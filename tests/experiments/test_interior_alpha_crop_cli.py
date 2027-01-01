"""Regression tests for Issue #77 + #76 crop_detail -> interior_alpha ordering and CLI track.

Verifies with Python 3.12 stdlib only (zero GPU, zero network, zero writes outside
`tempfile.TemporaryDirectory()`):
  1. `DiffusersInferenceEngine` (mocked CUDA stack):
     - Runs `run_crop_detail_refinement` BEFORE `apply_interior_material_translucency`
       on the intact opaque/base straight-alpha `output_image`.
     - When coarse whole-canvas output renders flat pastel pink lace (`0%` carved) and
       the zoomed `crop_detail` pass introduces openwork lace contrast (both backdrop
       openings and shaded-pink SDXL pores), `apply_interior_material_translucency`
       carves lace pores cleanly while keeping 0 holes on opaque wood/metal, 0 px changed
       outside active lasso `region_mask_weights`, 0 px changed on transparent bg, and
       passing multi-background fringe checks (under both `preserve` and `refine`).
     - Zero regression when `crop_detail_mode="off"` or `synthesis_mode="layout_guided"`.
  2. `StubInferenceEngine`:
     - Same `run_crop_detail_refinement` -> `apply_interior_material_translucency` order,
       exact straight-alpha input to `crop_detail`, lace pore carving strictly after
       crop refinement, 0 holes on wood/metal, 0 px outside lasso, and zero regression
       when `crop_detail_mode="off"` or `synthesis_mode="layout_guided"`.
  3. `experiments/compare_interior_alpha.py`:
     - `--help` advertises `--crop-detail-mode` and `--include-crop-detail-comparison`.
     - `--dry-run --size 64 --include-crop-detail-comparison` schema, side-by-side
       `crop_detail_comparison` metrics, 3-row contact sheet, 1-to-1 PNG CRC/IHDR/SHA-256
       completeness in `manifest["artifacts"]`, and strict safety invariants.
     - Backward-compatible defaults (`--crop-detail-mode off`) and validation errors.
     - Mocked Diffusers Wave-3 scenario confirming positive `lace_transparent_ratio_delta`
       and `lace_luma_std_delta` under `auto_crop_force` vs `auto`.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
        tests/experiments/test_interior_alpha_crop_cli.py -v
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from typing import Any, Callable, Sequence
from unittest import mock
import zlib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from experiments import compare_interior_alpha as mod77
from server.inference import diffusers_engine as diffusers_mod
from server.inference import stub_engine as stub_mod
from server.inference.base import InferenceEngineConfig, InferenceOutput, ModelMetadata
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.interior_alpha import check_multi_background_fringe
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "compare_interior_alpha.py"
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _snapshot_experiments_runs() -> frozenset[str]:
    if not EXPERIMENTS_RUNS_DIR.exists():
        return frozenset()
    return frozenset(
        str(p.relative_to(EXPERIMENTS_RUNS_DIR))
        for p in EXPERIMENTS_RUNS_DIR.rglob("*")
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_png_strict(path: Path) -> tuple[int, int, int]:
    """Validate PNG signature, IHDR, chunk CRCs, decompressed IDAT size, and IEND."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature in {path}")
    pos = 8
    idx = 0
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        p_start = pos + 8
        p_end = p_start + length
        crc_end = p_end + 4
        payload = data[p_start:p_end]
        expected_crc = struct.unpack(">I", data[p_end:crc_end])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on chunk {ctype!r} in {path}")
        if idx == 0:
            if ctype != b"IHDR" or length != 13:
                raise AssertionError(f"First chunk is not 13-byte IHDR in {path}")
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            if length != 0:
                raise AssertionError(f"Non-empty IEND in {path}")
            saw_iend = True
            pos = crc_end
            break
        pos = crc_end
        idx += 1
    if ihdr is None or not saw_iend or pos != len(data) or not idat_parts:
        raise AssertionError(f"Incomplete PNG structure in {path}")
    w, h, bit_depth, color_type, comp, flt, inter = ihdr
    if bit_depth != 8 or color_type not in (2, 6) or (comp, flt, inter) != (0, 0, 0):
        raise AssertionError(f"Unexpected PNG IHDR values in {path}: {ihdr}")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) != h * (1 + w * channels):
        raise AssertionError(f"Decompressed IDAT mismatch in {path}")
    return w, h, color_type


def _make_rect_mask(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    weight: int = 255,
) -> bytes:
    buf = bytearray(width * height)
    row = bytes((weight,)) * (x1 - x0)
    for y in range(y0, y1):
        off = y * width + x0
        buf[off : off + len(row)] = row
    return bytes(buf)


def _build_three_material_crop_scene(
    width: int = 128,
    height: int = 128,
) -> tuple[RgbaImage, tuple[MaterialSpec, ...], dict[str, bytes], bytes]:
    """128x128 straight-alpha scene with wood, metal, and flat pink lace + active lasso.

    Layout (transparent `(0, 0, 0, 0)` outside `[8..120)x[8..120)`):
      - `mat_wood`:  x in [8..60),  y in [8..60)   (52x52 = 2704 px = 16.5% <= 20%)
      - `mat_metal`: x in [68..120), y in [8..60)  (52x52 = 2704 px = 16.5% <= 20%)
      - `mat_lace`:  x in [8..60),  y in [68..120) (52x52 = 2704 px = 16.5% <= 20%)
        Flat solid pink `(255, 212, 212)` in input (zero holes in coarse sketch).
      - `lasso`:     covers x in [0..96), y in [0..104) so:
          * ALL of `mat_wood` is inside lasso,
          * left half of `mat_metal` is inside lasso and right strip (`x >= 96`) is outside,
          * top 36px of `mat_lace` (`y in [68..104)`) is inside lasso and bottom strip
            (`y in [104..120)`) is strictly outside lasso!
    """
    px = bytearray(width * height * 4)
    m_wood = _make_rect_mask(width, height, 8, 8, 60, 60)
    m_metal = _make_rect_mask(width, height, 68, 8, 120, 60)
    m_lace = _make_rect_mask(width, height, 8, 68, 60, 120)
    lasso = _make_rect_mask(width, height, 0, 0, 96, 104)

    for idx in range(width * height):
        o = idx * 4
        if m_wood[idx]:
            px[o : o + 4] = bytes((139, 90, 43, 255))
        elif m_metal[idx]:
            px[o : o + 4] = bytes((176, 184, 193, 255))
        elif m_lace[idx]:
            px[o : o + 4] = bytes((255, 212, 212, 255))

    img = RgbaImage(width=width, height=height, pixels=bytes(px))
    mats = (
        MaterialSpec(
            id="mat_wood",
            name="Carved Wood",
            prompt="opaque carved dark oak wood panel with natural timber grain",
            color="#8B5A2B",
            palette_colors=("#8B5A2B",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(width, height, m_wood),
            mask_weights=m_wood,
        ),
        MaterialSpec(
            id="mat_metal",
            name="Brushed Metal",
            prompt="opaque brushed polished silver metal plate with bright specular highlight",
            color="#B0B8C1",
            palette_colors=("#B0B8C1",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(width, height, m_metal),
            mask_weights=m_metal,
        ),
        MaterialSpec(
            id="mat_lace",
            name="Floral Lace",
            prompt="delicate pale pink openwork floral lace mesh with fine embroidered holes and airy threads",
            color="#FFD4D4",
            palette_colors=("#FFD4D4",),
            opacity=0.85,
            mask_image=mask_weights_to_rgba_image(width, height, m_lace),
            mask_weights=m_lace,
        ),
    )
    masks = {"mat_wood": m_wood, "mat_metal": m_metal, "mat_lace": m_lace}
    return img, mats, masks, lasso


def _render_openwork_lace_rgb(
    width: int,
    height: int,
    *,
    pore_style: str = "backdrop_white",
    cell_period: int = 24,
    hole_radius: float = 5.5,
) -> bytes:
    """Synthesize upscaled high-res openwork lace RGB (either white openings or SDXL shaded pores)."""
    out = bytearray(width * height * 3)
    half = (cell_period - 1) * 0.5
    for y in range(height):
        ly = (y % cell_period) - half
        row = y * width
        for x in range(width):
            lx = (x % cell_period) - half
            d = math.hypot(lx, ly)
            o3 = (row + x) * 3
            if pore_style == "backdrop_white":
                if d <= hole_radius:
                    out[o3] = 255
                    out[o3 + 1] = 255
                    out[o3 + 2] = 255
                else:
                    out[o3] = 248
                    out[o3 + 1] = 198
                    out[o3 + 2] = 204
            elif pore_style == "shaded_sdxl_pores":
                # Zero pure-white (>=235) pixels: shaded neutral recessed pores between pink threads
                if d <= hole_radius:
                    out[o3] = 164
                    out[o3 + 1] = 158
                    out[o3 + 2] = 160
                elif d <= hole_radius + 2.0:
                    t = (d - hole_radius) / 2.0
                    out[o3] = int(round(164.0 * (1.0 - t) + 232.0 * t))
                    out[o3 + 1] = int(round(158.0 * (1.0 - t) + 190.0 * t))
                    out[o3 + 2] = int(round(160.0 * (1.0 - t) + 196.0 * t))
                else:
                    out[o3] = 232
                    out[o3 + 1] = 190
                    out[o3 + 2] = 196
            else:
                raise ValueError(f"Unknown pore_style {pore_style!r}")
    return bytes(out)


def _render_detailed_opaque_crop_rgb(
    width: int,
    height: int,
    *,
    kind: str,
) -> bytes:
    """Render high-contrast opaque wood/metal crop including white specular streaks (must carve 0 holes)."""
    out = bytearray(width * height * 3)
    for y in range(height):
        row = y * width
        for x in range(width):
            o3 = (row + x) * 3
            if kind == "metal":
                # Brushed silver with bright pure-white specular highlight patches
                if (x % 32) in range(10, 20) and (y % 32) in range(10, 20):
                    out[o3], out[o3 + 1], out[o3 + 2] = 255, 255, 255
                else:
                    v = 168 + ((x + y) % 24)
                    out[o3], out[o3 + 1], out[o3 + 2] = v, v + 4, min(255, v + 10)
            else:
                # Carved oak wood grain with bright highlight knots
                if (x % 36) in range(12, 20) and (y % 36) in range(12, 20):
                    out[o3], out[o3 + 1], out[o3 + 2] = 255, 255, 255
                else:
                    delta = int(round(14.0 * math.sin(y * 0.25)))
                    out[o3] = max(0, min(255, 138 + delta))
                    out[o3 + 1] = max(0, min(255, 88 + delta // 2))
                    out[o3 + 2] = max(0, min(255, 42 + delta // 3))
    return bytes(out)


def _count_transparent_in_mask(img: RgbaImage, mask: bytes) -> int:
    px = img.pixels
    return sum(1 for i, mw in enumerate(mask) if mw > 0 and px[i * 4 + 3] == 0)


def _count_alpha_mismatch_in_mask(a: RgbaImage, b: RgbaImage, mask: bytes) -> int:
    pa, pb = a.pixels, b.pixels
    return sum(1 for i, mw in enumerate(mask) if mw > 0 and pa[i * 4 + 3] != pb[i * 4 + 3])


def _count_diff_outside_mask(a: RgbaImage, b: RgbaImage, mask: bytes) -> int:
    pa, pb = a.pixels, b.pixels
    return sum(
        1
        for i, mw in enumerate(mask)
        if mw == 0 and pa[i * 4 : i * 4 + 4] != pb[i * 4 : i * 4 + 4]
    )


def _count_transparent_bg_and_canonical_errors(
    orig: RgbaImage,
    out: RgbaImage,
) -> tuple[int, int]:
    pi, po = orig.pixels, out.pixels
    bg_changed = 0
    non_canonical = 0
    for o in range(0, len(pi), 4):
        if pi[o + 3] == 0 and po[o : o + 4] != b"\x00\x00\x00\x00":
            bg_changed += 1
        if po[o + 3] == 0 and po[o : o + 4] != b"\x00\x00\x00\x00":
            non_canonical += 1
    return bg_changed, non_canonical


def _build_fake_diffusers_stack(
    *,
    pore_style: str = "backdrop_white",
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build mocked torch + diffusers + PIL stack reproducing the Wave-3 lace crop scenario.

    - Coarse whole-canvas pass (`"crisp fine detail"` not in prompt): renders FLAT solid pink
      in `mat_lace` (zero pores), solid oak in `mat_wood`, solid silver in `mat_metal`.
    - Zoomed crop-detail pass (`"crisp fine detail"` in prompt): renders high-resolution
      openwork floral lace pores for `mat_lace` and detailed specular wood/metal for opaque
      materials!
    """
    trace: dict[str, Any] = {"calls": []}

    class FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _other: "FakeEvent") -> float:
            return 11.5

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakeInferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(
            total_memory=40 * 1024 * 1024 * 1024
        ),
        reset_peak_memory_stats=lambda idx=0: None,
        max_memory_allocated=lambda idx=0: 7_500_000_000,
        max_memory_reserved=lambda idx=0: 8_500_000_000,
        memory_allocated=lambda idx=0: 6_500_000_000,
        memory_reserved=lambda idx=0: 7_500_000_000,
        synchronize=lambda idx=0: None,
        empty_cache=lambda: None,
        Event=FakeEvent,
        OutOfMemoryError=RuntimeError,
    )
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        Generator=FakeGenerator,
        inference_mode=FakeInferenceMode,
    )

    class FakePil:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePil":
            if mode == self.mode:
                return self
            return FakePil(mode, self.size, self._data)

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePil(mode, size, data),
    )

    class FakeSched:
        def __init__(self) -> None:
            self.config = {"beta_schedule": "scaled_linear"}

        @classmethod
        def from_config(cls, _cfg: Any) -> "FakeSched":
            return cls()

    class FakePipe:
        def __init__(self) -> None:
            self.scheduler = FakeSched()
            self.vae = types.SimpleNamespace(config=types.SimpleNamespace(scaling_factor=0.13025))
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FakePipe":
            return cls()

        def to(self, *args: Any, **kwargs: Any) -> "FakePipe":
            return self

        def enable_vae_slicing(self) -> None:
            pass

        def load_lora_weights(self, *args: Any, **kwargs: Any) -> None:
            pass

        def fuse_lora(self, *args: Any, **kwargs: Any) -> None:
            pass

        def set_adapters(self, *args: Any, **kwargs: Any) -> None:
            pass

        def enable_lora(self) -> None:
            pass

        def disable_lora(self) -> None:
            pass

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePil,
            strength: float = 0.65,
            num_inference_steps: int = 8,
            guidance_scale: float = 7.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
        ) -> Any:
            w, h = image.size
            low = (prompt or "").lower()
            is_crop_pass = "crisp fine detail" in low
            trace["calls"].append(
                {
                    "prompt": prompt,
                    "size": (w, h),
                    "is_crop_pass": is_crop_pass,
                    "strength": strength,
                }
            )
            if is_crop_pass:
                if "lace" in low or "mesh" in low or "openwork" in low:
                    out_rgb = _render_openwork_lace_rgb(w, h, pore_style=pore_style)
                elif "metal" in low or "silver" in low:
                    out_rgb = _render_detailed_opaque_crop_rgb(w, h, kind="metal")
                else:
                    out_rgb = _render_detailed_opaque_crop_rgb(w, h, kind="wood")
            else:
                # Whole-canvas coarse pass: flat solid pastel pink lace (ZERO pores, replicating Wave 3!)
                if "lace" in low or "mesh" in low or "openwork" in low:
                    out_rgb = bytes((252, 214, 216)) * (w * h)
                elif "metal" in low or "silver" in low:
                    out_rgb = bytes((176, 184, 193)) * (w * h)
                elif "wood" in low or "oak" in low:
                    out_rgb = bytes((139, 90, 43)) * (w * h)
                else:
                    out_rgb = image.tobytes()
            return types.SimpleNamespace(images=[FakePil("RGB", (w, h), out_rgb)])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakePipe,
        EulerDiscreteScheduler=FakeSched,
        EulerAncestralDiscreteScheduler=FakeSched,
        DPMSolverMultistepScheduler=FakeSched,
        DDIMScheduler=FakeSched,
        LCMScheduler=FakeSched,
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, trace


# ---------------------------------------------------------------------------
# 1. DiffusersInferenceEngine ordering tests
# ---------------------------------------------------------------------------


class TestDiffusersCropDetailBeforeInteriorAlphaOrdering(unittest.TestCase):
    def _make_engine(
        self,
        *,
        silhouette_mode: str = "preserve",
        pore_style: str = "backdrop_white",
    ) -> tuple[DiffusersInferenceEngine, dict[str, Any]]:
        fake_torch, fake_diffusers, fake_pil, trace = _build_fake_diffusers_stack(
            pore_style=pore_style
        )
        cfg = InferenceEngineConfig(
            backend="diffusers",
            device="cuda",
            silhouette_mode=silhouette_mode,
            regional_strategy="pixel",
            use_prompt_cache=False,
            use_preview_tiny_vae=False,
        )
        eng = DiffusersInferenceEngine(
            cfg,
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        eng.load()
        return eng, trace

    def test_crop_detail_runs_before_interior_alpha_and_carves_zoomed_lace_pores(self) -> None:
        img, mats, masks, _ = _build_three_material_crop_scene()

        for pore_style in ("backdrop_white", "shaded_sdxl_pores"):
            for cdm in ("auto", "force"):
                with self.subTest(pore_style=pore_style, crop_detail_mode=cdm):
                    eng, trace = self._make_engine(
                        silhouette_mode="preserve",
                        pore_style=pore_style,
                    )

                    # Baseline: crop_detail_mode="off" -> coarse flat pink lace carves 0%
                    req_off = GenerateRequest(
                        request_id=f"diff-off-{pore_style}-{cdm}",
                        layer_id="layer_01",
                        edit_revision=1,
                        mode="finish",
                        image=img,
                        global_prompt="detailed game material swatch on white studio backdrop",
                        negative_prompt="",
                        materials=mats,
                        region_mask_image=None,
                        region_mask_weights=None,
                        reference_image=None,
                        settings=GenerationSettings(
                            steps=12,
                            strength=0.65,
                            guidance_scale=7.5,
                            seed=42,
                            crop_detail_mode="off",
                            interior_alpha_mode="auto",
                        ),
                    )
                    out_off = eng.generate(req_off, cancel_event=threading.Event())
                    self.assertFalse(out_off.applied_settings["crop_detail_applied"])
                    self.assertEqual(out_off.applied_settings["crop_detail_rois_processed"], 0)
                    self.assertEqual(_count_transparent_in_mask(out_off.image, masks["mat_lace"]), 0)
                    self.assertEqual(_count_transparent_in_mask(out_off.image, masks["mat_wood"]), 0)
                    self.assertEqual(_count_transparent_in_mask(out_off.image, masks["mat_metal"]), 0)

                    # With crop_detail_mode="auto"/"force" -> crop_detail runs FIRST on intact
                    # straight-alpha output_image, THEN apply_interior_material_translucency carves
                    # the zoomed lace pores!
                    call_order: list[str] = []
                    crop_input_alpha: list[bytes] = []
                    orig_crop_fn = diffusers_mod.run_crop_detail_refinement
                    orig_ia_fn = diffusers_mod.apply_interior_material_translucency

                    def _spy_crop(*args: Any, **kwargs: Any) -> Any:
                        call_order.append("run_crop_detail_refinement")
                        base_img = args[0]
                        crop_input_alpha.append(base_img.pixels[3::4])
                        return orig_crop_fn(*args, **kwargs)

                    def _spy_ia(*args: Any, **kwargs: Any) -> Any:
                        call_order.append("apply_interior_material_translucency")
                        return orig_ia_fn(*args, **kwargs)

                    trace["calls"].clear()
                    req_crop = GenerateRequest(
                        request_id=f"diff-crop-{pore_style}-{cdm}",
                        layer_id="layer_01",
                        edit_revision=2,
                        mode="finish",
                        image=img,
                        global_prompt="detailed game material swatch on white studio backdrop",
                        negative_prompt="",
                        materials=mats,
                        region_mask_image=None,
                        region_mask_weights=None,
                        reference_image=None,
                        settings=GenerationSettings(
                            steps=12,
                            strength=0.65,
                            guidance_scale=7.5,
                            seed=42,
                            crop_detail_mode=cdm,
                            interior_alpha_mode="auto",
                        ),
                    )
                    with (
                        mock.patch.object(diffusers_mod, "run_crop_detail_refinement", side_effect=_spy_crop),
                        mock.patch.object(
                            diffusers_mod, "apply_interior_material_translucency", side_effect=_spy_ia
                        ),
                    ):
                        out_crop = eng.generate(req_crop, cancel_event=threading.Event())

                    self.assertEqual(
                        call_order,
                        ["run_crop_detail_refinement", "apply_interior_material_translucency"],
                    )
                    # crop_detail received exact intact straight-alpha input (0 pre-carved holes)
                    self.assertEqual(len(crop_input_alpha), 1)
                    self.assertEqual(crop_input_alpha[0], img.pixels[3::4])

                    self.assertTrue(out_crop.applied_settings["crop_detail_applied"])
                    self.assertEqual(out_crop.applied_settings["crop_detail_rois_processed"], 3)
                    self.assertTrue(out_crop.applied_settings["interior_alpha_applied"])

                    # Zoomed lace pores were carved cleanly AFTER crop_detail!
                    lace_carved = _count_transparent_in_mask(out_crop.image, masks["mat_lace"])
                    lace_total = masks["mat_lace"].count(255)
                    self.assertGreater(
                        lace_carved,
                        lace_total // 20,
                        f"Expected >5% carved lace pores for {pore_style}/{cdm}, got {lace_carved}/{lace_total}",
                    )
                    # Opaque wood & metal MUST still carve 0 holes despite specular white streaks!
                    self.assertEqual(_count_transparent_in_mask(out_crop.image, masks["mat_wood"]), 0)
                    self.assertEqual(_count_transparent_in_mask(out_crop.image, masks["mat_metal"]), 0)
                    self.assertEqual(_count_alpha_mismatch_in_mask(img, out_crop.image, masks["mat_wood"]), 0)
                    self.assertEqual(_count_alpha_mismatch_in_mask(img, out_crop.image, masks["mat_metal"]), 0)

                    # Transparent background invariants & multi-background fringe check
                    bg_chg, non_canon = _count_transparent_bg_and_canonical_errors(img, out_crop.image)
                    self.assertEqual(bg_chg, 0)
                    self.assertEqual(non_canon, 0)
                    fringe = check_multi_background_fringe(
                        out_crop.image,
                        mask_weights=masks["mat_lace"],
                        backgrounds=((255, 255, 255), (0, 0, 0), (34, 197, 94)),
                    )
                    self.assertTrue(fringe["passed"], msg=str(fringe))
                    self.assertEqual(fringe["max_transparent_bleed"], 0.0)

    def test_crop_detail_before_interior_alpha_preserves_lasso_invariance(self) -> None:
        img, mats, masks, lasso = _build_three_material_crop_scene()
        lasso_img = mask_weights_to_rgba_image(img.width, img.height, lasso)

        for sil_mode in ("preserve", "refine"):
            with self.subTest(silhouette_mode=sil_mode):
                eng, _ = self._make_engine(
                    silhouette_mode=sil_mode,
                    pore_style="backdrop_white",
                )
                call_order: list[str] = []
                orig_crop_fn = diffusers_mod.run_crop_detail_refinement
                orig_ia_fn = diffusers_mod.apply_interior_material_translucency

                def _spy_crop(*args: Any, **kwargs: Any) -> Any:
                    call_order.append("run_crop_detail_refinement")
                    return orig_crop_fn(*args, **kwargs)

                def _spy_ia(*args: Any, **kwargs: Any) -> Any:
                    call_order.append("apply_interior_material_translucency")
                    return orig_ia_fn(*args, **kwargs)

                req = GenerateRequest(
                    request_id=f"diff-lasso-{sil_mode}",
                    layer_id="layer_lasso",
                    edit_revision=1,
                    mode="finish",
                    image=img,
                    global_prompt="detailed game material swatch",
                    negative_prompt="",
                    materials=mats,
                    region_mask_image=lasso_img,
                    region_mask_weights=lasso,
                    reference_image=None,
                    settings=GenerationSettings(
                        steps=12,
                        strength=0.65,
                        guidance_scale=7.5,
                        seed=42,
                        crop_detail_mode="force",
                        interior_alpha_mode="auto",
                    ),
                )
                with (
                    mock.patch.object(diffusers_mod, "run_crop_detail_refinement", side_effect=_spy_crop),
                    mock.patch.object(
                        diffusers_mod, "apply_interior_material_translucency", side_effect=_spy_ia
                    ),
                ):
                    out = eng.generate(req, cancel_event=threading.Event())

                self.assertEqual(
                    call_order,
                    ["run_crop_detail_refinement", "apply_interior_material_translucency"],
                )
                # Strictly 0 px changed outside lasso (including bottom strip of mat_lace and right strip of mat_metal)
                self.assertEqual(_count_diff_outside_mask(img, out.image, lasso), 0)
                # Lace inside lasso carved cleanly
                lace_in_lasso = bytes(a & b for a, b in zip(masks["mat_lace"], lasso))
                self.assertGreater(_count_transparent_in_mask(out.image, lace_in_lasso), 50)
                # 0 holes on wood & metal inside lasso
                wood_in_lasso = bytes(a & b for a, b in zip(masks["mat_wood"], lasso))
                metal_in_lasso = bytes(a & b for a, b in zip(masks["mat_metal"], lasso))
                self.assertEqual(_count_transparent_in_mask(out.image, wood_in_lasso), 0)
                self.assertEqual(_count_transparent_in_mask(out.image, metal_in_lasso), 0)
                bg_chg, non_canon = _count_transparent_bg_and_canonical_errors(img, out.image)
                if sil_mode == "preserve":
                    self.assertEqual(bg_chg, 0)
                self.assertEqual(non_canon, 0)

    def test_zero_regression_when_crop_detail_off_or_layout_guided(self) -> None:
        img, mats, masks, _ = _build_three_material_crop_scene()
        eng, _ = self._make_engine(silhouette_mode="preserve", pore_style="backdrop_white")

        # 1) crop_detail_mode="off" -> never invokes run_crop_detail_refinement
        req_off = GenerateRequest(
            request_id="diff-off-noreg",
            layer_id="layer_01",
            edit_revision=1,
            mode="finish",
            image=img,
            global_prompt="game swatch",
            negative_prompt="",
            materials=mats,
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=GenerationSettings(
                steps=10,
                strength=0.65,
                guidance_scale=7.5,
                seed=42,
                crop_detail_mode="off",
                interior_alpha_mode="auto",
            ),
        )
        with mock.patch.object(diffusers_mod, "run_crop_detail_refinement") as spy_crop:
            out_off = eng.generate(req_off, cancel_event=threading.Event())
            spy_crop.assert_not_called()
        self.assertFalse(out_off.applied_settings["crop_detail_applied"])
        self.assertEqual(out_off.applied_settings["crop_detail_rois_processed"], 0)
        self.assertEqual(_count_transparent_in_mask(out_off.image, masks["mat_wood"]), 0)
        self.assertEqual(_count_transparent_in_mask(out_off.image, masks["mat_metal"]), 0)

        # 2) synthesis_mode="layout_guided" with crop_detail_mode="force" -> suppresses crop_detail
        req_lg = GenerateRequest(
            request_id="diff-lg-noreg",
            layer_id="layer_01",
            edit_revision=2,
            mode="finish",
            image=img,
            global_prompt="game swatch",
            negative_prompt="",
            materials=mats,
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=GenerationSettings(
                steps=10,
                strength=0.65,
                guidance_scale=7.5,
                seed=42,
                synthesis_mode="layout_guided",
                crop_detail_mode="force",
                interior_alpha_mode="auto",
            ),
        )
        with mock.patch.object(diffusers_mod, "run_crop_detail_refinement") as spy_crop:
            out_lg = eng.generate(req_lg, cancel_event=threading.Event())
            spy_crop.assert_not_called()
        self.assertTrue(out_lg.applied_settings["layout_guided_applied"])
        self.assertFalse(out_lg.applied_settings["crop_detail_applied"])
        self.assertEqual(out_lg.applied_settings["crop_detail_rois_processed"], 0)


# ---------------------------------------------------------------------------
# 2. StubInferenceEngine ordering tests
# ---------------------------------------------------------------------------


class TestStubEngineCropDetailBeforeInteriorAlphaOrdering(unittest.TestCase):
    def test_stub_crop_detail_runs_before_interior_alpha_and_carves_zoomed_lace_pores(self) -> None:
        img, mats, masks, lasso = _build_three_material_crop_scene()
        lasso_img = mask_weights_to_rgba_image(img.width, img.height, lasso)

        eng = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        eng.load()

        orig_stylize = stub_mod._stylize_rgb_with_prompt
        orig_crop_fn = stub_mod.run_crop_detail_refinement
        orig_ia_fn = stub_mod.apply_interior_material_translucency

        def _crop_injecting_stylize(padded_rgb: bytes, **kwargs: Any) -> bytes:
            prompt = str(kwargs.get("prompt") or "").lower()
            if "crisp fine detail" in prompt:
                # Upscaled crop pass: determine square/rect size from len(padded_rgb)//3
                # and render crisp openwork lace contrast (or high-contrast wood/metal)!
                px_n = len(padded_rgb) // 3
                side = int(round(math.sqrt(px_n)))
                if side * side == px_n:
                    cw, ch = side, side
                else:
                    cw, ch = px_n, 1
                if "lace" in prompt or "mesh" in prompt or "openwork" in prompt:
                    return _render_openwork_lace_rgb(cw, ch, pore_style="shaded_sdxl_pores")
                if "metal" in prompt or "silver" in prompt:
                    return _render_detailed_opaque_crop_rgb(cw, ch, kind="metal")
                return _render_detailed_opaque_crop_rgb(cw, ch, kind="wood")
            return orig_stylize(padded_rgb, **kwargs)

        # Simulate coarse whole-canvas output having ZERO lace pores (flat pink) by making
        # `_prepare_stub_lace_backdrop_rgb` pass through unchanged; ONLY crop_detail injects pores!
        with (
            mock.patch.object(
                stub_mod, "_prepare_stub_lace_backdrop_rgb", side_effect=lambda _o, rgb, *_a: rgb
            ),
            mock.patch.object(stub_mod, "_stylize_rgb_with_prompt", side_effect=_crop_injecting_stylize),
        ):
            # A) crop_detail_mode="off" -> flat pink coarse lace carves 0 px
            req_off = GenerateRequest(
                request_id="stub-off",
                layer_id="layer_stub",
                edit_revision=1,
                mode="finish",
                image=img,
                global_prompt="detailed game material swatch",
                negative_prompt="",
                materials=mats,
                region_mask_image=lasso_img,
                region_mask_weights=lasso,
                reference_image=None,
                settings=GenerationSettings(
                    steps=8,
                    strength=0.65,
                    guidance_scale=7.5,
                    seed=42,
                    crop_detail_mode="off",
                    interior_alpha_mode="auto",
                ),
            )
            out_off = eng.generate(req_off, cancel_event=threading.Event())
            self.assertFalse(out_off.applied_settings["crop_detail_applied"])
            self.assertEqual(_count_transparent_in_mask(out_off.image, masks["mat_lace"]), 0)
            self.assertEqual(_count_diff_outside_mask(img, out_off.image, lasso), 0)

            # B) crop_detail_mode="auto" and "force" -> run_crop_detail_refinement runs FIRST on
            # intact straight-alpha output_image, THEN apply_interior_material_translucency carves
            # the newly introduced lace pores!
            for cdm in ("auto", "force"):
                with self.subTest(crop_detail_mode=cdm):
                    call_order: list[str] = []
                    crop_input_alpha: list[bytes] = []

                    def _spy_crop(*args: Any, **kwargs: Any) -> Any:
                        call_order.append("run_crop_detail_refinement")
                        crop_input_alpha.append(args[0].pixels[3::4])
                        return orig_crop_fn(*args, **kwargs)

                    def _spy_ia(*args: Any, **kwargs: Any) -> Any:
                        call_order.append("apply_interior_material_translucency")
                        return orig_ia_fn(*args, **kwargs)

                    req_crop = GenerateRequest(
                        request_id=f"stub-{cdm}",
                        layer_id="layer_stub",
                        edit_revision=2,
                        mode="finish",
                        image=img,
                        global_prompt="detailed game material swatch",
                        negative_prompt="",
                        materials=mats,
                        region_mask_image=lasso_img,
                        region_mask_weights=lasso,
                        reference_image=None,
                        settings=GenerationSettings(
                            steps=8,
                            strength=0.65,
                            guidance_scale=7.5,
                            seed=42,
                            crop_detail_mode=cdm,
                            interior_alpha_mode="auto",
                        ),
                    )
                    with (
                        mock.patch.object(stub_mod, "run_crop_detail_refinement", side_effect=_spy_crop),
                        mock.patch.object(
                            stub_mod, "apply_interior_material_translucency", side_effect=_spy_ia
                        ),
                    ):
                        out_crop = eng.generate(req_crop, cancel_event=threading.Event())

                    self.assertEqual(
                        call_order,
                        ["run_crop_detail_refinement", "apply_interior_material_translucency"],
                    )
                    self.assertEqual(len(crop_input_alpha), 1)
                    self.assertEqual(crop_input_alpha[0], img.pixels[3::4])
                    self.assertTrue(out_crop.applied_settings["crop_detail_applied"])
                    self.assertEqual(out_crop.applied_settings["crop_detail_rois_processed"], 3)
                    self.assertTrue(out_crop.applied_settings["interior_alpha_applied"])

                    # Lace pores inside lasso carved cleanly; bottom lace strip outside lasso untouched
                    lace_in_lasso = bytes(a & b for a, b in zip(masks["mat_lace"], lasso))
                    self.assertGreater(_count_transparent_in_mask(out_crop.image, lace_in_lasso), 50)
                    # 0 holes on opaque wood & metal
                    self.assertEqual(_count_transparent_in_mask(out_crop.image, masks["mat_wood"]), 0)
                    self.assertEqual(_count_transparent_in_mask(out_crop.image, masks["mat_metal"]), 0)
                    self.assertEqual(_count_alpha_mismatch_in_mask(img, out_crop.image, masks["mat_wood"]), 0)
                    self.assertEqual(_count_alpha_mismatch_in_mask(img, out_crop.image, masks["mat_metal"]), 0)
                    # Strictly 0 px outside lasso & 0 transparent bg drift
                    self.assertEqual(_count_diff_outside_mask(img, out_crop.image, lasso), 0)
                    bg_chg, non_canon = _count_transparent_bg_and_canonical_errors(img, out_crop.image)
                    self.assertEqual(bg_chg, 0)
                    self.assertEqual(non_canon, 0)
                    fringe = check_multi_background_fringe(
                        out_crop.image,
                        mask_weights=lace_in_lasso,
                        backgrounds=((255, 255, 255), (0, 0, 0), (34, 197, 94)),
                    )
                    self.assertTrue(fringe["passed"], msg=str(fringe))

    def test_stub_zero_regression_when_crop_detail_off_or_layout_guided(self) -> None:
        img, mats, masks, _ = _build_three_material_crop_scene()
        eng = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        eng.load()

        req_lg = GenerateRequest(
            request_id="stub-lg",
            layer_id="layer_stub",
            edit_revision=1,
            mode="finish",
            image=img,
            global_prompt="game swatch",
            negative_prompt="",
            materials=mats,
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=GenerationSettings(
                steps=6,
                strength=0.65,
                guidance_scale=7.5,
                seed=42,
                synthesis_mode="layout_guided",
                crop_detail_mode="force",
                interior_alpha_mode="auto",
            ),
        )
        with mock.patch.object(stub_mod, "run_crop_detail_refinement") as spy_crop:
            out_lg = eng.generate(req_lg, cancel_event=threading.Event())
            spy_crop.assert_not_called()
        self.assertTrue(out_lg.applied_settings["layout_guided_applied"])
        self.assertFalse(out_lg.applied_settings["crop_detail_applied"])
        self.assertEqual(out_lg.applied_settings["crop_detail_rois_processed"], 0)


# ---------------------------------------------------------------------------
# 3. experiments/compare_interior_alpha.py CLI tests
# ---------------------------------------------------------------------------


class TestCompareInteriorAlphaCropDetailCli(unittest.TestCase):
    def _run_cli(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        return subprocess.run(
            [sys.executable, "-B", str(CLI_SCRIPT), *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30.0,
        )

    def _assert_complete_png_manifest(self, out_dir: Path, manifest: dict[str, Any]) -> None:
        artifacts = manifest["artifacts"]
        disk_pngs = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.png"))
        self.assertGreater(len(disk_pngs), 0)

        listed = [e["path"] for e in artifacts["png_files"]]
        self.assertEqual(len(listed), len(set(listed)))
        self.assertEqual(sorted(listed), disk_pngs)
        self.assertEqual(sorted(artifacts["by_path"].keys()), disk_pngs)
        self.assertEqual(sorted(artifacts["sha256"].keys()), disk_pngs)
        self.assertEqual(artifacts["png_count"], len(disk_pngs))

        for entry in artifacts["png_files"]:
            rel = entry["path"]
            png_path = out_dir / rel
            w, h, _ct = _validate_png_strict(png_path)
            sha = _sha256_file(png_path)
            self.assertRegex(entry["sha256"], SHA256_RE)
            self.assertEqual(entry["sha256"], sha)
            self.assertEqual(artifacts["by_path"][rel]["sha256"], sha)
            self.assertEqual(artifacts["sha256"][rel], sha)
            self.assertEqual((entry["width"], entry["height"]), (w, h))
            self.assertEqual(entry["bytes"], png_path.stat().st_size)

        for rec in manifest["records"]:
            rel = rec["output_png"]
            self.assertIn(rel, artifacts["sha256"])
            self.assertEqual(rec["output_sha256"], artifacts["sha256"][rel])
            for bg_info in rec["background_previews"].values():
                self.assertIn(bg_info["path"], artifacts["sha256"])
                self.assertEqual(bg_info["sha256"], artifacts["sha256"][bg_info["path"]])

    def test_help_exposes_crop_detail_flags(self) -> None:
        proc = self._run_cli(["--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        self.assertIn("--crop-detail-mode", proc.stdout)
        self.assertIn("--include-crop-detail-comparison", proc.stdout)

    def test_dry_run_include_crop_detail_comparison_schema_png_sha256_and_invariants(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i77_crop_cmp_") as td:
            root = Path(td)
            out_cmp = root / "with_crop_cmp"
            out_base = root / "baseline"

            proc_cmp = self._run_cli(
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--seed",
                    "42",
                    "--modes",
                    "preview",
                    "finish",
                    "--include-crop-detail-comparison",
                    "--output-dir",
                    str(out_cmp),
                ]
            )
            self.assertEqual(proc_cmp.returncode, 0, proc_cmp.stderr)
            stdout_summary = json.loads(proc_cmp.stdout)
            self.assertEqual(stdout_summary["execution_mode"], "dry_run")
            self.assertIs(stdout_summary["real_gpu_verified"], False)
            self.assertEqual(stdout_summary["png_count"], 17)

            manifest = json.loads((out_cmp / "manifest.json").read_text(encoding="utf-8"))
            summary = (out_cmp / "summary.md").read_text(encoding="utf-8")

            # Honesty & top-level schema
            self.assertEqual(manifest["execution_mode"], "dry_run")
            self.assertIs(manifest["real_gpu_verified"], False)
            self.assertEqual(manifest["backend"], "stub")
            self.assertEqual(manifest["device"], "cpu")
            self.assertIsNone(manifest["model_revision"])
            self.assertRegex(manifest["git_sha"], GIT_SHA_RE)
            self.assertEqual(manifest["crop_detail_mode"], "off")
            self.assertIs(manifest["include_crop_detail_comparison"], True)
            self.assertEqual(manifest["conditions"], ["preserve", "auto", "auto_crop_force"])
            self.assertEqual(len(manifest["records"]), 6)

            # Verify every auto_crop_force record
            crop_force_recs = [r for r in manifest["records"] if r["condition"] == "auto_crop_force"]
            self.assertEqual(len(crop_force_recs), 2)
            for rec in crop_force_recs:
                self.assertEqual(rec["interior_alpha_mode"], "auto")
                self.assertEqual(rec["crop_detail_mode"], "force")
                self.assertIs(rec["crop_detail_applied"], True)
                self.assertEqual(rec["crop_detail_rois_processed"], 4)
                self.assertIs(rec["interior_alpha_applied"], True)
                self.assertIs(rec["opaque_materials_zero_holes"], True)
                self.assertGreater(rec["lace_transparent_ratio"], 0.0)
                self.assertGreaterEqual(rec["lace_luma_std"], 0.0)
                self.assertIs(rec["overall_fringe"]["passed"], True)
                self.assertEqual(rec["transparent_bg_changed_pixels"], 0)
                self.assertEqual(rec["non_canonical_transparent_pixels"], 0)
                self.assertGreaterEqual(rec["gpu_ms"], 0.0)
                self.assertGreaterEqual(rec["wall_ms"], 0.0)

            # Side-by-side crop_detail_comparison summary structure
            cmp_block = manifest["crop_detail_comparison"]
            self.assertIsInstance(cmp_block, dict)
            self.assertEqual(set(cmp_block.keys()), {"preview", "finish"})
            for mode in ("preview", "finish"):
                conds = cmp_block[mode]["conditions"]
                self.assertEqual(set(conds.keys()), {"preserve", "auto", "auto_crop_force"})
                for cid in ("preserve", "auto", "auto_crop_force"):
                    entry = conds[cid]
                    for field in (
                        "lace_transparent_ratio",
                        "lace_luma_std",
                        "lace_visible_luma_std",
                        "overall_fringe_passed",
                        "lace_fringe_passed",
                        "opaque_materials_zero_holes",
                        "gpu_ms",
                        "wall_ms",
                    ):
                        self.assertIn(field, entry)
                delta = cmp_block[mode]["delta_auto_crop_force_vs_auto"]
                self.assertIsInstance(delta, dict)
                for dkey in (
                    "lace_transparent_ratio_delta",
                    "lace_luma_std_delta",
                    "gpu_ms_delta",
                    "wall_ms_delta",
                ):
                    self.assertIn(dkey, delta)

            # Invariants
            inv = manifest["invariants"]
            self.assertIs(inv["all_opaque_materials_zero_holes"], True)
            self.assertIs(inv["all_preserve_mode_zero_alpha_drift"], True)
            self.assertIs(inv["all_overall_fringe_passed"], True)
            self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
            self.assertEqual(inv["non_canonical_transparent_pixels_total"], 0)
            self.assertIs(inv["auto_crop_force_applied"], True)

            # Complete 1:1 PNG & SHA-256 verification including auto_crop_force PNGs
            self._assert_complete_png_manifest(out_cmp, manifest)
            for rel in (
                "alpha_preview_auto_crop_force.png",
                "alpha_finish_auto_crop_force.png",
                "alpha_finish_auto_crop_force_on_white.png",
                "alpha_finish_auto_crop_force_on_black.png",
                "alpha_finish_auto_crop_force_on_green.png",
            ):
                self.assertIn(rel, manifest["artifacts"]["sha256"])

            self.assertIn("Side-by-Side Crop-Detail Comparison", summary)
            self.assertIn("auto_crop_force", summary)

            # Compare contact sheet height against baseline (3 rows vs 2 rows!)
            proc_base = self._run_cli(
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--seed",
                    "42",
                    "--modes",
                    "preview",
                    "finish",
                    "--output-dir",
                    str(out_base),
                ]
            )
            self.assertEqual(proc_base.returncode, 0, proc_base.stderr)
            m_base = json.loads((out_base / "manifest.json").read_text(encoding="utf-8"))
            self.assertIs(m_base["include_crop_detail_comparison"], False)
            self.assertIsNone(m_base["crop_detail_comparison"])
            self.assertEqual(m_base["artifacts"]["png_count"], 12)
            sheet_cmp_w, sheet_cmp_h, _ = _validate_png_strict(
                out_cmp / "contact_sheet_issue77_backgrounds.png"
            )
            sheet_base_w, sheet_base_h, _ = _validate_png_strict(
                out_base / "contact_sheet_issue77_backgrounds.png"
            )
            self.assertEqual(sheet_cmp_w, sheet_base_w)
            self.assertGreater(sheet_cmp_h, sheet_base_h)

        self.assertEqual(_snapshot_experiments_runs(), runs_before)

    def test_crop_detail_mode_flag_and_validation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i77_cdm_flag_") as td:
            root = Path(td)
            for cdm in ("auto", "force"):
                out_dir = root / f"run_{cdm}"
                proc = self._run_cli(
                    [
                        "--dry-run",
                        "--size",
                        "64",
                        "--modes",
                        "preview",
                        "--crop-detail-mode",
                        cdm,
                        "--output-dir",
                        str(out_dir),
                    ]
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["crop_detail_mode"], cdm)
                self.assertIs(manifest["include_crop_detail_comparison"], False)
                self.assertEqual(len(manifest["records"]), 2)
                for rec in manifest["records"]:
                    self.assertEqual(rec["crop_detail_mode"], cdm)
                    self.assertIs(rec["crop_detail_applied"], True)
                    self.assertEqual(rec["crop_detail_rois_processed"], 4)
                self.assertIs(manifest["invariants"]["all_opaque_materials_zero_holes"], True)
                self.assertIs(manifest["invariants"]["all_preserve_mode_zero_alpha_drift"], True)
                self.assertIs(manifest["invariants"]["all_overall_fringe_passed"], True)
                self._assert_complete_png_manifest(out_dir, manifest)

            # Invalid --crop-detail-mode fails cleanly with exit code 2
            bad_proc = self._run_cli(["--dry-run", "--crop-detail-mode", "ultra"])
            self.assertEqual(bad_proc.returncode, 2)

    def test_mocked_diffusers_cli_auto_crop_force_improves_lace_openwork_over_flat_coarse(self) -> None:
        """End-to-end mocked Diffusers CLI check reproducing Wave-3 coarse flat lace -> zoomed carved lace."""
        with tempfile.TemporaryDirectory(prefix="assetink_i77_diff_cmp_") as td:
            out_dir = Path(td) / "run_diffusers"
            fake_torch, fake_diffusers, fake_pil, _ = _build_fake_diffusers_stack(
                pore_style="shaded_sdxl_pores"
            )

            class _WrappedDiffusersEngine(DiffusersInferenceEngine):
                def __init__(self, cfg: InferenceEngineConfig) -> None:
                    super().__init__(
                        InferenceEngineConfig(
                            backend="diffusers",
                            device="cuda",
                            model_id=cfg.model_id,
                            dtype=cfg.dtype,
                            silhouette_mode=cfg.silhouette_mode,
                            interior_alpha_mode=cfg.interior_alpha_mode,
                            crop_detail_mode=cfg.crop_detail_mode,
                            regional_strategy="pixel",
                            use_prompt_cache=False,
                            use_preview_tiny_vae=False,
                        ),
                        torch_module=fake_torch,
                        diffusers_module=fake_diffusers,
                        pil_image_module=fake_pil,
                    )

            with (
                mock.patch.object(mod77, "DiffusersInferenceEngine", _WrappedDiffusersEngine),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res = mod77.run_interior_alpha_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=128,
                    modes=("finish",),
                    interior_alpha_modes=("preserve", "auto"),
                    include_crop_detail_comparison=True,
                    warmup=False,
                    output_dir=out_dir,
                )

            manifest = res["manifest"]
            self.assertIs(manifest["real_gpu_verified"], True)
            self._assert_complete_png_manifest(out_dir, manifest)
            self.assertIs(manifest["invariants"]["all_opaque_materials_zero_holes"], True)
            self.assertIs(manifest["invariants"]["all_preserve_mode_zero_alpha_drift"], True)
            self.assertIs(manifest["invariants"]["all_overall_fringe_passed"], True)
            self.assertIs(manifest["invariants"]["auto_crop_force_applied"], True)

            fin_cmp = manifest["crop_detail_comparison"]["finish"]
            # Coarse whole-canvas `auto` rendered flat pink lace (0% carved, luma_std == 0)
            self.assertEqual(fin_cmp["conditions"]["auto"]["lace_transparent_ratio"], 0.0)
            self.assertEqual(fin_cmp["conditions"]["auto"]["lace_luma_std"], 0.0)
            # `auto_crop_force` ran crop_detail BEFORE interior_alpha -> carved zoomed lace pores!
            self.assertGreater(fin_cmp["conditions"]["auto_crop_force"]["lace_transparent_ratio"], 0.05)
            self.assertGreater(fin_cmp["conditions"]["auto_crop_force"]["lace_luma_std"], 5.0)
            self.assertGreater(
                fin_cmp["delta_auto_crop_force_vs_auto"]["lace_transparent_ratio_delta"], 0.05
            )
            self.assertGreater(
                fin_cmp["delta_auto_crop_force_vs_auto"]["lace_luma_std_delta"], 5.0
            )


if __name__ == "__main__":
    unittest.main()
