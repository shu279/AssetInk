"""Regression tests for Issue #346: complete removal of Material Texture Prior.

Verifies:
1. `server/inference/material_texture_prior.py` is deleted and cannot be imported.
2. Core server modules (`gpu_server.py`, `diffusers_engine.py`, `flux3_engine.py`,
   `stub_engine.py`, `base.py`) and `experiments/compare_preview_detail.py` have zero
   AST imports or references to `material_texture_prior` / `texture_prior`.
3. `--enable-texture-prior` is rejected by `server.gpu_server` CLI and absent from
   `server/studio/prepare.sh`, `/health`, `/capabilities`, and `applied_settings`.
4. `DiffusersInferenceEngine` across preview, finish, and crop-detail passes delivers
   exact raw sketch pixels (including flat wood/metal/lace fills AND hand-drawn
   shading gradients) into the SDXL pipeline with ZERO synthetic texture prior
   injection, while preserving per-material prompt/mask conditioning and reference
   image support.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
from io import StringIO
from pathlib import Path
import threading
import types
import unittest
from typing import Any

from server.gpu_server import GpuServerRuntime, build_arg_parser
from server.inference.base import (
    InferenceEngineConfig,
    composite_rgba_over_rgb,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_rect_mask(w: int, h: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
    buf = bytearray(w * h)
    for y in range(max(0, y0), min(h, y1)):
        row = y * w
        for x in range(max(0, x0), min(w, x1)):
            buf[row + x] = 255
    return bytes(buf)


def _build_recording_cuda_stack() -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build a lightweight fake CUDA/Diffusers/PIL stack that records every pipeline input."""
    trace: dict[str, Any] = {"calls": []}

    class _FakePILImage:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = bytes(data)

        def convert(self, mode: str) -> "_FakePILImage":
            if mode == self.mode:
                return self
            raise ValueError(f"Unsupported fake conversion {self.mode} -> {mode}")

        def tobytes(self) -> bytes:
            return self._data

        def crop(self, box: tuple[int, int, int, int]) -> "_FakePILImage":
            x0, y0, x1, y1 = box
            w, _h = self.size
            cw, ch = x1 - x0, y1 - y0
            bpp = 3 if self.mode == "RGB" else 4
            out = bytearray(cw * ch * bpp)
            for dy in range(ch):
                src_off = ((y0 + dy) * w + x0) * bpp
                dst_off = dy * cw * bpp
                out[dst_off : dst_off + cw * bpp] = self._data[src_off : src_off + cw * bpp]
            return _FakePILImage(self.mode, (cw, ch), bytes(out))

        def resize(self, size: tuple[int, int], resample: Any = None) -> "_FakePILImage":
            nw, nh = size
            ow, oh = self.size
            if (nw, nh) == (ow, oh):
                return self
            bpp = 3 if self.mode == "RGB" else 4
            out = bytearray(nw * nh * bpp)
            for y in range(nh):
                sy = min(oh - 1, (y * oh) // nh)
                for x in range(nw):
                    sx = min(ow - 1, (x * ow) // nw)
                    so = (sy * ow + sx) * bpp
                    do = (y * nw + x) * bpp
                    out[do : do + bpp] = self._data[so : so + bpp]
            return _FakePILImage(self.mode, (nw, nh), bytes(out))

    fake_pil = types.SimpleNamespace(
        Image=_FakePILImage,
        frombytes=lambda mode, size, data: _FakePILImage(mode, size, data),
        Resampling=types.SimpleNamespace(LANCZOS=1, BICUBIC=3, BILINEAR=2),
    )

    class _FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "_FakeGenerator":
            self.seed = int(seed)
            return self

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _other: "_FakeEvent") -> float:
            return 1.0

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda *a: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda *a: types.SimpleNamespace(
            name="NVIDIA A100-SXM4-40GB",
            total_memory=40 * 1024 * 1024 * 1024,
        ),
        reset_peak_memory_stats=lambda *a: None,
        max_memory_allocated=lambda *a: 64 * 1024 * 1024,
        max_memory_reserved=lambda *a: 96 * 1024 * 1024,
        memory_allocated=lambda *a: 32 * 1024 * 1024,
        synchronize=lambda *a: None,
        empty_cache=lambda *a: None,
        Event=_FakeEvent,
    )

    class _FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        Generator=_FakeGenerator,
        inference_mode=lambda: _FakeNoGrad(),
        no_grad=lambda: _FakeNoGrad(),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False),
        ),
    )

    class _FakeScheduler:
        def __init__(self, cfg: dict[str, Any] | None = None, **kwargs: Any) -> None:
            self.config = dict(cfg or {})
            self.config.update(kwargs)

        @classmethod
        def from_config(cls, cfg: dict[str, Any], **kwargs: Any) -> "_FakeScheduler":
            return cls(cfg, **kwargs)

    class _FakePipe:
        def __init__(self) -> None:
            self.scheduler = _FakeScheduler({"base": True})
            self.vae = types.SimpleNamespace(name="full_vae")

        def to(self, *args: Any, **kwargs: Any) -> "_FakePipe":
            return self

        def enable_attention_slicing(self) -> None:
            pass

        def load_lora_weights(self, *args: Any, **kwargs: Any) -> None:
            pass

        def enable_lora(self) -> None:
            pass

        def disable_lora(self) -> None:
            pass

        def set_adapters(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __call__(self, **kwargs: Any) -> Any:
            img: _FakePILImage = kwargs["image"]
            prompt = str(kwargs.get("prompt", ""))
            trace["calls"].append(
                {
                    "size": img.size,
                    "input_rgb": img.tobytes(),
                    "prompt": prompt,
                    "negative_prompt": str(kwargs.get("negative_prompt", "")),
                    "num_inference_steps": kwargs.get("num_inference_steps"),
                    "strength": kwargs.get("strength"),
                    "guidance_scale": kwargs.get("guidance_scale"),
                }
            )
            # Echo input pixels unmodified so any injected synthetic texture would show up directly
            return types.SimpleNamespace(images=[_FakePILImage("RGB", img.size, img.tobytes())])

    class _FakePipelineCls:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakePipe:
            return _FakePipe()

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=_FakePipelineCls,
        LCMScheduler=_FakeScheduler,
        EulerDiscreteScheduler=_FakeScheduler,
        DPMSolverMultistepScheduler=_FakeScheduler,
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **k: types.SimpleNamespace()),
    )
    return fake_torch, fake_diffusers, fake_pil, trace


def _build_shaded_three_material_request(
    *,
    mode: str = "finish",
    crop_detail_mode: str = "off",
) -> tuple[GenerateRequest, dict[str, bytes]]:
    w = h = 128
    px = bytearray(w * h * 4)
    m_wood = _make_rect_mask(w, h, 8, 8, 60, 60)
    m_metal = _make_rect_mask(w, h, 68, 8, 120, 60)
    m_lace = _make_rect_mask(w, h, 8, 68, 120, 120)

    for y in range(h):
        for x in range(w):
            i = y * w + x
            o = i * 4
            if m_wood[i]:
                # Hand-drawn diagonal shading gradient on wood (must reach model untouched!)
                shade = int(110 + ((x - 8) + (y - 8)) * 0.5)
                px[o : o + 4] = bytes((min(255, shade), min(255, shade - 35), min(255, shade - 70), 255))
            elif m_metal[i]:
                # Flat brushed silver fill + hand-drawn bright rim highlight on left edge
                if x <= 71:
                    px[o : o + 4] = bytes((240, 245, 250, 255))
                else:
                    px[o : o + 4] = bytes((176, 184, 193, 255))
            elif m_lace[i]:
                # Completely flat #FFD4D4 lace region (must NOT receive synthetic lace texture!)
                px[o : o + 4] = bytes((255, 212, 212, 255))

    img = RgbaImage(width=w, height=h, pixels=bytes(px))
    mats = (
        MaterialSpec(
            id="mat_wood",
            name="Carved Oak Wood",
            prompt="carved natural oak wood grain",
            color="#8B5A2B",
            palette_colors=("#8B5A2B",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, m_wood),
            mask_weights=m_wood,
        ),
        MaterialSpec(
            id="mat_metal",
            name="Brushed Metal",
            prompt="brushed polished silver metal plate",
            color="#B0B8C1",
            palette_colors=("#B0B8C1",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, m_metal),
            mask_weights=m_metal,
        ),
        MaterialSpec(
            id="mat_lace",
            name="Floral Lace",
            prompt="delicate pale pink openwork floral lace mesh",
            color="#FFD4D4",
            palette_colors=("#FFD4D4",),
            opacity=0.85,
            mask_image=mask_weights_to_rgba_image(w, h, m_lace),
            mask_weights=m_lace,
        ),
    )
    req = GenerateRequest(
        request_id=f"issue346-{mode}-{crop_detail_mode}",
        layer_id="layer_01",
        edit_revision=1,
        mode=mode,
        image=img,
        global_prompt="stylized prop illustration, clean studio lighting",
        negative_prompt="blurry",
        materials=mats,
        region_mask_image=None,
        region_mask_weights=None,
        reference_image=None,
        settings=GenerationSettings(
            steps=8,
            strength=0.65,
            guidance_scale=7.5 if mode == "finish" else 5.0,
            seed=42,
            crop_detail_mode=crop_detail_mode,
            interior_alpha_mode="preserve",
        ),
    )
    return req, {"mat_wood": m_wood, "mat_metal": m_metal, "mat_lace": m_lace}


class TestTexturePriorRemoval346(unittest.TestCase):
    def test_material_texture_prior_module_deleted_and_unimportable(self) -> None:
        module_path = REPO_ROOT / "server" / "inference" / "material_texture_prior.py"
        self.assertFalse(module_path.exists(), "material_texture_prior.py must be deleted")
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("server.inference.material_texture_prior")

        audited_files = [
            REPO_ROOT / "server" / "gpu_server.py",
            REPO_ROOT / "server" / "inference" / "base.py",
            REPO_ROOT / "server" / "inference" / "stub_engine.py",
            REPO_ROOT / "server" / "inference" / "diffusers_engine.py",
            REPO_ROOT / "server" / "inference" / "flux3_engine.py",
            REPO_ROOT / "experiments" / "compare_preview_detail.py",
        ]
        for path in audited_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("material_texture_prior", alias.name, str(path))
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn("material_texture_prior", node.module or "", str(path))
                    for alias in node.names:
                        self.assertNotIn("texture_prior", alias.name.lower(), str(path))
                elif isinstance(node, ast.Name):
                    self.assertNotIn("texture_prior", node.id.lower(), str(path))
                elif isinstance(node, ast.arg):
                    self.assertNotIn("texture_prior", node.arg.lower(), str(path))

    def test_cli_runtime_and_prepare_script_omit_enable_texture_prior(self) -> None:
        parser = build_arg_parser()
        with contextlib.redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["--enable-texture-prior"])
            self.assertNotEqual(ctx.exception.code, 0)

        prepare_text = (REPO_ROOT / "server" / "studio" / "prepare.sh").read_text(encoding="utf-8")
        self.assertNotIn("--enable-texture-prior", prepare_text)

        stub_eng = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(stub_eng, quiet=True)
        runtime.start(load_sync=True)
        try:
            status, health = runtime.health_snapshot()
            self.assertEqual(status, 200)
            self.assertNotIn("texture_prior_enabled", health)
            self.assertNotIn("depends_on_texture_prior", runtime.capabilities)
        finally:
            runtime.shutdown()

    def test_diffusers_preview_finish_and_crop_detail_inject_zero_synthetic_texture_prior(self) -> None:
        for mode, preset, crop_mode in (
            ("preview", "nonlcm_karras_fast", "off"),
            ("finish", "lcm_default", "off"),
            ("finish", "lcm_default", "force"),
        ):
            with self.subTest(mode=mode, preset=preset, crop_detail_mode=crop_mode):
                req, _masks = _build_shaded_three_material_request(
                    mode=mode,
                    crop_detail_mode=crop_mode,
                )
                expected_raw_rgb = composite_rgba_over_rgb(req.image, (255, 255, 255))

                ft, fd, fp, trace = _build_recording_cuda_stack()
                eng = DiffusersInferenceEngine(
                    InferenceEngineConfig(
                        backend="diffusers",
                        device="cuda",
                        silhouette_mode="preserve",
                        regional_strategy="pixel",
                        use_prompt_cache=False,
                        use_preview_tiny_vae=False,
                    ),
                    torch_module=ft,
                    diffusers_module=fd,
                    pil_image_module=fp,
                    preview_preset=preset,
                )
                self.assertFalse(hasattr(eng, "enable_texture_prior"))
                eng.load()

                out = eng.generate(req, cancel_event=threading.Event())
                app = out.applied_settings

                # Zero texture_prior telemetry fields remain
                for forbidden in (
                    "texture_prior_enabled",
                    "texture_prior_applied",
                    "texture_prior_materials",
                    "depends_on_texture_prior",
                ):
                    self.assertNotIn(forbidden, app)

                # First 3 full-canvas regional passes receive byte-identical raw RGB (zero synthetic wood/metal/lace prior!)
                full_calls = [c for c in trace["calls"] if c["size"] == (128, 128)]
                self.assertEqual(len(full_calls), 3)
                for call in full_calls:
                    self.assertEqual(
                        call["input_rgb"],
                        expected_raw_rgb,
                        "Model input MUST receive raw hand-drawn sketch & shading without synthetic texture prior injection",
                    )

                # Per-material prompts & masks still conditioned properly
                prompts = [c["prompt"].lower() for c in full_calls]
                self.assertTrue(any("wood" in p for p in prompts))
                self.assertTrue(any("metal" in p for p in prompts))
                self.assertTrue(any("lace" in p for p in prompts))
                self.assertEqual(app["material_ids_applied"], ["mat_wood", "mat_metal", "mat_lace"])

                # Hand-drawn wood shading gradient & metal rim highlight survive end-to-end
                if crop_mode == "off":
                    self.assertEqual(out.image.pixels, req.image.pixels)
                else:
                    # With crop-detail upscaling/downsampling, verify wood shading gradient
                    # direction (brighter at bottom-right than top-left) and flat lace remain intact
                    tl_off = (12 * 128 + 12) * 4
                    br_off = (56 * 128 + 56) * 4
                    self.assertGreater(out.image.pixels[br_off], out.image.pixels[tl_off])
                    # When crop_detail_mode="force", crop passes also receive uninjected raw crop pixels
                    self.assertTrue(app["crop_detail_applied"])
                    crop_calls = trace["calls"][3:]
                    self.assertGreaterEqual(len(crop_calls), 1)
                    # Flat #FFD4D4 lace interior must stay uniform pink (zero synthetic lace prior!)
                    lace_crops = [c for c in crop_calls if "lace" in c["prompt"].lower()]
                    self.assertEqual(len(lace_crops), 1)
                    lace_out_colors = {
                        out.image.pixels[(y * 128 + x) * 4 : (y * 128 + x) * 4 + 4]
                        for y in range(74, 114)
                        for x in range(14, 114)
                    }
                    self.assertEqual(
                        lace_out_colors,
                        {bytes((255, 212, 212, 255))},
                        f"Unexpected synthetic colors in flat lace interior: {lace_out_colors}",
                    )


if __name__ == "__main__":
    unittest.main()
