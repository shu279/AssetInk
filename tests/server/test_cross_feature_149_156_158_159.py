"""Cross-feature integration test suite for newly merged inference pillars.

Verifies clean, conflict-free interoperation and invariant preservation across:
1. Issue #156 (`build_scene_cohesion_plan`, scene lighting & cross-layer category cohesion)
   + Issue #77 (`apply_interior_material_translucency`, shaded `lace_mesh` openwork pores,
     opaque wood shelf 0-hole protection, frosted vs clear glass isolation, <= 77 CLIP tokens).
2. Issue #149 (`ResidentIpAdapterManager` + `IpAdapterEmbedCache` + isolation guard)
   + Issue #156 global Style Reference attach / repeat / replace / clear cycle
     (1 weight load, cache hit on repeat, miss on replace, bounded LRU eviction,
      exact base UNet restoration & 0 residual leak on clear, cancel, and CUDA OOM).
3. Issue #158 (`GpuShareArbitrator` + `HeuristicLocalPromptSuggester`) running concurrently
   with simulated `auto_preview` + `manual_finish` jobs (input-priority suggestions,
   0 manual finish cancellations, per-layer coalescing, user-disabled auto-preview
   preservation, and feeding accepted suggestions back into `#156` scene cohesion).
4. Issue #159 (`DualGpuInferenceScheduler` + `Flux3InferenceEngine`, mocked 2x H100 GPUs)
   executing concurrent live preview (GPU 0) + manual finish (GPU 1) with `#156` Global
   Prompt lighting shift, `#149` conditioning cache invalidation on lighting/ref change,
   `#77` shaded lace alpha preservation, 0 px outside-lasso invariance, per-object
   sharding, project-switch fencing, and bidirectional single-GPU failover.

Pure Python standard library only; deterministic, offline, fast (< 15s).

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/server/test_cross_feature_149_156_158_159.py -v
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
import types
import unittest
from typing import Any

from server.inference.base import (
    GpuOutOfMemoryError,
    InferenceEngineConfig,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.dual_gpu_scheduler import DualGpuInferenceScheduler
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    Flux3EngineConfig,
    Flux3InferenceEngine,
)
from server.inference.interior_alpha import (
    DEFAULT_FRINGE_BACKGROUNDS,
    apply_interior_material_translucency,
    augment_lace_mesh_prompt,
    check_multi_background_fringe,
    infer_material_translucency_mode,
)
from server.inference.material_reference import (
    IpAdapterEmbedCache,
    MaterialReferenceSpec,
    ResidentIpAdapterManager,
    prepare_material_reference_isolation_guard,
    resolve_regional_references,
)
from server.inference.prompt_suggester import (
    GpuShareArbitrator,
    HeuristicLocalPromptSuggester,
    PromptSuggestionRequest,
    evaluate_suggestion_quality,
)
from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    SceneObjectInput,
    build_scene_cohesion_plan,
    estimate_clip_token_count,
    extract_global_reference_cue,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    ReferenceImageSpec,
)

FAKE_HF_SHA = "b4d2e9f01a23456789abcdef0123456789abcdef"


# ---------------------------------------------------------------------------
# Shared Pure-Stdlib Scene & Mock Builders
# ---------------------------------------------------------------------------


def _make_framed_rgba(
    size: int,
    interior_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    *,
    stripe_amp: int = 24,
) -> RgbaImage:
    """Create a framed style reference whose outer border differs sharply from its interior."""
    buf = bytearray(size * size * 4)
    border = max(4, size // 6)
    for y in range(size):
        for x in range(size):
            off = (y * size + x) * 4
            if x < border or x >= size - border or y < border or y >= size - border:
                r, g, b = border_rgb
            else:
                delta = stripe_amp if ((x // 4) % 2 == 0) else -stripe_amp
                r = max(0, min(255, interior_rgb[0] + delta))
                g = max(0, min(255, interior_rgb[1] + delta))
                b = max(0, min(255, interior_rgb[2] + delta))
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b
            buf[off + 3] = 255
    return RgbaImage(width=size, height=size, pixels=bytes(buf))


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


def _count_diff_outside_mask(
    img_a: RgbaImage,
    img_b: RgbaImage,
    region_mask_weights: bytes,
) -> int:
    changed = 0
    pa = img_a.pixels
    pb = img_b.pixels
    for idx, mw in enumerate(region_mask_weights):
        if mw == 0:
            off = idx * 4
            if pa[off : off + 4] != pb[off : off + 4]:
                changed += 1
    return changed


def _build_apothecary_multi_material_scene() -> dict[str, Any]:
    """Build a 128x112 composite apothecary canvas with 4 disjoint material zones:

    - Top-left [4..60)x[4..60): SDXL-like shaded pink floral lace (0 pure-white pixels,
      darker neutral inter-thread pores + anti-aliased rims + dark-pink rose embroidery).
    - Bottom-left [4..60)x[64..108): Opaque wooden shelf with grain, bright highlight
      streaks, and dark knots.
    - Top-right [68..120)x[8..56): Clear teal glass bottle (opacity=0.62) with rim + glint.
    - Bottom-right [68..120)x[62..106): Frosted violet glass bottle (opacity=0.82) with rim + glint.

    Also includes a left-half lasso mask covering lace + wood while excluding both glass bottles.
    """
    w, h = 128, 112
    orig_buf = bytearray(w * h * 4)
    gen_buf = bytearray(w * h * 4)

    lace_mask = bytearray(w * h)
    wood_mask = bytearray(w * h)
    clear_mask = bytearray(w * h)
    frost_mask = bytearray(w * h)
    lasso_left = _make_rect_mask(w, h, 0, 0, 64, h)

    lace_pore_cores: list[tuple[int, int]] = []
    lace_threads: list[tuple[int, int]] = []
    lace_rose: list[tuple[int, int]] = []
    wood_coords: list[tuple[int, int]] = []
    clear_interior: list[tuple[int, int]] = []
    clear_rim_spec: list[tuple[int, int]] = []
    frost_interior: list[tuple[int, int]] = []
    frost_rim_spec: list[tuple[int, int]] = []

    # 1. Top-left: Shaded pink floral lace [4..60)x[4..60) (56 = 4*14 periodic mesh)
    rose_cx, rose_cy = 32, 32
    for y in range(4, 60):
        for x in range(4, 60):
            idx = y * w + x
            off = idx * 4
            lace_mask[idx] = 255
            orig_buf[off : off + 4] = bytes((255, 212, 212, 255))

            if (x - rose_cx) ** 2 + (y - rose_cy) ** 2 <= 25:
                # Deep rose embroidered flower (higher saturation than threads -> MUST stay opaque)
                gen_buf[off : off + 4] = bytes((205, 116, 138, 255))
                lace_rose.append((x, y))
                continue

            lx = (x - 4) % 14
            ly = (y - 4) % 14
            dist = math.hypot(lx - 6.5, ly - 6.5)
            if dist <= 2.3:
                # Darker neutral shaded inter-thread pore (0 pure-white pixels)
                gen_buf[off : off + 4] = bytes((166, 159, 162, 255))
                lace_pore_cores.append((x, y))
            elif dist <= 3.5:
                t = (dist - 2.3) / 1.2
                r = int(round(166.0 * (1.0 - t) + 230.0 * t))
                g = int(round(159.0 * (1.0 - t) + 190.0 * t))
                b = int(round(162.0 * (1.0 - t) + 196.0 * t))
                gen_buf[off : off + 4] = bytes((r, g, b, 255))
            else:
                v = int(round(4.0 * math.sin(x * 0.21) * math.cos(y * 0.19)))
                gen_buf[off : off + 4] = bytes(
                    (min(234, 230 + v), min(210, 190 + v), min(214, 196 + v), 255)
                )
                lace_threads.append((x, y))

    # 2. Bottom-left: Opaque wooden shelf [4..60)x[64..108) with bright streaks & dark knots
    for y in range(64, 108):
        for x in range(4, 60):
            idx = y * w + x
            off = idx * 4
            wood_mask[idx] = 255
            wood_coords.append((x, y))
            orig_buf[off : off + 4] = bytes((156, 107, 63, 255))
            if y in (68, 69) and 12 <= x <= 48:
                # Bright specular wood highlight (must NOT be punched as a transparent hole!)
                gen_buf[off : off + 4] = bytes((252, 248, 242, 255))
            elif (x - 28) ** 2 + (y - 86) ** 2 <= 16:
                # Dark neutral wood knot (must NOT be carved like a lace pore!)
                gen_buf[off : off + 4] = bytes((88, 76, 68, 255))
            else:
                grain = int(round(14.0 * math.sin(y * 0.55 + x * 0.08)))
                gen_buf[off : off + 4] = bytes(
                    (
                        max(0, min(255, 156 + grain)),
                        max(0, min(255, 107 + grain // 2)),
                        max(0, min(255, 63 + grain // 3)),
                        255,
                    )
                )

    # 3. Top-right: Clear teal glass bottle [68..120)x[8..56)
    teal_rgb = (63, 169, 166)
    clear_comp = tuple(int(round(0.50 * c + 0.50 * 255)) for c in teal_rgb)
    for y in range(8, 56):
        for x in range(68, 120):
            idx = y * w + x
            off = idx * 4
            clear_mask[idx] = 255
            orig_buf[off : off + 4] = bytes((*teal_rgb, 255))
            is_rim = x in (68, 69, 118, 119) or y in (8, 9, 54, 55)
            is_spec = 76 <= x <= 84 and 14 <= y <= 19
            if is_rim:
                gen_buf[off : off + 4] = bytes((22, 54, 58, 255))
                clear_rim_spec.append((x, y))
            elif is_spec:
                gen_buf[off : off + 4] = bytes((253, 254, 255, 255))
                clear_rim_spec.append((x, y))
            else:
                gen_buf[off : off + 4] = bytes((*clear_comp, 255))
                clear_interior.append((x, y))

    # 4. Bottom-right: Frosted violet glass bottle [68..120)x[62..106)
    violet_rgb = (126, 107, 196)
    frost_comp = tuple(int(round(0.76 * c + 0.24 * 255)) for c in violet_rgb)
    for y in range(62, 106):
        for x in range(68, 120):
            idx = y * w + x
            off = idx * 4
            frost_mask[idx] = 255
            orig_buf[off : off + 4] = bytes((*violet_rgb, 255))
            is_rim = x in (68, 69, 118, 119) or y in (62, 63, 104, 105)
            is_spec = 75 <= x <= 82 and 68 <= y <= 73
            if is_rim:
                gen_buf[off : off + 4] = bytes((48, 36, 86, 255))
                frost_rim_spec.append((x, y))
            elif is_spec:
                gen_buf[off : off + 4] = bytes((250, 248, 255, 255))
                frost_rim_spec.append((x, y))
            else:
                gen_buf[off : off + 4] = bytes((*frost_comp, 255))
                frost_interior.append((x, y))

    mat_lace = MaterialSpec(
        id="floral_lace",
        name="花柄レース",
        prompt="美しいふんわりした花柄のレース。透かし網目",
        color="#FFD4D4",
        palette_colors=("#FFD4D4",),
        opacity=1.0,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(lace_mask)),
        mask_weights=bytes(lace_mask),
    )
    mat_wood = MaterialSpec(
        id="wood_shelf",
        name="木の棚",
        prompt="matte weathered oak shelf",
        color="#9C6B3F",
        palette_colors=("#9C6B3F",),
        opacity=1.0,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(wood_mask)),
        mask_weights=bytes(wood_mask),
    )
    mat_clear = MaterialSpec(
        id="bottle_clear",
        name="丸いガラスの薬瓶",
        prompt="",
        color="#3FA9A6",
        palette_colors=("#3FA9A6",),
        opacity=0.62,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(clear_mask)),
        mask_weights=bytes(clear_mask),
    )
    mat_frosted = MaterialSpec(
        id="bottle_frosted",
        name="細長いガラスの薬瓶",
        prompt="すりガラス",
        color="#7E6BC4",
        palette_colors=("#7E6BC4",),
        opacity=0.82,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(frost_mask)),
        mask_weights=bytes(frost_mask),
    )

    return {
        "width": w,
        "height": h,
        "original": RgbaImage(width=w, height=h, pixels=bytes(orig_buf)),
        "generated": RgbaImage(width=w, height=h, pixels=bytes(gen_buf)),
        "materials": (mat_lace, mat_wood, mat_clear, mat_frosted),
        "scene_inputs": (
            SceneObjectInput(
                object_id=mat_clear.id,
                name=mat_clear.name,
                prompt=mat_clear.prompt,
                color=mat_clear.color,
                layer_id="layer_bottle_1",
            ),
            SceneObjectInput(
                object_id=mat_frosted.id,
                name=mat_frosted.name,
                prompt=mat_frosted.prompt,
                color=mat_frosted.color,
                layer_id="layer_bottle_2",
            ),
            SceneObjectInput(
                object_id=mat_wood.id,
                name=mat_wood.name,
                prompt=mat_wood.prompt,
                color=mat_wood.color,
                layer_id="layer_shelf",
            ),
            SceneObjectInput(
                object_id=mat_lace.id,
                name=mat_lace.name,
                prompt=mat_lace.prompt,
                color=mat_lace.color,
                layer_id="layer_lace",
            ),
        ),
        "lasso_left": lasso_left,
        "lace_mask": bytes(lace_mask),
        "lace_pore_cores": lace_pore_cores,
        "lace_threads": lace_threads,
        "lace_rose": lace_rose,
        "wood_coords": wood_coords,
        "clear_interior": clear_interior,
        "clear_rim_spec": clear_rim_spec,
        "frost_interior": frost_interior,
        "frost_rim_spec": frost_rim_spec,
    }


# ---------------------------------------------------------------------------
# Full-Fidelity Mocked SDXL Resident IP-Adapter Stack (for #149 + #156)
# ---------------------------------------------------------------------------


class _FrozenConfig(dict):
    """Simulates Diffusers FrozenDict requiring `register_to_config(...)`."""

    def __setitem__(self, key: Any, value: Any) -> None:
        raise TypeError("FrozenConfig blocks direct item assignment; use register_to_config")

    def _internal_set(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)


class _MockTensor:
    def __init__(
        self,
        tag: str,
        *,
        num_elements: int = 2048,
        elem_size: int = 2,
        device: str = "cuda:0",
        dtype: str = "bf16",
    ) -> None:
        self.tag = tag
        self._num_elements = num_elements
        self._elem_size = elem_size
        self.device = device
        self.dtype = dtype

    def element_size(self) -> int:
        return self._elem_size

    def nelement(self) -> int:
        return self._num_elements

    def to(self, device: Any = None, dtype: Any = None) -> "_MockTensor":
        if device is not None:
            self.device = str(device)
        if dtype is not None:
            self.dtype = str(dtype)
        return self


class _MockModule:
    def __init__(self, name: str, *, device: str = "cpu", dtype: str = "fp32") -> None:
        self.name = name
        self.device = device
        self.dtype = dtype
        self.to_calls = 0

    def to(self, device: Any = None, dtype: Any = None) -> "_MockModule":
        self.to_calls += 1
        if device is not None:
            self.device = str(device)
        if dtype is not None:
            self.dtype = str(dtype)
        return self


class _FullFidelityMockUNet:
    """Simulates Diffusers UNet whose `set_attn_processor` mutates the caller dict via `.pop`."""

    def __init__(self) -> None:
        self.dtype = "bf16"
        self.base_procs: dict[str, _MockModule] = {
            "down_blocks.1.attentions.0.attn2.processor": _MockModule(
                "base_down1", device="cuda:0", dtype="bf16"
            ),
            "mid_block.attentions.0.attn2.processor": _MockModule(
                "base_mid", device="cuda:0", dtype="bf16"
            ),
            "up_blocks.0.attentions.0.attn2.processor": _MockModule(
                "base_up0", device="cuda:0", dtype="bf16"
            ),
        }
        self._procs: dict[str, Any] = dict(self.base_procs)
        self.encoder_hid_proj: Any = None
        self.config = _FrozenConfig(encoder_hid_dim_type=None)

    @property
    def attn_processors(self) -> dict[str, Any]:
        return dict(self._procs)

    def register_to_config(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self.config._internal_set(k, v)

    def set_attn_processor(self, processor: dict[str, Any]) -> None:
        if len(processor) != len(self._procs):
            raise ValueError(f"Expected {len(self._procs)} processors, got {len(processor)}")
        new_procs: dict[str, Any] = {}
        for key in list(self._procs.keys()):
            new_procs[key] = processor.pop(key)
        self._procs = new_procs


def _build_sdxl_resident_ip_stack(
    *,
    step_delay_s: float = 0.0,
    oom_on_call: int | None = None,
    embed_num_elements: int = 2048,
    embed_elem_size: int = 2,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    state: dict[str, Any] = {
        "load_ip_adapter_calls": 0,
        "unload_ip_adapter_calls": 0,
        "prepare_embeds_calls": [],
        "pipe_calls": [],
        "empty_cache_calls": 0,
        "pipe_ref": None,
    }

    class FakeOutOfMemoryError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.ts = 0.0

        def record(self) -> None:
            self.ts = time.perf_counter()

        def elapsed_time(self, other: "FakeEvent") -> float:
            return max(0.5, (other.ts - self.ts) * 1000.0)

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakeNoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeOutOfMemoryError,
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 8 * 1024**3,
        memory_reserved=lambda idx=0: 10 * 1024**3,
        max_memory_allocated=lambda idx=0: 12 * 1024**3,
        max_memory_reserved=lambda idx=0: 14 * 1024**3,
        empty_cache=lambda: state.__setitem__("empty_cache_calls", state["empty_cache_calls"] + 1),
        Event=FakeEvent,
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        device=lambda d: str(d),
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        Generator=FakeGenerator,
        inference_mode=FakeNoGrad,
        no_grad=FakeNoGrad,
    )

    class FakePilImage:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePilImage":
            _ = mode
            return self

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePilImage(mode, size, data)
    )

    def _sched_cls(name: str) -> Any:
        class _S:
            scheduler_name = name

            def __init__(self) -> None:
                self.config = {"scheduler_name": name}

            @classmethod
            def from_config(cls, cfg: Any, **kwargs: Any) -> "_S":
                return cls()

        return _S

    class _MockSdxlIpPipe:
        def __init__(self) -> None:
            self.scheduler = _sched_cls("euler")()
            self.unet = _FullFidelityMockUNet()
            self.image_encoder: _MockModule | None = None
            self._commit_hash = "cross-feature-149-sdxl"
            self._interrupt = False
            self.current_scale: Any = None
            state["pipe_ref"] = self

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "_MockSdxlIpPipe":
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "_MockSdxlIpPipe":
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_ip_adapter(
            self,
            repo: str,
            *,
            subfolder: str = "",
            weight_name: str = "",
            local_files_only: bool = False,
            low_cpu_mem_usage: bool = False,
        ) -> None:
            state["load_ip_adapter_calls"] += 1
            self.image_encoder = _MockModule("clip_vision", device="cpu", dtype="fp32")
            ip_proj = _MockModule("ip_proj", device="cpu", dtype="fp32")
            ip_procs = {
                k: _MockModule(f"ip_{k}", device="cpu", dtype="fp32")
                for k in self.unet.base_procs
            }
            self.unet.encoder_hid_proj = ip_proj
            self.unet.register_to_config(encoder_hid_dim_type="ip_image_proj")
            self.unet.set_attn_processor(dict(ip_procs))

        def set_ip_adapter_scale(self, scale: Any) -> None:
            self.current_scale = scale

        def unload_ip_adapter(self) -> None:
            state["unload_ip_adapter_calls"] += 1
            self.image_encoder = None
            self.unet.encoder_hid_proj = None
            self.unet.register_to_config(encoder_hid_dim_type=None)
            self.unet.set_attn_processor(dict(self.unet.base_procs))
            self.current_scale = None

        def prepare_ip_adapter_image_embeds(
            self,
            ip_adapter_image: Any,
            ip_adapter_image_embeds: Any,
            device: Any,
            num_images_per_prompt: int,
            do_classifier_free_guidance: bool,
        ) -> list[_MockTensor]:
            if self.unet.encoder_hid_proj is None:
                raise RuntimeError("prepare_ip_adapter_image_embeds called while detached")
            raw = ip_adapter_image.tobytes()
            digest = hashlib.sha256(raw).hexdigest()[:16]
            state["prepare_embeds_calls"].append(
                {
                    "digest": digest,
                    "do_cfg": bool(do_classifier_free_guidance),
                    "device": str(device),
                }
            )
            return [
                _MockTensor(
                    tag=f"{digest}|cfg={int(do_classifier_free_guidance)}",
                    num_elements=embed_num_elements,
                    elem_size=embed_elem_size,
                    device=str(device),
                    dtype="bf16",
                )
            ]

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePilImage,
            strength: float = 0.55,
            num_inference_steps: int = 4,
            guidance_scale: float = 1.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
            ip_adapter_image: FakePilImage | None = None,
            ip_adapter_image_embeds: list[_MockTensor] | None = None,
        ) -> Any:
            if ip_adapter_image is not None and ip_adapter_image_embeds is not None:
                raise ValueError("Cannot pass both ip_adapter_image and ip_adapter_image_embeds")

            ip_active = (
                self.unet.encoder_hid_proj is not None
                and self.unet.config.get("encoder_hid_dim_type") == "ip_image_proj"
            )
            if ip_active and ip_adapter_image is None and ip_adapter_image_embeds is None:
                raise ValueError("IP-Adapter attached without image embeds")

            embed_tag: str | None = None
            if ip_adapter_image_embeds is not None:
                # Pop from list like real Diffusers to verify cache shallow-copy protection
                embed_tag = ip_adapter_image_embeds.pop(0).tag

            base_active = all(
                self.unet.attn_processors[k] is self.unet.base_procs[k]
                for k in self.unet.base_procs
            )
            call_num = len(state["pipe_calls"]) + 1
            state["pipe_calls"].append(
                {
                    "call_num": call_num,
                    "ip_active": ip_active,
                    "base_active": base_active,
                    "has_ip_image": ip_adapter_image is not None,
                    "has_ip_embeds": embed_tag is not None,
                    "embed_tag": embed_tag,
                    "scale": copy.deepcopy(self.current_scale),
                }
            )

            if oom_on_call is not None and call_num == oom_on_call:
                raise FakeOutOfMemoryError("Simulated CUDA OOM inside SDXL UNet")

            eff_steps = max(1, int(num_inference_steps * strength))
            for step_idx in range(eff_steps):
                if step_delay_s > 0:
                    time.sleep(step_delay_s)
                if callable(callback_on_step_end):
                    callback_on_step_end(self, step_idx, step_idx, {})

            cond_key = f"{prompt}|{negative_prompt}|{generator.seed if generator else 0}"
            if ip_active and embed_tag is not None:
                cond_key += f"|ip={embed_tag}|scale={self.current_scale}"
            sig = hashlib.sha256(cond_key.encode("utf-8")).digest()
            sr, sg, sb = (sig[0] % 33) - 16, (sig[1] % 33) - 16, (sig[2] % 33) - 16
            src = image.tobytes()
            out = bytearray(len(src))
            for i in range(0, len(src), 3):
                out[i] = max(0, min(255, src[i] + sr))
                out[i + 1] = max(0, min(255, src[i + 1] + sg))
                out[i + 2] = max(0, min(255, src[i + 2] + sb))
            return types.SimpleNamespace(images=[FakePilImage("RGB", image.size, bytes(out))])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=_MockSdxlIpPipe,
        EulerDiscreteScheduler=_sched_cls("euler"),
        EulerAncestralDiscreteScheduler=_sched_cls("euler_a"),
        DPMSolverMultistepScheduler=_sched_cls("dpmpp_2m"),
        DDIMScheduler=_sched_cls("ddim"),
        LCMScheduler=_sched_cls("lcm"),
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, state


# ---------------------------------------------------------------------------
# Mocked 2x NVIDIA H100 FLUX 3 Stack (for #159 + #156 + #149 + #77)
# ---------------------------------------------------------------------------


def _build_mock_2x_h100_flux3_stack(
    *,
    first_pair_barrier: threading.Barrier | None = None,
    step_sleep_s: float = 0.0,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build deterministic mocked 2x H100 CUDA + FLUX 3 diffusers modules.

    Outputs respond deterministically to prompt & global style reference embeddings
    while preserving any shaded lace pores already rendered on the input image so
    `#77` `apply_interior_material_translucency` runs end-to-end inside `Flux3InferenceEngine`.
    """
    log: dict[str, Any] = {
        "to_devices": [],
        "encode_prompt_calls": 0,
        "encode_ref_calls": 0,
        "pipe_calls": [],
        "empty_cache_calls": 0,
        "synchronized_devices": [],
        "barrier_lock": threading.Lock(),
        "barrier_used_count": 0,
    }

    class _FakeOom(RuntimeError):
        pass

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.ts = 0.0

        def record(self) -> None:
            self.ts = time.perf_counter()

        def elapsed_time(self, end_event: "_FakeEvent") -> float:
            return max(0.5, (end_event.ts - self.ts) * 1000.0)

    class _FakeGen:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "_FakeGen":
            self.seed = seed
            return self

    class _FakePil:
        def __init__(self, size: tuple[int, int], raw: bytes) -> None:
            self.size = size
            self._raw = raw

        def convert(self, mode: str) -> "_FakePil":
            _ = mode
            return self

        def tobytes(self) -> bytes:
            return self._raw

    device_names = ("NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3")
    vram_alloc = {0: 21 * 1024**3, 1: 24 * 1024**3}
    vram_resv = {0: 25 * 1024**3, 1: 28 * 1024**3}

    cuda_ns = types.SimpleNamespace(
        OutOfMemoryError=_FakeOom,
        Event=_FakeEvent,
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_name=lambda idx=0: device_names[idx],
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=80 * 1024**3),
        synchronize=lambda idx=0: log["synchronized_devices"].append(idx),
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: vram_alloc.get(idx, 0),
        memory_reserved=lambda idx=0: vram_resv.get(idx, 0),
        max_memory_allocated=lambda idx=0: vram_alloc.get(idx, 0),
        max_memory_reserved=lambda idx=0: vram_resv.get(idx, 0),
        empty_cache=lambda: log.__setitem__("empty_cache_calls", log["empty_cache_calls"] + 1),
    )
    torch_mod = types.SimpleNamespace(
        cuda=cuda_ns,
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        float32="torch.float32",
        Generator=_FakeGen,
    )
    pil_mod = types.SimpleNamespace(
        frombytes=lambda mode, size, data: _FakePil(size, bytes(data))
    )

    class _FakeFlux3Img2ImgPipeline:
        def __init__(self, model_id: str) -> None:
            self._commit_hash = FAKE_HF_SHA
            self.model_id = model_id
            self.device = "cpu"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "_FakeFlux3Img2ImgPipeline":
            return cls(model_id)

        def to(self, device: str) -> "_FakeFlux3Img2ImgPipeline":
            self.device = device
            log["to_devices"].append(device)
            return self

        def encode_prompt(
            self,
            prompt: str,
            device: str = "cuda:0",
            guidance_scale: float = 1.0,
        ) -> dict[str, Any]:
            _ = (device, guidance_scale)
            log["encode_prompt_calls"] += 1
            return {"prompt_embeds": f"prompt:{prompt}".encode("utf-8")}

        def encode_reference_image(self, pil_img: Any, weight: float = 0.6) -> bytes:
            log["encode_ref_calls"] += 1
            digest = hashlib.sha256(pil_img.tobytes()).hexdigest()[:16]
            return f"ref:{digest}:{weight:.2f}".encode("utf-8")

        def __call__(self, **kwargs: Any) -> Any:
            log["pipe_calls"].append({"device": self.device, "keys": sorted(kwargs.keys())})

            # One-shot barrier on the initial concurrent 2-GPU pair (first pass on each GPU)
            if first_pair_barrier is not None:
                wait_on_barrier = False
                with log["barrier_lock"]:
                    if log["barrier_used_count"] < 2:
                        log["barrier_used_count"] += 1
                        wait_on_barrier = True
                if wait_on_barrier:
                    first_pair_barrier.wait(timeout=5.0)

            steps = int(kwargs.get("num_inference_steps", 4))
            cb = kwargs.get("callback_on_step_end")
            for s in range(steps):
                if step_sleep_s > 0:
                    time.sleep(step_sleep_s)
                if callable(cb):
                    cb(self, s, s, {})

            in_img: _FakePil = kwargs["image"]
            raw = bytearray(in_img.tobytes())

            # Subtle deterministic conditioning delta based on prompt + global style ref
            p_tag = kwargs.get("prompt_embeds", b"")
            r_tag = kwargs.get("style_reference_embeds", b"")
            sig = hashlib.sha256(bytes(p_tag) + b"|" + bytes(r_tag)).digest()
            dr = (sig[0] % 7) - 3
            dg = (sig[1] % 7) - 3
            db = (sig[2] % 7) - 3

            # Apply tiny deterministic shift without destroying shaded lace pores
            # (keeps neutral pore shadows & pink thread contrast intact for #77 carving)
            for i in range(0, len(raw), 3):
                r, g, b = raw[i], raw[i + 1], raw[i + 2]
                if abs(r - g) <= 10 and abs(r - b) <= 10 and 150 <= r <= 180:
                    # Shaded neutral inter-thread pore: keep crisp pore luminance/chroma
                    continue
                raw[i] = max(0, min(255, r + dr))
                raw[i + 1] = max(0, min(255, g + dg))
                raw[i + 2] = max(0, min(255, b + db))

            return types.SimpleNamespace(images=[_FakePil(in_img.size, bytes(raw))])

    diffusers_mod = types.SimpleNamespace(Flux3Img2ImgPipeline=_FakeFlux3Img2ImgPipeline)
    return torch_mod, diffusers_mod, pil_mod, log


class _FailingMockEngine:
    """Mock InferenceEngine that raises a controlled error to test GPU failover."""

    def __init__(self, gpu_slot_id: str, exc_factory: Any) -> None:
        self._slot = gpu_slot_id
        self._exc_factory = exc_factory
        self._load_count = 0
        self._metadata: ModelMetadata | None = None

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    def load(self) -> ModelMetadata:
        self._load_count += 1
        self._metadata = ModelMetadata(
            backend="flux3_stub",
            model_id=DEFAULT_FLUX3_MODEL_ID,
            model_revision=None,
            scheduler="flow_match_euler",
            dtype="bf16",
            pipeline_class="FailingMockPipeline",
            gpu_available=False,
            gpu_device_name=f"CPU (failing mock - {self._slot})",
            gpu_policy_matched=None,
            vram_total_mb=None,
            load_wall_ms=0.1,
            model_load_count=self._load_count,
            real_gpu_verified=False,
        )
        return self._metadata

    def current_vram_used_mb(self) -> float | None:
        return None

    def generate(self, req: GenerateRequest, *, cancel_event: threading.Event) -> InferenceOutput:
        _ = (req, cancel_event)
        raise self._exc_factory()

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
    ) -> dict[str, Any]:
        return {"reason": reason, "clear_prompt_cache": clear_prompt_cache}


class _FakeClock:
    def __init__(self, start_ms: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = start_ms

    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, delta_ms: float) -> float:
        with self._lock:
            self._now += delta_ms
            return self._now


def _make_flux3_request(
    *,
    request_id: str,
    image: RgbaImage,
    materials: tuple[MaterialSpec, ...],
    layer_id: str = "layer_01",
    edit_revision: int = 1,
    mode: str = "preview",
    phase: str | None = "stroke_stream",
    global_prompt: str = "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
    reference_image: ReferenceImageSpec | None = None,
    region_mask_weights: bytes | None = None,
    steps: int = 4,
    seed: int = 42,
    interior_alpha_mode: str = "auto",
) -> GenerateRequest:
    return GenerateRequest(
        request_id=request_id,
        layer_id=layer_id,
        edit_revision=edit_revision,
        mode=mode,
        phase=phase,
        image=image,
        global_prompt=global_prompt,
        negative_prompt="blurry",
        materials=materials,
        region_mask_image=(
            mask_weights_to_rgba_image(image.width, image.height, region_mask_weights)
            if region_mask_weights is not None
            else None
        ),
        region_mask_weights=region_mask_weights,
        reference_image=reference_image,
        settings=GenerationSettings(
            steps=steps,
            strength=0.55,
            guidance_scale=1.5,
            seed=seed,
            interior_alpha_mode=interior_alpha_mode,
        ),
    )


# ---------------------------------------------------------------------------
# 1. #156 Scene Cohesion + #77 Interior Material Translucency
# ---------------------------------------------------------------------------


class TestSceneCohesionAndInteriorTranslucencyInterop(unittest.TestCase):
    """Cross-pillar verification of #156 `build_scene_cohesion_plan` + #77 `apply_interior_material_translucency`."""

    def test_apothecary_shaded_lace_opaque_wood_and_frosted_vs_clear_glass_under_clip_77(self) -> None:
        scene = _build_apothecary_multi_material_scene()
        warm_ref_img = _make_framed_rgba(48, (220, 155, 85), (240, 20, 220))
        warm_ref = ReferenceImageSpec(image=warm_ref_img, mode="style", weight=0.6)

        # #156: Build scene cohesion plan across 4 objects spanning 4 layers
        plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            scene["scene_inputs"],
            global_reference=warm_ref,
        )

        # All positive & negative prompts strictly <= 77 CLIP tokens
        self.assertTrue(plan.all_within_clip_budget)
        self.assertLessEqual(plan.global_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(plan.global_negative_clip_token_count, CLIP_MAX_TOKENS)

        b_clear = plan.objects["bottle_clear"]
        b_frost = plan.objects["bottle_frosted"]
        wood = plan.objects["wood_shelf"]
        lace = plan.objects["floral_lace"]

        for obj in (b_clear, b_frost, wood, lace):
            self.assertTrue(obj.within_clip_budget)
            self.assertLessEqual(obj.clip_token_count, CLIP_MAX_TOKENS)
            self.assertLessEqual(obj.negative_clip_token_count, CLIP_MAX_TOKENS)
            self.assertEqual(obj.clip_token_count, estimate_clip_token_count(obj.compiled_prompt))
            self.assertIn("left", obj.compiled_prompt.lower())
            self.assertIn("warm", obj.compiled_prompt.lower())

        # Cross-layer glass cohesion active ONLY on the 2 bottles; wood & lace stay distinct
        self.assertIn("glass", plan.category_cohesion)
        self.assertTrue(plan.category_cohesion["glass"].is_cross_layer)
        self.assertEqual(
            plan.category_cohesion["glass"].member_object_ids,
            ("bottle_clear", "bottle_frosted"),
        )
        self.assertNotIn("wood", plan.category_cohesion)
        self.assertNotIn("fabric_lace", plan.category_cohesion)

        # Frosted override & shape cues strictly isolated between bottle_clear and bottle_frosted
        self.assertEqual(b_clear.overrides_applied, ())
        self.assertIn("clear transparent glass", b_clear.compiled_prompt.lower())
        self.assertNotIn("frosted", b_clear.compiled_prompt.lower())
        self.assertRegex(b_clear.compiled_prompt.lower(), r"\bround\b")
        self.assertNotIn("slender", b_clear.compiled_prompt.lower())

        self.assertEqual(b_frost.overrides_applied, ("frosted",))
        self.assertIn("frosted", b_frost.compiled_prompt.lower())
        self.assertIn("diffused", b_frost.compiled_prompt.lower())
        self.assertIn("slender", b_frost.compiled_prompt.lower())
        self.assertNotRegex(b_frost.compiled_prompt.lower(), r"\bround\b")
        self.assertIn("clear transparent glass", b_frost.compiled_negative_prompt.lower())

        # Wood gets diffuse grain response, NOT glass speculars
        self.assertIn("wood grain", wood.material_light_response.lower())
        self.assertIn("soft diffuse", wood.material_light_response.lower())
        self.assertNotIn("specular highlight", wood.material_light_response.lower())

        # #77 prompt helper on compiled lace prompt stays <= 77 tokens & preserves openwork cues
        lace_aug = augment_lace_mesh_prompt(lace.compiled_prompt, mode="lace_mesh", max_clip_tokens=CLIP_MAX_TOKENS)
        self.assertIn("openwork", lace_aug.lower())
        self.assertIn("perforations", lace_aug.lower())
        self.assertLessEqual(estimate_clip_token_count(lace_aug), CLIP_MAX_TOKENS)
        self.assertEqual(augment_lace_mesh_prompt(wood.compiled_prompt, mode="preserve"), wood.compiled_prompt)

        # Telemetry JSON-safe & zero Base64
        encoded_plan = json.dumps(plan.to_applied_settings(), ensure_ascii=False)
        self.assertNotIn("image_png_base64", encoded_plan)

        # #77: Verify raw MaterialSpec classification (as used by engines) + translucency pass
        materials: tuple[MaterialSpec, ...] = scene["materials"]
        modes = {
            m.id: infer_material_translucency_mode(m.prompt, m.name, m.opacity)
            for m in materials
        }
        self.assertEqual(
            modes,
            {
                "floral_lace": "lace_mesh",
                "wood_shelf": "preserve",
                "bottle_clear": "tinted_glass",
                "bottle_frosted": "tinted_glass",
            },
        )

        out = apply_interior_material_translucency(
            scene["original"],
            scene["generated"],
            materials,
            backdrop_rgb=(255, 255, 255),
            mode_overrides="auto",
        )

        # 1) Shaded floral lace pores carved cleanly to canonical (0, 0, 0, 0)
        self.assertGreater(len(scene["lace_pore_cores"]), 100)
        carved_pores = sum(
            1 for x, y in scene["lace_pore_cores"] if out.get_pixel(x, y) == (0, 0, 0, 0)
        )
        self.assertEqual(carved_pores, len(scene["lace_pore_cores"]))

        # Surrounding pink threads stay high alpha (>= 220), rose embroidery stays 100% opaque
        for x, y in scene["lace_threads"]:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)
        for x, y in scene["lace_rose"]:
            self.assertEqual(out.get_pixel(x, y), scene["generated"].get_pixel(x, y))
            self.assertEqual(out.get_pixel(x, y)[3], 255)

        fringe = check_multi_background_fringe(
            out,
            scene["lace_mask"],
            DEFAULT_FRINGE_BACKGROUNDS,
            backdrop_rgb=(255, 255, 255),
        )
        self.assertTrue(fringe["passed"], msg=str(fringe))
        self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
        self.assertEqual(fringe["max_transparent_bleed"], 0.0)

        # 2) Opaque wood shelf: STRICTLY 0 holes (alpha == 255 on every wood pixel, incl. highlights & knots)
        wood_holes = 0
        for x, y in scene["wood_coords"]:
            px = out.get_pixel(x, y)
            if px[3] != 255:
                wood_holes += 1
            self.assertEqual(px, scene["generated"].get_pixel(x, y))
        self.assertEqual(wood_holes, 0)

        # 3) Glass bottles: semi-transparent interiors with high-alpha rims & specular highlights
        clear_alphas = [out.get_pixel(x, y)[3] for x, y in scene["clear_interior"]]
        frost_alphas = [out.get_pixel(x, y)[3] for x, y in scene["frost_interior"]]
        self.assertTrue(all(40 <= a <= 210 for a in clear_alphas))
        self.assertTrue(all(40 <= a <= 230 for a in frost_alphas))
        self.assertGreater(
            sum(frost_alphas) / len(frost_alphas),
            sum(clear_alphas) / len(clear_alphas),
        )
        for x, y in scene["clear_rim_spec"] + scene["frost_rim_spec"]:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 215)

        # Lossless straight-alpha PNG round-trip
        self.assertEqual(RgbaImage.from_png_bytes(out.to_png_bytes()).pixels, out.pixels)

    def test_lighting_flip_and_lasso_scoping_keep_clip_budget_lace_and_zero_outside_drift(self) -> None:
        scene = _build_apothecary_multi_material_scene()

        cool_plan = build_scene_cohesion_plan(
            "右から冷たい光が差し込む",
            scene["scene_inputs"],
        )
        self.assertEqual(cool_plan.lighting.light_direction, "right")
        self.assertEqual(cool_plan.lighting.light_temperature, "cool")
        self.assertTrue(cool_plan.all_within_clip_budget)
        for oid, hue in (
            ("bottle_clear", "teal cyan"),
            ("bottle_frosted", "violet purple"),
            ("wood_shelf", "warm brown"),
            ("floral_lace", "soft pink"),
        ):
            p = cool_plan.objects[oid].compiled_prompt.lower()
            self.assertIn("right", p)
            self.assertIn("cool", p)
            self.assertIn(hue, p)
            self.assertLessEqual(cool_plan.objects[oid].clip_token_count, CLIP_MAX_TOKENS)

        # Apply #77 with lasso restricted to left half (lace + wood ONLY)
        lasso_out = apply_interior_material_translucency(
            scene["original"],
            scene["generated"],
            scene["materials"],
            backdrop_rgb=(255, 255, 255),
            region_mask_weights=scene["lasso_left"],
            mode_overrides="auto",
        )
        # Strictly 0 px changed outside the lasso (both right-half glass bottles match original!)
        self.assertEqual(
            _count_diff_outside_mask(scene["original"], lasso_out, scene["lasso_left"]),
            0,
        )
        # Inside lasso: shaded lace pores carved, wood shelf still 0 holes
        for x, y in scene["lace_pore_cores"]:
            self.assertEqual(lasso_out.get_pixel(x, y), (0, 0, 0, 0))
        for x, y in scene["wood_coords"]:
            self.assertEqual(lasso_out.get_pixel(x, y)[3], 255)

    def test_huge_prompts_enforce_clip_77_cap_without_breaking_wood_opaque_contract(self) -> None:
        scene = _build_apothecary_multi_material_scene()
        long_flourish = " ".join(f"filigree_motif_{i}" for i in range(60))
        plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            [
                SceneObjectInput("bottle_clear", "丸いガラスの薬瓶", long_flourish, "#3FA9A6", layer_id="L1"),
                SceneObjectInput(
                    "bottle_frosted",
                    "細長いガラスの薬瓶",
                    f"すりガラス {long_flourish}",
                    "#7E6BC4",
                    layer_id="L2",
                ),
                SceneObjectInput("wood_shelf", "木の棚", f"matte oak {long_flourish}", "#9C6B3F", layer_id="L3"),
                SceneObjectInput("floral_lace", "花柄レース", f"透かし網目 {long_flourish}", "#FFD4D4", layer_id="L4"),
            ],
            negative_prompt=", ".join(f"artifact_{i}" for i in range(70)),
        )
        self.assertTrue(plan.all_within_clip_budget)
        self.assertLessEqual(plan.global_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(plan.global_negative_clip_token_count, CLIP_MAX_TOKENS)
        for oid, obj in plan.objects.items():
            self.assertLessEqual(obj.clip_token_count, CLIP_MAX_TOKENS, f"{oid} exceeded 77 tokens")
            self.assertLessEqual(obj.negative_clip_token_count, CLIP_MAX_TOKENS, f"{oid} neg exceeded 77 tokens")

        # Raw MaterialSpec preserves opaque wood (`preserve`) even under warm-amber scene lighting
        raw_wood = scene["materials"][1]
        self.assertEqual(raw_wood.id, "wood_shelf")
        self.assertEqual(
            infer_material_translucency_mode(raw_wood.prompt, raw_wood.name, raw_wood.opacity),
            "preserve",
        )


# ---------------------------------------------------------------------------
# 2. #149 Resident IP-Adapter + Embed Cache Combined with #156 Global Ref Cycle
# ---------------------------------------------------------------------------


class TestResidentIpAdapterWithGlobalStyleReferenceCycle(unittest.TestCase):
    """Cross-pillar verification of #149 ResidentIpAdapterManager + IpAdapterEmbedCache with #156."""

    def test_global_style_ref_attach_repeat_replace_clear_cycle_with_exact_base_restore(self) -> None:
        torch_mod, diffusers_mod, pil_mod, state = _build_sdxl_resident_ip_stack()
        pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained("sdxl-mock")
        mgr = ResidentIpAdapterManager(max_entries=4, max_bytes=16_384, torch_module=torch_mod)
        mgr.bind_pipeline(pipe, torch_module=torch_mod)

        # Two framed global Style References (warm A vs cool B)
        ref_warm_a = ReferenceImageSpec(
            image=_make_framed_rgba(48, (225, 160, 85), (15, 200, 40)),
            mode="style",
            weight=0.65,
        )
        ref_cool_b = ReferenceImageSpec(
            image=_make_framed_rgba(48, (80, 130, 225), (240, 20, 220)),
            mode="style",
            weight=0.65,
        )
        scene = _build_apothecary_multi_material_scene()
        canvas_pil = pil_mod.frombytes("RGB", (32, 32), bytes((150, 110, 75)) * (32 * 32))

        def _assert_base_unet_exact() -> None:
            for k, bp in pipe.unet.base_procs.items():
                self.assertIs(pipe.unet.attn_processors[k], bp)
            self.assertIsNone(pipe.unet.encoder_hid_proj)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))
            self.assertFalse(mgr.is_attached)

        def _run_pass(
            global_ref: ReferenceImageSpec | None,
            *,
            global_prompt: str = "手描き風のゲーム背景",
        ) -> tuple[bytes, Any, dict[str, Any]]:
            # #156 scene cohesion plan synchronized with global Style Reference
            plan = build_scene_cohesion_plan(
                global_prompt,
                scene["scene_inputs"],
                global_reference=global_ref,
            )
            self.assertTrue(plan.all_within_clip_budget)

            # #149 regional reference resolution (global only, no per-material overrides)
            resolution = resolve_regional_references(
                material_refs_by_id={},
                global_ref=global_ref,
                region_ids=["wood_shelf"],
                server_supports_reference=True,
            )
            guard = prepare_material_reference_isolation_guard(
                pipe,
                pil_image_module=pil_mod,
                device="cuda",
                torch_dtype="bf16",
                resident_manager=mgr,
                do_cfg=True,
                torch_module=torch_mod,
            )
            with guard.isolate(resolution.get("wood_shelf")) as ctx:
                res = pipe(
                    prompt=plan.objects["wood_shelf"].compiled_prompt,
                    negative_prompt=plan.objects["wood_shelf"].compiled_negative_prompt,
                    image=canvas_pil,
                    guidance_scale=1.5,
                    generator=torch_mod.Generator("cuda").manual_seed(42),
                    **ctx.call_kwargs(),
                )
                out_bytes = res.images[0].tobytes()
            _assert_base_unet_exact()
            return out_bytes, plan, guard.telemetry()

        # Phase 0: Baseline reference-free pass (0 loads, exact base UNet)
        base_bytes, plan0, tel0 = _run_pass(None)
        self.assertFalse(plan0.lighting.has_global_reference)
        self.assertEqual(state["load_ip_adapter_calls"], 0)
        self.assertEqual(tel0["ip_adapter_load_count"], 0)
        self.assertTrue(state["pipe_calls"][-1]["base_active"])

        # Phase 1: Attach Global Style Ref A -> 1 weight load, cold cache miss, warm #156 cue
        cue_a = extract_global_reference_cue(ref_warm_a)
        assert cue_a is not None
        self.assertEqual(cue_a.inferred_temperature, "warm")
        ref_a_bytes_1, plan_a1, tel_a1 = _run_pass(ref_warm_a)
        self.assertTrue(plan_a1.lighting.has_global_reference)
        self.assertEqual(plan_a1.lighting.light_temperature, "warm")
        self.assertEqual(state["load_ip_adapter_calls"], 1)
        self.assertEqual(state["unload_ip_adapter_calls"], 0)
        self.assertEqual(len(state["prepare_embeds_calls"]), 1)
        self.assertEqual(tel_a1["ip_adapter_cache_hit"], 0)
        self.assertEqual(mgr.embed_cache.entry_count, 1)
        self.assertNotEqual(ref_a_bytes_1, base_bytes)
        self.assertTrue(state["pipe_calls"][-1]["has_ip_embeds"])
        self.assertFalse(state["pipe_calls"][-1]["has_ip_image"])

        # Phase 2: Repeat Global Style Ref A across 4 strokes -> 0 reloads, 4/4 cache hits!
        for _ in range(4):
            ref_a_repeat, _, tel_rep = _run_pass(ref_warm_a)
            self.assertEqual(ref_a_repeat, ref_a_bytes_1)
            self.assertEqual(tel_rep["ip_adapter_cache_hit"], 1)
            self.assertEqual(tel_rep["ip_adapter_load_count"], 1)
        self.assertEqual(state["load_ip_adapter_calls"], 1)
        self.assertEqual(len(state["prepare_embeds_calls"]), 1)

        # Phase 3: Replace Global Style Ref A -> Ref B -> clean cache miss, 0 reload, cool #156 cue
        cue_b = extract_global_reference_cue(ref_cool_b)
        assert cue_b is not None
        self.assertEqual(cue_b.inferred_temperature, "cool")
        self.assertNotEqual(cue_a.digest, cue_b.digest)

        ref_b_bytes_1, plan_b1, tel_b1 = _run_pass(ref_cool_b)
        self.assertTrue(plan_b1.lighting.has_global_reference)
        self.assertEqual(plan_b1.lighting.light_temperature, "cool")
        self.assertEqual(state["load_ip_adapter_calls"], 1)
        self.assertEqual(state["unload_ip_adapter_calls"], 0)
        self.assertEqual(len(state["prepare_embeds_calls"]), 2)
        self.assertEqual(tel_b1["ip_adapter_cache_hit"], 0)
        self.assertEqual(mgr.embed_cache.entry_count, 2)
        self.assertNotEqual(ref_b_bytes_1, ref_a_bytes_1)

        # Repeat Ref B -> cache hit
        ref_b_bytes_2, _, tel_b2 = _run_pass(ref_cool_b)
        self.assertEqual(ref_b_bytes_2, ref_b_bytes_1)
        self.assertEqual(tel_b2["ip_adapter_cache_hit"], 1)
        self.assertEqual(len(state["prepare_embeds_calls"]), 2)

        # Phase 4: Clear Global Style Ref -> exact base UNet restoration & 0 residual leak!
        cleared_bytes, plan_cleared, tel_cleared = _run_pass(None)
        self.assertFalse(plan_cleared.lighting.has_global_reference)
        self.assertIsNone(plan_cleared.lighting.global_reference_cue)
        self.assertEqual(cleared_bytes, base_bytes)
        self.assertTrue(state["pipe_calls"][-1]["base_active"])
        self.assertFalse(state["pipe_calls"][-1]["ip_active"])
        self.assertEqual(state["load_ip_adapter_calls"], 1)
        self.assertEqual(state["unload_ip_adapter_calls"], 0)
        self.assertEqual(tel_cleared["ip_adapter_load_count"], 1)

    def test_lru_bounds_midflight_cancel_and_cuda_oom_restore_base_unet_with_zero_leak(self) -> None:
        # Part A: Bounded LRU eviction on IpAdapterEmbedCache (max_entries=2, max_bytes=10_000)
        cache = IpAdapterEmbedCache(max_entries=2, max_bytes=10_000)
        for idx in range(5):
            k = cache.make_key(
                image_sha256=f"sha-{idx}",
                adapter_key="ip-plus",
                do_cfg=True,
                device="cuda",
                dtype="bf16",
            )
            # Each mock tensor is 4096 bytes -> at most 2 entries (8192 bytes) fit
            ok, nbytes = cache.put(k, [_MockTensor(f"t{idx}", num_elements=2048, elem_size=2)])
            self.assertTrue(ok)
            self.assertEqual(nbytes, 4096)
            self.assertLessEqual(cache.entry_count, 2)
            self.assertLessEqual(cache.total_bytes, 10_000)
        self.assertEqual(cache.stats()["evictions"], 3)

        # Helper to build a single-stroke RGBA canvas for DiffusersInferenceEngine
        w = h = 48
        px = bytearray(w * h * 4)
        for y in range(8, 40):
            for x in range(8, 40):
                off = (y * w + x) * 4
                px[off : off + 4] = bytes((150, 105, 65, 255))
        canvas_img = RgbaImage(width=w, height=h, pixels=bytes(px))
        ref_spec = ReferenceImageSpec(
            image=_make_framed_rgba(32, (220, 150, 80), (20, 180, 40)),
            mode="style",
            weight=0.65,
        )

        # Part B: Mid-flight cancellation inside DiffusersInferenceEngine restores base UNet & clears cache
        torch_c, diff_c, pil_c, st_c = _build_sdxl_resident_ip_stack(step_delay_s=0.02)
        eng_c = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda", silhouette_mode="preserve"),
            torch_module=torch_c,
            diffusers_module=diff_c,
            pil_image_module=pil_c,
        )
        eng_c.load()
        pipe_c = st_c["pipe_ref"]
        assert pipe_c is not None

        base_req = _make_flux3_request(
            request_id="sdxl-cancel-base",
            image=canvas_img,
            materials=(),
            reference_image=None,
            steps=4,
            interior_alpha_mode="preserve",
        )
        base_out = eng_c.generate(base_req, cancel_event=threading.Event())

        cancel_req = _make_flux3_request(
            request_id="sdxl-cancel-ref",
            image=canvas_img,
            materials=(),
            mode="finish",
            phase=None,
            reference_image=ref_spec,
            steps=10,
            interior_alpha_mode="preserve",
        )
        cancel_ev = threading.Event()
        timer = threading.Timer(0.025, cancel_ev.set)
        timer.start()
        try:
            with self.assertRaises(JobCancelledError):
                eng_c.generate(cancel_req, cancel_event=cancel_ev)
        finally:
            timer.cancel()

        for k, bp in pipe_c.unet.base_procs.items():
            self.assertIs(pipe_c.unet.attn_processors[k], bp)
        self.assertIsNone(pipe_c.unet.encoder_hid_proj)
        self.assertIsNone(pipe_c.unet.config.get("encoder_hid_dim_type"))
        self.assertEqual(eng_c.ip_adapter_manager.embed_cache.entry_count, 0)

        # Post-cancel reference-free pass matches baseline bit-for-bit (0 residual leak)
        post_cancel_out = eng_c.generate(base_req, cancel_event=threading.Event())
        self.assertEqual(post_cancel_out.image.pixels, base_out.image.pixels)

        # Part C: Simulated CUDA OOM restores exact base UNet, clears cache, runs empty_cache(), and recovers
        torch_o, diff_o, pil_o, st_o = _build_sdxl_resident_ip_stack(oom_on_call=2)
        eng_o = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda", silhouette_mode="preserve"),
            torch_module=torch_o,
            diffusers_module=diff_o,
            pil_image_module=pil_o,
        )
        eng_o.load()
        pipe_o = st_o["pipe_ref"]
        assert pipe_o is not None

        oom_base_out = eng_o.generate(base_req, cancel_event=threading.Event())
        oom_ref_req = _make_flux3_request(
            request_id="sdxl-oom-ref",
            image=canvas_img,
            materials=(),
            reference_image=ref_spec,
            steps=4,
            interior_alpha_mode="preserve",
        )
        before_empty = st_o["empty_cache_calls"]
        with self.assertRaises(GpuOutOfMemoryError):
            eng_o.generate(oom_ref_req, cancel_event=threading.Event())

        self.assertGreater(st_o["empty_cache_calls"], before_empty)
        for k, bp in pipe_o.unet.base_procs.items():
            self.assertIs(pipe_o.unet.attn_processors[k], bp)
        self.assertIsNone(pipe_o.unet.encoder_hid_proj)
        self.assertIsNone(pipe_o.unet.config.get("encoder_hid_dim_type"))
        self.assertEqual(eng_o.ip_adapter_manager.embed_cache.entry_count, 0)
        self.assertEqual(eng_o.ip_adapter_load_count, 1)

        # Clean post-OOM recovery with 0 residual leak
        recovered_out = eng_o.generate(base_req, cancel_event=threading.Event())
        self.assertEqual(recovered_out.image.pixels, oom_base_out.image.pixels)


# ---------------------------------------------------------------------------
# 3. #158 GpuShareArbitrator + HeuristicLocalPromptSuggester Concurrency
# ---------------------------------------------------------------------------


class TestPromptSuggesterAndGpuArbitratorInterop(unittest.TestCase):
    """Cross-pillar verification of #158 GPU sharing, prompt suggestions, and #156 cohesion."""

    def test_input_priority_suggestions_zero_finish_cancel_per_layer_coalescing_and_cohesion_feed(
        self,
    ) -> None:
        suggester = HeuristicLocalPromptSuggester()
        suggester.load()
        arb = GpuShareArbitrator(mode="input_priority", hold_timeout_ms=5000.0)
        self.addCleanup(arb.shutdown)

        order: list[str] = []
        active_lock = threading.Lock()
        active_count = 0
        max_active = 0

        finish_started = threading.Event()
        finish_gate = threading.Event()

        def _track_gpu(label: str, fn: Any) -> Any:
            nonlocal active_count, max_active
            with active_lock:
                active_count += 1
                max_active = max(max_active, active_count)
            try:
                res = fn()
                order.append(label)
                return res
            finally:
                with active_lock:
                    active_count -= 1

        # 1. Manual finish starts on GPU
        def _finish_work() -> str:
            finish_started.set()
            finish_gate.wait(timeout=3.0)
            return "manual_finish_ok"

        h_finish = arb.submit_manual_finish(
            lambda: _track_gpu("manual_finish", _finish_work),
            task_id="fin-1",
            layer_id="layer_bottle_2",
            revision=1,
        )
        self.assertTrue(finish_started.wait(timeout=2.0))

        # 2. User starts typing -> hold NEW auto-previews without disturbing manual finish
        self.assertTrue(arb.begin_typing_hold(reason="prompt_input"))

        # Rapid auto-previews arrive across TWO layers -> MUST coalesce per layer!
        h_b_r1 = arb.submit_auto_preview(
            lambda: _track_gpu("prev_bottle_r1", lambda: "b1"),
            task_id="prev-b1",
            layer_id="layer_bottle_2",
            revision=1,
        )
        h_b_r2 = arb.submit_auto_preview(
            lambda: _track_gpu("prev_bottle_r2", lambda: "b2"),
            task_id="prev-b2",
            layer_id="layer_bottle_2",
            revision=2,
        )
        h_b_r3 = arb.submit_auto_preview(
            lambda: _track_gpu("prev_bottle_r3", lambda: "b3"),
            task_id="prev-b3",
            layer_id="layer_bottle_2",
            revision=3,
        )
        h_l_r10 = arb.submit_auto_preview(
            lambda: _track_gpu("prev_lace_r10", lambda: "l10"),
            task_id="prev-l10",
            layer_id="layer_lace",
            revision=10,
        )
        h_l_r11 = arb.submit_auto_preview(
            lambda: _track_gpu("prev_lace_r11", lambda: "l11"),
            task_id="prev-l11",
            layer_id="layer_lace",
            revision=11,
        )

        # Two prompt suggestions arrive -> older superseded, latest runs right after finish!
        req_sug1 = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="",
            global_style="手描き風のゲーム背景",
            user_language="ja",
        )
        req_sug2 = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            global_style="手描き風のゲーム背景",
            user_language="ja",
        )
        h_s1 = arb.submit_prompt_suggestion(
            lambda: _track_gpu("suggest_1", lambda: suggester.suggest(req_sug1)),
            task_id="sug-1",
        )
        h_s2 = arb.submit_prompt_suggestion(
            lambda: _track_gpu("suggest_2", lambda: suggester.suggest(req_sug2)),
            task_id="sug-2",
        )

        # 3. Release manual finish -> completes cleanly, then sug-2 runs BEFORE any previews!
        finish_gate.set()
        self.assertEqual(h_finish.wait(timeout=3.0), "manual_finish_ok")
        sug2_result = h_s2.wait(timeout=3.0)

        self.assertEqual(h_s1.status, "superseded")
        self.assertEqual(h_b_r1.status, "superseded")
        self.assertEqual(h_b_r2.status, "superseded")
        self.assertEqual(h_l_r10.status, "superseded")
        self.assertEqual(h_b_r3.status, "held")
        self.assertEqual(h_l_r11.status, "held")
        self.assertEqual(order, ["manual_finish", "suggest_2"])

        # Verify suggestion quality (3 non-contradictory frosted-glass details)
        qual = evaluate_suggestion_quality(req_sug2, sug2_result.suggestions)
        self.assertTrue(qual["passed"], msg=str(qual))
        self.assertEqual(qual["contradiction_count"], 0)
        self.assertEqual(len(sug2_result.suggestions), 3)

        # 4. User resumes drawing -> ONLY latest coalesced preview per layer (rev 3 & rev 11) executes
        promoted = arb.on_draw_resume()
        self.assertEqual(promoted, 2)
        self.assertEqual(h_b_r3.wait(timeout=3.0), "b3")
        self.assertEqual(h_l_r11.wait(timeout=3.0), "l11")

        self.assertEqual(order[:2], ["manual_finish", "suggest_2"])
        self.assertEqual(set(order[2:]), {"prev_bottle_r3", "prev_lace_r11"})
        self.assertEqual(max_active, 1)

        stats = arb.get_stats()
        self.assertEqual(stats["manual_finish_cancelled"], 0)
        self.assertEqual(stats["manual_finish_completed"], 1)
        self.assertEqual(stats["auto_preview_coalesced"], 3)
        self.assertEqual(stats["prompt_suggestion_superseded"], 1)

        # 5. Cross-pillar #158 -> #156: feed accepted frosted suggestion into build_scene_cohesion_plan
        chosen_chip = sug2_result.suggestions[0]
        plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            [
                SceneObjectInput("bottle_clear", "丸いガラスの薬瓶", "", "#3FA9A6", layer_id="layer_bottle_1"),
                SceneObjectInput(
                    "bottle_frosted",
                    "細長いガラスの薬瓶",
                    f"すりガラス、{chosen_chip}",
                    "#7E6BC4",
                    layer_id="layer_bottle_2",
                ),
                SceneObjectInput("wood_shelf", "木の棚", "matte oak", "#9C6B3F", layer_id="layer_shelf"),
            ],
        )
        self.assertTrue(plan.all_within_clip_budget)
        self.assertEqual(plan.objects["bottle_clear"].overrides_applied, ())
        self.assertIn("clear transparent glass", plan.objects["bottle_clear"].compiled_prompt.lower())
        self.assertIn("frosted", plan.objects["bottle_frosted"].overrides_applied)
        self.assertIn("clear transparent glass", plan.objects["bottle_frosted"].compiled_negative_prompt.lower())
        self.assertLessEqual(plan.objects["bottle_frosted"].clip_token_count, CLIP_MAX_TOKENS)

    def test_user_disabled_auto_preview_preserved_across_draw_resume_and_idle_timeout(self) -> None:
        clock = _FakeClock(start_ms=1000.0)
        arb = GpuShareArbitrator(
            mode="input_priority",
            hold_timeout_ms=2000.0,
            now_ms=clock.now,
            auto_preview_enabled=True,
        )
        self.addCleanup(arb.shutdown)
        suggester = HeuristicLocalPromptSuggester()
        suggester.load()

        ran_previews: list[str] = []

        # Per-layer disable: layer_off disabled while layer_on remains enabled
        arb.begin_typing_hold(reason="typing")
        h_off = arb.submit_auto_preview(
            lambda: (ran_previews.append("layer_off"), "off")[1],
            layer_id="layer_off",
            revision=1,
        )
        h_on = arb.submit_auto_preview(
            lambda: (ran_previews.append("layer_on"), "on")[1],
            layer_id="layer_on",
            revision=1,
        )
        arb.set_auto_preview_enabled(False, layer_id="layer_off")
        self.assertEqual(h_off.status, "skipped")

        # Idle timeout releases hold -> ONLY layer_on runs, layer_off NEVER resumes!
        clock.advance(2500.0)
        self.assertTrue(arb.poll_hold_timeout())
        self.assertEqual(h_on.wait(timeout=3.0), "on")
        self.assertEqual(ran_previews, ["layer_on"])

        # Global disable during a new hold -> draw resume MUST NOT run any auto-preview,
        # while manual_finish and prompt_suggestion continue working cleanly!
        arb.begin_typing_hold(reason="typing")
        h_g = arb.submit_auto_preview(
            lambda: (ran_previews.append("layer_on_global_off"), "nope")[1],
            layer_id="layer_on",
            revision=2,
        )
        arb.set_auto_preview_enabled(False)
        self.assertEqual(h_g.status, "skipped")
        self.assertEqual(arb.on_draw_resume(), 0)
        self.assertEqual(ran_previews, ["layer_on"])

        h_fin = arb.submit_manual_finish(lambda: "finish_while_preview_disabled")
        h_sug = arb.submit_prompt_suggestion(
            lambda: suggester.suggest(
                PromptSuggestionRequest(field_kind="global", current_text="", user_language="en")
            )
        )
        self.assertEqual(h_fin.wait(timeout=3.0), "finish_while_preview_disabled")
        sug_res = h_sug.wait(timeout=3.0)
        self.assertEqual(len(sug_res.suggestions), 3)
        self.assertEqual(arb.get_stats()["manual_finish_cancelled"], 0)

    def test_concurrent_multithread_load_preserves_single_gpu_exclusion_and_zero_finish_loss(self) -> None:
        suggester = HeuristicLocalPromptSuggester()
        suggester.load()
        arb = GpuShareArbitrator(mode="input_priority", hold_timeout_ms=100.0)
        self.addCleanup(arb.shutdown)

        lock = threading.Lock()
        active = 0
        max_active = 0
        finish_results: list[str] = []
        sug_results: list[Any] = []
        handles: list[Any] = []

        def _gpu_step(work: Any) -> Any:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            try:
                time.sleep(0.002)
                return work()
            finally:
                with lock:
                    active -= 1

        def _submit_worker(worker_id: int) -> None:
            for step in range(4):
                if step == 0:
                    h = arb.submit_manual_finish(
                        lambda wid=worker_id: _gpu_step(lambda: f"fin-{wid}"),
                        layer_id=f"L{worker_id}",
                        revision=step,
                    )
                    with lock:
                        handles.append(("finish", h))
                elif step == 1:
                    arb.begin_typing_hold(reason=f"w{worker_id}")
                    req = PromptSuggestionRequest(
                        field_kind="material",
                        material_name="potion bottle" if worker_id % 2 else "薬瓶",
                        current_text="frosted glass" if worker_id % 2 else "すりガラス",
                        user_language="en" if worker_id % 2 else "ja",
                    )
                    h = arb.submit_prompt_suggestion(
                        lambda r=req: _gpu_step(lambda: (r, suggester.suggest(r)))
                    )
                    with lock:
                        handles.append(("suggest", h))
                else:
                    h = arb.submit_auto_preview(
                        lambda wid=worker_id, st=step: _gpu_step(lambda: f"prev-{wid}-{st}"),
                        layer_id=f"L{worker_id}",
                        revision=step,
                    )
                    with lock:
                        handles.append(("preview", h))
            arb.on_draw_resume()

        threads = [threading.Thread(target=_submit_worker, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        arb.on_draw_resume()

        for kind, h in handles:
            val = h.wait(timeout=5.0)
            if kind == "finish":
                finish_results.append(val)
            elif kind == "suggest" and h.status == "completed":
                sug_results.append(val)

        self.assertEqual(max_active, 1)
        self.assertEqual(sorted(finish_results), ["fin-0", "fin-1", "fin-2"])
        self.assertEqual(arb.get_stats()["manual_finish_cancelled"], 0)
        self.assertEqual(arb.get_stats()["manual_finish_completed"], 3)
        self.assertGreaterEqual(len(sug_results), 1)
        for req, res in sug_results:
            self.assertTrue(evaluate_suggestion_quality(req, res.suggestions)["passed"])


# ---------------------------------------------------------------------------
# 4. #159 Dual-GPU Scheduler + FLUX 3 Cross-Pillar Integration
# ---------------------------------------------------------------------------


class TestDualGpuFlux3CrossPillarPipeline(unittest.TestCase):
    """End-to-end 2x GPU integration of #159 + #156 + #149 + #77 + lasso/failover safety."""

    def test_concurrent_2gpu_preview_and_finish_with_lighting_shift_cache_invalidation_lace_and_lasso(
        self,
    ) -> None:
        scene = _build_apothecary_multi_material_scene()
        # Use the generated shaded-lace + wood + glass image as canvas so mocked FLUX 3
        # renders shaded lace pores inside the opaque lace mask and #77 carves them end-to-end.
        canvas = scene["generated"]
        canvas_snapshot = bytes(canvas.pixels)
        lasso_left = scene["lasso_left"]
        mat_lace, mat_wood, mat_clear, mat_frosted = scene["materials"]

        # Attach a legacy per-material ref to mat_wood to verify FLUX 3 strictly ignores it (#156/#159)
        legacy_ref = MaterialReferenceSpec(
            image=_make_framed_rgba(24, (240, 30, 30), (10, 10, 10)),
            mode="style",
            weight=0.9,
        )
        mat_wood_legacy = MaterialSpec(
            id=mat_wood.id,
            name=mat_wood.name,
            prompt=mat_wood.prompt,
            color=mat_wood.color,
            palette_colors=mat_wood.palette_colors,
            opacity=mat_wood.opacity,
            mask_image=mat_wood.mask_image,
            mask_weights=mat_wood.mask_weights,
            reference=legacy_ref,
        )
        materials = (mat_lace, mat_wood_legacy, mat_clear, mat_frosted)

        global_ref_warm = ReferenceImageSpec(
            image=_make_framed_rgba(32, (225, 160, 85), (15, 200, 40)),
            mode="style",
            weight=0.65,
        )
        global_ref_cool = ReferenceImageSpec(
            image=_make_framed_rgba(32, (80, 130, 225), (240, 20, 220)),
            mode="style",
            weight=0.65,
        )

        # Barrier proves GPU 0 (live preview) & GPU 1 (manual finish) execute simultaneously!
        pair_barrier = threading.Barrier(2)
        fake_torch, fake_diffusers, fake_pil, diff_log = _build_mock_2x_h100_flux3_stack(
            first_pair_barrier=pair_barrier,
            step_sleep_s=0.005,
        )
        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", gpu_slot_id="gpu0"),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:1", gpu_slot_id="gpu1"),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )

        warm_prompt = "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
        cool_prompt = "夜、右の窓から冷たい光が差し込む薬屋。手描き風のゲーム背景"

        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            # 1) Concurrent live preview (GPU 0) + manual finish (GPU 1) with warm lighting & global Ref A
            h_finish = sched.submit(
                _make_flux3_request(
                    request_id="x-finish-warm-a",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=1,
                    mode="finish",
                    phase=None,
                    global_prompt=warm_prompt,
                    reference_image=global_ref_warm,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            h_preview = sched.submit(
                _make_flux3_request(
                    request_id="x-preview-warm-a",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=2,
                    mode="preview",
                    phase="stroke_stream",
                    global_prompt=warm_prompt,
                    reference_image=global_ref_warm,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            res_preview = h_preview.wait(timeout=10.0)
            res_finish = h_finish.wait(timeout=10.0)

            self.assertEqual(res_preview.status, "completed")
            self.assertEqual(res_finish.status, "completed")
            self.assertTrue(res_preview.accepted)
            self.assertTrue(res_finish.accepted)
            self.assertEqual(res_preview.gpu_id, "gpu0")
            self.assertEqual(res_finish.gpu_id, "gpu1")
            self.assertFalse(res_preview.auto_commit)
            self.assertFalse(res_finish.auto_commit)
            assert res_preview.output is not None and res_finish.output is not None

            # Real 2-GPU overlap & per-GPU CUDA device binding verified
            conc = sched.compute_concurrency_report()
            self.assertTrue(conc["overlap_detected"])
            self.assertGreaterEqual(conc["overlap_pair_count"], 1)
            self.assertEqual(set(diff_log["to_devices"]), {"cuda:0", "cuda:1"})
            self.assertEqual(res_preview.output.timing_method, "cuda_event")
            self.assertEqual(res_finish.output.timing_method, "cuda_event")
            self.assertEqual(res_preview.output.peak_vram_allocated_mb, 21 * 1024.0)
            self.assertEqual(res_finish.output.peak_vram_allocated_mb, 24 * 1024.0)

            # Uncommitted base canvas untouched (0 px mutated)
            self.assertEqual(canvas.pixels, canvas_snapshot)

            # Verify #156/#159 global-only ref, #77 shaded lace carving, opaque wood 0 holes, 0 px outside lasso
            for label, res in (("preview_gpu0", res_preview), ("finish_gpu1", res_finish)):
                assert res.output is not None
                s = res.output.applied_settings
                self.assertEqual(s["scene_lighting"]["direction"], "left")
                self.assertEqual(s["scene_lighting"]["temperature"], "warm")
                self.assertTrue(s["reference_image_applied"])
                self.assertEqual(s["reference_image_scope"], "global_only")
                self.assertFalse(s["per_material_reference_applied"])
                self.assertEqual(s["per_material_references_ignored"], ["wood_shelf"])
                self.assertTrue(any("Per-material reference image" in w for w in res.output.warnings))

                # Strictly 0 px changed outside lasso
                self.assertEqual(
                    _count_diff_outside_mask(canvas, res.output.image, lasso_left),
                    0,
                    f"{label} drifted outside lasso!",
                )
                # Shaded floral lace pores carved cleanly to canonical (0, 0, 0, 0) inside lasso
                carved = sum(
                    1
                    for x, y in scene["lace_pore_cores"]
                    if res.output.image.get_pixel(x, y) == (0, 0, 0, 0)
                )
                self.assertEqual(carved, len(scene["lace_pore_cores"]), f"{label} missed lace pores")
                # Lace threads remain opaque (>= 220) and wood shelf has strictly 0 holes (alpha == 255)
                for x, y in scene["lace_threads"]:
                    self.assertGreaterEqual(res.output.image.get_pixel(x, y)[3], 220)
                for x, y in scene["wood_coords"]:
                    self.assertEqual(res.output.image.get_pixel(x, y)[3], 255)

            # 2) Repeat on GPU 0 with identical warm lighting + global Ref A -> #149 cache HIT!
            ref_enc_before_repeat = diff_log["encode_ref_calls"]
            res_repeat = sched.execute(
                _make_flux3_request(
                    request_id="x-preview-warm-a-repeat",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=3,
                    mode="preview",
                    phase="stroke_stream",
                    global_prompt=warm_prompt,
                    reference_image=global_ref_warm,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            assert res_repeat.output is not None
            self.assertTrue(res_repeat.output.applied_settings["reference_cache_hit"])
            self.assertGreater(res_repeat.output.applied_settings["prompt_cache_hits"], 0)
            self.assertEqual(diff_log["encode_ref_calls"], ref_enc_before_repeat)

            # 3) #156 Global Prompt lighting shift (warm-left -> cool-right) invalidates #149 prompt cache!
            res_cool = sched.execute(
                _make_flux3_request(
                    request_id="x-preview-cool-a",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=4,
                    mode="preview",
                    phase="stroke_stream",
                    global_prompt=cool_prompt,
                    reference_image=global_ref_warm,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            assert res_cool.output is not None
            cs_cool = res_cool.output.applied_settings["cache_sync"]
            self.assertTrue(cs_cool["lighting_changed"])
            self.assertTrue(cs_cool["dirty_all_objects"])
            self.assertEqual(res_cool.output.applied_settings["scene_lighting"]["direction"], "right")
            self.assertEqual(res_cool.output.applied_settings["scene_lighting"]["temperature"], "cool")
            self.assertGreaterEqual(eng0.conditioning_cache.stats()["lighting_invalidations"], 1)
            self.assertEqual(_count_diff_outside_mask(canvas, res_cool.output.image, lasso_left), 0)

            # 4) Global Style Ref replace (warm -> cool) invalidates #149 reference cache cleanly!
            res_ref_b = sched.execute(
                _make_flux3_request(
                    request_id="x-preview-cool-b",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=5,
                    mode="preview",
                    phase="stroke_stream",
                    global_prompt=cool_prompt,
                    reference_image=global_ref_cool,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            assert res_ref_b.output is not None
            self.assertFalse(res_ref_b.output.applied_settings["reference_cache_hit"])
            self.assertTrue(res_ref_b.output.applied_settings["cache_sync"]["reference_changed"])
            self.assertEqual(diff_log["encode_ref_calls"], ref_enc_before_repeat + 1)
            self.assertEqual(eng0.conditioning_cache.stats()["ref_entries"], 1)

            # 5) Clear Global Style Ref -> 0 ref entries, clean no-ref conditioning & 0 px outside lasso
            res_clear_1 = sched.execute(
                _make_flux3_request(
                    request_id="x-preview-cool-noref-1",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=6,
                    mode="preview",
                    phase="stroke_stream",
                    global_prompt=cool_prompt,
                    reference_image=None,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            res_clear_2 = sched.execute(
                _make_flux3_request(
                    request_id="x-preview-cool-noref-2",
                    image=canvas,
                    materials=materials,
                    layer_id="layer_main",
                    edit_revision=7,
                    mode="preview",
                    phase="stroke_stream",
                    global_prompt=cool_prompt,
                    reference_image=None,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            assert res_clear_1.output is not None and res_clear_2.output is not None
            self.assertEqual(eng0.conditioning_cache.stats()["ref_entries"], 0)
            self.assertFalse(res_clear_1.output.applied_settings["reference_image_applied"])
            self.assertEqual(res_clear_1.output.image.pixels, res_clear_2.output.image.pixels)
            self.assertEqual(_count_diff_outside_mask(canvas, res_clear_1.output.image, lasso_left), 0)

    def test_per_object_sharding_and_project_switch_clear_both_gpu_caches(self) -> None:
        scene = _build_apothecary_multi_material_scene()
        mat_lace, mat_wood, mat_clear, mat_frosted = scene["materials"]

        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0", stub_step_delay_ms=4)
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu1", stub_step_delay_ms=4)
        )

        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            res_shard = sched.execute(
                _make_flux3_request(
                    request_id="x-shard-4mat",
                    image=scene["generated"],
                    materials=(mat_lace, mat_wood, mat_clear, mat_frosted),
                    mode="finish",
                    phase=None,
                    steps=3,
                ),
                dispatch_mode="per_object_sharding",
            )
            self.assertTrue(res_shard.sharded)
            self.assertEqual(res_shard.status, "completed")
            self.assertTrue(res_shard.accepted)
            self.assertFalse(res_shard.auto_commit)
            self.assertEqual(set(res_shard.shard_gpu_ids), {"gpu0", "gpu1"})
            assert res_shard.output is not None

            # Both GPUs populated their #149 conditioning caches
            self.assertGreater(eng0.conditioning_cache.stats()["prompt_entries"], 0)
            self.assertGreater(eng1.conditioning_cache.stats()["prompt_entries"], 0)

            # Project switch fences old project and clears BOTH engines' caches cleanly
            sw = sched.switch_project("apothecary-v2", session_id="sess-v2")
            self.assertEqual(sw["project_id"], "apothecary-v2")
            self.assertEqual(eng0.conditioning_cache.stats()["prompt_entries"], 0)
            self.assertEqual(eng1.conditioning_cache.stats()["prompt_entries"], 0)
            self.assertEqual(eng0.conditioning_cache.stats()["ref_entries"], 0)
            self.assertEqual(eng1.conditioning_cache.stats()["ref_entries"], 0)

            fenced = sched.execute(
                _make_flux3_request(
                    request_id="x-old-proj",
                    image=scene["generated"],
                    materials=(mat_clear, mat_frosted),
                ),
                project_id="default-project",
                session_id="default-session",
            )
            self.assertEqual(fenced.status, "project_fenced")
            self.assertFalse(fenced.accepted)

    def test_bidirectional_single_gpu_failover_preserves_lace_alpha_and_outside_lasso_invariance(
        self,
    ) -> None:
        scene = _build_apothecary_multi_material_scene()
        canvas = scene["generated"]
        lasso_left = scene["lasso_left"]
        materials = scene["materials"]

        # Direction A: GPU 1 crashes with CUDA OOM during manual finish -> reroutes to mocked H100 GPU 0!
        torch_a, diff_a, pil_a, _ = _build_mock_2x_h100_flux3_stack()
        healthy_gpu0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", gpu_slot_id="gpu0"),
            torch_module=torch_a,
            diffusers_module=diff_a,
            pil_image_module=pil_a,
        )
        oom_gpu1 = _FailingMockEngine(
            "gpu1", lambda: GpuOutOfMemoryError("Simulated H100 #1 OOM")
        )
        with DualGpuInferenceScheduler(healthy_gpu0, oom_gpu1) as sched:
            res_fin = sched.execute(
                _make_flux3_request(
                    request_id="failover-finish-g1-to-g0",
                    image=canvas,
                    materials=materials,
                    mode="finish",
                    phase=None,
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            self.assertEqual(res_fin.status, "completed")
            self.assertTrue(res_fin.accepted)
            self.assertFalse(res_fin.auto_commit)
            self.assertEqual(res_fin.gpu_id, "gpu0")
            self.assertTrue(res_fin.failover_rerouted)
            self.assertEqual(res_fin.original_gpu_id, "gpu1")
            assert res_fin.output is not None
            self.assertEqual(res_fin.output.timing_method, "cuda_event")

            # Safety invariants hold identically after GPU 1 -> GPU 0 failover!
            self.assertEqual(_count_diff_outside_mask(canvas, res_fin.output.image, lasso_left), 0)
            for x, y in scene["wood_coords"]:
                self.assertEqual(res_fin.output.image.get_pixel(x, y)[3], 255)
            carved = sum(
                1
                for x, y in scene["lace_pore_cores"]
                if res_fin.output.image.get_pixel(x, y) == (0, 0, 0, 0)
            )
            self.assertEqual(carved, len(scene["lace_pore_cores"]))
            for x, y in scene["lace_threads"]:
                self.assertGreaterEqual(res_fin.output.image.get_pixel(x, y)[3], 220)

            health = sched.health_snapshot()
            self.assertTrue(health["degraded_single_gpu_mode"])
            self.assertTrue(health["gpus"]["gpu0"]["healthy"])
            self.assertFalse(health["gpus"]["gpu1"]["healthy"])

        # Direction B: GPU 0 stops -> live preview reroutes to mocked H100 GPU 1; then both stop -> structured failure
        torch_b, diff_b, pil_b, _ = _build_mock_2x_h100_flux3_stack()
        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", gpu_slot_id="gpu0"),
            torch_module=torch_b,
            diffusers_module=diff_b,
            pil_image_module=pil_b,
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:1", gpu_slot_id="gpu1"),
            torch_module=torch_b,
            diffusers_module=diff_b,
            pil_image_module=pil_b,
        )
        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            sched.mark_gpu_unhealthy("gpu0", reason="gpu0_process_stopped")
            res_live = sched.execute(
                _make_flux3_request(
                    request_id="failover-live-g0-to-g1",
                    image=canvas,
                    materials=materials,
                    mode="preview",
                    phase="stroke_stream",
                    region_mask_weights=lasso_left,
                    steps=2,
                )
            )
            self.assertEqual(res_live.status, "completed")
            self.assertTrue(res_live.accepted)
            self.assertFalse(res_live.auto_commit)
            self.assertEqual(res_live.gpu_id, "gpu1")
            self.assertTrue(res_live.failover_rerouted)
            self.assertEqual(res_live.original_gpu_id, "gpu0")
            assert res_live.output is not None
            self.assertEqual(_count_diff_outside_mask(canvas, res_live.output.image, lasso_left), 0)
            carved_b = sum(
                1
                for x, y in scene["lace_pore_cores"]
                if res_live.output.image.get_pixel(x, y) == (0, 0, 0, 0)
            )
            self.assertEqual(carved_b, len(scene["lace_pore_cores"]))
            for x, y in scene["wood_coords"]:
                self.assertEqual(res_live.output.image.get_pixel(x, y)[3], 255)

            sched.mark_gpu_unhealthy("gpu1", reason="gpu1_also_stopped")
            res_down = sched.execute(
                _make_flux3_request(
                    request_id="failover-both-down",
                    image=canvas,
                    materials=materials,
                )
            )
            self.assertEqual(res_down.status, "failed")
            self.assertFalse(res_down.accepted)
            self.assertEqual(res_down.error_code, "ALL_GPUS_UNHEALTHY")


if __name__ == "__main__":
    unittest.main()
