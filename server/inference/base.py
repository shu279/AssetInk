"""Base inference engine interfaces, GPU policy guard, and RGBA/mask helpers.

Designed as a clean extension seam:
- Issue #9 uses `InferenceEngine` + `ConditioningPlan` for resident SDXL img2img
  (and CPU `StubInferenceEngine`) with exact alpha preservation, pad-and-crop
  dimension handling, and step-level cancellation.
- Issue #11 extends `ConditioningPlan` / engine implementations to apply
  material prompts & masks (MultiDiffusion / SemanticDraw), lasso conditioning,
  preview/finish mode switching (#8), and optional reference images (#7).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

from server.png_codec import RgbaImage
from server.protocol import GenerateRequest

ALLOWED_GPU_SUBSTRINGS = ("A100", "H100")
DEFAULT_SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
VALID_SCHEDULERS = ("euler", "euler_a", "dpmpp_2m", "dpmpp_2m_karras", "ddim", "lcm")
VALID_DTYPES = ("bf16", "fp16", "fp32")


class JobCancelledError(Exception):
    """Raised cleanly when a job's cancel_event triggers during execution."""


class GpuPolicyError(RuntimeError):
    """Raised when CUDA is unavailable or active GPU is not NVIDIA A100/H100."""


class EngineLoadError(RuntimeError):
    """Raised when resident model loading fails."""


class GpuOutOfMemoryError(RuntimeError):
    """Raised when CUDA runs out of VRAM during model load or inference."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


class EngineRuntimeError(RuntimeError):
    """Raised when inference encounters an unexpected runtime error."""


def check_allowed_gpu_name(device_name: str) -> str:
    """Enforce AGENTS.md policy: only NVIDIA A100 or H100 may run image generation."""
    upper = device_name.upper()
    for token in ALLOWED_GPU_SUBSTRINGS:
        if token in upper:
            return token
    raise GpuPolicyError(
        f"Detected GPU '{device_name}' is not permitted for AssetInk image generation. "
        "Only NVIDIA A100 or H100 may be used (see AGENTS.md)."
    )


@dataclass(frozen=True)
class InferenceEngineConfig:
    backend: str = "diffusers"  # "diffusers" | "stub"
    model_id: str = DEFAULT_SDXL_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    vae_id: str | None = None
    scheduler: str = "euler"
    dtype: str = "bf16"
    device: str = "cuda"
    local_files_only: bool = False
    warmup: bool = False
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    stub_step_delay_ms: int = 0
    presets_path: str | None = None
    preview_no_cfg: bool = False
    reference_image_mode: str | None = None  # "instantstyle" | "ip_adapter" | "disabled"
    regional_feather_radius_px: int = 1


@dataclass(frozen=True)
class ModelMetadata:
    backend: str
    model_id: str
    model_revision: str | None
    scheduler: str
    dtype: str
    pipeline_class: str
    gpu_available: bool
    gpu_device_name: str
    gpu_policy_matched: str | None
    vram_total_mb: float | None
    load_wall_ms: float
    model_load_count: int
    real_gpu_verified: bool
    supports_preview_negative_prompt: bool = True
    lora_load_count: int = 0
    lcm_lora_loaded: bool = False
    preset_id: str | None = None
    preset_verification_status: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConditioningPlan:
    """Structured conditioning summary passed to engines (extension seam for Issue #11)."""

    mode: str
    prompt: str
    negative_prompt: str
    material_ids: tuple[str, ...]
    has_region_mask: bool
    has_reference_image: bool


def build_conditioning_plan(req: GenerateRequest) -> ConditioningPlan:
    """Build baseline conditioning plan from GenerateRequest.

    In Issue #9, this passes `global_prompt` and `negative_prompt` directly as
    the baseline SDXL prompt (falling back to a neutral prompt when blank so
    Diffusers always receives valid conditioning). Issue #11 extends this seam
    with regional material masks and reference-image conditioning.
    """
    prompt = req.global_prompt.strip()
    if not prompt:
        material_hints = [m.prompt.strip() or m.name.strip() for m in req.materials if (m.prompt or m.name)]
        prompt = ", ".join(material_hints) if material_hints else "clean stylized game asset illustration"
    return ConditioningPlan(
        mode=req.mode,
        prompt=prompt,
        negative_prompt=req.negative_prompt.strip(),
        material_ids=tuple(m.id for m in req.materials),
        has_region_mask=req.region_mask_weights is not None,
        has_reference_image=req.reference_image is not None,
    )


@dataclass(frozen=True)
class InferenceOutput:
    image: RgbaImage
    gpu_ms: float
    timing_method: str
    peak_vram_allocated_mb: float | None
    peak_vram_reserved_mb: float | None
    steps_executed: int
    applied_settings: dict[str, Any]
    warnings: tuple[str, ...] = ()
    switch_ms: float = 0.0
    mode_switched: bool = False
    weights_reloaded: bool = False


class InferenceEngine(Protocol):
    """Resident inference engine protocol shared by stub and Diffusers backends."""

    @property
    def load_count(self) -> int: ...

    @property
    def metadata(self) -> ModelMetadata | None: ...

    def load(self) -> ModelMetadata: ...

    def current_vram_used_mb(self) -> float | None: ...

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput: ...


def composite_rgba_over_rgb(
    image: RgbaImage,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    """Composite straight-alpha RGBA image onto an opaque RGB background for SDXL input."""
    src = image.pixels
    out = bytearray(image.width * image.height * 3)
    bg_r, bg_g, bg_b = bg_rgb
    dst = 0
    for idx in range(0, len(src), 4):
        a = src[idx + 3]
        if a == 255:
            out[dst] = src[idx]
            out[dst + 1] = src[idx + 1]
            out[dst + 2] = src[idx + 2]
        elif a == 0:
            out[dst] = bg_r
            out[dst + 1] = bg_g
            out[dst + 2] = bg_b
        else:
            inv = 255 - a
            out[dst] = (src[idx] * a + bg_r * inv + 127) // 255
            out[dst + 1] = (src[idx + 1] * a + bg_g * inv + 127) // 255
            out[dst + 2] = (src[idx + 2] * a + bg_b * inv + 127) // 255
        dst += 3
    return bytes(out)


def pad_rgb_to_multiple(
    rgb_bytes: bytes,
    width: int,
    height: int,
    multiple: int = 8,
) -> tuple[bytes, int, int]:
    """Replicate-edge pad RGB image to next multiple of `multiple` pixels."""
    pad_w = ((width + multiple - 1) // multiple) * multiple
    pad_h = ((height + multiple - 1) // multiple) * multiple
    if pad_w == width and pad_h == height:
        return rgb_bytes, width, height

    src = memoryview(rgb_bytes)
    src_row_bytes = width * 3
    dst_row_bytes = pad_w * 3
    out = bytearray(pad_h * dst_row_bytes)
    extra_cols = pad_w - width

    for y in range(height):
        src_start = y * src_row_bytes
        dst_start = y * dst_row_bytes
        out[dst_start : dst_start + src_row_bytes] = src[src_start : src_start + src_row_bytes]
        if extra_cols > 0:
            edge_px = bytes(src[src_start + src_row_bytes - 3 : src_start + src_row_bytes])
            out[dst_start + src_row_bytes : dst_start + dst_row_bytes] = edge_px * extra_cols

    if pad_h > height:
        last_row = bytes(out[(height - 1) * dst_row_bytes : height * dst_row_bytes])
        for y in range(height, pad_h):
            out[y * dst_row_bytes : (y + 1) * dst_row_bytes] = last_row

    return bytes(out), pad_w, pad_h


def crop_rgb(
    rgb_bytes: bytes,
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
) -> bytes:
    """Crop padded RGB image back to exact `(target_width, target_height)` from top-left."""
    if src_width == target_width and src_height == target_height:
        return rgb_bytes
    if target_width > src_width or target_height > src_height:
        raise ValueError(
            f"Cannot crop {src_width}x{src_height} image to larger {target_width}x{target_height}"
        )
    src = memoryview(rgb_bytes)
    src_row_bytes = src_width * 3
    dst_row_bytes = target_width * 3
    out = bytearray(target_height * dst_row_bytes)
    for y in range(target_height):
        out[y * dst_row_bytes : (y + 1) * dst_row_bytes] = src[
            y * src_row_bytes : y * src_row_bytes + dst_row_bytes
        ]
    return bytes(out)


def compose_output_rgba(
    original: RgbaImage,
    generated_rgb: bytes,
    region_mask_weights: bytes | None = None,
) -> RgbaImage:
    """Combine generated RGB with original straight alpha and optional lasso region mask.

    Guarantees:
    - Exact `(width, height)` match with `original`.
    - Fully transparent pixels (`A == 0`) remain canonical `(0, 0, 0, 0)`.
    - Semi-transparent pixels (`1 <= A <= 254`) preserve their original straight alpha `A`.
    - Pixels outside `region_mask_weights` (`rw == 0`) remain byte-for-byte identical to `original`.
    """
    expected_rgb_len = original.width * original.height * 3
    if len(generated_rgb) != expected_rgb_len:
        raise ValueError(
            f"generated_rgb length {len(generated_rgb)} does not match "
            f"{original.width}x{original.height} RGB ({expected_rgb_len})"
        )

    orig = original.pixels
    out = bytearray(orig)
    total_pixels = original.width * original.height

    if region_mask_weights is None:
        rgb_idx = 0
        rgba_idx = 0
        for _ in range(total_pixels):
            a = orig[rgba_idx + 3]
            if a == 0:
                out[rgba_idx] = 0
                out[rgba_idx + 1] = 0
                out[rgba_idx + 2] = 0
                out[rgba_idx + 3] = 0
            else:
                out[rgba_idx] = generated_rgb[rgb_idx]
                out[rgba_idx + 1] = generated_rgb[rgb_idx + 1]
                out[rgba_idx + 2] = generated_rgb[rgb_idx + 2]
                out[rgba_idx + 3] = a
            rgb_idx += 3
            rgba_idx += 4
    else:
        rgb_idx = 0
        rgba_idx = 0
        for px_idx in range(total_pixels):
            a = orig[rgba_idx + 3]
            if a == 0:
                out[rgba_idx] = 0
                out[rgba_idx + 1] = 0
                out[rgba_idx + 2] = 0
                out[rgba_idx + 3] = 0
            else:
                rw = region_mask_weights[px_idx]
                if rw == 255:
                    out[rgba_idx] = generated_rgb[rgb_idx]
                    out[rgba_idx + 1] = generated_rgb[rgb_idx + 1]
                    out[rgba_idx + 2] = generated_rgb[rgb_idx + 2]
                    out[rgba_idx + 3] = a
                elif rw > 0:
                    inv = 255 - rw
                    out[rgba_idx] = (orig[rgba_idx] * inv + generated_rgb[rgb_idx] * rw + 127) // 255
                    out[rgba_idx + 1] = (
                        orig[rgba_idx + 1] * inv + generated_rgb[rgb_idx + 1] * rw + 127
                    ) // 255
                    out[rgba_idx + 2] = (
                        orig[rgba_idx + 2] * inv + generated_rgb[rgb_idx + 2] * rw + 127
                    ) // 255
                    out[rgba_idx + 3] = a
                # rw == 0: out already contains exact original pixel bytes
            rgb_idx += 3
            rgba_idx += 4

    return RgbaImage(width=original.width, height=original.height, pixels=bytes(out))
