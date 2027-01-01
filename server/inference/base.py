"""Base inference engine interfaces, GPU policy guard, and RGBA/mask helpers.

Designed as a clean extension seam:
- Issue #9 uses `InferenceEngine` + `ConditioningPlan` for resident SDXL img2img
  (and CPU `StubInferenceEngine`) with exact alpha preservation, pad-and-crop
  dimension handling, and step-level cancellation.
- Issue #11 extends `ConditioningPlan` / engine implementations to apply
  material prompts & masks (MultiDiffusion / SemanticDraw), lasso conditioning,
  preview/finish mode switching (#8), and optional reference images (#7).
- Issue #46 accelerates RGBA compositing, output alpha/lasso composition, and
  pad/crop with optional NumPy vectorization plus an optimized zero-dependency
  stdlib fallback, preserving pixel-for-pixel exactness.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.interior_alpha import VALID_INTERIOR_ALPHA_MODES
from server.png_codec import RgbaImage
from server.protocol import (
    VALID_CROP_DETAIL_MODES,
    VALID_SYNTHESIS_MODES,
    GenerateRequest,
)

ALLOWED_GPU_SUBSTRINGS = ("A100", "H100")
DEFAULT_SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
VALID_SCHEDULERS = ("euler", "euler_a", "dpmpp_2m", "dpmpp_2m_karras", "ddim", "lcm")
VALID_DTYPES = ("bf16", "fp16", "fp32")
VALID_SILHOUETTE_MODES = ("refine", "preserve")

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_ZERO_TO_FF = b"\xff" + b"\x00" * 255
_EQ255_TO_FF = b"\x00" * 255 + b"\xff"
_SEMI_LUT = b"\x00" + b"\x01" * 254 + b"\x00"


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
    scheduler: str | None = "euler"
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
    use_prompt_cache: bool = True
    use_preview_tiny_vae: bool = True
    preview_tiny_vae_repo: str = "madebyollin/taesdxl"
    regional_strategy: str = "latent_multidiffusion"  # "latent_multidiffusion" | "pixel"
    latent_feather_px: int = 1
    silhouette_mode: str = "refine"  # "refine" | "preserve"
    interior_alpha_mode: str = "preserve"  # "preserve" | "lace_mesh" | "tinted_glass" | "auto"
    crop_detail_mode: str = "off"  # "off" | "auto" | "force"
    synthesis_mode: str = "standard"  # "standard" | "layout_guided"
    enable_stream_preview: bool = False
    stream_t_index_list: tuple[int, ...] = (23, 34, 45)
    stream_cfg_type: str = "initialize"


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
        has_reference_image=(
            req.reference_image is not None
            or any(m.reference is not None for m in req.materials)
        ),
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

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
    ) -> dict[str, Any]: ...


def _composite_rgba_over_rgb_numpy(
    image: RgbaImage,
    bg_rgb: tuple[int, int, int],
) -> bytes:
    assert _NP is not None
    bg_r, bg_g, bg_b = bg_rgb
    arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(-1, 4)
    if 0 <= bg_r <= 255 and 0 <= bg_g <= 255 and 0 <= bg_b <= 255:
        # Max value: 255 * 255 + 127 = 65152 <= 65535 (overflow-free in uint16)
        rgb = arr[:, :3].astype(_NP.uint16)
        a = arr[:, 3:4].astype(_NP.uint16)
        inv = _NP.uint16(255) - a
        bg = _NP.array((bg_r, bg_g, bg_b), dtype=_NP.uint16).reshape(1, 3)
        out = ((rgb * a + bg * inv + _NP.uint16(127)) // _NP.uint16(255)).astype(_NP.uint8)
        return out.tobytes()

    rgb_i = arr[:, :3].astype(_NP.int32)
    a_i = arr[:, 3:4].astype(_NP.int32)
    inv_i = _NP.int32(255) - a_i
    bg_i = _NP.array((bg_r, bg_g, bg_b), dtype=_NP.int32).reshape(1, 3)
    out = ((rgb_i * a_i + bg_i * inv_i + _NP.int32(127)) // _NP.int32(255)).astype(_NP.uint8)
    return out.tobytes()


def _composite_rgba_over_rgb_stdlib(
    image: RgbaImage,
    bg_rgb: tuple[int, int, int],
) -> bytes:
    src = image.pixels
    n = image.width * image.height
    bg_r, bg_g, bg_b = bg_rgb
    r = src[0::4]
    g = src[1::4]
    b = src[2::4]
    a = src[3::4]

    if a.count(255) == n:
        out = bytearray(n * 3)
        out[0::3] = r
        out[1::3] = g
        out[2::3] = b
        return bytes(out)

    if a.count(0) == n:
        return bytes((bg_r, bg_g, bg_b)) * n

    keep_i = int.from_bytes(a.translate(_NONZERO_TO_FF), "little")
    bg_mask_i = int.from_bytes(a.translate(_ZERO_TO_FF), "little")

    def _merge_ch(ch: bytes, bg_c: int) -> bytearray:
        val = int.from_bytes(ch, "little") & keep_i
        if bg_c == 255:
            val |= bg_mask_i
        elif bg_c != 0:
            val |= int.from_bytes(bytes((bg_c,)) * n, "little") & bg_mask_i
        return bytearray(val.to_bytes(n, "little"))

    out_r = _merge_ch(r, bg_r)
    out_g = _merge_ch(g, bg_g)
    out_b = _merge_ch(b, bg_b)

    semi = a.translate(_SEMI_LUT)
    semi_count = semi.count(1)
    if semi_count > 0:
        if semi_count <= n // 4:
            pos = semi.find(1, 0)
            while pos != -1:
                av = a[pos]
                inv = 255 - av
                out_r[pos] = (r[pos] * av + bg_r * inv + 127) // 255
                out_g[pos] = (g[pos] * av + bg_g * inv + 127) // 255
                out_b[pos] = (b[pos] * av + bg_b * inv + 127) // 255
                pos = semi.find(1, pos + 1)
        else:
            for pos in range(n):
                if semi[pos]:
                    av = a[pos]
                    inv = 255 - av
                    out_r[pos] = (r[pos] * av + bg_r * inv + 127) // 255
                    out_g[pos] = (g[pos] * av + bg_g * inv + 127) // 255
                    out_b[pos] = (b[pos] * av + bg_b * inv + 127) // 255

    out = bytearray(n * 3)
    out[0::3] = out_r
    out[1::3] = out_g
    out[2::3] = out_b
    return bytes(out)


def composite_rgba_over_rgb(
    image: RgbaImage,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    """Composite straight-alpha RGBA image onto an opaque RGB background for SDXL input."""
    if _NP is not None:
        return _composite_rgba_over_rgb_numpy(image, bg_rgb)
    return _composite_rgba_over_rgb_stdlib(image, bg_rgb)


def _pad_rgb_to_multiple_numpy(
    rgb_bytes: bytes,
    width: int,
    height: int,
    pad_w: int,
    pad_h: int,
) -> tuple[bytes, int, int]:
    assert _NP is not None
    arr = _NP.frombuffer(rgb_bytes, dtype=_NP.uint8).reshape(height, width, 3)
    out = _NP.empty((pad_h, pad_w, 3), dtype=_NP.uint8)
    out[:height, :width, :] = arr
    if pad_w > width:
        out[:height, width:, :] = arr[:, -1:, :]
    if pad_h > height:
        out[height:, :, :] = out[height - 1 : height, :, :]
    return out.tobytes(), pad_w, pad_h


def _pad_rgb_to_multiple_stdlib(
    rgb_bytes: bytes,
    width: int,
    height: int,
    pad_w: int,
    pad_h: int,
) -> tuple[bytes, int, int]:
    src = memoryview(rgb_bytes)
    src_row_bytes = width * 3
    dst_row_bytes = pad_w * 3
    out = bytearray(pad_h * dst_row_bytes)
    extra_cols = pad_w - width

    if extra_cols == 0:
        out[: height * dst_row_bytes] = src[: height * src_row_bytes]
    else:
        for y in range(height):
            src_start = y * src_row_bytes
            dst_start = y * dst_row_bytes
            out[dst_start : dst_start + src_row_bytes] = src[src_start : src_start + src_row_bytes]
            edge_px = bytes(src[src_start + src_row_bytes - 3 : src_start + src_row_bytes])
            out[dst_start + src_row_bytes : dst_start + dst_row_bytes] = edge_px * extra_cols

    if pad_h > height:
        last_row = bytes(out[(height - 1) * dst_row_bytes : height * dst_row_bytes])
        out[height * dst_row_bytes :] = last_row * (pad_h - height)

    return bytes(out), pad_w, pad_h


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
    if _NP is not None:
        return _pad_rgb_to_multiple_numpy(rgb_bytes, width, height, pad_w, pad_h)
    return _pad_rgb_to_multiple_stdlib(rgb_bytes, width, height, pad_w, pad_h)


def _crop_rgb_numpy(
    rgb_bytes: bytes,
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
) -> bytes:
    assert _NP is not None
    arr = _NP.frombuffer(rgb_bytes, dtype=_NP.uint8).reshape(src_height, src_width, 3)
    return _NP.ascontiguousarray(arr[:target_height, :target_width, :]).tobytes()


def _crop_rgb_stdlib(
    rgb_bytes: bytes,
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
) -> bytes:
    src = memoryview(rgb_bytes)
    src_row_bytes = src_width * 3
    dst_row_bytes = target_width * 3
    if target_width == src_width:
        return bytes(src[: target_height * src_row_bytes])
    out = bytearray(target_height * dst_row_bytes)
    for y in range(target_height):
        out[y * dst_row_bytes : (y + 1) * dst_row_bytes] = src[
            y * src_row_bytes : y * src_row_bytes + dst_row_bytes
        ]
    return bytes(out)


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
    if _NP is not None:
        return _crop_rgb_numpy(rgb_bytes, src_width, src_height, target_width, target_height)
    return _crop_rgb_stdlib(rgb_bytes, src_width, src_height, target_width, target_height)


def _compose_output_rgba_numpy(
    original: RgbaImage,
    generated_rgb: bytes,
    region_mask_weights: bytes | None,
) -> RgbaImage:
    assert _NP is not None
    orig_arr = _NP.frombuffer(original.pixels, dtype=_NP.uint8).reshape(-1, 4)
    gen_arr = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(-1, 3)
    alpha = orig_arr[:, 3]
    out = _NP.empty_like(orig_arr)

    if region_mask_weights is None:
        out[:, :3] = gen_arr
    else:
        rw = _NP.frombuffer(region_mask_weights, dtype=_NP.uint8).reshape(-1, 1).astype(_NP.uint16)
        inv = _NP.uint16(255) - rw
        # Max value: 255 * 255 + 127 = 65152 <= 65535 (overflow-free in uint16)
        out[:, :3] = (
            (
                orig_arr[:, :3].astype(_NP.uint16) * inv
                + gen_arr.astype(_NP.uint16) * rw
                + _NP.uint16(127)
            )
            // _NP.uint16(255)
        ).astype(_NP.uint8)

    out[:, 3] = alpha
    out[alpha == 0] = 0
    return RgbaImage(width=original.width, height=original.height, pixels=out.tobytes())


def _compose_output_rgba_stdlib(
    original: RgbaImage,
    generated_rgb: bytes,
    region_mask_weights: bytes | None,
) -> RgbaImage:
    orig = original.pixels
    n = original.width * original.height
    alpha = orig[3::4]
    gen_r = generated_rgb[0::3]
    gen_g = generated_rgb[1::3]
    gen_b = generated_rgb[2::3]
    out = bytearray(len(orig))

    if region_mask_weights is None:
        if b"\x00" not in alpha:
            out[0::4] = gen_r
            out[1::4] = gen_g
            out[2::4] = gen_b
            out[3::4] = alpha
        else:
            keep_i = int.from_bytes(alpha.translate(_NONZERO_TO_FF), "little")
            out[0::4] = (int.from_bytes(gen_r, "little") & keep_i).to_bytes(n, "little")
            out[1::4] = (int.from_bytes(gen_g, "little") & keep_i).to_bytes(n, "little")
            out[2::4] = (int.from_bytes(gen_b, "little") & keep_i).to_bytes(n, "little")
            out[3::4] = alpha
        return RgbaImage(width=original.width, height=original.height, pixels=bytes(out))

    rw = bytes(region_mask_weights) if not isinstance(region_mask_weights, bytes) else region_mask_weights
    keep_a_i = int.from_bytes(alpha.translate(_NONZERO_TO_FF), "little")
    rw_255_i = int.from_bytes(rw.translate(_EQ255_TO_FF), "little") & keep_a_i
    rw_0_i = int.from_bytes(rw.translate(_ZERO_TO_FF), "little") & keep_a_i

    orig_r = orig[0::4]
    orig_g = orig[1::4]
    orig_b = orig[2::4]

    out_r = bytearray(
        ((int.from_bytes(orig_r, "little") & rw_0_i) | (int.from_bytes(gen_r, "little") & rw_255_i)).to_bytes(
            n, "little"
        )
    )
    out_g = bytearray(
        ((int.from_bytes(orig_g, "little") & rw_0_i) | (int.from_bytes(gen_g, "little") & rw_255_i)).to_bytes(
            n, "little"
        )
    )
    out_b = bytearray(
        ((int.from_bytes(orig_b, "little") & rw_0_i) | (int.from_bytes(gen_b, "little") & rw_255_i)).to_bytes(
            n, "little"
        )
    )

    semi_rw_bytes = (int.from_bytes(rw.translate(_SEMI_LUT), "little") & keep_a_i).to_bytes(
        n, "little"
    )
    semi_count = semi_rw_bytes.count(1)
    if semi_count > 0:
        if semi_count <= n // 4:
            pos = semi_rw_bytes.find(1, 0)
            while pos != -1:
                rv = rw[pos]
                inv = 255 - rv
                out_r[pos] = (orig_r[pos] * inv + gen_r[pos] * rv + 127) // 255
                out_g[pos] = (orig_g[pos] * inv + gen_g[pos] * rv + 127) // 255
                out_b[pos] = (orig_b[pos] * inv + gen_b[pos] * rv + 127) // 255
                pos = semi_rw_bytes.find(1, pos + 1)
        else:
            for pos in range(n):
                if semi_rw_bytes[pos]:
                    rv = rw[pos]
                    inv = 255 - rv
                    out_r[pos] = (orig_r[pos] * inv + gen_r[pos] * rv + 127) // 255
                    out_g[pos] = (orig_g[pos] * inv + gen_g[pos] * rv + 127) // 255
                    out_b[pos] = (orig_b[pos] * inv + gen_b[pos] * rv + 127) // 255

    out[0::4] = out_r
    out[1::4] = out_g
    out[2::4] = out_b
    out[3::4] = alpha
    return RgbaImage(width=original.width, height=original.height, pixels=bytes(out))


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
    if region_mask_weights is not None:
        expected_mask_len = original.width * original.height
        if len(region_mask_weights) != expected_mask_len:
            raise ValueError(
                f"region_mask_weights length {len(region_mask_weights)} does not match "
                f"{original.width}x{original.height} ({expected_mask_len})"
            )

    # Benchmarked on A100 VM (Issue #46): stdlib byte-slicing/bitmask path is ~2x
    # faster than NumPy for 1024x1024 RGBA output composition (14.3 ms vs 28.2 ms)
    # while remaining bit-for-bit identical.
    return _compose_output_rgba_stdlib(original, generated_rgb, region_mask_weights)
