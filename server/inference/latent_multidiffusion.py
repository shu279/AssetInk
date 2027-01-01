"""Latent-Space MultiDiffusion img2img runner and wood/metal seam test fixture (Issue #48).

Implements a self-contained Latent-Space MultiDiffusion runner for Diffusers
`StableDiffusionXLImg2ImgPipeline`:
- Encodes the input RGB image into SDXL latents ONCE via `pipe.vae.encode(...)`
  (scaled by `pipe.vae.config.scaling_factor`, respecting `bf16`/target dtype).
- Downsamples each material's `(W, H)` mask (`mat_wood`, `mat_metal`, plus
  optional unassigned region) to the `(W//8, H//8)` latent grid with
  configurable latent-space feathering (`latent_feather_px`, default `1`) and
  normalizes per-latent-cell weights so `sum_k w_k == 1.0` everywhere.
- Encodes prompt embeddings ONCE per active region via `pipe.encode_prompt(...)`
  combining `global_prompt` + material prompt and shared `negative_prompt`.
- Runs ONE unified denoising schedule (`scheduler.set_timesteps`, strength
  slicing + `set_begin_index`, deterministic `add_noise`):
  at every timestep `t`, predicts noise per region (with SDXL
  `added_cond_kwargs = {"text_embeds": ..., "time_ids": ...}` and CFG when
  `guidance_scale > 1.0`), fuses predicted noise
  `noise_pred = sum_k (w_k * noise_pred_k)` BEFORE calling
  `scheduler.step(fused_noise_pred, t, latents)`. Fusing predicted noise prior
  to `scheduler.step(...)` guarantees exact scheduler internal state consistency
  across `EulerDiscreteScheduler`, `EulerAncestralDiscreteScheduler`,
  `DPMSolverMultistepScheduler` (including Karras sigmas), `DDIMScheduler`, and
  `LCMScheduler`.
- Checks `cancel_event` at every denoising step and raises `JobCancelledError`.
- Decodes final latents ONCE via `pipe.vae.decode(...)` and crops to exact
  `(width, height)` RGB bytes.

Also provides:
- `render_adjacent_wood_metal_1024(same_color: bool)` producing a deterministic
  `1024x1024` (or custom size) RGBA sketch of an adjacent wooden handle and
  metallic guard seam with transparent background, semi-transparent anti-aliased
  edge, distinct-color & same-color modes, and exact `mat_wood`, `mat_metal`,
  and `lasso_metal_only` masks.
- Quantitative seam discontinuity, swap interior L1, and alpha/lasso invariance
  diagnostics for Issue #48.
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import sys
import threading
import time
from typing import Any, Sequence

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.base import (
    JobCancelledError,
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.prompt_i18n import merge_negative_prompts
from server.png_codec import RgbaImage

DEFAULT_GLOBAL_PROMPT = (
    "stylized game asset illustration, crisp painterly shading, "
    "clean silhouette, studio lighting, isolated object"
)
DEFAULT_NEGATIVE_PROMPT = (
    "text, watermark, signature, photographic, blurry, lowres, deformed, busy background"
)
DEFAULT_WOOD_PROMPT = (
    "warm carved cedar wood handle, matte organic wood grain, rich carved timber fibers"
)
DEFAULT_METAL_PROMPT = (
    "brushed polished silver steel guard ornament, crisp metallic reflections, beveled specular highlights"
)


@dataclass(frozen=True)
class LatentRegionSpec:
    """Single semantic material region passed to Latent-Space MultiDiffusion."""

    region_id: str
    prompt: str
    mask_weights: bytes  # length == width * height, values 0..255
    is_fallback: bool = False
    negative_prompt: str = ""
    full_prompt: str | None = None


@dataclass(frozen=True)
class LatentMaskGrid:
    """Normalized per-region weight maps on the `(latent_width, latent_height)` grid."""

    latent_width: int
    latent_height: int
    region_ids: tuple[str, ...]
    weights: tuple[tuple[float, ...], ...]  # shape: [K][lat_h * lat_w]
    latent_feather_px: int


@dataclass(frozen=True)
class LatentMultiDiffusionResult:
    """Structured output & execution telemetry from one Latent MultiDiffusion run."""

    rgb_bytes: bytes
    width: int
    height: int
    padded_width: int
    padded_height: int
    latent_width: int
    latent_height: int
    steps_executed: int
    region_count: int
    region_ids: tuple[str, ...]
    latent_feather_px: int
    vae_encode_count: int
    vae_decode_count: int
    unet_forward_count: int
    scheduler_step_count: int
    gpu_ms: float
    wall_ms: float
    timing_method: str
    peak_vram_allocated_bytes: int
    peak_vram_reserved_bytes: int


@dataclass(frozen=True)
class AdjacentWoodMetalFixture:
    """Deterministic RGBA sketch & semantic/lasso masks for wood+metal seam testing."""

    image: RgbaImage
    width: int
    height: int
    same_color: bool
    seam_x: int
    seam_y_range: tuple[int, int]
    mat_wood_mask: bytes
    mat_metal_mask: bytes
    lasso_metal_only_mask: bytes
    global_prompt: str = DEFAULT_GLOBAL_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    wood_prompt: str = DEFAULT_WOOD_PROMPT
    metal_prompt: str = DEFAULT_METAL_PROMPT


def compose_region_prompt(global_prompt: str, region_prompt: str) -> str:
    """Combine shared global style prompt with a region-specific material prompt."""
    g = global_prompt.strip()
    r = region_prompt.strip()
    if g and r:
        return f"{g}, {r}"
    if g:
        return g
    if r:
        return r
    return "clean stylized game asset illustration"


def pad_mask_to_multiple(
    mask_weights: bytes,
    width: int,
    height: int,
    multiple: int = 8,
) -> tuple[bytes, int, int]:
    """Replicate-edge pad a single-channel 0..255 mask to multiples of `multiple`."""
    expected = width * height
    if len(mask_weights) != expected:
        raise ValueError(
            f"mask_weights length {len(mask_weights)} does not match {width}x{height} ({expected})"
        )
    pad_w = ((width + multiple - 1) // multiple) * multiple
    pad_h = ((height + multiple - 1) // multiple) * multiple
    if pad_w == width and pad_h == height:
        return mask_weights, width, height

    src = memoryview(mask_weights)
    out = bytearray(pad_w * pad_h)
    extra_cols = pad_w - width
    for y in range(height):
        src_start = y * width
        dst_start = y * pad_w
        out[dst_start : dst_start + width] = src[src_start : src_start + width]
        if extra_cols > 0:
            edge_val = src[src_start + width - 1]
            out[dst_start + width : dst_start + pad_w] = bytes([edge_val]) * extra_cols

    if pad_h > height:
        last_row = bytes(out[(height - 1) * pad_w : height * pad_w])
        for y in range(height, pad_h):
            out[y * pad_w : (y + 1) * pad_w] = last_row

    return bytes(out), pad_w, pad_h


def downsample_mask_to_latent(
    mask_weights: bytes,
    width: int,
    height: int,
    *,
    vae_scale_factor: int = 8,
) -> tuple[list[float], int, int]:
    """Area-average downsample a `(width, height)` 0..255 mask to latent grid `(W//s, H//s)`.

    Returns `(grid_floats, lat_w, lat_h)` with values in `[0.0, 1.0]`.
    """
    if vae_scale_factor <= 0:
        raise ValueError(f"vae_scale_factor must be positive, got {vae_scale_factor}")
    padded, pad_w, pad_h = pad_mask_to_multiple(mask_weights, width, height, vae_scale_factor)
    lat_w = pad_w // vae_scale_factor
    lat_h = pad_h // vae_scale_factor
    total_cells = lat_w * lat_h
    denom = float(vae_scale_factor * vae_scale_factor * 255)

    if _NP is not None:
        arr = _NP.frombuffer(padded, dtype=_NP.uint8).reshape(
            lat_h, vae_scale_factor, lat_w, vae_scale_factor
        )
        sums = arr.sum(axis=(1, 3), dtype=_NP.uint32)
        return (sums.astype(_NP.float64) * (1.0 / denom)).ravel().tolist(), lat_w, lat_h

    total_bytes = pad_w * pad_h
    if padded.count(0) == total_bytes:
        return [0.0] * total_cells, lat_w, lat_h
    if padded.count(255) == total_bytes:
        return [1.0] * total_cells, lat_w, lat_h

    inv_denom = 1.0 / denom
    out = [0.0] * total_cells
    zero_row = b"\x00" * pad_w
    full_row = b"\xff" * pad_w
    full_row_contrib = 255 * vae_scale_factor

    if vae_scale_factor == 8 and sys.byteorder == "little":
        mv_q = memoryview(padded).cast("Q")
        m_even = 0x00FF00FF00FF00FF
        s_mul = 0x0001000100010001
        mask16 = 0xFFFF
        lx_range = range(lat_w)
        for ly in range(lat_h):
            b0 = (ly * 8) * lat_w
            b1 = b0 + lat_w
            b2 = b1 + lat_w
            b3 = b2 + lat_w
            b4 = b3 + lat_w
            b5 = b4 + lat_w
            b6 = b5 + lat_w
            b7 = b6 + lat_w
            dst_row = ly * lat_w
            for lx in lx_range:
                x0 = mv_q[b0 + lx]
                x1 = mv_q[b1 + lx]
                x2 = mv_q[b2 + lx]
                x3 = mv_q[b3 + lx]
                x4 = mv_q[b4 + lx]
                x5 = mv_q[b5 + lx]
                x6 = mv_q[b6 + lx]
                x7 = mv_q[b7 + lx]
                if not (x0 | x1 | x2 | x3 | x4 | x5 | x6 | x7):
                    continue
                acc = (
                    (((((x0 & m_even) + ((x0 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x1 & m_even) + ((x1 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x2 & m_even) + ((x2 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x3 & m_even) + ((x3 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x4 & m_even) + ((x4 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x5 & m_even) + ((x5 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x6 & m_even) + ((x6 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                    + (((((x7 & m_even) + ((x7 >> 8) & m_even)) * s_mul) >> 48) & mask16)
                )
                out[dst_row + lx] = acc * inv_denom
        return out, lat_w, lat_h

    lx_range = range(lat_w)
    for ly in range(lat_h):
        py0 = ly * vae_scale_factor
        band_sums = [0] * lat_w
        non_zero_rows = 0
        for dy in range(vae_scale_factor):
            r_off = (py0 + dy) * pad_w
            row_bytes = padded[r_off : r_off + pad_w]
            if row_bytes == zero_row:
                continue
            if row_bytes == full_row:
                for lx in lx_range:
                    band_sums[lx] += full_row_contrib
                non_zero_rows += 1
                continue
            non_zero_rows += 1
            px = 0
            for lx in lx_range:
                band_sums[lx] += sum(row_bytes[px : px + vae_scale_factor])
                px += vae_scale_factor
        if non_zero_rows:
            dst_row = ly * lat_w
            for lx in lx_range:
                s = band_sums[lx]
                if s:
                    out[dst_row + lx] = s * inv_denom

    return out, lat_w, lat_h


def feather_latent_grid(
    grid: Sequence[float],
    lat_w: int,
    lat_h: int,
    radius: int,
) -> list[float]:
    """Apply O(lat_w * lat_h) separable box-blur feathering on a latent float grid."""
    if radius < 0:
        raise ValueError(f"latent_feather_px must be >= 0, got {radius}")
    if radius == 0:
        return list(grid)

    # Horizontal pass using prefix sums
    horiz = [0.0] * (lat_w * lat_h)
    prefix = [0.0] * (lat_w + 1)
    for y in range(lat_h):
        row_off = y * lat_w
        acc = 0.0
        prefix[0] = 0.0
        for x in range(lat_w):
            acc += grid[row_off + x]
            prefix[x + 1] = acc
        for x in range(lat_w):
            x0 = 0 if x - radius < 0 else x - radius
            x1 = lat_w - 1 if x + radius >= lat_w else x + radius
            horiz[row_off + x] = (prefix[x1 + 1] - prefix[x0]) / float(x1 - x0 + 1)

    # Vertical pass using column prefix sums
    out = [0.0] * (lat_w * lat_h)
    col_prefix = [0.0] * (lat_h + 1)
    for x in range(lat_w):
        acc = 0.0
        col_prefix[0] = 0.0
        for y in range(lat_h):
            acc += horiz[y * lat_w + x]
            col_prefix[y + 1] = acc
        for y in range(lat_h):
            y0 = 0 if y - radius < 0 else y - radius
            y1 = lat_h - 1 if y + radius >= lat_h else y + radius
            out[y * lat_w + x] = (col_prefix[y1 + 1] - col_prefix[y0]) / float(y1 - y0 + 1)

    return out


def build_normalized_latent_masks(
    regions: Sequence[LatentRegionSpec],
    width: int,
    height: int,
    *,
    latent_feather_px: int = 1,
    vae_scale_factor: int = 8,
) -> LatentMaskGrid:
    """Downsample, feather, and normalize region masks so `sum_k w_k == 1.0` at every cell.

    For cells where all explicit region weights sum to 0 (e.g., transparent
    background far from foreground objects):
    - If a region has `is_fallback=True` (such as an unassigned/global region),
      that fallback region receives weight `1.0`.
    - Otherwise, weights are distributed uniformly `1.0 / K` across all regions
      so the denoiser still receives valid `sum_k w_k == 1.0` conditioning
      everywhere without requiring an extra UNet forward pass.
    """
    if not regions:
        raise ValueError("build_normalized_latent_masks requires at least one region")
    if latent_feather_px < 0:
        raise ValueError(f"latent_feather_px must be >= 0, got {latent_feather_px}")

    raw_grids: list[list[float]] = []
    lat_w = 0
    lat_h = 0
    fallback_idx: int | None = None

    for idx, region in enumerate(regions):
        down, lw, lh = downsample_mask_to_latent(
            region.mask_weights,
            width,
            height,
            vae_scale_factor=vae_scale_factor,
        )
        if idx == 0:
            lat_w, lat_h = lw, lh
        feathered = feather_latent_grid(down, lat_w, lat_h, latent_feather_px)
        raw_grids.append(feathered)
        if region.is_fallback and fallback_idx is None:
            fallback_idx = idx

    num_regions = len(raw_grids)
    num_cells = lat_w * lat_h
    inv_k = 1.0 / float(num_regions)

    if _NP is not None:
        arr = _NP.asarray(raw_grids, dtype=_NP.float64)
        pos = _NP.where(arr > 0.0, arr, 0.0)
        totals = pos.sum(axis=0)
        nonzero = totals > 1e-8
        norm_arr = _NP.zeros_like(pos)
        if bool(_NP.any(nonzero)):
            norm_arr[:, nonzero] = pos[:, nonzero] / totals[nonzero]
        if bool(_NP.any(~nonzero)):
            if fallback_idx is not None:
                norm_arr[fallback_idx, ~nonzero] = 1.0
            else:
                norm_arr[:, ~nonzero] = inv_k
        return LatentMaskGrid(
            latent_width=lat_w,
            latent_height=lat_h,
            region_ids=tuple(r.region_id for r in regions),
            weights=tuple(tuple(row.tolist()) for row in norm_arr),
            latent_feather_px=latent_feather_px,
        )

    norm_grids: list[list[float]] = [[0.0] * num_cells for _ in range(num_regions)]

    for cell in range(num_cells):
        total = 0.0
        for k in range(num_regions):
            val = raw_grids[k][cell]
            if val > 0.0:
                total += val
        if total > 1e-8:
            inv_total = 1.0 / total
            for k in range(num_regions):
                val = raw_grids[k][cell]
                if val > 0.0:
                    norm_grids[k][cell] = val * inv_total
        elif fallback_idx is not None:
            norm_grids[fallback_idx][cell] = 1.0
        else:
            for k in range(num_regions):
                norm_grids[k][cell] = inv_k

    return LatentMaskGrid(
        latent_width=lat_w,
        latent_height=lat_h,
        region_ids=tuple(r.region_id for r in regions),
        weights=tuple(tuple(g) for g in norm_grids),
        latent_feather_px=latent_feather_px,
    )


def _rgb_bytes_to_tensor(
    rgb_bytes: bytes,
    width: int,
    height: int,
    *,
    pipe: Any,
    torch_mod: Any,
    pil_image_mod: Any | None,
    device: str,
    dtype: Any,
) -> Any:
    """Convert padded RGB bytes `(width, height)` into `(1, 3, H, W)` tensor in `[-1, 1]`."""
    if pil_image_mod is not None and hasattr(pipe, "image_processor"):
        pil_img = pil_image_mod.frombytes("RGB", (width, height), rgb_bytes)
        tensor = pipe.image_processor.preprocess(pil_img)
        return tensor.to(device=device, dtype=dtype)

    # Pure-torch fallback when image_processor or PIL is unavailable (e.g. unit test mocks)
    if hasattr(torch_mod, "tensor"):
        data = [((b / 127.5) - 1.0) for b in rgb_bytes]
        t = torch_mod.tensor(data, device=device, dtype=dtype)
        if hasattr(t, "reshape"):
            return t.reshape(height, width, 3).permute(2, 0, 1).unsqueeze(0)
        return t
    raise RuntimeError("Cannot build input image tensor: neither image_processor nor torch.tensor available")


def _decoded_tensor_to_rgb_bytes(
    decoded: Any,
    pad_w: int,
    pad_h: int,
    target_w: int,
    target_h: int,
    *,
    pipe: Any,
) -> bytes:
    """Convert VAE-decoded `(1, 3, pad_h, pad_w)` tensor in `[-1, 1]` to cropped RGB bytes."""
    decoded_f32 = decoded.detach().float() if hasattr(decoded, "detach") else decoded
    if hasattr(pipe, "image_processor") and hasattr(pipe.image_processor, "postprocess"):
        out_pil = pipe.image_processor.postprocess(decoded_f32, output_type="pil")[0].convert("RGB")
        out_w, out_h = out_pil.size
        return crop_rgb(out_pil.tobytes(), out_w, out_h, target_w, target_h)

    if hasattr(decoded_f32, "to_rgb_bytes"):
        raw = decoded_f32.to_rgb_bytes()
        return crop_rgb(raw, pad_w, pad_h, target_w, target_h)

    img = (decoded_f32 / 2.0 + 0.5).clamp(0.0, 1.0)
    img_u8 = (img[0].permute(1, 2, 0) * 255.0).round().to(dtype=img.dtype).cpu()
    if hasattr(img_u8, "tobytes"):
        raw = img_u8.tobytes()
    else:
        flat = img_u8.reshape(-1).tolist()
        raw = bytes(max(0, min(255, int(round(v)))) for v in flat)
    return crop_rgb(raw, pad_w, pad_h, target_w, target_h)


def _scheduler_step_accepts_generator(scheduler: Any) -> bool:
    try:
        sig = inspect.signature(scheduler.step)
        return "generator" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def _build_sdxl_time_ids(
    pipe: Any,
    torch_mod: Any,
    pad_w: int,
    pad_h: int,
    *,
    do_cfg: bool,
    device: str,
    dtype: Any,
) -> Any:
    """Build SDXL micro-conditioning `time_ids` tensor matching Diffusers SDXL Img2Img."""
    requires_aesthetics = bool(
        getattr(getattr(pipe, "config", None), "requires_aesthetics_score", False)
    )
    if requires_aesthetics:
        pos_ids = [float(pad_h), float(pad_w), 0.0, 0.0, 6.0]
        neg_ids = [float(pad_h), float(pad_w), 0.0, 0.0, 2.5]
    else:
        pos_ids = [float(pad_h), float(pad_w), 0.0, 0.0, float(pad_h), float(pad_w)]
        neg_ids = pos_ids

    pos_tensor = torch_mod.tensor([pos_ids], device=device, dtype=dtype)
    if not do_cfg:
        return pos_tensor
    neg_tensor = torch_mod.tensor([neg_ids], device=device, dtype=dtype)
    return torch_mod.cat([neg_tensor, pos_tensor], dim=0)


def _mask_grid_to_tensors(
    mask_grid: LatentMaskGrid,
    *,
    torch_mod: Any,
    device: str,
    dtype: Any,
) -> list[Any]:
    """Convert normalized latent mask rows into `(1, 1, lat_h, lat_w)` tensors on `(device, dtype)`."""
    lat_w = mask_grid.latent_width
    lat_h = mask_grid.latent_height
    tensors: list[Any] = []
    for flat_weights in mask_grid.weights:
        rows = [
            list(flat_weights[y * lat_w : (y + 1) * lat_w])
            for y in range(lat_h)
        ]
        t = torch_mod.tensor([[rows]], device=device, dtype=dtype)
        tensors.append(t)
    return tensors


def run_latent_multidiffusion_img2img(
    pipe: Any,
    *,
    rgb_bytes: bytes,
    width: int,
    height: int,
    regions: Sequence[LatentRegionSpec],
    global_prompt: str,
    negative_prompt: str = "",
    strength: float = 0.55,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 42,
    latent_feather_px: int = 1,
    device: str = "cuda",
    torch_dtype: Any | None = None,
    cancel_event: threading.Event | None = None,
    ip_adapter_image_embeds: Any | None = None,
    torch_module: Any | None = None,
    pil_image_module: Any | None = None,
) -> LatentMultiDiffusionResult:
    """Execute fused-noise Latent-Space MultiDiffusion img2img on an SDXL pipeline.

    Key guarantees:
    - Single `pipe.vae.encode(...)` and single `pipe.vae.decode(...)` per request.
    - Single `pipe.encode_prompt(...)` per active region (never repeated per step).
    - Single unified denoising schedule; per-region noise predictions are fused
      via normalized latent weights (`sum_k w_k == 1.0`) BEFORE calling
      `pipe.scheduler.step(fused_noise_pred, t, latents)` so scheduler internal
      state remains exact across Euler, Euler A, DPM++ 2M Karras, DDIM, and LCM.
    - Checks `cancel_event` at every step and raises `JobCancelledError`.
    - Respects `bf16` / `torch_dtype` across VAE, prompt embeddings, time IDs,
      latent masks, and UNet inputs.
    """
    if not regions:
        raise ValueError("run_latent_multidiffusion_img2img requires at least one region")
    if not (0.0 < strength <= 1.0):
        raise ValueError(f"strength must be in (0.0, 1.0], got {strength}")
    effective_steps = int(num_inference_steps * strength)
    if num_inference_steps < 1 or effective_steps < 1:
        raise ValueError(
            f"Effective steps int({num_inference_steps} * {strength}) must be >= 1"
        )
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before latent MultiDiffusion started")

    if torch_module is None:
        import torch as torch_mod  # type: ignore[import-not-found]
    else:
        torch_mod = torch_module

    if pil_image_module is None:
        try:
            from PIL import Image as pil_mod  # type: ignore[import-not-found]
        except ImportError:
            pil_mod = None
    else:
        pil_mod = pil_image_module

    unet_dtype = torch_dtype if torch_dtype is not None else getattr(pipe.unet, "dtype", None)
    if unet_dtype is None:
        unet_dtype = getattr(torch_mod, "bfloat16", getattr(torch_mod, "float32", None))
    vae_dtype = getattr(pipe.vae, "dtype", unet_dtype)
    vae_scale_factor = int(getattr(pipe, "vae_scale_factor", 8))

    padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(rgb_bytes, width, height, vae_scale_factor)
    mask_grid = build_normalized_latent_masks(
        regions,
        width,
        height,
        latent_feather_px=latent_feather_px,
        vae_scale_factor=vae_scale_factor,
    )

    do_cfg = guidance_scale > 1.0
    effective_neg = negative_prompt.strip() if do_cfg else None
    is_cuda = device.startswith("cuda") and hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available()

    if is_cuda:
        torch_mod.cuda.synchronize(0)
        torch_mod.cuda.reset_peak_memory_stats(0)
        start_event = torch_mod.cuda.Event(enable_timing=True)
        end_event = torch_mod.cuda.Event(enable_timing=True)
    else:
        start_event = None
        end_event = None

    wall_start = time.perf_counter()
    if start_event is not None:
        start_event.record()

    steps_executed = 0
    unet_forward_count = 0
    scheduler_step_count = 0

    with torch_mod.inference_mode():
        generator = torch_mod.Generator(device=device).manual_seed(seed)

        # 1. Encode input RGB image ONCE via VAE
        image_tensor = _rgb_bytes_to_tensor(
            padded_rgb,
            pad_w,
            pad_h,
            pipe=pipe,
            torch_mod=torch_mod,
            pil_image_mod=pil_mod,
            device=device,
            dtype=vae_dtype,
        )
        enc_out = pipe.vae.encode(image_tensor)
        if hasattr(enc_out, "latent_dist"):
            init_latents = enc_out.latent_dist.sample(generator=generator)
        elif hasattr(enc_out, "latents"):
            init_latents = enc_out.latents
        else:
            init_latents = enc_out[0]

        scaling_factor = float(
            getattr(getattr(pipe.vae, "config", None), "scaling_factor", 0.13025)
        )
        init_latents = (init_latents * scaling_factor).to(device=device, dtype=unet_dtype)

        # 2. Encode prompt embeddings ONCE per region
        region_conds: list[tuple[Any, Any]] = []
        for reg in regions:
            full_prompt = (
                reg.full_prompt.strip()
                if reg.full_prompt is not None and reg.full_prompt.strip()
                else compose_region_prompt(global_prompt, reg.prompt)
            )
            if do_cfg and reg.negative_prompt.strip():
                reg_neg: str | None = merge_negative_prompts(
                    effective_neg or "", (reg.negative_prompt.strip(),)
                )
            else:
                reg_neg = effective_neg
            (
                prompt_embeds,
                neg_prompt_embeds,
                pooled_embeds,
                neg_pooled_embeds,
            ) = pipe.encode_prompt(
                prompt=full_prompt,
                prompt_2=None,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=do_cfg,
                negative_prompt=reg_neg,
                negative_prompt_2=None,
            )
            if do_cfg:
                cond_prompt = torch_mod.cat([neg_prompt_embeds, prompt_embeds], dim=0).to(
                    device=device, dtype=unet_dtype
                )
                cond_pooled = torch_mod.cat([neg_pooled_embeds, pooled_embeds], dim=0).to(
                    device=device, dtype=unet_dtype
                )
            else:
                cond_prompt = prompt_embeds.to(device=device, dtype=unet_dtype)
                cond_pooled = pooled_embeds.to(device=device, dtype=unet_dtype)
            region_conds.append((cond_prompt, cond_pooled))

        add_time_ids = _build_sdxl_time_ids(
            pipe,
            torch_mod,
            pad_w,
            pad_h,
            do_cfg=do_cfg,
            device=device,
            dtype=unet_dtype,
        )
        mask_tensors = _mask_grid_to_tensors(
            mask_grid,
            torch_mod=torch_mod,
            device=device,
            dtype=unet_dtype,
        )

        # 3. Single unified denoising schedule
        scheduler = pipe.scheduler
        scheduler.set_timesteps(num_inference_steps, device=device)
        init_timestep = min(int(num_inference_steps * strength), num_inference_steps)
        t_start = max(num_inference_steps - init_timestep, 0)
        order = int(getattr(scheduler, "order", 1))
        timesteps = scheduler.timesteps[t_start * order :]
        if hasattr(scheduler, "set_begin_index"):
            scheduler.set_begin_index(t_start * order)
        if len(timesteps) < 1:
            raise ValueError(
                f"Sliced denoising schedule is empty for steps={num_inference_steps}, strength={strength}"
            )

        noise = torch_mod.randn(
            init_latents.shape,
            generator=generator,
            device=device,
            dtype=unet_dtype,
        )
        if strength >= 1.0 and hasattr(scheduler, "init_noise_sigma"):
            latents = noise * scheduler.init_noise_sigma
        else:
            latent_timestep = timesteps[:1]
            latents = scheduler.add_noise(init_latents, noise, latent_timestep)
        latents = latents.to(device=device, dtype=unet_dtype)

        step_accepts_gen = _scheduler_step_accepts_generator(scheduler)
        step_kwargs: dict[str, Any] = {"generator": generator} if step_accepts_gen else {}

        # Hoist per-region added_cond_kwargs dicts outside the denoising step loop.
        region_step_inputs: list[tuple[Any, dict[str, Any], Any]] = []
        for (cond_prompt, cond_pooled), weight_t in zip(region_conds, mask_tensors):
            added_cond_kwargs: dict[str, Any] = {
                "text_embeds": cond_pooled,
                "time_ids": add_time_ids,
            }
            if ip_adapter_image_embeds is not None:
                added_cond_kwargs["image_embeds"] = ip_adapter_image_embeds
            region_step_inputs.append((cond_prompt, added_cond_kwargs, weight_t))

        # 4. Denoise with per-step fused predicted noise across regions
        for step_idx, t in enumerate(timesteps):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError(
                    f"Cancelled before latent MultiDiffusion step {step_idx + 1}"
                )

            latent_model_input = torch_mod.cat([latents, latents], dim=0) if do_cfg else latents
            latent_model_input = scheduler.scale_model_input(latent_model_input, t)
            latent_model_input = latent_model_input.to(device=device, dtype=unet_dtype)

            fused_noise_pred: Any | None = None
            for cond_prompt, added_cond_kwargs, weight_t in region_step_inputs:
                noise_pred_k = pipe.unet(
                    latent_model_input,
                    t,
                    encoder_hidden_states=cond_prompt,
                    added_cond_kwargs=added_cond_kwargs,
                    return_dict=False,
                )[0]
                unet_forward_count += 1

                if do_cfg:
                    noise_pred_uncond, noise_pred_text = noise_pred_k.chunk(2)
                    noise_pred_k = noise_pred_uncond + guidance_scale * (
                        noise_pred_text - noise_pred_uncond
                    )

                weighted = noise_pred_k * weight_t
                fused_noise_pred = (
                    weighted if fused_noise_pred is None else (fused_noise_pred + weighted)
                )

            latents = scheduler.step(
                fused_noise_pred,
                t,
                latents,
                return_dict=False,
                **step_kwargs,
            )[0]
            scheduler_step_count += 1
            steps_executed += 1

            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError(
                    f"Cancelled during latent MultiDiffusion at step {steps_executed}"
                )

        # 5. Decode final latents ONCE via VAE
        decode_latents = (latents / scaling_factor).to(device=device, dtype=vae_dtype)
        decoded = pipe.vae.decode(decode_latents, return_dict=False)[0]

    if end_event is not None:
        end_event.record()
        torch_mod.cuda.synchronize(0)
        gpu_ms = round(float(start_event.elapsed_time(end_event)), 3)  # type: ignore[union-attr]
        peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
        peak_reserved = int(torch_mod.cuda.max_memory_reserved(0))
        timing_method = "cuda_event"
    else:
        gpu_ms = round((time.perf_counter() - wall_start) * 1000.0, 3)
        peak_alloc = 0
        peak_reserved = 0
        timing_method = "perf_counter_cpu"

    cropped_rgb = _decoded_tensor_to_rgb_bytes(
        decoded,
        pad_w,
        pad_h,
        width,
        height,
        pipe=pipe,
    )
    wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 3)

    return LatentMultiDiffusionResult(
        rgb_bytes=cropped_rgb,
        width=width,
        height=height,
        padded_width=pad_w,
        padded_height=pad_h,
        latent_width=mask_grid.latent_width,
        latent_height=mask_grid.latent_height,
        steps_executed=steps_executed,
        region_count=len(regions),
        region_ids=mask_grid.region_ids,
        latent_feather_px=latent_feather_px,
        vae_encode_count=1,
        vae_decode_count=1,
        unet_forward_count=unet_forward_count,
        scheduler_step_count=scheduler_step_count,
        gpu_ms=gpu_ms,
        wall_ms=wall_ms,
        timing_method=timing_method,
        peak_vram_allocated_bytes=peak_alloc,
        peak_vram_reserved_bytes=peak_reserved,
    )


def run_latent_multidiffusion_rgba(
    pipe: Any,
    *,
    image: RgbaImage,
    regions: Sequence[LatentRegionSpec],
    global_prompt: str,
    negative_prompt: str = "",
    region_mask_weights: bytes | None = None,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
    strength: float = 0.55,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    seed: int = 42,
    latent_feather_px: int = 1,
    device: str = "cuda",
    torch_dtype: Any | None = None,
    cancel_event: threading.Event | None = None,
    ip_adapter_image_embeds: Any | None = None,
    torch_module: Any | None = None,
    pil_image_module: Any | None = None,
) -> tuple[RgbaImage, LatentMultiDiffusionResult]:
    """Run Latent MultiDiffusion on straight-alpha `RgbaImage`, preserving alpha & lasso."""
    rgb_in = composite_rgba_over_rgb(image, background_rgb)
    md_res = run_latent_multidiffusion_img2img(
        pipe,
        rgb_bytes=rgb_in,
        width=image.width,
        height=image.height,
        regions=regions,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        strength=strength,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=seed,
        latent_feather_px=latent_feather_px,
        device=device,
        torch_dtype=torch_dtype,
        cancel_event=cancel_event,
        ip_adapter_image_embeds=ip_adapter_image_embeds,
        torch_module=torch_module,
        pil_image_module=pil_image_module,
    )
    out_rgba = compose_output_rgba(image, md_res.rgb_bytes, region_mask_weights)
    return out_rgba, md_res


def _clamp8(val: float) -> int:
    iv = int(round(val))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _rounded_rect_sdf(
    dx: float,
    dy: float,
    half_w: float,
    half_h: float,
    radius: float,
) -> float:
    qx = abs(dx) - max(0.0, half_w - radius)
    qy = abs(dy) - max(0.0, half_h - radius)
    out_d = math.hypot(qx if qx > 0.0 else 0.0, qy if qy > 0.0 else 0.0)
    in_d = min(max(qx, qy), 0.0)
    return out_d + in_d - radius


def render_adjacent_wood_metal_1024(
    same_color: bool = False,
    *,
    size: int = 1024,
) -> AdjacentWoodMetalFixture:
    """Render a deterministic RGBA sketch of an adjacent wooden handle & metallic guard seam.

    Features:
    - Exact `(size, size)` dimensions (default `1024x1024`).
    - Transparent background (`A == 0`, normalized to `(0, 0, 0, 0)`).
    - Crisp semi-transparent anti-aliased outer edge (`1 <= A <= 254`) and opaque
      interior (`A == 255`).
    - Clean vertical material seam at `seam_x = size // 2`:
      - Left half (`x < seam_x`): cylindrical carved wooden handle (`mat_wood`).
      - Right half (`x >= seam_x`): metallic cross-guard collar + tapered crest (`mat_metal`).
    - `same_color=False`: distinct wood brown (`#8B5A2B`) vs steel (`#B0B8C1`).
    - `same_color=True`: identical warm neutral grey (`#968B7E`) and continuous
      cylindrical shading across both halves so wood vs metal separation depends
      100% on semantic masks + material prompts.
    - Exact non-overlapping `mat_wood_mask`, `mat_metal_mask`, and
      `lasso_metal_only_mask` (255 strictly on `x >= seam_x`, 0 on `x < seam_x`).
    """
    if size < 32 or size > 4096:
        raise ValueError(f"size must be between 32 and 4096, got {size}")

    w = size
    h = size
    s = float(size)
    seam_x = w // 2
    feather = max(1.0, s / 384.0)
    cy = s * 0.50

    rgba = bytearray(w * h * 4)
    wood_mask = bytearray(w * h)
    metal_mask = bytearray(w * h)
    lasso_metal = bytearray(w * h)

    # Color palettes
    if same_color:
        wood_base = (150.0, 139.0, 126.0)
        metal_base = (150.0, 139.0, 126.0)
        outline_rgb = (62.0, 56.0, 50.0)
        accent_wood = (132.0, 122.0, 110.0)
        accent_metal = (132.0, 122.0, 110.0)
    else:
        wood_base = (139.0, 90.0, 43.0)       # #8B5A2B
        metal_base = (176.0, 184.0, 193.0)    # #B0B8C1
        outline_rgb = (38.0, 30.0, 26.0)
        accent_wood = (92.0, 56.0, 26.0)
        accent_metal = (226.0, 234.0, 242.0)

    # Shape geometry (centered horizontally around seam_x = 0.5 * s):
    # 1. Handle body spans x in [0.12*s, 0.50*s], y in [0.36*s, 0.64*s]
    #    with rounded pommel bulb on far left.
    # 2. Metal collar + flared guard + tapered crest spans x in [0.50*s, 0.88*s]:
    #    - Collar joins flush with handle at x = 0.50*s, y in [0.36*s, 0.64*s]
    #    - Flared cross-guard bar at x in [0.54*s, 0.64*s], y in [0.21*s, 0.79*s]
    #    - Tapered blade/crest ornament at x in [0.62*s, 0.88*s], y tapering around cy
    outline_px = max(2.0, 0.012 * s)
    handle_cx = 0.32 * s
    handle_hw = 0.20 * s  # reaches 0.52*s so it joins cleanly at seam_x
    handle_hh = 0.135 * s
    handle_r = 0.055 * s

    collar_cx = 0.56 * s
    collar_hw = 0.08 * s  # starts at 0.48*s so it joins cleanly at seam_x
    collar_hh = 0.135 * s
    collar_r = 0.025 * s

    guard_cx = 0.59 * s
    guard_hw = 0.048 * s
    guard_hh = 0.285 * s
    guard_r = 0.032 * s

    # Tapered crest bounds
    crest_x0 = 0.62 * s
    crest_x1 = 0.88 * s
    crest_len = max(1.0, crest_x1 - crest_x0)
    crest_hh0 = 0.135 * s
    crest_hh1 = 0.020 * s

    min_y = max(0, int(math.floor(cy - guard_hh - feather - 3.0)))
    max_y = min(h - 1, int(math.ceil(cy + guard_hh + feather + 3.0)))
    min_x = max(0, int(math.floor(handle_cx - handle_hw - feather - 3.0)))
    max_x = min(w - 1, int(math.ceil(crest_x1 + feather + 3.0)))

    seam_y_min = h
    seam_y_max = -1

    for y in range(min_y, max_y + 1):
        py = y + 0.5
        dy = py - cy
        abs_dy = abs(dy)
        # Cylindrical vertical shading factor shared across the seam
        cyl_t = max(-1.0, min(1.0, dy / max(1.0, handle_hh)))
        # Top-lit smooth highlight & bottom shadow
        shade = 1.0 + 0.22 * (1.0 - cyl_t * cyl_t) - 0.18 * cyl_t

        row_px = y * w
        for x in range(min_x, max_x + 1):
            px = x + 0.5

            # Union SDF of handle + collar + guard + tapered crest
            d_handle = _rounded_rect_sdf(px - handle_cx, dy, handle_hw, handle_hh, handle_r)
            d_collar = _rounded_rect_sdf(px - collar_cx, dy, collar_hw, collar_hh, collar_r)
            d_guard = _rounded_rect_sdf(px - guard_cx, dy, guard_hw, guard_hh, guard_r)
            sdf = d_handle if d_handle < d_collar else d_collar
            if d_guard < sdf:
                sdf = d_guard

            if px >= crest_x0 - feather - 4.0:
                u = (px - crest_x0) / crest_len
                if u < 0.0:
                    d_crest = math.hypot(crest_x0 - px, max(0.0, abs_dy - crest_hh0))
                elif u > 1.0:
                    d_crest = math.hypot(px - crest_x1, max(0.0, abs_dy - crest_hh1))
                else:
                    local_hh = crest_hh0 * (1.0 - u) + crest_hh1 * u
                    d_crest = max(abs_dy - local_hh, px - crest_x1)
                if d_crest < sdf:
                    sdf = d_crest

            if sdf >= feather:
                continue

            if sdf <= -feather:
                alpha = 255
            else:
                cov = (feather - sdf) / (2.0 * feather)
                alpha = max(1, min(254, int(round(cov * 255.0))))

            is_wood = x < seam_x
            base_r, base_g, base_b = wood_base if is_wood else metal_base

            # Subtle outline near outer silhouette edge
            if sdf > -outline_px:
                edge_t = max(0.0, min(1.0, (sdf + outline_px) / outline_px))
                r = base_r * shade * (1.0 - edge_t * 0.72) + outline_rgb[0] * (edge_t * 0.72)
                g = base_g * shade * (1.0 - edge_t * 0.72) + outline_rgb[1] * (edge_t * 0.72)
                b = base_b * shade * (1.0 - edge_t * 0.72) + outline_rgb[2] * (edge_t * 0.72)
            else:
                r = base_r * shade
                g = base_g * shade
                b = base_b * shade

                # Subtle internal detail cues (identical subtle shading in same_color mode)
                if not same_color:
                    if is_wood:
                        # Horizontal wood grain bands
                        wave = math.sin(dy * (18.0 / max(1.0, handle_hh)) + (px / s) * 6.0)
                        if wave > 0.65:
                            mix = 0.25 * (wave - 0.65) / 0.35
                            r = r * (1.0 - mix) + accent_wood[0] * mix
                            g = g * (1.0 - mix) + accent_wood[1] * mix
                            b = b * (1.0 - mix) + accent_wood[2] * mix
                    else:
                        # Central specular bevel ridge on metal guard/crest
                        ridge = max(0.0, 1.0 - abs_dy / max(1.0, 0.025 * s))
                        if ridge > 0.0:
                            mix = 0.42 * ridge
                            r = r * (1.0 - mix) + accent_metal[0] * mix
                            g = g * (1.0 - mix) + accent_metal[1] * mix
                            b = b * (1.0 - mix) + accent_metal[2] * mix

            px_idx = row_px + x
            off = px_idx * 4
            rgba[off] = _clamp8(r)
            rgba[off + 1] = _clamp8(g)
            rgba[off + 2] = _clamp8(b)
            rgba[off + 3] = alpha

            if is_wood:
                wood_mask[px_idx] = 255
            else:
                metal_mask[px_idx] = 255

        # Track exact y-range where wood (seam_x - 1) and metal (seam_x) both have foreground
        if wood_mask[row_px + seam_x - 1] > 0 and metal_mask[row_px + seam_x] > 0:
            if y < seam_y_min:
                seam_y_min = y
            if y > seam_y_max:
                seam_y_max = y

    # Build lasso_metal_only mask covering the entire right half (x >= seam_x)
    right_span = w - seam_x
    ones_row = b"\xff" * right_span
    for y in range(h):
        row_start = y * w + seam_x
        lasso_metal[row_start : row_start + right_span] = ones_row

    image = RgbaImage(width=w, height=h, pixels=bytes(rgba))
    seam_y_range = (seam_y_min, seam_y_max) if seam_y_max >= seam_y_min else (0, 0)

    return AdjacentWoodMetalFixture(
        image=image,
        width=w,
        height=h,
        same_color=same_color,
        seam_x=seam_x,
        seam_y_range=seam_y_range,
        mat_wood_mask=bytes(wood_mask),
        mat_metal_mask=bytes(metal_mask),
        lasso_metal_only_mask=bytes(lasso_metal),
    )


def compute_seam_discontinuity_metrics(
    image: RgbaImage,
    *,
    seam_x: int,
    seam_y_range: tuple[int, int],
    mat_wood_mask: bytes,
    mat_metal_mask: bytes,
    band_half_width: int = 8,
) -> dict[str, float | int]:
    """Quantify RGB/luminance discontinuity right across the wood/metal seam vs nearby interiors."""
    w = image.width
    h = image.height
    px = image.pixels
    y0, y1 = seam_y_range
    if y1 < y0 or seam_x <= 0 or seam_x >= w:
        return {
            "seam_pair_count": 0,
            "cross_seam_mean_l1_rgb": 0.0,
            "cross_seam_mean_luma_jump": 0.0,
            "interior_adjacent_mean_l1_rgb": 0.0,
            "seam_discontinuity_ratio": 0.0,
            "seam_band_peak_jump_ratio": 0.0,
        }

    def _pair_l1_and_luma(idx_a: int, idx_b: int) -> tuple[int, float]:
        oa = idx_a * 4
        ob = idx_b * 4
        dr = abs(px[oa] - px[ob])
        dg = abs(px[oa + 1] - px[ob + 1])
        db = abs(px[oa + 2] - px[ob + 2])
        ya = 0.299 * px[oa] + 0.587 * px[oa + 1] + 0.114 * px[oa + 2]
        yb = 0.299 * px[ob] + 0.587 * px[ob + 1] + 0.114 * px[ob + 2]
        return dr + dg + db, abs(ya - yb)

    cross_l1: list[int] = []
    cross_luma: list[float] = []
    interior_l1: list[int] = []

    col_start = max(1, seam_x - band_half_width)
    col_end = min(w - 1, seam_x + band_half_width)
    col_grads: dict[int, list[int]] = {cx: [] for cx in range(col_start, col_end + 1)}

    for y in range(max(0, y0), min(h, y1 + 1)):
        row = y * w
        left_idx = row + seam_x - 1
        right_idx = row + seam_x
        if mat_wood_mask[left_idx] > 0 and mat_metal_mask[right_idx] > 0:
            l1, dy_luma = _pair_l1_and_luma(left_idx, right_idx)
            cross_l1.append(l1)
            cross_luma.append(dy_luma)

            # Nearby interior horizontal gradients (2..band_half_width px away from seam)
            for cx in range(col_start, col_end + 1):
                ia = row + cx - 1
                ib = row + cx
                if px[ia * 4 + 3] > 0 and px[ib * 4 + 3] > 0:
                    g_l1, _ = _pair_l1_and_luma(ia, ib)
                    col_grads[cx].append(g_l1)
                    if abs(cx - seam_x) >= 2:
                        interior_l1.append(g_l1)

    cross_mean = (sum(cross_l1) / len(cross_l1)) if cross_l1 else 0.0
    luma_mean = (sum(cross_luma) / len(cross_luma)) if cross_luma else 0.0
    interior_mean = (sum(interior_l1) / len(interior_l1)) if interior_l1 else 0.0
    disc_ratio = (cross_mean / interior_mean) if interior_mean > 1e-6 else 0.0

    col_means = sorted(
        (sum(vals) / len(vals)) for vals in col_grads.values() if vals
    )
    if col_means:
        median_col = col_means[len(col_means) // 2]
        peak_jump_ratio = (cross_mean / median_col) if median_col > 1e-6 else 0.0
    else:
        peak_jump_ratio = 0.0

    return {
        "seam_pair_count": len(cross_l1),
        "cross_seam_mean_l1_rgb": round(cross_mean, 3),
        "cross_seam_mean_luma_jump": round(luma_mean, 3),
        "interior_adjacent_mean_l1_rgb": round(interior_mean, 3),
        "seam_discontinuity_ratio": round(disc_ratio, 4),
        "seam_band_peak_jump_ratio": round(peak_jump_ratio, 4),
    }


def evaluate_wood_metal_outputs(
    fixture: AdjacentWoodMetalFixture,
    *,
    out_normal: RgbaImage,
    out_swapped: RgbaImage,
    out_lasso: RgbaImage | None = None,
) -> dict[str, Any]:
    """Evaluate interior L1 swap diffs, seam discontinuity, and alpha/lasso invariants."""
    w, h = fixture.width, fixture.height
    in_px = fixture.image.pixels
    n_px = out_normal.pixels
    s_px = out_swapped.pixels
    wood_m = fixture.mat_wood_mask
    metal_m = fixture.mat_metal_mask
    seam_x = fixture.seam_x

    wood_l1_sum = 0
    wood_count = 0
    metal_l1_sum = 0
    metal_count = 0
    seam_l1_sum = 0
    seam_count = 0
    alpha_mismatches = 0
    transparent_bg_changed = 0

    for y in range(h):
        row = y * w
        for x in range(w):
            px_idx = row + x
            off = px_idx * 4
            in_a = in_px[off + 3]
            if n_px[off + 3] != in_a or s_px[off + 3] != in_a:
                alpha_mismatches += 1
            if in_a == 0:
                if (
                    n_px[off : off + 4] != b"\x00\x00\x00\x00"
                    or s_px[off : off + 4] != b"\x00\x00\x00\x00"
                ):
                    transparent_bg_changed += 1
                continue

            diff = (
                abs(n_px[off] - s_px[off])
                + abs(n_px[off + 1] - s_px[off + 1])
                + abs(n_px[off + 2] - s_px[off + 2])
            )
            if x == seam_x - 1 or x == seam_x:
                seam_l1_sum += diff
                seam_count += 1
            elif wood_m[px_idx] > 0:
                wood_l1_sum += diff
                wood_count += 1
            elif metal_m[px_idx] > 0:
                metal_l1_sum += diff
                metal_count += 1

    outside_lasso_changed = 0
    inside_lasso_changed = 0
    lasso_alpha_mismatches = 0
    lasso_transparent_changed = 0
    if out_lasso is not None:
        l_px = out_lasso.pixels
        lasso_m = fixture.lasso_metal_only_mask
        for px_idx in range(w * h):
            off = px_idx * 4
            in_a = in_px[off + 3]
            if l_px[off + 3] != in_a:
                lasso_alpha_mismatches += 1
            if in_a == 0:
                if l_px[off : off + 4] != b"\x00\x00\x00\x00":
                    lasso_transparent_changed += 1
                continue
            if lasso_m[px_idx] == 0:
                if l_px[off : off + 4] != in_px[off : off + 4]:
                    outside_lasso_changed += 1
            else:
                if l_px[off : off + 3] != in_px[off : off + 3]:
                    inside_lasso_changed += 1

    seam_metrics_normal = compute_seam_discontinuity_metrics(
        out_normal,
        seam_x=fixture.seam_x,
        seam_y_range=fixture.seam_y_range,
        mat_wood_mask=wood_m,
        mat_metal_mask=metal_m,
    )
    seam_metrics_swapped = compute_seam_discontinuity_metrics(
        out_swapped,
        seam_x=fixture.seam_x,
        seam_y_range=fixture.seam_y_range,
        mat_wood_mask=wood_m,
        mat_metal_mask=metal_m,
    )

    return {
        "same_color": fixture.same_color,
        "dimensions": {"width": w, "height": h},
        "wood_interior_pixels": wood_count,
        "metal_interior_pixels": metal_count,
        "wood_interior_mean_l1_rgb_diff": round(wood_l1_sum / wood_count, 3) if wood_count else 0.0,
        "metal_interior_mean_l1_rgb_diff": round(metal_l1_sum / metal_count, 3) if metal_count else 0.0,
        "seam_pixel_count": seam_count,
        "seam_mean_l1_rgb_diff": round(seam_l1_sum / seam_count, 3) if seam_count else 0.0,
        "seam_discontinuity_normal": seam_metrics_normal,
        "seam_discontinuity_swapped": seam_metrics_swapped,
        "alpha_mismatched_pixels": alpha_mismatches + lasso_alpha_mismatches,
        "transparent_bg_changed_pixels": transparent_bg_changed + lasso_transparent_changed,
        "outside_lasso_changed_pixels": outside_lasso_changed,
        "inside_lasso_changed_pixels": inside_lasso_changed,
    }
