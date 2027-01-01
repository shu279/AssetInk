"""SDXL StreamDiffusion-style batched denoiser & A/B/C live-preview harness (Issue #108).

Addresses the exact upstream StreamDiffusion (`b623251`) SDXL failure recorded in
Issue #8 (`TypeError: argument of type 'NoneType' is not iterable` at
`diffusers/models/unets/unet_2d_condition.py:get_aug_embed` because SDXL's
`added_cond_kwargs = {"text_embeds": ..., "time_ids": ...}` were never passed to
the UNet) by implementing a self-contained, zero-extra-dependency SDXL Stream Batch
engine directly on standard `diffusers` SDXL + LCM-LoRA.

Key components:
1. `build_sdxl_added_cond_kwargs(...)` & `SdxlAddedCondCache`:
   Computes and caches exact SDXL pooled `text_embeds` and micro-conditioning
   `time_ids` (`[original_h, original_w, crop_top, crop_left, target_h, target_w]`)
   on the active CUDA device and `bf16` dtype so batched UNet forwards NEVER fail
   with missing `added_cond_kwargs`.
2. `probe_external_streamdiffusion(...)`:
   Optionally probes upstream `streamdiffusion` if installed and records exact
   file/line/exception diagnostics when incompatible with SDXL.
3. `check_stream_conditioning_support(...)` & `STREAM_CONDITIONING_COMPATIBILITY_MATRIX`:
   Explicitly documents and enforces which conditioning features are supported in
   Condition C (single-material SDXL + LCM-LoRA) and cleanly triggers Condition B
   fallback for unsupported features (multi-material regional masks, global or
   per-material reference images, ControlNet, lasso region masks) rather than
   silently corrupting output.
4. `SdxlStreamBatchEngine`:
   Batched multi-timestep SDXL + LCM-LoRA denoiser (`t_index_list`, 2–4 LCM steps)
   with cached prompt embeddings + cached `added_cond_kwargs`, optional TAESDXL
   fast preview VAE via `TinyVaePreviewManager`, `similarity_skip=False` by
   default, strict `edit_revision` deduplication, clean `reset_stream_state()` on
   project/layer/prompt switch / stop / disconnect / manual finish (zero cross-
   frame or cross-project bleed), and high-detail `pen_up_final` handoff using
   full SDXL `AutoencoderKL` VAE, higher steps, latest `edit_revision`, and full
   material conditioning.
5. `LatestFrameReplayRunner` & deterministic stroke histories (`wood_metal`,
   `floral_lace`, `potion_bottle`, including thin strokes & eraser strokes):
   Deterministically compares Condition A (5s poll), Condition B (continuous
   latest-frame SDXL + pen-up final), and Condition C (StreamDiffusion batched
   denoiser + pen-up final) with per-trial + median + p95 telemetry.

Zero new required pip dependencies: pure Python 3.12 stdlib with optional
`numpy`, `PIL`, `torch`, and `diffusers`.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import importlib.util
import inspect
import math
import statistics
import threading
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

try:
    import numpy as _NP  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _NP = None

from server.inference.base import (
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    check_allowed_gpu_name,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.latent_multidiffusion import (
    LatentRegionSpec,
    run_latent_multidiffusion_img2img,
)
from server.inference.preview_accel import (
    DEFAULT_TAESDXL_REPO,
    PromptEmbedCache,
    PromptEmbeddings,
    TinyVaePreviewManager,
    prompt_kwargs_for_pipe,
)
from server.png_codec import RgbaImage

DEFAULT_SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_LCM_LORA_REPO = "latent-consistency/lcm-lora-sdxl"
DEFAULT_STREAM_T_INDEX_LIST: tuple[int, ...] = (23, 34, 45)
DEFAULT_TOTAL_LCM_TIMESTEPS = 50
VALID_CFG_TYPES: tuple[str, ...] = ("none", "full", "initialize", "self")

DEFAULT_WOOD_METAL_PROMPT = (
    "stylized game asset illustration of a carved dark wooden handle with an ornate "
    "brushed steel and gold metal guard ornament, crisp painterly anime shading, "
    "clean silhouette, studio lighting, isolated object"
)
DEFAULT_WOOD_METAL_NEGATIVE_PROMPT = (
    "text, watermark, signature, photographic, blurry, lowres, deformed, cropped, busy background"
)

CONDITION_A_POLL_5S = "A_poll_5s"
CONDITION_B_LOW_LATENCY_SDXL = "B_low_latency_sdxl"
CONDITION_C_STREAM_BATCH = "C_stream_batch"
ALL_REPLAY_CONDITIONS: tuple[str, ...] = (
    CONDITION_A_POLL_5S,
    CONDITION_B_LOW_LATENCY_SDXL,
    CONDITION_C_STREAM_BATCH,
)

ISSUE8_KNOWN_UPSTREAM_FAILURE = (
    "Upstream cumulo-autumn/StreamDiffusion (commit b623251) omits SDXL "
    "added_cond_kwargs (text_embeds, time_ids) when calling UNet2DConditionModel, "
    "failing with TypeError: argument of type 'NoneType' is not iterable at "
    "diffusers/models/unets/unet_2d_condition.py:get_aug_embed."
)


# ---------------------------------------------------------------------------
# Pure-Python math & statistics helpers
# ---------------------------------------------------------------------------


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in `[0, 100]` (matching sdxl_baseline)."""
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (max(0.0, min(100.0, float(pct))) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def summarize_samples(values: Sequence[float]) -> dict[str, float | int]:
    """Return count, min, median, mean, p95, and max for a numeric sample sequence."""
    clean = [float(v) for v in values]
    if not clean:
        return {
            "count": 0,
            "min": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(clean),
        "min": round(min(clean), 3),
        "median": round(float(statistics.median(clean)), 3),
        "mean": round(sum(clean) / len(clean), 3),
        "p95": round(compute_percentile(clean, 95.0), 3),
        "max": round(max(clean), 3),
    }


def cosine_similarity_rgb(
    rgb_a: bytes,
    rgb_b: bytes,
    *,
    sample_stride_px: int = 1,
    use_numpy: bool = True,
) -> float:
    """Compute cosine similarity between two equal-size 8-bit RGB buffers."""
    if len(rgb_a) != len(rgb_b):
        raise ValueError(
            f"RGB buffers must have identical byte lengths ({len(rgb_a)} vs {len(rgb_b)})."
        )
    stride = max(1, int(sample_stride_px))
    if use_numpy and _NP is not None and len(rgb_a) > 0:
        arr_a = _NP.frombuffer(rgb_a, dtype=_NP.uint8).reshape(-1, 3)[::stride].astype(_NP.int64)
        arr_b = _NP.frombuffer(rgb_b, dtype=_NP.uint8).reshape(-1, 3)[::stride].astype(_NP.int64)
        dot = int(_NP.sum(arr_a * arr_b))
        na = int(_NP.sum(arr_a * arr_a))
        nb = int(_NP.sum(arr_b * arr_b))
        denom = math.sqrt(float(na)) * math.sqrt(float(nb))
        return (dot / denom) if denom > 0.0 else 1.0

    step = stride * 3
    dot = 0
    na = 0
    nb = 0
    for i in range(0, len(rgb_a), step):
        ra, ga, ba = rgb_a[i], rgb_a[i + 1], rgb_a[i + 2]
        rb, gb, bb = rgb_b[i], rgb_b[i + 1], rgb_b[i + 2]
        dot += ra * rb + ga * gb + ba * bb
        na += ra * ra + ga * ga + ba * ba
        nb += rb * rb + gb * gb + bb * bb
    denom = math.sqrt(float(na)) * math.sqrt(float(nb))
    return (dot / denom) if denom > 0.0 else 1.0


def compute_rgb_region_diff(
    prev_input_rgb: bytes,
    curr_input_rgb: bytes,
    prev_output_rgb: bytes,
    curr_output_rgb: bytes,
    *,
    input_change_threshold: int = 6,
    use_numpy: bool = True,
) -> dict[str, Any]:
    """Measure whether localized input changes (thin strokes / erasers) reflect in outputs."""
    n_bytes = len(prev_input_rgb)
    if not (
        n_bytes == len(curr_input_rgb) == len(prev_output_rgb) == len(curr_output_rgb)
    ):
        raise ValueError("All four RGB buffers must have identical byte lengths.")
    total_px = n_bytes // 3

    if use_numpy and _NP is not None and total_px > 0:
        prev_in = _NP.frombuffer(prev_input_rgb, dtype=_NP.uint8).reshape(-1, 3).astype(_NP.int16)
        curr_in = _NP.frombuffer(curr_input_rgb, dtype=_NP.uint8).reshape(-1, 3).astype(_NP.int16)
        prev_out = _NP.frombuffer(prev_output_rgb, dtype=_NP.uint8).reshape(-1, 3).astype(_NP.int16)
        curr_out = _NP.frombuffer(curr_output_rgb, dtype=_NP.uint8).reshape(-1, 3).astype(_NP.int16)

        in_diff = _NP.abs(curr_in - prev_in).sum(axis=1)
        out_diff = _NP.abs(curr_out - prev_out).sum(axis=1)
        changed_mask = in_diff >= input_change_threshold

        changed_px = int(_NP.count_nonzero(changed_mask))
        unchanged_px = total_px - changed_px
        if changed_px > 0:
            changed_vals = out_diff[changed_mask]
            changed_out_l1_acc = int(changed_vals.sum())
            changed_out_max_delta = int(changed_vals.max())
        else:
            changed_out_l1_acc = 0
            changed_out_max_delta = 0
        unchanged_out_l1_acc = int(out_diff[~changed_mask].sum()) if unchanged_px > 0 else 0
    else:
        changed_px = 0
        changed_out_l1_acc = 0
        unchanged_out_l1_acc = 0
        unchanged_px = 0
        changed_out_max_delta = 0

        for i in range(0, n_bytes, 3):
            in_diff = (
                abs(curr_input_rgb[i] - prev_input_rgb[i])
                + abs(curr_input_rgb[i + 1] - prev_input_rgb[i + 1])
                + abs(curr_input_rgb[i + 2] - prev_input_rgb[i + 2])
            )
            out_diff = (
                abs(curr_output_rgb[i] - prev_output_rgb[i])
                + abs(curr_output_rgb[i + 1] - prev_output_rgb[i + 1])
                + abs(curr_output_rgb[i + 2] - prev_output_rgb[i + 2])
            )
            if in_diff >= input_change_threshold:
                changed_px += 1
                changed_out_l1_acc += out_diff
                if out_diff > changed_out_max_delta:
                    changed_out_max_delta = out_diff
            else:
                unchanged_px += 1
                unchanged_out_l1_acc += out_diff

    changed_l1 = (
        changed_out_l1_acc / float(changed_px * 3 * 255) if changed_px > 0 else 0.0
    )
    unchanged_l1 = (
        unchanged_out_l1_acc / float(unchanged_px * 3 * 255) if unchanged_px > 0 else 0.0
    )
    return {
        "total_pixels": total_px,
        "input_changed_pixels": changed_px,
        "input_changed_ratio": round(changed_px / max(1, total_px), 6),
        "input_cosine_similarity": round(
            cosine_similarity_rgb(prev_input_rgb, curr_input_rgb, use_numpy=use_numpy), 6
        ),
        "output_changed_region_l1": round(changed_l1, 6),
        "output_changed_region_max_rgb_delta": changed_out_max_delta,
        "output_unchanged_region_l1": round(unchanged_l1, 6),
        "output_retained_change": changed_px > 0 and changed_out_l1_acc > 0,
    }


def compute_stream_t_index_list(
    *,
    strength: float = 0.55,
    num_steps: int = 3,
    total_lcm_timesteps: int = DEFAULT_TOTAL_LCM_TIMESTEPS,
) -> tuple[int, ...]:
    """Compute strictly increasing `t_index_list` into a `total_lcm_timesteps` LCM schedule.

    Matches `strength` img2img start index `t_start = total - int(total * strength)`
    and spaces `num_steps` (typically 2..4) denoising indices evenly through `[t_start, total - 1]`.
    """
    if not (0.0 < float(strength) <= 1.0):
        raise ValueError(f"strength must be in (0.0, 1.0], got {strength}")
    if num_steps < 1 or num_steps > total_lcm_timesteps:
        raise ValueError(
            f"num_steps must be in [1, {total_lcm_timesteps}], got {num_steps}"
        )
    init_step = max(1, min(total_lcm_timesteps, int(total_lcm_timesteps * float(strength))))
    t_start = max(0, total_lcm_timesteps - init_step)
    t_end = total_lcm_timesteps - 1
    if num_steps == 1:
        return (t_start,)
    if t_end - t_start + 1 < num_steps:
        t_start = max(0, t_end - num_steps + 1)
    span = t_end - t_start
    indices: list[int] = []
    for k in range(num_steps):
        idx = t_start + int(round((span * k) / float(num_steps)))
        if indices and idx <= indices[-1]:
            idx = indices[-1] + 1
        idx = min(t_end, idx)
        indices.append(idx)
    return tuple(indices)


# ---------------------------------------------------------------------------
# 1. SDXL added_cond_kwargs micro-conditioning helper & cache
# ---------------------------------------------------------------------------


def _canonical_dtype_str(dtype: Any) -> str:
    raw = str(dtype).strip().lower()
    if raw in ("bf16", "bfloat16", "torch.bfloat16"):
        return "bf16"
    if raw in ("fp16", "float16", "half", "torch.float16"):
        return "fp16"
    if raw in ("fp32", "float32", "float", "torch.float32"):
        return "fp32"
    return raw


def _cast_tensor(tensor: Any, *, device: Any | None, dtype: Any | None) -> Any:
    if tensor is None or not hasattr(tensor, "to"):
        return tensor
    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    if dtype is not None:
        kwargs["dtype"] = dtype
    if not kwargs:
        return tensor
    try:
        return tensor.to(**kwargs)
    except TypeError:
        if device is not None and dtype is not None:
            try:
                return tensor.to(device, dtype)
            except TypeError:
                return tensor.to(device)
        if device is not None:
            return tensor.to(device)
        return tensor.to(dtype)


def _repeat_batch_dim0(tensor: Any, batch_size: int, torch_mod: Any) -> Any:
    """Repeat a batch-1 tensor along dim 0 to `batch_size` (works on torch & FakeTensor)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if batch_size == 1:
        return tensor
    return torch_mod.cat([tensor] * batch_size, dim=0)


def _resolve_torch_module(torch_module: Any | None) -> Any:
    if torch_module is not None:
        return torch_module
    import torch as torch_mod  # type: ignore[import-not-found]

    return torch_mod


def _resolve_torch_dtype(torch_mod: Any, dtype: Any | None) -> Any:
    if dtype is None:
        return getattr(torch_mod, "bfloat16", getattr(torch_mod, "float32", "bf16"))
    if isinstance(dtype, str):
        canon = _canonical_dtype_str(dtype)
        mapping = {
            "bf16": getattr(torch_mod, "bfloat16", "bf16"),
            "fp16": getattr(torch_mod, "float16", "fp16"),
            "fp32": getattr(torch_mod, "float32", "fp32"),
        }
        if canon not in mapping:
            raise ValueError(f"Unsupported dtype '{dtype}' (expected bf16, fp16, or fp32).")
        return mapping[canon]
    return dtype


def build_sdxl_added_cond_kwargs(
    *,
    pooled_prompt_embeds: Any,
    negative_pooled_prompt_embeds: Any | None = None,
    original_size: tuple[int, int],
    crops_coords_top_left: tuple[int, int] = (0, 0),
    target_size: tuple[int, int] | None = None,
    batch_size: int = 1,
    do_cfg: bool = True,
    requires_aesthetics_score: bool = False,
    aesthetic_score: float = 6.0,
    negative_aesthetic_score: float = 2.5,
    device: Any = "cuda",
    dtype: Any | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Build exact SDXL `added_cond_kwargs = {"text_embeds": ..., "time_ids": ...}`.

    Computes SDXL micro-conditioning `time_ids`:
      - Standard SDXL Base: `[original_h, original_w, crop_top, crop_left, target_h, target_w]`
      - Refiner (`requires_aesthetics_score=True`):
        `[original_h, original_w, crop_top, crop_left, aesthetic_score]`

    Repeats `pooled_prompt_embeds` and `time_ids` cleanly across `batch_size`
    (for multi-timestep StreamDiffusion denoising batches), prepends unconditional
    embeddings when `do_cfg=True` (yielding batch dimension `2 * batch_size`),
    and places both tensors explicitly on `(device, dtype)` (e.g. `cuda` / `bf16`).
    """
    if pooled_prompt_embeds is None:
        raise ValueError(
            "pooled_prompt_embeds is required for SDXL added_cond_kwargs['text_embeds']."
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    orig_h, orig_w = int(original_size[0]), int(original_size[1])
    crop_top, crop_left = int(crops_coords_top_left[0]), int(crops_coords_top_left[1])
    resolved_target = target_size if target_size is not None else (orig_h, orig_w)
    tgt_h, tgt_w = int(resolved_target[0]), int(resolved_target[1])

    if orig_h <= 0 or orig_w <= 0 or tgt_h <= 0 or tgt_w <= 0:
        raise ValueError(
            f"original_size {(orig_h, orig_w)} and target_size {(tgt_h, tgt_w)} must be positive."
        )
    if crop_top < 0 or crop_left < 0:
        raise ValueError(
            f"crops_coords_top_left {(crop_top, crop_left)} must be non-negative."
        )

    torch_mod = _resolve_torch_module(torch_module)
    resolved_dtype = _resolve_torch_dtype(torch_mod, dtype)

    if requires_aesthetics_score:
        pos_ids_row = [
            float(orig_h),
            float(orig_w),
            float(crop_top),
            float(crop_left),
            float(aesthetic_score),
        ]
        neg_ids_row = [
            float(orig_h),
            float(orig_w),
            float(crop_top),
            float(crop_left),
            float(negative_aesthetic_score),
        ]
    else:
        pos_ids_row = [
            float(orig_h),
            float(orig_w),
            float(crop_top),
            float(crop_left),
            float(tgt_h),
            float(tgt_w),
        ]
        neg_ids_row = list(pos_ids_row)

    pos_pooled = _cast_tensor(pooled_prompt_embeds, device=device, dtype=resolved_dtype)
    pos_pooled_batch = _repeat_batch_dim0(pos_pooled, batch_size, torch_mod)
    pos_time_ids = torch_mod.tensor(
        [list(pos_ids_row) for _ in range(batch_size)],
        device=device,
        dtype=resolved_dtype,
    )

    if do_cfg:
        if negative_pooled_prompt_embeds is None:
            raise ValueError(
                "negative_pooled_prompt_embeds is required when do_cfg=True for SDXL added_cond_kwargs."
            )
        neg_pooled = _cast_tensor(
            negative_pooled_prompt_embeds, device=device, dtype=resolved_dtype
        )
        neg_pooled_batch = _repeat_batch_dim0(neg_pooled, batch_size, torch_mod)
        neg_time_ids = torch_mod.tensor(
            [list(neg_ids_row) for _ in range(batch_size)],
            device=device,
            dtype=resolved_dtype,
        )
        text_embeds = torch_mod.cat([neg_pooled_batch, pos_pooled_batch], dim=0)
        time_ids = torch_mod.cat([neg_time_ids, pos_time_ids], dim=0)
    else:
        text_embeds = pos_pooled_batch
        time_ids = pos_time_ids

    text_embeds = _cast_tensor(text_embeds, device=device, dtype=resolved_dtype)
    time_ids = _cast_tensor(time_ids, device=device, dtype=resolved_dtype)
    return {
        "text_embeds": text_embeds,
        "time_ids": time_ids,
    }


@dataclass(frozen=True)
class CachedStreamConditioning:
    """Cached prompt hidden states & SDXL `added_cond_kwargs` for batched UNet steps."""

    encoder_hidden_states: Any
    added_cond_kwargs: dict[str, Any]
    single_neg_prompt_embeds: Any | None
    single_neg_added_cond_kwargs: dict[str, Any] | None
    do_cfg: bool
    batch_size: int
    prompt_key: str


class SdxlAddedCondCache:
    """Thread-safe LRU cache for SDXL prompt embeddings + batched `added_cond_kwargs`.

    Eliminates repeated dual-CLIP text encoding and tensor construction across
    consecutive stroke frames sharing the same prompt/material/resolution.
    """

    def __init__(
        self,
        maxsize: int = 32,
        *,
        torch_module: Any | None = None,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"SdxlAddedCondCache maxsize must be >= 1, got {maxsize}.")
        self._maxsize = int(maxsize)
        self._torch = torch_module
        self._prompt_cache = PromptEmbedCache(maxsize=maxsize, torch_module=torch_module)
        self._lock = threading.RLock()
        self._entries: OrderedDict[tuple[Any, ...], CachedStreamConditioning] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get_or_build(
        self,
        pipe: Any,
        *,
        prompt: str,
        negative_prompt: str | None,
        original_size: tuple[int, int],
        crops_coords_top_left: tuple[int, int] = (0, 0),
        target_size: tuple[int, int] | None = None,
        batch_size: int = 1,
        guidance_scale: float = 1.5,
        cfg_type: str = "full",
        model_id: str = DEFAULT_SDXL_MODEL_ID,
        device: Any = "cuda",
        dtype: Any = "bf16",
        torch_dtype: Any | None = None,
    ) -> CachedStreamConditioning:
        resolved_target = target_size if target_size is not None else original_size
        need_neg = float(guidance_scale) > 1.0 and cfg_type in ("full", "initialize")
        do_full_cfg = float(guidance_scale) > 1.0 and cfg_type == "full"
        neg_str = (negative_prompt or "").strip() if need_neg else ""
        key = (
            prompt.strip(),
            neg_str,
            (int(original_size[0]), int(original_size[1])),
            (int(crops_coords_top_left[0]), int(crops_coords_top_left[1])),
            (int(resolved_target[0]), int(resolved_target[1])),
            int(batch_size),
            round(float(guidance_scale), 4),
            str(cfg_type),
            str(model_id),
            str(device).lower(),
            _canonical_dtype_str(dtype),
        )

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return cached

            torch_mod = _resolve_torch_module(self._torch)
            resolved_dtype = (
                torch_dtype
                if torch_dtype is not None
                else _resolve_torch_dtype(torch_mod, dtype)
            )
            embeds = self._prompt_cache.get_or_encode(
                pipe,
                prompt=prompt.strip(),
                negative_prompt=neg_str if need_neg else None,
                guidance_scale=guidance_scale if need_neg else 1.0,
                do_cfg=need_neg,
                model_id=model_id,
                device=device,
                dtype=dtype,
                torch_dtype=resolved_dtype,
            )
            if embeds is None:
                raise EngineRuntimeError(
                    "SDXL pipeline does not expose a compatible encode_prompt() returning 4-tuple embeddings."
                )

            requires_aesthetics = bool(
                getattr(getattr(pipe, "config", None), "requires_aesthetics_score", False)
            )
            pos_pe = _cast_tensor(embeds.prompt_embeds, device=device, dtype=resolved_dtype)
            pos_pe_batch = _repeat_batch_dim0(pos_pe, batch_size, torch_mod)
            if do_full_cfg:
                if embeds.negative_prompt_embeds is None:
                    raise EngineRuntimeError(
                        "negative_prompt_embeds missing when cfg_type='full' and guidance_scale > 1.0."
                    )
                neg_pe = _cast_tensor(
                    embeds.negative_prompt_embeds, device=device, dtype=resolved_dtype
                )
                neg_pe_batch = _repeat_batch_dim0(neg_pe, batch_size, torch_mod)
                encoder_hidden_states = torch_mod.cat([neg_pe_batch, pos_pe_batch], dim=0)
            else:
                encoder_hidden_states = pos_pe_batch

            added_cond = build_sdxl_added_cond_kwargs(
                pooled_prompt_embeds=embeds.pooled_prompt_embeds,
                negative_pooled_prompt_embeds=(
                    embeds.negative_pooled_prompt_embeds if do_full_cfg else None
                ),
                original_size=original_size,
                crops_coords_top_left=crops_coords_top_left,
                target_size=resolved_target,
                batch_size=batch_size,
                do_cfg=do_full_cfg,
                requires_aesthetics_score=requires_aesthetics,
                device=device,
                dtype=resolved_dtype,
                torch_module=torch_mod,
            )

            single_neg_pe = None
            single_neg_added = None
            if (
                cfg_type == "initialize"
                and float(guidance_scale) > 1.0
                and embeds.negative_prompt_embeds is not None
                and embeds.negative_pooled_prompt_embeds is not None
            ):
                single_neg_pe = _cast_tensor(
                    embeds.negative_prompt_embeds, device=device, dtype=resolved_dtype
                )
                single_neg_added = build_sdxl_added_cond_kwargs(
                    pooled_prompt_embeds=embeds.negative_pooled_prompt_embeds,
                    negative_pooled_prompt_embeds=None,
                    original_size=original_size,
                    crops_coords_top_left=crops_coords_top_left,
                    target_size=resolved_target,
                    batch_size=1,
                    do_cfg=False,
                    requires_aesthetics_score=requires_aesthetics,
                    device=device,
                    dtype=resolved_dtype,
                    torch_module=torch_mod,
                )

            prompt_key = hashlib.sha256(
                f"{prompt.strip()}|{neg_str}|{cfg_type}|{guidance_scale:.4f}".encode("utf-8")
            ).hexdigest()[:16]
            entry = CachedStreamConditioning(
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=added_cond,
                single_neg_prompt_embeds=single_neg_pe,
                single_neg_added_cond_kwargs=single_neg_added,
                do_cfg=do_full_cfg,
                batch_size=batch_size,
                prompt_key=prompt_key,
            )
            self._misses += 1
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
            return entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._prompt_cache.clear()
            self._hits = 0
            self._misses = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._entries),
                "maxsize": self._maxsize,
                "prompt_cache": self._prompt_cache.stats(),
            }


# ---------------------------------------------------------------------------
# 2. Optional external StreamDiffusion package probe & error diagnosis
# ---------------------------------------------------------------------------


def probe_external_streamdiffusion(
    *,
    pipe: Any | None = None,
    streamdiffusion_module: Any | None = None,
    attempt_sdxl_call: bool = False,
    t_index_list: Sequence[int] = (22, 32, 45),
    cfg_type: str = "initialize",
    sample_image: Any | None = None,
    prompt: str = "test prompt",
) -> dict[str, Any]:
    """Inspect external `streamdiffusion` availability & diagnose SDXL `added_cond_kwargs` errors.

    Never raises when upstream `streamdiffusion` is absent or incompatible with SDXL;
    instead returns exact error type, message, file, line, and function so Issue #108
    experiments record exact failure locations while falling back cleanly to our
    native `SdxlStreamBatchEngine`.
    """
    mod = streamdiffusion_module
    if mod is None:
        spec = importlib.util.find_spec("streamdiffusion")
        if spec is None:
            return {
                "package_installed": False,
                "version": None,
                "compatible_with_sdxl": False,
                "fallback_engine": "native_sdxl_stream_batch",
                "error_code": "STREAMDIFFUSION_PACKAGE_NOT_INSTALLED",
                "failure_location": None,
                "known_issue8_reference": ISSUE8_KNOWN_UPSTREAM_FAILURE,
            }
        try:
            import streamdiffusion as mod  # type: ignore[import-not-found]
        except BaseException as exc:
            return {
                "package_installed": True,
                "version": None,
                "compatible_with_sdxl": False,
                "fallback_engine": "native_sdxl_stream_batch",
                "error_code": "STREAMDIFFUSION_IMPORT_FAILED",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "failure_location": _extract_failure_location(exc),
                "known_issue8_reference": ISSUE8_KNOWN_UPSTREAM_FAILURE,
            }

    version = str(getattr(mod, "__version__", "unknown"))
    stream_cls = getattr(mod, "StreamDiffusion", None)
    if stream_cls is None:
        return {
            "package_installed": True,
            "version": version,
            "compatible_with_sdxl": False,
            "fallback_engine": "native_sdxl_stream_batch",
            "error_code": "STREAMDIFFUSION_MISSING_CLASS",
            "failure_location": None,
            "known_issue8_reference": ISSUE8_KNOWN_UPSTREAM_FAILURE,
        }

    if not attempt_sdxl_call or pipe is None:
        return {
            "package_installed": True,
            "version": version,
            "compatible_with_sdxl": False,
            "probed_live_call": False,
            "fallback_engine": "native_sdxl_stream_batch",
            "reason": (
                "External streamdiffusion detected but live SDXL probe skipped; "
                "using native SdxlStreamBatchEngine with explicit SDXL added_cond_kwargs."
            ),
            "known_issue8_reference": ISSUE8_KNOWN_UPSTREAM_FAILURE,
        }

    try:
        sd = stream_cls(
            pipe,
            t_index_list=list(t_index_list),
            torch_dtype=getattr(pipe, "dtype", None),
            cfg_type=cfg_type,
            use_denoising_batch=True,
        )
        if hasattr(sd, "prepare"):
            sd.prepare(prompt=prompt)
        if sample_image is not None and callable(sd):
            sd(sample_image)
        return {
            "package_installed": True,
            "version": version,
            "compatible_with_sdxl": True,
            "probed_live_call": True,
            "fallback_engine": None,
            "error_code": None,
            "failure_location": None,
        }
    except BaseException as exc:
        loc = _extract_failure_location(exc)
        msg = str(exc)
        is_added_cond_bug = (
            isinstance(exc, TypeError)
            and "nonetype" in msg.lower()
            and "iterable" in msg.lower()
        ) or ("added_cond_kwargs" in msg.lower()) or ("text_embeds" in msg.lower())
        return {
            "package_installed": True,
            "version": version,
            "compatible_with_sdxl": False,
            "probed_live_call": True,
            "fallback_engine": "native_sdxl_stream_batch",
            "error_code": (
                "UPSTREAM_STREAMDIFFUSION_MISSING_SDXL_ADDED_COND_KWARGS"
                if is_added_cond_bug
                else "UPSTREAM_STREAMDIFFUSION_SDXL_INCOMPATIBLE"
            ),
            "error_type": type(exc).__name__,
            "error_message": msg,
            "failure_location": loc,
            "known_issue8_reference": ISSUE8_KNOWN_UPSTREAM_FAILURE,
        }


def _extract_failure_location(exc: BaseException) -> dict[str, Any] | None:
    tb = exc.__traceback__
    if tb is None:
        return None
    frames = traceback.extract_tb(tb)
    if not frames:
        return None
    last = frames[-1]
    return {
        "filename": last.filename,
        "lineno": last.lineno,
        "function": last.name,
        "line": last.line,
    }


# ---------------------------------------------------------------------------
# 3. Conditioning compatibility matrix (Condition C vs Condition B fallback)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamConditioningRequest:
    """Conditioning features active on a preview request (used to route C vs B)."""

    material_count: int = 1
    has_material_masks: bool = False
    has_global_reference_image: bool = False
    has_per_material_reference_image: bool = False
    has_negative_prompt: bool = False
    guidance_scale: float = 1.5
    cfg_type: str = "initialize"
    has_region_mask: bool = False
    has_controlnet: bool = False
    interior_alpha_mode: str = "preserve"
    stream_engine_available: bool = True


@dataclass(frozen=True)
class ConditioningSupportReport:
    """Structured routing & compatibility verdict for Condition C Stream Batch."""

    supported_in_condition_c: bool
    recommended_condition: str  # CONDITION_C_STREAM_BATCH | CONDITION_B_LOW_LATENCY_SDXL
    fallback_triggered: bool
    negative_prompt_effective_in_c: bool
    unsupported_reasons: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "supported_in_condition_c": self.supported_in_condition_c,
            "recommended_condition": self.recommended_condition,
            "fallback_triggered": self.fallback_triggered,
            "negative_prompt_effective_in_c": self.negative_prompt_effective_in_c,
            "unsupported_reasons": list(self.unsupported_reasons),
            "warnings": list(self.warnings),
        }


STREAM_CONDITIONING_COMPATIBILITY_MATRIX: tuple[dict[str, Any], ...] = (
    {
        "feature": "single_material_sdxl_lcm_lora",
        "condition_c_stream_batch": "supported",
        "condition_b_low_latency_sdxl": "supported",
        "pen_up_final_high_detail": "supported",
        "fallback_behavior": "none (runs natively in Condition C with explicit SDXL added_cond_kwargs)",
    },
    {
        "feature": "negative_prompt_with_cfg_full_or_initialize",
        "condition_c_stream_batch": "supported_when_cfg_gt_1",
        "condition_b_low_latency_sdxl": "supported_when_cfg_gt_1",
        "pen_up_final_high_detail": "supported",
        "fallback_behavior": "Exact CFG in cfg_type='full'; approximate image-independent RCFG in cfg_type='initialize'; ignored if cfg_type in ('none','self') or guidance_scale<=1.0.",
    },
    {
        "feature": "multi_material_regional_masks",
        "condition_c_stream_batch": "unsupported_fallback_to_B",
        "condition_b_low_latency_sdxl": "supported",
        "pen_up_final_high_detail": "supported",
        "fallback_behavior": "Automatically falls back from Condition C to Condition B (Latent-Space MultiDiffusion) so distinct materials never cross-bleed in a single-prompt Stream Batch.",
    },
    {
        "feature": "global_or_per_material_reference_image",
        "condition_c_stream_batch": "unsupported_fallback_to_B",
        "condition_b_low_latency_sdxl": "supported",
        "pen_up_final_high_detail": "supported",
        "fallback_behavior": "Automatically falls back from Condition C to Condition B (isolated IP-Adapter/InstantStyle) rather than silently ignoring references.",
    },
    {
        "feature": "lasso_region_mask_partial_edit",
        "condition_c_stream_batch": "unsupported_fallback_to_B",
        "condition_b_low_latency_sdxl": "supported",
        "pen_up_final_high_detail": "supported",
        "fallback_behavior": "Automatically falls back from Condition C to Condition B to strictly preserve pixels outside region_mask.",
    },
    {
        "feature": "controlnet_contour_guidance",
        "condition_c_stream_batch": "unsupported_fallback_to_B",
        "condition_b_low_latency_sdxl": "supported",
        "pen_up_final_high_detail": "supported",
        "fallback_behavior": "Automatically falls back from Condition C to Condition B.",
    },
    {
        "feature": "similarity_skip_filter",
        "condition_c_stream_batch": "disabled_by_default",
        "condition_b_low_latency_sdxl": "disabled_by_default",
        "pen_up_final_high_detail": "always_disabled",
        "fallback_behavior": "similarity_skip=False by default; unchanged frames deduplicated strictly by edit_revision + settings_version so thin strokes and erasers are never silently dropped.",
    },
)


def check_stream_conditioning_support(
    req: StreamConditioningRequest,
) -> ConditioningSupportReport:
    """Evaluate whether a request can safely execute in Condition C Stream Batch.

    Any unsupported multi-material, reference-image, lasso, or ControlNet feature
    explicitly triggers fallback to Condition B rather than silently corrupting
    conditioning or leaking across materials.
    """
    unsupported: list[str] = []
    warnings: list[str] = []

    if not req.stream_engine_available:
        unsupported.append("STREAM_ENGINE_UNAVAILABLE")
    if req.material_count > 1 or req.has_material_masks:
        unsupported.append("UNSUPPORTED_MULTI_MATERIAL_IN_STREAM_BATCH")
    if req.has_global_reference_image:
        unsupported.append("UNSUPPORTED_GLOBAL_REFERENCE_IMAGE_IN_STREAM_BATCH")
    if req.has_per_material_reference_image:
        unsupported.append("UNSUPPORTED_PER_MATERIAL_REFERENCE_IMAGE_IN_STREAM_BATCH")
    if req.has_region_mask:
        unsupported.append("UNSUPPORTED_REGION_MASK_IN_STREAM_BATCH")
    if req.has_controlnet:
        unsupported.append("UNSUPPORTED_CONTROLNET_IN_STREAM_BATCH")

    neg_effective = float(req.guidance_scale) > 1.0 and req.cfg_type in (
        "full",
        "initialize",
    )
    if req.has_negative_prompt and not neg_effective:
        warnings.append(
            "negative_prompt is inactive in Condition C when guidance_scale <= 1.0 "
            f"or cfg_type='{req.cfg_type}' (enable cfg_type='full'/'initialize' with guidance_scale > 1.0 "
            "or rely on pen_up_final high-detail preview)."
        )

    if unsupported:
        return ConditioningSupportReport(
            supported_in_condition_c=False,
            recommended_condition=CONDITION_B_LOW_LATENCY_SDXL,
            fallback_triggered=True,
            negative_prompt_effective_in_c=False,
            unsupported_reasons=tuple(unsupported),
            warnings=tuple(warnings),
        )

    return ConditioningSupportReport(
        supported_in_condition_c=True,
        recommended_condition=CONDITION_C_STREAM_BATCH,
        fallback_triggered=False,
        negative_prompt_effective_in_c=neg_effective,
        unsupported_reasons=(),
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# 4. SdxlStreamBatchEngine (Diffusers CUDA + pure-stdlib CPU stub)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SdxlStreamBatchConfig:
    """Configuration for `SdxlStreamBatchEngine` (Issue #108 Condition C & pen-up)."""

    backend: str = "diffusers"  # "diffusers" | "stub"
    device: str = "cuda"
    dtype: str = "bf16"
    model_id: str = DEFAULT_SDXL_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    lcm_lora_repo: str = DEFAULT_LCM_LORA_REPO
    lcm_lora_revision: str | None = None
    taesdxl_repo: str = DEFAULT_TAESDXL_REPO
    use_taesdxl: bool = True
    local_files_only: bool = False
    t_index_list: tuple[int, ...] = DEFAULT_STREAM_T_INDEX_LIST
    total_lcm_timesteps: int = DEFAULT_TOTAL_LCM_TIMESTEPS
    strength: float = 0.55
    guidance_scale: float = 1.5
    cfg_type: str = "initialize"  # "full" | "initialize" | "none"
    seed: int = 42
    similarity_skip: bool = False  # MUST default to False (Issue #108 §2)
    similarity_threshold: float = 0.98
    condition_b_steps: int = 6
    condition_b_guidance_scale: float = 1.5
    pen_up_steps: int = 8
    pen_up_guidance_scale: float = 1.5
    pen_up_strength: float = 0.55
    prompt_cache_maxsize: int = 32


@dataclass(frozen=True)
class StreamFrameInput:
    """Single incoming canvas frame for during-stroke streaming or `pen_up_final`."""

    rgb_bytes: bytes
    width: int
    height: int
    prompt: str
    negative_prompt: str = ""
    project_id: str = "project_default"
    layer_id: str = "layer_01"
    edit_revision: int = 1
    settings_version: int = 1
    seed: int = 42
    strength: float = 0.55
    material_count: int = 1
    has_material_masks: bool = False
    has_global_reference_image: bool = False
    has_per_material_reference_image: bool = False
    has_region_mask: bool = False
    has_controlnet: bool = False
    latent_regions: tuple[LatentRegionSpec, ...] = ()
    timestamp_ms: float = 0.0
    is_pen_up: bool = False
    stroke_kind: str = "normal"  # "normal" | "thin_stroke" | "eraser"


@dataclass(frozen=True)
class StreamFrameOutput:
    """Result returned by `SdxlStreamBatchEngine` for one frame or `pen_up_final`."""

    rgb_bytes: bytes | None
    width: int
    height: int
    phase: str  # "stroke_stream" | "condition_b_fallback" | "condition_b" | "pen_up_final"
    project_id: str
    layer_id: str
    input_edit_revision: int
    emitted_edit_revision: int
    gpu_ms: float
    wall_ms: float
    peak_vram_bytes: int
    timing_method: str
    vae_kind: str  # "taesdxl" | "full" | "stub"
    unet_calls: int
    unet_batch_size: int
    prompt_cache_hit: bool
    skipped: bool = False
    skipped_reason: str | None = None
    used_fallback_to_b: bool = False
    fallback_reasons: tuple[str, ...] = ()
    stream_epoch: int = 0
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class StreamResetRecord:
    """Audit record captured whenever `reset_stream_state()` clears pipeline state."""

    epoch: int
    reason: str
    cleared_slots: int
    cleared_prompt_cache: bool
    timestamp_monotonic_ms: float


@lru_cache(maxsize=64)
def _build_stub_luts(
    steps_tag: str,
    vae_kind: str,
    seed: int,
    prompt_stripped: str,
    strength_key: str,
    strength: float,
) -> tuple[bytes, bytes, bytes]:
    """Build and cache 3-channel 256-byte LUTs for deterministic stub stylization."""
    sig = hashlib.sha256(
        f"{steps_tag}|{vae_kind}|{seed}|{prompt_stripped}|{strength_key}".encode("utf-8")
    ).digest()
    contrast = 1.18 if vae_kind == "full" else 1.12
    levels = 42 if vae_kind == "full" else 28
    step_size = 255.0 / float(levels - 1)
    luts: list[bytes] = []
    for ch in range(3):
        shift = ((sig[ch] / 255.0) - 0.5) * (18.0 if vae_kind == "full" else 14.0)
        table = bytearray(256)
        for v in range(256):
            stylized = (v - 127.5) * contrast + 127.5 + shift
            stylized = round(stylized / step_size) * step_size
            blended = v * (1.0 - strength) + stylized * strength
            table[v] = 0 if blended < 0 else (255 if blended > 255 else int(round(blended)))
        luts.append(bytes(table))
    return (luts[0], luts[1], luts[2])


def _stub_stylize_rgb(
    rgb_bytes: bytes,
    *,
    width: int,
    height: int,
    prompt: str,
    seed: int,
    strength: float,
    steps_tag: str,
    vae_kind: str,
    edit_revision: int,
) -> bytes:
    """Fast deterministic pure-stdlib RGB transform preserving thin strokes & erasers."""
    luts = _build_stub_luts(
        steps_tag,
        vae_kind,
        seed,
        prompt.strip(),
        f"{strength:.4f}",
        float(strength),
    )
    out = bytearray(len(rgb_bytes))
    out[0::3] = rgb_bytes[0::3].translate(luts[0])
    out[1::3] = rgb_bytes[1::3].translate(luts[1])
    out[2::3] = rgb_bytes[2::3].translate(luts[2])
    return bytes(out)


def _rgb_bytes_to_tensor(
    rgb_bytes: bytes,
    width: int,
    height: int,
    *,
    pipe: Any,
    torch_mod: Any,
    pil_image_mod: Any | None,
    device: Any,
    dtype: Any,
) -> Any:
    if pil_image_mod is not None and hasattr(pipe, "image_processor"):
        pil_img = pil_image_mod.frombytes("RGB", (width, height), rgb_bytes)
        tensor = pipe.image_processor.preprocess(pil_img)
        return _cast_tensor(tensor, device=device, dtype=dtype)
    if _NP is not None and hasattr(torch_mod, "from_numpy"):
        arr = (
            _NP.frombuffer(rgb_bytes, dtype=_NP.uint8)
            .reshape(height, width, 3)
            .astype(_NP.float32)
            / 127.5
            - 1.0
        )
        t = torch_mod.from_numpy(_NP.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)
        return _cast_tensor(t, device=device, dtype=dtype)
    # Lightweight fallback for unit-test FakeTensor / no-PIL environments
    scale_vals = [((b / 127.5) - 1.0) for b in rgb_bytes]
    t = torch_mod.tensor(scale_vals, device=device, dtype=dtype)
    if hasattr(t, "reshape"):
        return t.reshape(height, width, 3).permute(2, 0, 1).unsqueeze(0)
    return t


def _decoded_tensor_to_rgb_bytes(
    decoded: Any,
    pad_w: int,
    pad_h: int,
    target_w: int,
    target_h: int,
    *,
    pipe: Any,
) -> bytes:
    decoded_f32 = decoded.detach().float() if hasattr(decoded, "detach") else decoded
    if hasattr(pipe, "image_processor") and hasattr(pipe.image_processor, "postprocess"):
        out_pil = pipe.image_processor.postprocess(decoded_f32, output_type="pil")[0].convert("RGB")
        ow, oh = out_pil.size
        return crop_rgb(out_pil.tobytes(), ow, oh, target_w, target_h)
    if hasattr(decoded_f32, "to_rgb_bytes"):
        return crop_rgb(decoded_f32.to_rgb_bytes(), pad_w, pad_h, target_w, target_h)
    img = (decoded_f32 / 2.0 + 0.5).clamp(0.0, 1.0)
    img_u8 = (img[0].permute(1, 2, 0) * 255.0).round().cpu()
    if hasattr(img_u8, "tobytes"):
        raw = img_u8.tobytes()
    elif _NP is not None and hasattr(img_u8, "numpy"):
        raw = _NP.clip(_NP.rint(img_u8.numpy()), 0, 255).astype(_NP.uint8).tobytes()
    else:
        flat = img_u8.reshape(-1).tolist()
        raw = bytes(max(0, min(255, int(round(v)))) for v in flat)
    return crop_rgb(raw, pad_w, pad_h, target_w, target_h)


class SdxlStreamBatchEngine:
    """SDXL + LCM-LoRA StreamDiffusion-style denoised-batch engine (Condition C & B & pen-up).

    - Always supplies valid SDXL `added_cond_kwargs = {"text_embeds": ..., "time_ids": ...}`
      on `(device, bf16)` to every batched UNet call.
    - Caches prompt embeddings and `added_cond_kwargs` across consecutive frames of
      the same prompt/material.
    - Keeps `similarity_skip=False` by default, deduplicating strictly by
      `(project_id, layer_id, edit_revision, settings_version, prompt_key)`.
    - Resets internal pipeline latents cleanly on `reset_stream_state()` and
      automatically on project/layer/prompt/size switches (zero cross-layer or
      cross-project contamination).
    - Supports both live Diffusers CUDA execution (A100/H100) and zero-dependency
      CPU `stub` execution for deterministic unit & dry-run verification.
    """

    def __init__(
        self,
        config: SdxlStreamBatchConfig | None = None,
        *,
        pipe: Any | None = None,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        self._config = config or SdxlStreamBatchConfig()
        if self._config.cfg_type not in VALID_CFG_TYPES:
            raise ValueError(
                f"Unsupported cfg_type '{self._config.cfg_type}' (expected one of {VALID_CFG_TYPES})."
            )
        if not self._config.t_index_list:
            raise ValueError("t_index_list must contain at least 1 timestep index.")
        for i in range(len(self._config.t_index_list)):
            idx = self._config.t_index_list[i]
            if not (0 <= idx < self._config.total_lcm_timesteps):
                raise ValueError(
                    f"t_index_list entry {idx} out of range [0, {self._config.total_lcm_timesteps - 1}]."
                )
            if i > 0 and idx <= self._config.t_index_list[i - 1]:
                raise ValueError(
                    f"t_index_list must be strictly increasing, got {self._config.t_index_list}."
                )

        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe = pipe
        self._torch_dtype: Any | None = None
        self._tiny_vae_mgr: TinyVaePreviewManager | None = None
        self._tiny_vae_loaded = False
        self._active_vae = "full"
        self._added_cond_cache = SdxlAddedCondCache(
            maxsize=self._config.prompt_cache_maxsize,
            torch_module=torch_module,
        )
        self._prompt_cache = PromptEmbedCache(
            maxsize=self._config.prompt_cache_maxsize,
            torch_module=torch_module,
        )
        self._loaded = pipe is not None or self._config.backend == "stub"
        self._load_info: dict[str, Any] = {}
        self._lock = threading.RLock()

        # Stream Batch pipeline state (strictly cleared on reset_stream_state)
        self._stream_epoch = 0
        self._active_project_id: str | None = None
        self._active_layer_id: str | None = None
        self._active_prompt_key: str | None = None
        self._active_resolution: tuple[int, int] | None = None
        self._latent_queue: list[Any] = []  # length L - 1 tensors (1, 4, lh, lw)
        self._stub_queue: list[dict[str, Any]] = []  # length L - 1 dicts in stub mode
        self._slot_revisions: list[int] = []  # length L - 1 source edit_revisions
        self._slot_projects: list[str] = []
        self._slot_layers: list[str] = []
        self._slot_noises: list[Any] = []  # length L fixed-seed per-slot noises
        self._init_neg_channel_bias: Any | None = None
        self._last_accepted_dedup_key: tuple[Any, ...] | None = None
        self._last_accepted_edit_revision: int | None = None
        self._last_input_rgb: bytes | None = None
        self._last_output: StreamFrameOutput | None = None
        self._reset_history: list[StreamResetRecord] = []
        self._telemetry: dict[str, int] = {
            "frames_processed": 0,
            "frames_skipped_duplicate_revision": 0,
            "frames_skipped_stale_revision": 0,
            "frames_skipped_similarity": 0,
            "pen_up_final_count": 0,
            "fallback_to_condition_b_count": 0,
            "resets_count": 0,
        }

        # Cached LCM schedule constants for t_index_list
        self._lcm_sub_timesteps: list[int] = []
        self._lcm_timestep_tensor: Any | None = None
        self._lcm_sqrt_alpha: list[float] = []
        self._lcm_sqrt_one_minus_alpha: list[float] = []
        self._lcm_c_skip: list[float] = []
        self._lcm_c_out: list[float] = []

        if pipe is not None and self._config.backend == "diffusers":
            self._torch = _resolve_torch_module(torch_module)
            self._torch_dtype = _resolve_torch_dtype(self._torch, self._config.dtype)
            self._prepare_lcm_schedule(pipe)

    @property
    def config(self) -> SdxlStreamBatchConfig:
        return self._config

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def stream_epoch(self) -> int:
        return self._stream_epoch

    @property
    def reset_history(self) -> tuple[StreamResetRecord, ...]:
        return tuple(self._reset_history)

    @property
    def load_info(self) -> dict[str, Any]:
        return dict(self._load_info)

    def stream_telemetry(self) -> dict[str, int]:
        """Return counters for processed, skipped/coalesced, fallback, and pen-up frames."""
        with self._lock:
            out = dict(self._telemetry)
            out["coalesced_frames"] = (
                out["frames_skipped_duplicate_revision"]
                + out["frames_skipped_stale_revision"]
                + out["frames_skipped_similarity"]
            )
            return out

    def cache_stats(self) -> dict[str, Any]:
        return {
            "added_cond_cache": self._added_cond_cache.stats(),
            "prompt_cache": self._prompt_cache.stats(),
            "tiny_vae": self._tiny_vae_mgr.stats() if self._tiny_vae_mgr is not None else None,
            "stream_telemetry": self.stream_telemetry(),
        }

    def _import_gpu_deps(self) -> tuple[Any, Any, Any]:
        missing: list[str] = []
        torch_mod = self._torch
        diffusers_mod = self._diffusers
        pil_mod = self._pil_image
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("torch")
        if diffusers_mod is None:
            try:
                import diffusers as diffusers_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("diffusers")
        if pil_mod is None:
            try:
                from PIL import Image as pil_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("Pillow")
        if missing:
            raise EngineLoadError(
                f"Missing GPU inference dependencies: {', '.join(missing)}. "
                "Install PyTorch CUDA + experiments/requirements-gpu.txt on A100/H100, or use backend='stub'."
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _is_cuda_active(self) -> bool:
        if self._config.backend == "stub" or self._torch is None:
            return False
        cuda = getattr(self._torch, "cuda", None)
        return (
            str(self._config.device).startswith("cuda")
            and cuda is not None
            and callable(getattr(cuda, "is_available", None))
            and bool(cuda.is_available())
        )

    def _prepare_lcm_schedule(self, pipe: Any) -> None:
        """Precompute exact LCM boundary scaling & alpha tables for `t_index_list`."""
        torch_mod = self._torch
        assert torch_mod is not None
        scheduler = pipe.scheduler
        scheduler.set_timesteps(self._config.total_lcm_timesteps, device=self._config.device)
        timesteps = scheduler.timesteps
        alphas_cumprod = scheduler.alphas_cumprod
        timestep_scaling = float(
            getattr(getattr(scheduler, "config", None), "timestep_scaling", 10.0)
        )
        sigma_data = 0.5

        sub_t: list[int] = []
        sqrt_a: list[float] = []
        sqrt_1ma: list[float] = []
        c_skip: list[float] = []
        c_out: list[float] = []

        for idx in self._config.t_index_list:
            raw_t = timesteps[idx]
            t_int = int(raw_t.item()) if hasattr(raw_t, "item") else int(raw_t)
            sub_t.append(t_int)

            raw_a = alphas_cumprod[t_int]
            alpha_val = float(raw_a.item()) if hasattr(raw_a, "item") else float(raw_a)
            alpha_val = max(1e-6, min(1.0 - 1e-6, alpha_val))
            sqrt_a.append(math.sqrt(alpha_val))
            sqrt_1ma.append(math.sqrt(1.0 - alpha_val))

            scaled_t = float(t_int) * timestep_scaling
            denom = scaled_t * scaled_t + sigma_data * sigma_data
            c_skip.append((sigma_data * sigma_data) / denom)
            c_out.append(scaled_t / math.sqrt(denom))

        self._lcm_sub_timesteps = sub_t
        long_dtype = getattr(torch_mod, "long", getattr(torch_mod, "int64", "int64"))
        self._lcm_timestep_tensor = torch_mod.tensor(
            sub_t, device=self._config.device, dtype=long_dtype
        )
        self._lcm_sqrt_alpha = sqrt_a
        self._lcm_sqrt_one_minus_alpha = sqrt_1ma
        self._lcm_c_skip = c_skip
        self._lcm_c_out = c_out

    def load(self) -> dict[str, Any]:
        """Load SDXL + LCM-LoRA + optional TAESDXL (or initialize CPU stub)."""
        with self._lock:
            if self._config.backend == "stub":
                t0 = time.perf_counter()
                cold_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self._loaded = True
                self._load_info = {
                    "execution_mode": "dry_run",
                    "real_gpu_verified": False,
                    "disclaimer": (
                        "Simulated CPU stub output; NOT real SDXL / LCM-LoRA / StreamDiffusion "
                        "timing or image quality on NVIDIA A100/H100."
                    ),
                    "gpu": {
                        "available": False,
                        "device": "cpu-stub",
                        "device_name": "cpu-stub (no NVIDIA GPU)",
                        "gpu_policy_matched": None,
                        "total_memory_bytes": 0,
                    },
                    "cold_base_load_ms": cold_ms,
                    "cold_lcm_lora_load_ms": 0.0,
                    "cold_taesdxl_load_ms": 0.0,
                    "cold_total_load_ms": cold_ms,
                    "taesdxl_loaded": False,
                    "t_index_list": list(self._config.t_index_list),
                    "cfg_type": self._config.cfg_type,
                    "similarity_skip": self._config.similarity_skip,
                }
                return dict(self._load_info)

            torch_mod, diffusers_mod, pil_mod = self._import_gpu_deps()
            self._torch = torch_mod
            self._diffusers = diffusers_mod
            self._pil_image = pil_mod
            self._added_cond_cache = SdxlAddedCondCache(
                maxsize=self._config.prompt_cache_maxsize,
                torch_module=torch_mod,
            )
            self._prompt_cache = PromptEmbedCache(
                maxsize=self._config.prompt_cache_maxsize,
                torch_module=torch_mod,
            )

            if self._config.device != "cuda":
                raise GpuPolicyError(
                    f"Diffusers SdxlStreamBatchEngine requires device='cuda' on NVIDIA A100/H100, "
                    f"got '{self._config.device}'. Use backend='stub' on CPU."
                )
            if not torch_mod.cuda.is_available():
                raise GpuPolicyError(
                    "CUDA is not available. AssetInk Diffusers stream engine requires NVIDIA A100/H100."
                )

            device_name = str(torch_mod.cuda.get_device_name(0))
            matched = check_allowed_gpu_name(device_name)
            props = torch_mod.cuda.get_device_properties(0)
            total_mem = int(getattr(props, "total_memory", 0))

            cuda_backend = getattr(getattr(torch_mod, "backends", None), "cuda", None)
            tf32_enabled = False
            if cuda_backend is not None and hasattr(cuda_backend, "matmul"):
                cuda_backend.matmul.allow_tf32 = True
                tf32_enabled = True

            torch_dtype = _resolve_torch_dtype(torch_mod, self._config.dtype)
            self._torch_dtype = torch_dtype

            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

            t_base0 = time.perf_counter()
            try:
                if self._pipe is None:
                    load_kwargs: dict[str, Any] = {
                        "torch_dtype": torch_dtype,
                        "use_safetensors": True,
                        "local_files_only": self._config.local_files_only,
                        "add_watermarker": False,
                    }
                    if self._config.model_revision:
                        load_kwargs["revision"] = self._config.model_revision
                    if self._config.variant and self._config.variant.lower() != "none":
                        load_kwargs["variant"] = self._config.variant
                    pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained(
                        self._config.model_id, **load_kwargs
                    )
                    pipe.scheduler = diffusers_mod.LCMScheduler.from_config(pipe.scheduler.config)
                    pipe = pipe.to(device="cuda", dtype=torch_dtype)
                    if hasattr(pipe, "set_progress_bar_config"):
                        pipe.set_progress_bar_config(disable=True)
                    self._pipe = pipe
                torch_mod.cuda.synchronize(0)
            except BaseException as exc:
                if self._is_oom(torch_mod, exc):
                    torch_mod.cuda.empty_cache()
                    raise GpuOutOfMemoryError(f"CUDA OOM loading SDXL base: {exc}") from exc
                raise EngineLoadError(f"Failed to load SDXL base: {exc}") from exc
            cold_base_ms = round((time.perf_counter() - t_base0) * 1000.0, 3)

            t_lora0 = time.perf_counter()
            try:
                assert self._pipe is not None
                if hasattr(self._pipe, "load_lora_weights") and self._config.lcm_lora_repo:
                    lora_kwargs: dict[str, Any] = {
                        "adapter_name": "lcm",
                        "local_files_only": self._config.local_files_only,
                    }
                    if self._config.local_files_only:
                        lora_kwargs["weight_name"] = "pytorch_lora_weights.safetensors"
                    if self._config.lcm_lora_revision:
                        lora_kwargs["revision"] = self._config.lcm_lora_revision
                    self._pipe.load_lora_weights(self._config.lcm_lora_repo, **lora_kwargs)
                    if hasattr(self._pipe, "enable_lora"):
                        self._pipe.enable_lora()
                    if hasattr(self._pipe, "set_adapters"):
                        self._pipe.set_adapters(["lcm"], adapter_weights=[1.0])
                    # Cast newly added LoRA weights cleanly to active device & bf16 dtype
                    self._pipe = self._pipe.to(device="cuda", dtype=torch_dtype)
                torch_mod.cuda.synchronize(0)
            except BaseException as exc:
                if self._is_oom(torch_mod, exc):
                    torch_mod.cuda.empty_cache()
                    raise GpuOutOfMemoryError(f"CUDA OOM loading LCM-LoRA: {exc}") from exc
                raise EngineLoadError(f"Failed to load LCM-LoRA: {exc}") from exc
            cold_lora_ms = round((time.perf_counter() - t_lora0) * 1000.0, 3)

            cold_tae_ms = 0.0
            self._tiny_vae_loaded = False
            self._tiny_vae_mgr = None
            if (
                self._config.use_taesdxl
                and hasattr(diffusers_mod, "AutoencoderTiny")
                and hasattr(self._pipe, "vae")
            ):
                try:
                    mgr = TinyVaePreviewManager(
                        taesdxl_repo=self._config.taesdxl_repo,
                        local_files_only=self._config.local_files_only,
                        torch_module=torch_mod,
                        diffusers_module=diffusers_mod,
                    )
                    cold_tae_ms = mgr.load_tiny_vae(
                        self._pipe, device="cuda", torch_dtype=torch_dtype
                    )
                    self._tiny_vae_mgr = mgr
                    self._tiny_vae_loaded = True
                except Exception:
                    self._tiny_vae_mgr = None
                    self._tiny_vae_loaded = False

            self._prepare_lcm_schedule(self._pipe)
            cold_peak_vram = int(torch_mod.cuda.max_memory_allocated(0))
            self._loaded = True
            self._load_info = {
                "execution_mode": "gpu_diffusers",
                "real_gpu_verified": True,
                "disclaimer": None,
                "gpu": {
                    "available": True,
                    "device": "cuda:0",
                    "device_name": device_name,
                    "gpu_policy_matched": matched,
                    "total_memory_bytes": total_mem,
                },
                "tf32_enabled": tf32_enabled,
                "dtype": self._config.dtype,
                "cold_base_load_ms": cold_base_ms,
                "cold_lcm_lora_load_ms": cold_lora_ms,
                "cold_taesdxl_load_ms": cold_tae_ms,
                "cold_total_load_ms": round(cold_base_ms + cold_lora_ms + cold_tae_ms, 3),
                "cold_peak_vram_bytes": cold_peak_vram,
                "taesdxl_loaded": self._tiny_vae_loaded,
                "t_index_list": list(self._config.t_index_list),
                "lcm_sub_timesteps": list(self._lcm_sub_timesteps),
                "cfg_type": self._config.cfg_type,
                "similarity_skip": self._config.similarity_skip,
            }
            return dict(self._load_info)

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
    ) -> StreamResetRecord:
        """Clear all pipelined stream latents and frame tracking (0 cross-context bleed).

        MUST be called on project switch (#93), layer switch, prompt change, stop,
        disconnect, or manual finish; also invoked automatically inside
        `process_frame()` whenever project, layer, prompt, or resolution changes.
        """
        with self._lock:
            cleared_slots = max(len(self._latent_queue), len(self._stub_queue))
            self._latent_queue.clear()
            self._stub_queue.clear()
            self._slot_revisions.clear()
            self._slot_projects.clear()
            self._slot_layers.clear()
            self._slot_noises.clear()
            self._init_neg_channel_bias = None
            self._last_accepted_dedup_key = None
            self._last_accepted_edit_revision = None
            self._last_input_rgb = None
            self._last_output = None
            self._active_project_id = None
            self._active_layer_id = None
            self._active_prompt_key = None
            self._active_resolution = None
            if clear_prompt_cache:
                self._added_cond_cache.clear()
                self._prompt_cache.clear()
            self._stream_epoch += 1
            self._telemetry["resets_count"] += 1
            rec = StreamResetRecord(
                epoch=self._stream_epoch,
                reason=str(reason),
                cleared_slots=cleared_slots,
                cleared_prompt_cache=bool(clear_prompt_cache),
                timestamp_monotonic_ms=round(time.perf_counter() * 1000.0, 3),
            )
            self._reset_history.append(rec)
            return rec

    def _use_preview_vae(self) -> str:
        if self._config.backend == "stub":
            self._active_vae = "stub"
            return "stub"
        assert self._pipe is not None
        if self._tiny_vae_loaded and self._tiny_vae_mgr is not None:
            self._tiny_vae_mgr.use_preview_vae(
                self._pipe, device=self._config.device, torch_dtype=self._torch_dtype
            )
            self._active_vae = "taesdxl"
            return "taesdxl"
        self._active_vae = "full"
        return "full"

    def _use_full_vae(self) -> str:
        if self._config.backend == "stub":
            self._active_vae = "full"
            return "full"
        assert self._pipe is not None
        if self._tiny_vae_loaded and self._tiny_vae_mgr is not None:
            self._tiny_vae_mgr.use_finish_vae(self._pipe)
        self._active_vae = "full"
        return "full"

    @staticmethod
    def _prompt_signature(frame: StreamFrameInput) -> str:
        return hashlib.sha256(
            f"{frame.prompt.strip()}|{frame.negative_prompt.strip()}".encode("utf-8")
        ).hexdigest()[:16]

    def _encode_rgb(
        self,
        padded_rgb: bytes,
        pad_w: int,
        pad_h: int,
        *,
        seed: int,
    ) -> Any:
        assert self._pipe is not None and self._torch is not None
        torch_mod = self._torch
        vae = self._pipe.vae
        vae_dtype = getattr(vae, "dtype", self._torch_dtype)
        unet_dtype = self._torch_dtype or getattr(self._pipe.unet, "dtype", vae_dtype)
        img_tensor = _rgb_bytes_to_tensor(
            padded_rgb,
            pad_w,
            pad_h,
            pipe=self._pipe,
            torch_mod=torch_mod,
            pil_image_mod=self._pil_image,
            device=self._config.device,
            dtype=vae_dtype,
        )
        gen = torch_mod.Generator(device=self._config.device).manual_seed(seed)
        enc_out = vae.encode(img_tensor)
        if hasattr(enc_out, "latent_dist"):
            raw = enc_out.latent_dist.sample(generator=gen)
        elif hasattr(enc_out, "latents"):
            raw = enc_out.latents
        else:
            raw = enc_out[0]
        scaling = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.13025))
        shift = float(getattr(getattr(vae, "config", None), "shift_factor", None) or 0.0)
        return _cast_tensor(
            (raw - shift) * scaling, device=self._config.device, dtype=unet_dtype
        )

    def _decode_latent(
        self,
        latent: Any,
        pad_w: int,
        pad_h: int,
        target_w: int,
        target_h: int,
    ) -> bytes:
        assert self._pipe is not None
        vae = self._pipe.vae
        vae_dtype = getattr(vae, "dtype", self._torch_dtype)
        scaling = float(getattr(getattr(vae, "config", None), "scaling_factor", 0.13025))
        shift = float(getattr(getattr(vae, "config", None), "shift_factor", None) or 0.0)
        dec_in = _cast_tensor(
            (latent / scaling) + shift, device=self._config.device, dtype=vae_dtype
        )
        dec_out = vae.decode(dec_in, return_dict=False)
        if isinstance(dec_out, tuple):
            decoded = dec_out[0]
        elif hasattr(dec_out, "sample"):
            decoded = dec_out.sample
        else:
            decoded = dec_out
        return _decoded_tensor_to_rgb_bytes(
            decoded, pad_w, pad_h, target_w, target_h, pipe=self._pipe
        )

    def _ensure_slot_noises(self, latent_shape: tuple[int, ...], *, seed: int) -> None:
        assert self._torch is not None
        num_slots = len(self._config.t_index_list)
        if (
            len(self._slot_noises) == num_slots
            and getattr(self._slot_noises[0], "shape", None) == latent_shape
        ):
            return
        torch_mod = self._torch
        gen = torch_mod.Generator(device=self._config.device).manual_seed(seed)
        self._slot_noises = [
            torch_mod.randn(
                latent_shape,
                generator=gen,
                device=self._config.device,
                dtype=self._torch_dtype,
            )
            for _ in range(num_slots)
        ]

    def _step_lcm_slot(
        self,
        x_t: Any,
        eps_pred: Any,
        slot_idx: int,
    ) -> Any:
        """Compute boundary-scaled LCM denoised `x_0` for a single pipeline slot in fp32."""
        sqrt_a = self._lcm_sqrt_alpha[slot_idx]
        sqrt_1ma = self._lcm_sqrt_one_minus_alpha[slot_idx]
        c_skip = self._lcm_c_skip[slot_idx]
        c_out = self._lcm_c_out[slot_idx]
        x_f = x_t.float() if hasattr(x_t, "float") else x_t
        e_f = eps_pred.float() if hasattr(eps_pred, "float") else eps_pred
        pred_x0 = (x_f - sqrt_1ma * e_f) / sqrt_a
        denoised = c_out * pred_x0 + c_skip * x_f
        return _cast_tensor(denoised, device=self._config.device, dtype=self._torch_dtype)

    def _run_condition_b_single(
        self,
        frame: StreamFrameInput,
        *,
        phase: str,
        num_steps: int,
        guidance_scale: float,
        use_full_vae: bool,
        fallback_reasons: tuple[str, ...] = (),
        warnings: tuple[str, ...] = (),
    ) -> StreamFrameOutput:
        """Run standard SDXL + LCM-LoRA preview (Condition B, fallback, or `pen_up_final`)."""
        wall_t0 = time.perf_counter()
        if self._config.backend == "stub":
            vae_kind = "full" if use_full_vae else "taesdxl"
            out_rgb = _stub_stylize_rgb(
                frame.rgb_bytes,
                width=frame.width,
                height=frame.height,
                prompt=frame.prompt,
                seed=frame.seed,
                strength=frame.strength,
                steps_tag=f"{phase}_s{num_steps}",
                vae_kind=vae_kind,
                edit_revision=frame.edit_revision,
            )
            elapsed_ms = round((time.perf_counter() - wall_t0) * 1000.0, 3)
            return StreamFrameOutput(
                rgb_bytes=out_rgb,
                width=frame.width,
                height=frame.height,
                phase=phase,
                project_id=frame.project_id,
                layer_id=frame.layer_id,
                input_edit_revision=frame.edit_revision,
                emitted_edit_revision=frame.edit_revision,
                gpu_ms=elapsed_ms,
                wall_ms=elapsed_ms,
                peak_vram_bytes=0,
                timing_method="perf_counter_stub",
                vae_kind=vae_kind,
                unet_calls=max(1, int(num_steps * frame.strength)),
                unet_batch_size=2 if guidance_scale > 1.0 else 1,
                prompt_cache_hit=False,
                used_fallback_to_b=bool(fallback_reasons),
                fallback_reasons=fallback_reasons,
                stream_epoch=self._stream_epoch,
                warnings=warnings,
            )

        assert self._pipe is not None and self._torch is not None
        torch_mod = self._torch
        pipe = self._pipe
        vae_kind = self._use_full_vae() if use_full_vae else self._use_preview_vae()
        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(
            frame.rgb_bytes, frame.width, frame.height, 8
        )

        # Multi-material path on pen_up_final or Condition B fallback -> Latent-Space MultiDiffusion!
        if frame.latent_regions and (len(frame.latent_regions) > 1 or frame.has_material_masks):
            md_res = run_latent_multidiffusion_img2img(
                pipe,
                rgb_bytes=frame.rgb_bytes,
                width=frame.width,
                height=frame.height,
                regions=frame.latent_regions,
                global_prompt=frame.prompt,
                negative_prompt=frame.negative_prompt,
                strength=frame.strength,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                seed=frame.seed,
                device=self._config.device,
                torch_dtype=self._torch_dtype,
                torch_module=torch_mod,
                pil_image_module=self._pil_image,
            )
            return StreamFrameOutput(
                rgb_bytes=md_res.rgb_bytes,
                width=frame.width,
                height=frame.height,
                phase=phase,
                project_id=frame.project_id,
                layer_id=frame.layer_id,
                input_edit_revision=frame.edit_revision,
                emitted_edit_revision=frame.edit_revision,
                gpu_ms=md_res.gpu_ms,
                wall_ms=md_res.wall_ms,
                peak_vram_bytes=md_res.peak_vram_allocated_bytes,
                timing_method=md_res.timing_method,
                vae_kind=vae_kind,
                unet_calls=md_res.unet_forward_count,
                unet_batch_size=2 if guidance_scale > 1.0 else 1,
                prompt_cache_hit=False,
                used_fallback_to_b=bool(fallback_reasons),
                fallback_reasons=fallback_reasons,
                stream_epoch=self._stream_epoch,
                warnings=warnings,
            )

        is_cuda = self._is_cuda_active()
        do_cfg = float(guidance_scale) > 1.0
        neg_text = frame.negative_prompt.strip() if do_cfg else None

        before_hits = self._prompt_cache.stats()["hits"]
        embeds = self._prompt_cache.get_or_encode(
            pipe,
            prompt=frame.prompt.strip(),
            negative_prompt=neg_text,
            guidance_scale=guidance_scale,
            do_cfg=do_cfg,
            model_id=self._config.model_id,
            device=self._config.device,
            dtype=self._config.dtype,
            torch_dtype=self._torch_dtype,
        )
        cache_hit = self._prompt_cache.stats()["hits"] > before_hits

        if is_cuda:
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)
            ev_start = torch_mod.cuda.Event(enable_timing=True)
            ev_end = torch_mod.cuda.Event(enable_timing=True)
            ev_start.record()
        else:
            ev_start = ev_end = None

        gen = torch_mod.Generator(device=self._config.device).manual_seed(frame.seed)
        if self._pil_image is not None:
            img_arg: Any = self._pil_image.frombytes("RGB", (pad_w, pad_h), padded_rgb)
        else:
            img_arg = _rgb_bytes_to_tensor(
                padded_rgb,
                pad_w,
                pad_h,
                pipe=pipe,
                torch_mod=torch_mod,
                pil_image_mod=None,
                device=self._config.device,
                dtype=self._torch_dtype,
            )

        call_kwargs: dict[str, Any] = {
            "image": img_arg,
            "strength": frame.strength,
            "num_inference_steps": num_steps,
            "guidance_scale": guidance_scale,
            "generator": gen,
        }
        call_kwargs.update(
            prompt_kwargs_for_pipe(
                embeds,
                prompt=frame.prompt.strip(),
                negative_prompt=neg_text,
                do_cfg=do_cfg,
            )
        )
        # Ensure pipe scheduler is reset cleanly for standard Diffusers call
        pipe.scheduler.set_timesteps(num_steps, device=self._config.device)

        inf_ctx = (
            torch_mod.inference_mode()
            if callable(getattr(torch_mod, "inference_mode", None))
            else nullcontext()
        )
        try:
            with inf_ctx:
                res = pipe(**call_kwargs)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if is_cuda:
                    torch_mod.cuda.empty_cache()
                raise GpuOutOfMemoryError(f"CUDA OOM during {phase}: {exc}") from exc
            raise EngineRuntimeError(f"Diffusers inference failed during {phase}: {exc}") from exc

        if ev_end is not None and ev_start is not None:
            ev_end.record()
            torch_mod.cuda.synchronize(0)
            gpu_ms = round(float(ev_start.elapsed_time(ev_end)), 3)
            peak_vram = int(torch_mod.cuda.max_memory_allocated(0))
            timing_method = "cuda_event"
        else:
            gpu_ms = round((time.perf_counter() - wall_t0) * 1000.0, 3)
            peak_vram = 0
            timing_method = "perf_counter_cpu"

        out_img = res.images[0]
        if hasattr(out_img, "convert"):
            out_rgb_pil = out_img.convert("RGB")
            ow, oh = out_rgb_pil.size
            cropped = crop_rgb(out_rgb_pil.tobytes(), ow, oh, frame.width, frame.height)
        elif isinstance(out_img, (bytes, bytearray)):
            cropped = crop_rgb(bytes(out_img), pad_w, pad_h, frame.width, frame.height)
        else:
            cropped = _decoded_tensor_to_rgb_bytes(
                out_img, pad_w, pad_h, frame.width, frame.height, pipe=pipe
            )

        wall_ms = round((time.perf_counter() - wall_t0) * 1000.0, 3)
        eff_steps = max(1, int(num_steps * frame.strength))
        return StreamFrameOutput(
            rgb_bytes=cropped,
            width=frame.width,
            height=frame.height,
            phase=phase,
            project_id=frame.project_id,
            layer_id=frame.layer_id,
            input_edit_revision=frame.edit_revision,
            emitted_edit_revision=frame.edit_revision,
            gpu_ms=gpu_ms,
            wall_ms=wall_ms,
            peak_vram_bytes=peak_vram,
            timing_method=timing_method,
            vae_kind=vae_kind,
            unet_calls=eff_steps,
            unet_batch_size=2 if do_cfg else 1,
            prompt_cache_hit=cache_hit,
            used_fallback_to_b=bool(fallback_reasons),
            fallback_reasons=fallback_reasons,
            stream_epoch=self._stream_epoch,
            warnings=warnings,
        )

    def run_condition_b_frame(self, frame: StreamFrameInput) -> StreamFrameOutput:
        """Execute one Condition B (low-latency Diffusers SDXL + LCM-LoRA + TAESDXL) frame."""
        with self._lock:
            if not self._loaded:
                raise EngineRuntimeError("SdxlStreamBatchEngine.load() must be called first.")
            return self._run_condition_b_single(
                frame,
                phase="condition_b",
                num_steps=self._config.condition_b_steps,
                guidance_scale=self._config.condition_b_guidance_scale,
                use_full_vae=False,
            )

    def process_frame(self, frame: StreamFrameInput) -> StreamFrameOutput:
        """Process one active-stroke frame through Condition C Stream Batch denoiser.

        Guarantees:
        - Auto-resets stream state on project/layer/prompt/resolution switch.
        - Deduplicates unchanged inputs strictly by `edit_revision` + `settings_version`.
        - Never skips thin strokes or erasers when `similarity_skip=False` (default).
        - Falls back cleanly to Condition B if unsupported conditioning is active.
        - Passes exact SDXL `added_cond_kwargs = {"text_embeds": ..., "time_ids": ...}`
          on `(device, bf16)` to every batched UNet forward call.
        """
        with self._lock:
            if not self._loaded:
                raise EngineRuntimeError("SdxlStreamBatchEngine.load() must be called first.")

            prompt_key = self._prompt_signature(frame)
            resolution = (frame.width, frame.height)

            # 1. Context-switch auto-reset (0 cross-project / cross-layer contamination!)
            if self._active_project_id is not None and (
                frame.project_id != self._active_project_id
                or frame.layer_id != self._active_layer_id
                or prompt_key != self._active_prompt_key
                or resolution != self._active_resolution
            ):
                project_changed = frame.project_id != self._active_project_id
                self.reset_stream_state(
                    reason=(
                        "project_switch"
                        if project_changed
                        else (
                            "layer_switch"
                            if frame.layer_id != self._active_layer_id
                            else (
                                "prompt_change"
                                if prompt_key != self._active_prompt_key
                                else "resolution_change"
                            )
                        )
                    ),
                    clear_prompt_cache=project_changed,
                )

            # 2. Conditioning compatibility matrix check (Condition C -> B fallback)
            cond_req = StreamConditioningRequest(
                material_count=frame.material_count,
                has_material_masks=frame.has_material_masks,
                has_global_reference_image=frame.has_global_reference_image,
                has_per_material_reference_image=frame.has_per_material_reference_image,
                has_negative_prompt=bool(frame.negative_prompt.strip()),
                guidance_scale=self._config.guidance_scale,
                cfg_type=self._config.cfg_type,
                has_region_mask=frame.has_region_mask,
                has_controlnet=frame.has_controlnet,
                stream_engine_available=True,
            )
            support = check_stream_conditioning_support(cond_req)
            if not support.supported_in_condition_c:
                # Clear stale stream queue before falling back to Condition B
                if self._latent_queue or self._stub_queue:
                    self.reset_stream_state(reason="fallback_to_condition_b")
                self._telemetry["fallback_to_condition_b_count"] += 1
                self._telemetry["frames_processed"] += 1
                return self._run_condition_b_single(
                    frame,
                    phase="condition_b_fallback",
                    num_steps=self._config.condition_b_steps,
                    guidance_scale=self._config.condition_b_guidance_scale,
                    use_full_vae=False,
                    fallback_reasons=support.unsupported_reasons,
                    warnings=support.warnings,
                )

            # 3. Strict edit_revision deduplication (never skips changed edits or final commit frames!)
            dedup_key = (
                frame.project_id,
                frame.layer_id,
                frame.edit_revision,
                frame.settings_version,
                prompt_key,
                resolution,
            )
            if (
                not frame.is_pen_up
                and dedup_key == self._last_accepted_dedup_key
                and self._last_output is not None
            ):
                self._telemetry["frames_skipped_duplicate_revision"] += 1
                return StreamFrameOutput(
                    rgb_bytes=self._last_output.rgb_bytes,
                    width=frame.width,
                    height=frame.height,
                    phase="stroke_stream",
                    project_id=frame.project_id,
                    layer_id=frame.layer_id,
                    input_edit_revision=frame.edit_revision,
                    emitted_edit_revision=self._last_output.emitted_edit_revision,
                    gpu_ms=0.0,
                    wall_ms=0.0,
                    peak_vram_bytes=0,
                    timing_method="dedup_skip",
                    vae_kind=self._active_vae,
                    unet_calls=0,
                    unet_batch_size=0,
                    prompt_cache_hit=True,
                    skipped=True,
                    skipped_reason="duplicate_edit_revision",
                    stream_epoch=self._stream_epoch,
                    warnings=support.warnings,
                )

            if (
                not frame.is_pen_up
                and self._last_accepted_edit_revision is not None
                and frame.edit_revision < self._last_accepted_edit_revision
                and self._last_output is not None
            ):
                self._telemetry["frames_skipped_stale_revision"] += 1
                return StreamFrameOutput(
                    rgb_bytes=self._last_output.rgb_bytes,
                    width=frame.width,
                    height=frame.height,
                    phase="stroke_stream",
                    project_id=frame.project_id,
                    layer_id=frame.layer_id,
                    input_edit_revision=frame.edit_revision,
                    emitted_edit_revision=self._last_output.emitted_edit_revision,
                    gpu_ms=0.0,
                    wall_ms=0.0,
                    peak_vram_bytes=0,
                    timing_method="stale_skip",
                    vae_kind=self._active_vae,
                    unet_calls=0,
                    unet_batch_size=0,
                    prompt_cache_hit=True,
                    skipped=True,
                    skipped_reason="stale_edit_revision",
                    stream_epoch=self._stream_epoch,
                    warnings=support.warnings,
                )

            # 4. Optional similarity skip (DISABLED by default per Issue #108; never drops pen_up!)
            if (
                not frame.is_pen_up
                and self._config.similarity_skip
                and self._last_input_rgb is not None
                and len(self._last_input_rgb) == len(frame.rgb_bytes)
                and self._last_output is not None
            ):
                sim = cosine_similarity_rgb(self._last_input_rgb, frame.rgb_bytes)
                if sim >= self._config.similarity_threshold:
                    self._telemetry["frames_skipped_similarity"] += 1
                    return StreamFrameOutput(
                        rgb_bytes=self._last_output.rgb_bytes,
                        width=frame.width,
                        height=frame.height,
                        phase="stroke_stream",
                        project_id=frame.project_id,
                        layer_id=frame.layer_id,
                        input_edit_revision=frame.edit_revision,
                        emitted_edit_revision=self._last_output.emitted_edit_revision,
                        gpu_ms=0.0,
                        wall_ms=0.0,
                        peak_vram_bytes=0,
                        timing_method="similarity_skip",
                        vae_kind=self._active_vae,
                        unet_calls=0,
                        unet_batch_size=0,
                        prompt_cache_hit=True,
                        skipped=True,
                        skipped_reason=f"similarity_skip:{sim:.6f}>={self._config.similarity_threshold}",
                        stream_epoch=self._stream_epoch,
                        warnings=support.warnings,
                    )

            self._active_project_id = frame.project_id
            self._active_layer_id = frame.layer_id
            self._active_prompt_key = prompt_key
            self._active_resolution = resolution
            self._last_accepted_dedup_key = dedup_key
            self._last_accepted_edit_revision = frame.edit_revision
            self._last_input_rgb = frame.rgb_bytes if self._config.similarity_skip else None
            self._telemetry["frames_processed"] += 1

            if self._config.backend == "stub":
                out = self._process_frame_stub(frame, warnings=support.warnings)
                self._last_output = out
                return out

            out = self._process_frame_diffusers(frame, warnings=support.warnings)
            self._last_output = out
            return out

    def _process_frame_stub(
        self,
        frame: StreamFrameInput,
        *,
        warnings: tuple[str, ...],
    ) -> StreamFrameOutput:
        """Pure-stdlib Stream Batch pipeline queue simulation for CPU dry-run & tests."""
        t0 = time.perf_counter()
        depth = len(self._config.t_index_list)
        first_call = len(self._stub_queue) == 0

        if depth == 1:
            emitted_entry = {
                "rgb": frame.rgb_bytes,
                "edit_revision": frame.edit_revision,
                "project_id": frame.project_id,
                "layer_id": frame.layer_id,
            }
        else:
            if first_call:
                for _ in range(depth - 1):
                    self._stub_queue.append(
                        {
                            "rgb": frame.rgb_bytes,
                            "edit_revision": frame.edit_revision,
                            "project_id": frame.project_id,
                            "layer_id": frame.layer_id,
                        }
                    )
            emitted_entry = self._stub_queue.pop()
            self._stub_queue.insert(
                0,
                {
                    "rgb": frame.rgb_bytes,
                    "edit_revision": frame.edit_revision,
                    "project_id": frame.project_id,
                    "layer_id": frame.layer_id,
                },
            )

        out_rgb = _stub_stylize_rgb(
            emitted_entry["rgb"],
            width=frame.width,
            height=frame.height,
            prompt=frame.prompt,
            seed=frame.seed,
            strength=frame.strength,
            steps_tag=f"stream_L{depth}_{self._config.cfg_type}",
            vae_kind="taesdxl",
            edit_revision=emitted_entry["edit_revision"],
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        do_full_cfg = (
            self._config.cfg_type == "full" and self._config.guidance_scale > 1.0
        )
        return StreamFrameOutput(
            rgb_bytes=out_rgb,
            width=frame.width,
            height=frame.height,
            phase="stroke_stream",
            project_id=emitted_entry["project_id"],
            layer_id=emitted_entry["layer_id"],
            input_edit_revision=frame.edit_revision,
            emitted_edit_revision=int(emitted_entry["edit_revision"]),
            gpu_ms=elapsed_ms,
            wall_ms=elapsed_ms,
            peak_vram_bytes=0,
            timing_method="perf_counter_stub",
            vae_kind="taesdxl",
            unet_calls=1,
            unet_batch_size=(2 * depth) if do_full_cfg else depth,
            prompt_cache_hit=not first_call,
            stream_epoch=self._stream_epoch,
            warnings=warnings,
        )

    def _process_frame_diffusers(
        self,
        frame: StreamFrameInput,
        *,
        warnings: tuple[str, ...],
    ) -> StreamFrameOutput:
        """Real batched multi-timestep SDXL + LCM-LoRA StreamDiffusion forward pass."""
        assert self._pipe is not None and self._torch is not None
        torch_mod = self._torch
        pipe = self._pipe
        wall_t0 = time.perf_counter()

        vae_kind = self._use_preview_vae()
        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(
            frame.rgb_bytes, frame.width, frame.height, 8
        )
        depth = len(self._config.t_index_list)

        before_hits = self._added_cond_cache.stats()["hits"]
        cond = self._added_cond_cache.get_or_build(
            pipe,
            prompt=frame.prompt,
            negative_prompt=frame.negative_prompt,
            original_size=(pad_h, pad_w),
            crops_coords_top_left=(0, 0),
            target_size=(pad_h, pad_w),
            batch_size=depth,
            guidance_scale=self._config.guidance_scale,
            cfg_type=self._config.cfg_type,
            model_id=self._config.model_id,
            device=self._config.device,
            dtype=self._config.dtype,
            torch_dtype=self._torch_dtype,
        )
        cache_hit = self._added_cond_cache.stats()["hits"] > before_hits

        is_cuda = self._is_cuda_active()
        if is_cuda:
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)
            ev_start = torch_mod.cuda.Event(enable_timing=True)
            ev_end = torch_mod.cuda.Event(enable_timing=True)
            ev_start.record()
        else:
            ev_start = ev_end = None

        no_grad_ctx = (
            torch_mod.no_grad()
            if callable(getattr(torch_mod, "no_grad", None))
            else (
                torch_mod.inference_mode()
                if callable(getattr(torch_mod, "inference_mode", None))
                else nullcontext()
            )
        )
        unet_calls = 0

        try:
            with no_grad_ctx:
                # 1. Encode incoming frame ONCE via fast preview VAE (TAESDXL when loaded)
                z_init = self._encode_rgb(padded_rgb, pad_w, pad_h, seed=frame.seed)
                self._ensure_slot_noises(tuple(z_init.shape), seed=frame.seed)

                # 2. Construct entry noisy latent at t_0
                x_t0 = _cast_tensor(
                    self._lcm_sqrt_alpha[0] * z_init
                    + self._lcm_sqrt_one_minus_alpha[0] * self._slot_noises[0],
                    device=self._config.device,
                    dtype=self._torch_dtype,
                )

                # 3. Prime trailing pipeline slots if queue is empty (post-init or post-reset)
                if depth > 1 and len(self._latent_queue) != depth - 1:
                    self._latent_queue = [
                        _cast_tensor(
                            self._lcm_sqrt_alpha[k] * z_init
                            + self._lcm_sqrt_one_minus_alpha[k] * self._slot_noises[k],
                            device=self._config.device,
                            dtype=self._torch_dtype,
                        )
                        for k in range(1, depth)
                    ]
                    self._slot_revisions = [frame.edit_revision] * (depth - 1)
                    self._slot_projects = [frame.project_id] * (depth - 1)
                    self._slot_layers = [frame.layer_id] * (depth - 1)

                # 4. Assemble multi-timestep Stream Batch [x^{(n)}_{t_0}, x^{(n-1)}_{t_1}, ..., x^{(n-L+1)}_{t_{L-1}}]
                batch_slots = [x_t0, *self._latent_queue]
                slot_revs = [frame.edit_revision, *self._slot_revisions]
                slot_projs = [frame.project_id, *self._slot_projects]
                slot_layers = [frame.layer_id, *self._slot_layers]

                x_batch = (
                    batch_slots[0]
                    if depth == 1
                    else torch_mod.cat(batch_slots, dim=0)
                )
                x_batch = _cast_tensor(
                    x_batch, device=self._config.device, dtype=self._torch_dtype
                )

                # Optional one-time image-independent negative prompt bias for RCFG initialize
                if (
                    self._config.cfg_type == "initialize"
                    and self._config.guidance_scale > 1.0
                    and self._init_neg_channel_bias is None
                    and cond.single_neg_prompt_embeds is not None
                    and cond.single_neg_added_cond_kwargs is not None
                ):
                    t0_only = self._lcm_timestep_tensor[:1]
                    neg_pred = pipe.unet(
                        self._slot_noises[0],
                        t0_only,
                        encoder_hidden_states=cond.single_neg_prompt_embeds,
                        added_cond_kwargs=cond.single_neg_added_cond_kwargs,
                        return_dict=False,
                    )[0]
                    unet_calls += 1
                    delta = neg_pred - self._slot_noises[0]
                    if hasattr(delta, "mean"):
                        try:
                            self._init_neg_channel_bias = delta.mean(
                                dim=(2, 3), keepdim=True
                            )
                        except TypeError:
                            self._init_neg_channel_bias = delta
                    else:
                        self._init_neg_channel_bias = delta

                # 5. ONE batched SDXL UNet call with explicit added_cond_kwargs!
                if cond.do_cfg:
                    latent_in = torch_mod.cat([x_batch, x_batch], dim=0)
                    t_in = torch_mod.cat(
                        [self._lcm_timestep_tensor, self._lcm_timestep_tensor], dim=0
                    )
                    unet_batch_size = 2 * depth
                else:
                    latent_in = x_batch
                    t_in = self._lcm_timestep_tensor
                    unet_batch_size = depth

                model_pred = pipe.unet(
                    latent_in,
                    t_in,
                    encoder_hidden_states=cond.encoder_hidden_states,
                    added_cond_kwargs=cond.added_cond_kwargs,
                    return_dict=False,
                )[0]
                unet_calls += 1

                if cond.do_cfg:
                    pred_uncond, pred_cond = model_pred.chunk(2)
                    eps_batch = pred_uncond + self._config.guidance_scale * (
                        pred_cond - pred_uncond
                    )
                elif (
                    self._config.cfg_type in ("initialize", "self")
                    and self._config.guidance_scale > 1.0
                ):
                    noise_batch = (
                        self._slot_noises[0]
                        if depth == 1
                        else torch_mod.cat(self._slot_noises, dim=0)
                    )
                    if (
                        self._config.cfg_type == "initialize"
                        and self._init_neg_channel_bias is not None
                    ):
                        virtual_uncond = noise_batch + 0.15 * self._init_neg_channel_bias
                    else:
                        virtual_uncond = noise_batch
                    rcfg_scale = 0.35 * (self._config.guidance_scale - 1.0)
                    eps_batch = model_pred + rcfg_scale * (model_pred - virtual_uncond)
                else:
                    eps_batch = model_pred

                # 6. Advance each slot via LCM boundary scaling
                denoised_slots: list[Any] = []
                for k in range(depth):
                    x_k = x_batch[k : k + 1]
                    e_k = eps_batch[k : k + 1]
                    denoised_slots.append(self._step_lcm_slot(x_k, e_k, k))

                # Slot L-1 finishes denoising -> decode & emit
                output_latent = denoised_slots[-1]
                emitted_rev = slot_revs[-1]
                emitted_proj = slot_projs[-1]
                emitted_layer = slot_layers[-1]

                # Slots 0..L-2 advance to timesteps t_1..t_{L-1} for next frame
                if depth > 1:
                    self._latent_queue = [
                        _cast_tensor(
                            self._lcm_sqrt_alpha[k + 1] * denoised_slots[k]
                            + self._lcm_sqrt_one_minus_alpha[k + 1]
                            * self._slot_noises[k + 1],
                            device=self._config.device,
                            dtype=self._torch_dtype,
                        )
                        for k in range(depth - 1)
                    ]
                    self._slot_revisions = slot_revs[:-1]
                    self._slot_projects = slot_projs[:-1]
                    self._slot_layers = slot_layers[:-1]

                # 7. Decode finished slot ONCE via preview VAE
                out_rgb = self._decode_latent(
                    output_latent, pad_w, pad_h, frame.width, frame.height
                )
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if is_cuda:
                    torch_mod.cuda.empty_cache()
                raise GpuOutOfMemoryError(
                    f"CUDA OOM in SdxlStreamBatchEngine.process_frame: {exc}"
                ) from exc
            raise EngineRuntimeError(
                f"SdxlStreamBatchEngine.process_frame failed: {exc}"
            ) from exc

        if ev_end is not None and ev_start is not None:
            ev_end.record()
            torch_mod.cuda.synchronize(0)
            gpu_ms = round(float(ev_start.elapsed_time(ev_end)), 3)
            peak_vram = int(torch_mod.cuda.max_memory_allocated(0))
            timing_method = "cuda_event"
        else:
            gpu_ms = round((time.perf_counter() - wall_t0) * 1000.0, 3)
            peak_vram = 0
            timing_method = "perf_counter_cpu"

        wall_ms = round((time.perf_counter() - wall_t0) * 1000.0, 3)
        return StreamFrameOutput(
            rgb_bytes=out_rgb,
            width=frame.width,
            height=frame.height,
            phase="stroke_stream",
            project_id=emitted_proj,
            layer_id=emitted_layer,
            input_edit_revision=frame.edit_revision,
            emitted_edit_revision=int(emitted_rev),
            gpu_ms=gpu_ms,
            wall_ms=wall_ms,
            peak_vram_bytes=peak_vram,
            timing_method=timing_method,
            vae_kind=vae_kind,
            unet_calls=unet_calls,
            unet_batch_size=unet_batch_size,
            prompt_cache_hit=cache_hit,
            stream_epoch=self._stream_epoch,
            warnings=warnings,
        )

    def flush_latest_frame(self, frame: StreamFrameInput) -> StreamFrameOutput:
        """Drain pipeline slots so `frame.edit_revision` emerges fully L-step denoised."""
        depth = len(self._config.t_index_list)
        out = self.process_frame(frame)
        # Push depth - 1 flush steps with bumped virtual revisions disabled via direct internal push
        if depth <= 1 or out.emitted_edit_revision >= frame.edit_revision:
            return out
        with self._lock:
            for step in range(depth - 1):
                # Bypass dedup cleanly by advancing queue with the same final image
                self._last_accepted_dedup_key = None
                out = self.process_frame(frame)
                if out.emitted_edit_revision >= frame.edit_revision:
                    break
            return out

    def run_pen_up_final(self, frame: StreamFrameInput) -> StreamFrameOutput:
        """Clean `pen_up_final` handoff: full SDXL VAE, higher steps, latest revision, full materials."""
        with self._lock:
            if not self._loaded:
                raise EngineRuntimeError("SdxlStreamBatchEngine.load() must be called first.")
            # Clear stream pipeline state immediately so older during-stroke latents never leak
            self.reset_stream_state(reason="pen_up_final", clear_prompt_cache=False)
            self._telemetry["pen_up_final_count"] += 1
            self._telemetry["frames_processed"] += 1
            final_frame = StreamFrameInput(
                rgb_bytes=frame.rgb_bytes,
                width=frame.width,
                height=frame.height,
                prompt=frame.prompt,
                negative_prompt=frame.negative_prompt,
                project_id=frame.project_id,
                layer_id=frame.layer_id,
                edit_revision=frame.edit_revision,
                settings_version=frame.settings_version,
                seed=frame.seed,
                strength=self._config.pen_up_strength,
                material_count=frame.material_count,
                has_material_masks=frame.has_material_masks,
                has_global_reference_image=frame.has_global_reference_image,
                has_per_material_reference_image=frame.has_per_material_reference_image,
                has_region_mask=frame.has_region_mask,
                has_controlnet=frame.has_controlnet,
                latent_regions=frame.latent_regions,
                timestamp_ms=frame.timestamp_ms,
                is_pen_up=True,
                stroke_kind=frame.stroke_kind,
            )
            return self._run_condition_b_single(
                final_frame,
                phase="pen_up_final",
                num_steps=self._config.pen_up_steps,
                guidance_scale=self._config.pen_up_guidance_scale,
                use_full_vae=True,
            )


# ---------------------------------------------------------------------------
# 5. Deterministic stroke histories (wood+metal, floral lace, potion bottle)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrokeHistoryFrame:
    """One timestamped stroke snapshot in a reproducible Issue #108 history."""

    frame_index: int
    step_id: str
    edit_revision: int
    timestamp_ms: float
    stroke_kind: str  # "normal" | "thin_stroke" | "eraser"
    is_small_incremental_edit: bool
    is_eraser_stroke: bool
    is_pen_up: bool
    description: str
    rgba_bytes: bytes
    rgb_bytes: bytes


@dataclass(frozen=True)
class StrokeHistorySequence:
    """Complete progressive stroke history for a single subject/layer/project."""

    history_id: str
    project_id: str
    layer_id: str
    width: int
    height: int
    prompt: str
    negative_prompt: str
    frames: tuple[StrokeHistoryFrame, ...]
    pen_up_ms: float


@dataclass
class _Canvas:
    width: int
    height: int
    buf: bytearray

    @classmethod
    def create(cls, size: int) -> "_Canvas":
        return cls(width=size, height=size, buf=bytearray(size * size * 4))

    def blend_pixel(self, x: int, y: int, r: int, g: int, b: int, a: float) -> None:
        if x < 0 or y < 0 or x >= self.width or y >= self.height or a <= 0.0:
            return
        sa = min(1.0, max(0.0, a))
        idx = (y * self.width + x) * 4
        da = self.buf[idx + 3] / 255.0
        out_a = sa + da * (1.0 - sa)
        if out_a <= 1e-6:
            return
        dr = self.buf[idx]
        dg = self.buf[idx + 1]
        db = self.buf[idx + 2]
        inv = da * (1.0 - sa)
        self.buf[idx] = int(round((r * sa + dr * inv) / out_a))
        self.buf[idx + 1] = int(round((g * sa + dg * inv) / out_a))
        self.buf[idx + 2] = int(round((b * sa + db * inv) / out_a))
        self.buf[idx + 3] = int(round(out_a * 255.0))

    def fill_capsule(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        radius: float,
        color: tuple[int, int, int],
        opacity: float = 1.0,
        feather: float = 1.6,
    ) -> None:
        r, g, b = color
        vx = x1 - x0
        vy = y1 - y0
        seg_len_sq = vx * vx + vy * vy
        pad = radius + feather + 1.0
        min_x = max(0, int(math.floor(min(x0, x1) - pad)))
        max_x = min(self.width - 1, int(math.ceil(max(x0, x1) + pad)))
        min_y = max(0, int(math.floor(min(y0, y1) - pad)))
        max_y = min(self.height - 1, int(math.ceil(max(y0, y1) + pad)))

        for y in range(min_y, max_y + 1):
            py = y + 0.5
            for x in range(min_x, max_x + 1):
                px = x + 0.5
                if seg_len_sq <= 1e-9:
                    dist = math.hypot(px - x0, py - y0)
                else:
                    t = ((px - x0) * vx + (py - y0) * vy) / seg_len_sq
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    cx = x0 + t * vx
                    cy = y0 + t * vy
                    dist = math.hypot(px - cx, py - cy)
                edge = radius - dist
                if edge <= -feather:
                    continue
                cov = 1.0 if edge >= feather else (edge + feather) / (2.0 * feather)
                self.blend_pixel(x, y, r, g, b, cov * opacity)

    def fill_rotated_rect(
        self,
        cx: float,
        cy: float,
        half_w: float,
        half_h: float,
        angle_rad: float,
        corner_r: float,
        color: tuple[int, int, int],
        opacity: float = 1.0,
        feather: float = 1.5,
    ) -> None:
        r, g, b = color
        cos_a = math.cos(-angle_rad)
        sin_a = math.sin(-angle_rad)
        bound = math.hypot(half_w, half_h) + feather + 2.0
        min_x = max(0, int(math.floor(cx - bound)))
        max_x = min(self.width - 1, int(math.ceil(cx + bound)))
        min_y = max(0, int(math.floor(cy - bound)))
        max_y = min(self.height - 1, int(math.ceil(cy + bound)))
        bx = max(0.0, half_w - corner_r)
        by = max(0.0, half_h - corner_r)

        for y in range(min_y, max_y + 1):
            dy = (y + 0.5) - cy
            for x in range(min_x, max_x + 1):
                dx = (x + 0.5) - cx
                lx = abs(dx * cos_a - dy * sin_a)
                ly = abs(dx * sin_a + dy * cos_a)
                qx = max(lx - bx, 0.0)
                qy = max(ly - by, 0.0)
                sdf = math.hypot(qx, qy) + min(max(lx - bx, ly - by), 0.0) - corner_r
                if sdf >= feather:
                    continue
                cov = 1.0 if sdf <= -feather else (feather - sdf) / (2.0 * feather)
                self.blend_pixel(x, y, r, g, b, cov * opacity)

    def fill_diamond(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        angle_rad: float,
        color: tuple[int, int, int],
        opacity: float = 1.0,
        feather: float = 1.5,
    ) -> None:
        r, g, b = color
        cos_a = math.cos(-angle_rad)
        sin_a = math.sin(-angle_rad)
        bound = max(rx, ry) + feather + 2.0
        min_x = max(0, int(math.floor(cx - bound)))
        max_x = min(self.width - 1, int(math.ceil(cx + bound)))
        min_y = max(0, int(math.floor(cy - bound)))
        max_y = min(self.height - 1, int(math.ceil(cy + bound)))
        scale = min(rx, ry)

        for y in range(min_y, max_y + 1):
            dy = (y + 0.5) - cy
            for x in range(min_x, max_x + 1):
                dx = (x + 0.5) - cx
                lx = abs(dx * cos_a - dy * sin_a)
                ly = abs(dx * sin_a + dy * cos_a)
                sdf = ((lx / rx) + (ly / ry) - 1.0) * scale * 0.7071
                if sdf >= feather:
                    continue
                cov = 1.0 if sdf <= -feather else (feather - sdf) / (2.0 * feather)
                self.blend_pixel(x, y, r, g, b, cov * opacity)

    def fill_ring(
        self,
        cx: float,
        cy: float,
        outer_r: float,
        inner_r: float,
        color: tuple[int, int, int],
        opacity: float = 1.0,
        feather: float = 1.5,
    ) -> None:
        r, g, b = color
        pad = outer_r + feather + 1.0
        min_x = max(0, int(math.floor(cx - pad)))
        max_x = min(self.width - 1, int(math.ceil(cx + pad)))
        min_y = max(0, int(math.floor(cy - pad)))
        max_y = min(self.height - 1, int(math.ceil(cy + pad)))

        for y in range(min_y, max_y + 1):
            dy = (y + 0.5) - cy
            for x in range(min_x, max_x + 1):
                dx = (x + 0.5) - cx
                dist = math.hypot(dx, dy)
                sdf = max(dist - outer_r, inner_r - dist)
                if sdf >= feather:
                    continue
                cov = 1.0 if sdf <= -feather else (feather - sdf) / (2.0 * feather)
                self.blend_pixel(x, y, r, g, b, cov * opacity)


def render_stroke_history_frames(
    size: int = 1024,
    *,
    max_frame: int = 7,
) -> list[dict[str, object]]:
    """Render deterministic progressive RGBA frames of the wood+metal stroke history."""
    if size < 64 or size > 4096:
        raise ValueError(f"Sketch size must be between 64 and 4096, got {size}.")
    if not (1 <= max_frame <= 7):
        raise ValueError(f"max_frame must be between 1 and 7, got {max_frame}.")

    canvas = _Canvas.create(size)
    s = float(size)
    f = max(1.0, s / 512.0)  # scale-proportional anti-aliasing feather

    # Diagonal axis from lower-left (wooden grip) toward upper-right (metal guard ornament)
    angle = -math.pi / 4.0  # -45 deg (pointing up-right)
    ux = math.cos(angle)
    uy = math.sin(angle)
    nx = -uy  # perpendicular normal (up-left)
    ny = ux

    def pt(along: float, perp: float) -> tuple[float, float]:
        return (
            s * 0.50 + (along * ux + perp * nx) * s,
            s * 0.52 + (along * uy + perp * ny) * s,
        )

    def _snapshot() -> bytes:
        snap = bytearray(canvas.buf)
        for idx in range(0, len(snap), 4):
            if snap[idx + 3] == 0:
                snap[idx] = 0
                snap[idx + 1] = 0
                snap[idx + 2] = 0
        return bytes(snap)

    # Color palette aligned with AssetInk Issue #1 wood + metal motif
    ink_dark = (36, 26, 22)
    wood_shadow = (98, 60, 32)
    wood_base = (139, 90, 43)       # #8B5A2B
    wood_highlight = (182, 129, 74)
    wood_grain = (82, 49, 25)
    metal_dark = (94, 104, 116)
    metal_mid = (176, 184, 193)     # #B0B8C1
    metal_light = (228, 234, 240)
    gold_shadow = (158, 118, 42)
    gold_bright = (218, 178, 86)
    gem_teal = (68, 168, 184)

    frames: list[dict[str, object]] = []

    # --- Frame 1: Wooden handle silhouette + dark sketch outline ---
    grip_start = pt(-0.31, 0.0)
    grip_end = pt(0.08, 0.0)
    canvas.fill_capsule(
        *grip_start, *grip_end, radius=0.056 * s, color=ink_dark, opacity=0.95, feather=f * 1.4
    )
    canvas.fill_capsule(
        *grip_start, *grip_end, radius=0.049 * s, color=wood_shadow, opacity=1.0, feather=f
    )
    canvas.fill_capsule(
        *pt(-0.305, 0.005), *pt(0.075, 0.005), radius=0.041 * s, color=wood_base, opacity=1.0, feather=f
    )
    canvas.fill_capsule(
        *pt(-0.28, 0.022), *pt(0.06, 0.022), radius=0.013 * s, color=wood_highlight, opacity=0.72, feather=f * 1.6
    )
    frames.append(
        {
            "frame_index": 1,
            "step_id": "01_wooden_grip_base",
            "edit_revision": 1,
            "delta_category": "large_block",
            "description": "Draw initial wooden handle silhouette, outline, and base shading",
            "is_small_incremental_edit": False,
            "pixels": _snapshot(),
        }
    )
    if max_frame == 1:
        return frames

    # --- Frame 2: Wood grain & carved diagonal wrap sketch strokes ---
    for perp_off in (-0.024, -0.006, 0.012):
        canvas.fill_capsule(
            *pt(-0.27, perp_off),
            *pt(0.04, perp_off + 0.004),
            radius=0.0032 * s,
            color=wood_grain,
            opacity=0.68,
            feather=f,
        )
    for along_off in (-0.23, -0.15, -0.07, 0.01):
        canvas.fill_capsule(
            *pt(along_off - 0.018, -0.045),
            *pt(along_off + 0.018, 0.045),
            radius=0.0045 * s,
            color=ink_dark,
            opacity=0.58,
            feather=f,
        )
    frames.append(
        {
            "frame_index": 2,
            "step_id": "02_wood_grain_and_wraps",
            "edit_revision": 2,
            "delta_category": "medium_detail",
            "description": "Add fine wood grain lines and diagonal grip wrap strokes",
            "is_small_incremental_edit": False,
            "pixels": _snapshot(),
        }
    )
    if max_frame == 2:
        return frames

    # --- Frame 3: Lower metal pommel cap + decorative ring ---
    pommel_c = pt(-0.335, 0.0)
    canvas.fill_ring(*pommel_c, outer_r=0.062 * s, inner_r=0.0, color=ink_dark, opacity=0.95, feather=f * 1.4)
    canvas.fill_ring(*pommel_c, outer_r=0.055 * s, inner_r=0.0, color=metal_dark, opacity=1.0, feather=f)
    canvas.fill_ring(
        *pt(-0.332, 0.006), outer_r=0.044 * s, inner_r=0.0, color=metal_mid, opacity=1.0, feather=f
    )
    canvas.fill_ring(
        *pt(-0.328, 0.016), outer_r=0.020 * s, inner_r=0.0, color=metal_light, opacity=0.82, feather=f * 1.5
    )
    finial_c = pt(-0.405, 0.0)
    canvas.fill_ring(*finial_c, outer_r=0.032 * s, inner_r=0.013 * s, color=ink_dark, opacity=0.92, feather=f * 1.2)
    canvas.fill_ring(*finial_c, outer_r=0.027 * s, inner_r=0.017 * s, color=gold_bright, opacity=0.95, feather=f)
    frames.append(
        {
            "frame_index": 3,
            "step_id": "03_metal_pommel_cap",
            "edit_revision": 3,
            "delta_category": "medium_shape",
            "description": "Add lower steel pommel cap and gold finial ring",
            "is_small_incremental_edit": False,
            "pixels": _snapshot(),
        }
    )
    if max_frame == 3:
        return frames

    # --- Frame 4: Ornate metal guard / crosspiece ornament + central gold collar ---
    wing_pairs = [
        (pt(0.08, 0.0), pt(0.10, 0.16), pt(0.17, 0.23)),
        (pt(0.08, 0.0), pt(0.10, -0.16), pt(0.17, -0.23)),
    ]
    for p0, p1, p2 in wing_pairs:
        canvas.fill_capsule(*p0, *p1, radius=0.032 * s, color=ink_dark, opacity=0.95, feather=f * 1.4)
        canvas.fill_capsule(*p1, *p2, radius=0.024 * s, color=ink_dark, opacity=0.95, feather=f * 1.4)
        canvas.fill_capsule(*p0, *p1, radius=0.025 * s, color=metal_dark, opacity=1.0, feather=f)
        canvas.fill_capsule(*p1, *p2, radius=0.018 * s, color=metal_dark, opacity=1.0, feather=f)
        canvas.fill_capsule(*p0, *p1, radius=0.019 * s, color=metal_mid, opacity=1.0, feather=f)
        canvas.fill_capsule(*p1, *p2, radius=0.013 * s, color=metal_mid, opacity=1.0, feather=f)
        canvas.fill_capsule(*p0, *p1, radius=0.008 * s, color=metal_light, opacity=0.78, feather=f * 1.3)
        canvas.fill_ring(*p2, outer_r=0.022 * s, inner_r=0.0, color=ink_dark, opacity=0.95, feather=f * 1.2)
        canvas.fill_ring(*p2, outer_r=0.017 * s, inner_r=0.0, color=gold_bright, opacity=1.0, feather=f)

    collar_c = pt(0.09, 0.0)
    canvas.fill_rotated_rect(
        *collar_c, half_w=0.044 * s, half_h=0.076 * s, angle_rad=angle,
        corner_r=0.016 * s, color=ink_dark, opacity=0.96, feather=f * 1.4,
    )
    canvas.fill_rotated_rect(
        *collar_c, half_w=0.037 * s, half_h=0.069 * s, angle_rad=angle,
        corner_r=0.013 * s, color=gold_shadow, opacity=1.0, feather=f,
    )
    canvas.fill_rotated_rect(
        *pt(0.093, 0.004), half_w=0.028 * s, half_h=0.058 * s, angle_rad=angle,
        corner_r=0.010 * s, color=gold_bright, opacity=0.95, feather=f,
    )
    frames.append(
        {
            "frame_index": 4,
            "step_id": "04_metal_guard_and_collar",
            "edit_revision": 4,
            "delta_category": "large_shape",
            "description": "Add curved brushed-steel guard wings and central gold collar",
            "is_small_incremental_edit": False,
            "pixels": _snapshot(),
        }
    )
    if max_frame == 4:
        return frames

    # --- Frame 5: Upper ornate filigree crest + inset jewel emblem ---
    crest_base = pt(0.15, 0.0)
    crest_mid = pt(0.25, 0.0)
    crest_tip = pt(0.39, 0.0)
    canvas.fill_diamond(
        *crest_mid, rx=0.155 * s, ry=0.088 * s, angle_rad=angle,
        color=ink_dark, opacity=0.95, feather=f * 1.4,
    )
    canvas.fill_diamond(
        *crest_mid, rx=0.145 * s, ry=0.078 * s, angle_rad=angle,
        color=metal_dark, opacity=1.0, feather=f,
    )
    canvas.fill_diamond(
        *pt(0.255, 0.005), rx=0.125 * s, ry=0.062 * s, angle_rad=angle,
        color=metal_mid, opacity=1.0, feather=f,
    )
    canvas.fill_capsule(
        *crest_base, *crest_tip, radius=0.007 * s, color=metal_light, opacity=0.9, feather=f * 1.2
    )
    emblem_c = pt(0.215, 0.0)
    canvas.fill_diamond(
        *emblem_c, rx=0.045 * s, ry=0.032 * s, angle_rad=angle,
        color=ink_dark, opacity=0.95, feather=f * 1.2,
    )
    canvas.fill_diamond(
        *emblem_c, rx=0.037 * s, ry=0.025 * s, angle_rad=angle,
        color=gold_bright, opacity=1.0, feather=f,
    )
    canvas.fill_diamond(
        *emblem_c, rx=0.024 * s, ry=0.016 * s, angle_rad=angle,
        color=gem_teal, opacity=1.0, feather=f,
    )
    canvas.fill_ring(
        *pt(0.222, 0.006), outer_r=0.007 * s, inner_r=0.0, color=metal_light, opacity=0.88, feather=f
    )
    frames.append(
        {
            "frame_index": 5,
            "step_id": "05_metal_crest_and_emblem",
            "edit_revision": 5,
            "delta_category": "large_shape",
            "description": "Add upper metal crest silhouette, specular ridge, and turquoise emblem",
            "is_small_incremental_edit": False,
            "pixels": _snapshot(),
        }
    )
    if max_frame == 5:
        return frames

    # --- Frame 6: Small fine-line engraved filigree strokes inside crest (equals baseline sketch!) ---
    for sign in (-1.0, 1.0):
        canvas.fill_capsule(
            *pt(0.20, sign * 0.040),
            *pt(0.31, sign * 0.020),
            radius=0.0034 * s,
            color=ink_dark,
            opacity=0.62,
            feather=f,
        )
    frames.append(
        {
            "frame_index": 6,
            "step_id": "06_small_filigree_fine_lines",
            "edit_revision": 6,
            "delta_category": "small_fine_line_addition",
            "description": "Add two delicate engraved thin filigree lines inside upper metal crest (small-stroke skip probe)",
            "is_small_incremental_edit": True,
            "pixels": _snapshot(),
        }
    )
    if max_frame == 6:
        return frames

    # --- Frame 7: Tiny specular highlight accent stroke on guard wing ---
    canvas.fill_capsule(
        *pt(0.11, 0.14),
        *pt(0.16, 0.20),
        radius=0.0030 * s,
        color=(248, 250, 255),
        opacity=0.90,
        feather=f,
    )
    frames.append(
        {
            "frame_index": 7,
            "step_id": "07_tiny_guard_highlight",
            "edit_revision": 7,
            "delta_category": "tiny_accent_addition",
            "description": "Add a single tiny specular accent stroke on upper guard wing (fine-stroke skip probe)",
            "is_small_incremental_edit": True,
            "pixels": _snapshot(),
        }
    )
    return frames


def _erase_capsule_on_canvas(
    canvas: _Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    feather: float = 1.4,
) -> None:
    """Erase RGBA pixels along a capsule stroke (simulating user eraser tool)."""
    vx = x1 - x0
    vy = y1 - y0
    seg_len_sq = vx * vx + vy * vy
    pad = radius + feather + 1.0
    min_x = max(0, int(math.floor(min(x0, x1) - pad)))
    max_x = min(canvas.width - 1, int(math.ceil(max(x0, x1) + pad)))
    min_y = max(0, int(math.floor(min(y0, y1) - pad)))
    max_y = min(canvas.height - 1, int(math.ceil(max(y0, y1) + pad)))

    for y in range(min_y, max_y + 1):
        py = y + 0.5
        for x in range(min_x, max_x + 1):
            px = x + 0.5
            if seg_len_sq <= 1e-9:
                dist = math.hypot(px - x0, py - y0)
            else:
                t = ((px - x0) * vx + (py - y0) * vy) / seg_len_sq
                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                dist = math.hypot(px - (x0 + t * vx), py - (y0 + t * vy))
            edge = radius - dist
            if edge <= -feather:
                continue
            cov = 1.0 if edge >= feather else (edge + feather) / (2.0 * feather)
            idx = (y * canvas.width + x) * 4
            old_a = canvas.buf[idx + 3]
            new_a = int(round(old_a * (1.0 - cov)))
            canvas.buf[idx + 3] = new_a
            if new_a == 0:
                canvas.buf[idx] = 0
                canvas.buf[idx + 1] = 0
                canvas.buf[idx + 2] = 0


def _snapshot_canvas_rgba(canvas: _Canvas, *, use_numpy: bool = True) -> bytes:
    if use_numpy and _NP is not None and len(canvas.buf) > 0:
        arr = _NP.frombuffer(canvas.buf, dtype=_NP.uint8).reshape(-1, 4).copy()
        arr[arr[:, 3] == 0] = 0
        return arr.tobytes()
    snap = bytearray(canvas.buf)
    for idx in range(0, len(snap), 4):
        if snap[idx + 3] == 0:
            snap[idx] = 0
            snap[idx + 1] = 0
            snap[idx + 2] = 0
    return bytes(snap)


def _rgba_to_rgb_white(rgba_bytes: bytes, width: int, height: int) -> bytes:
    return composite_rgba_over_rgb(
        RgbaImage(width=width, height=height, pixels=rgba_bytes),
        (255, 255, 255),
    )


def render_wood_metal_history(
    size: int = 512,
    *,
    stroke_interval_ms: float = 180.0,
) -> StrokeHistorySequence:
    """Wood+metal history: exact Issue #8 frames 1..7 + eraser (8) + final thin accent (9)."""
    base_frames = render_stroke_history_frames(size=size, max_frame=7)
    s = float(size)
    f = max(1.0, s / 512.0)
    angle = -math.pi / 4.0
    ux, uy = math.cos(angle), math.sin(angle)
    nx, ny = -uy, ux

    def pt(along: float, perp: float) -> tuple[float, float]:
        return (
            s * 0.50 + (along * ux + perp * nx) * s,
            s * 0.52 + (along * uy + perp * ny) * s,
        )

    out_frames: list[StrokeHistoryFrame] = []
    for idx, raw in enumerate(base_frames):
        rgba: bytes = raw["pixels"]  # type: ignore[assignment]
        is_small = bool(raw["is_small_incremental_edit"])
        out_frames.append(
            StrokeHistoryFrame(
                frame_index=int(raw["frame_index"]),  # type: ignore[arg-type]
                step_id=str(raw["step_id"]),
                edit_revision=int(raw["edit_revision"]),  # type: ignore[arg-type]
                timestamp_ms=round(idx * stroke_interval_ms, 3),
                stroke_kind="thin_stroke" if is_small else "normal",
                is_small_incremental_edit=is_small,
                is_eraser_stroke=False,
                is_pen_up=False,
                description=str(raw["description"]),
                rgba_bytes=rgba,
                rgb_bytes=_rgba_to_rgb_white(rgba, size, size),
            )
        )

    # Frame 8: localized eraser stroke carving a clean notch on lower wooden grip
    canvas = _Canvas(width=size, height=size, buf=bytearray(out_frames[-1].rgba_bytes))
    _erase_capsule_on_canvas(
        canvas, *pt(-0.18, -0.048), *pt(-0.12, -0.025), radius=0.016 * s, feather=f
    )
    rgba8 = _snapshot_canvas_rgba(canvas)
    out_frames.append(
        StrokeHistoryFrame(
            frame_index=8,
            step_id="08_eraser_grip_notch",
            edit_revision=8,
            timestamp_ms=round(7 * stroke_interval_ms, 3),
            stroke_kind="eraser",
            is_small_incremental_edit=True,
            is_eraser_stroke=True,
            is_pen_up=False,
            description="Erase localized notch on lower wooden grip edge (eraser retention probe)",
            rgba_bytes=rgba8,
            rgb_bytes=_rgba_to_rgb_white(rgba8, size, size),
        )
    )

    # Frame 9: final thin bright highlight stroke on upper metal crest tip (pen-up)
    canvas.fill_capsule(
        *pt(0.28, -0.012),
        *pt(0.36, 0.002),
        radius=0.0032 * s,
        color=(250, 252, 255),
        opacity=0.95,
        feather=f,
    )
    rgba9 = _snapshot_canvas_rgba(canvas)
    pen_up_ms = round(8 * stroke_interval_ms, 3)
    out_frames.append(
        StrokeHistoryFrame(
            frame_index=9,
            step_id="09_final_thin_crest_highlight",
            edit_revision=9,
            timestamp_ms=pen_up_ms,
            stroke_kind="thin_stroke",
            is_small_incremental_edit=True,
            is_eraser_stroke=False,
            is_pen_up=True,
            description="Final thin specular highlight stroke before pen-up",
            rgba_bytes=rgba9,
            rgb_bytes=_rgba_to_rgb_white(rgba9, size, size),
        )
    )
    return StrokeHistorySequence(
        history_id="wood_metal",
        project_id="project_alpha",
        layer_id="layer_01",
        width=size,
        height=size,
        prompt=DEFAULT_WOOD_METAL_PROMPT,
        negative_prompt=DEFAULT_WOOD_METAL_NEGATIVE_PROMPT,
        frames=tuple(out_frames),
        pen_up_ms=pen_up_ms,
    )


def render_floral_lace_history(
    size: int = 512,
    *,
    stroke_interval_ms: float = 180.0,
) -> StrokeHistorySequence:
    """Floral lace (#FFD4D4) 7-frame history including thin threads & openwork eraser holes."""
    canvas = _Canvas.create(size)
    s = float(size)
    f = max(1.0, s / 512.0)

    lace_pink = (255, 212, 212)  # exact Issue #72/#75 #FFD4D4
    lace_shadow = (224, 168, 174)
    thread_cream = (252, 244, 242)
    petal_rose = (240, 146, 162)
    leaf_sage = (164, 198, 172)

    frames: list[StrokeHistoryFrame] = []

    def _add_frame(
        idx: int,
        step_id: str,
        kind: str,
        small: bool,
        eraser: bool,
        pen_up: bool,
        desc: str,
    ) -> None:
        rgba = _snapshot_canvas_rgba(canvas)
        frames.append(
            StrokeHistoryFrame(
                frame_index=idx,
                step_id=step_id,
                edit_revision=idx,
                timestamp_ms=round((idx - 1) * stroke_interval_ms, 3),
                stroke_kind=kind,
                is_small_incremental_edit=small,
                is_eraser_stroke=eraser,
                is_pen_up=pen_up,
                description=desc,
                rgba_bytes=rgba,
                rgb_bytes=_rgba_to_rgb_white(rgba, size, size),
            )
        )

    # 1. Base pink lace swatch
    canvas.fill_rotated_rect(
        0.5 * s, 0.5 * s, 0.30 * s, 0.24 * s, 0.0, 0.04 * s, lace_pink, 1.0, f * 1.4
    )
    _add_frame(1, "01_lace_pink_base", "normal", False, False, False, "Draw pale pink #FFD4D4 lace base")

    # 2. Scalloped decorative border
    for i in range(6):
        cx = (0.24 + i * 0.104) * s
        canvas.fill_ring(cx, 0.74 * s, 0.052 * s, 0.0, lace_pink, 1.0, f)
        canvas.fill_ring(cx, 0.74 * s, 0.052 * s, 0.042 * s, lace_shadow, 0.85, f)
    _add_frame(2, "02_scalloped_hem", "normal", False, False, False, "Add scalloped hem border")

    # 3. Central embroidered rose motif
    canvas.fill_ring(0.50 * s, 0.48 * s, 0.085 * s, 0.0, petal_rose, 0.92, f)
    canvas.fill_ring(0.50 * s, 0.48 * s, 0.052 * s, 0.036 * s, thread_cream, 0.95, f)
    canvas.fill_ring(0.50 * s, 0.48 * s, 0.024 * s, 0.0, lace_shadow, 0.9, f)
    _add_frame(3, "03_center_rose_embroidery", "normal", False, False, False, "Add central embroidered flower")

    # 4. Flanking embroidered leaves
    canvas.fill_diamond(0.36 * s, 0.50 * s, 0.075 * s, 0.032 * s, -0.35, leaf_sage, 0.85, f)
    canvas.fill_diamond(0.64 * s, 0.50 * s, 0.075 * s, 0.032 * s, 0.35, leaf_sage, 0.85, f)
    _add_frame(4, "04_flanking_leaves", "normal", False, False, False, "Add flanking embroidered leaves")

    # 5. Thin delicate lace thread embroidery lines
    for y_frac in (0.34, 0.62):
        canvas.fill_capsule(
            0.24 * s, y_frac * s, 0.76 * s, y_frac * s, 0.003 * s, thread_cream, 0.95, f
        )
    _add_frame(
        5, "05_thin_lace_threads", "thin_stroke", True, False, False,
        "Add delicate thin lace thread lines (thin-stroke probe)"
    )

    # 6. Eraser stroke punching openwork eyelet holes
    for ex in (0.30, 0.50, 0.70):
        _erase_capsule_on_canvas(
            canvas, ex * s, 0.68 * s, ex * s, 0.68 * s, radius=0.016 * s, feather=f
        )
    _add_frame(
        6, "06_eraser_openwork_eyelets", "eraser", True, True, False,
        "Erase three openwork lace eyelet holes (eraser probe)"
    )

    # 7. Final thin cream border stitch (pen-up)
    canvas.fill_capsule(
        0.42 * s, 0.40 * s, 0.58 * s, 0.40 * s, 0.0028 * s, thread_cream, 0.95, f
    )
    _add_frame(
        7, "07_final_thin_stitch", "thin_stroke", True, False, True,
        "Add final thin cream thread accent before pen-up"
    )

    return StrokeHistorySequence(
        history_id="floral_lace",
        project_id="project_alpha",
        layer_id="layer_02",
        width=size,
        height=size,
        prompt=(
            "stylized game asset illustration of delicate fluffy pale pink floral lace fabric, "
            "ornate embroidered flowers, openwork lace eyelet mesh, fine woven threads, "
            "clean silhouette, studio lighting, isolated object"
        ),
        negative_prompt=DEFAULT_WOOD_METAL_NEGATIVE_PROMPT,
        frames=tuple(frames),
        pen_up_ms=frames[-1].timestamp_ms,
    )


def render_potion_bottle_history(
    size: int = 512,
    *,
    stroke_interval_ms: float = 180.0,
) -> StrokeHistorySequence:
    """Potion bottle 7-frame history (Issue #108 motif) with glass highlights & eraser."""
    canvas = _Canvas.create(size)
    s = float(size)
    f = max(1.0, s / 512.0)

    outline = (34, 52, 66)
    glass_tint = (156, 230, 242)
    glass_rim = (98, 186, 206)
    liquid_base = (52, 208, 148)
    liquid_deep = (28, 152, 108)
    cork_wood = (184, 132, 84)
    specular = (248, 253, 255)

    frames: list[StrokeHistoryFrame] = []

    def _add_frame(
        idx: int,
        step_id: str,
        kind: str,
        small: bool,
        eraser: bool,
        pen_up: bool,
        desc: str,
    ) -> None:
        rgba = _snapshot_canvas_rgba(canvas)
        frames.append(
            StrokeHistoryFrame(
                frame_index=idx,
                step_id=step_id,
                edit_revision=idx,
                timestamp_ms=round((idx - 1) * stroke_interval_ms, 3),
                stroke_kind=kind,
                is_small_incremental_edit=small,
                is_eraser_stroke=eraser,
                is_pen_up=pen_up,
                description=desc,
                rgba_bytes=rgba,
                rgb_bytes=_rgba_to_rgb_white(rgba, size, size),
            )
        )

    # 1. Rounded glass flask silhouette
    canvas.fill_ring(0.50 * s, 0.62 * s, 0.24 * s, 0.0, outline, 0.92, f * 1.4)
    canvas.fill_ring(0.50 * s, 0.62 * s, 0.228 * s, 0.0, glass_tint, 0.72, f)
    canvas.fill_ring(0.50 * s, 0.62 * s, 0.228 * s, 0.205 * s, glass_rim, 0.85, f)
    _add_frame(1, "01_glass_flask_body", "normal", False, False, False, "Draw translucent glass flask silhouette")

    # 2. Emerald potion liquid inside lower flask
    canvas.fill_ring(0.50 * s, 0.66 * s, 0.195 * s, 0.0, liquid_base, 0.90, f)
    canvas.fill_ring(0.50 * s, 0.72 * s, 0.155 * s, 0.0, liquid_deep, 0.65, f)
    _add_frame(2, "02_emerald_potion_liquid", "normal", False, False, False, "Fill lower flask with glowing emerald potion")

    # 3. Bottle neck, flared glass lip, and cork stopper + accidental smudge to erase later
    canvas.fill_rotated_rect(0.50 * s, 0.34 * s, 0.068 * s, 0.095 * s, 0.0, 0.015 * s, outline, 0.92, f)
    canvas.fill_rotated_rect(0.50 * s, 0.34 * s, 0.056 * s, 0.088 * s, 0.0, 0.012 * s, glass_tint, 0.82, f)
    canvas.fill_rotated_rect(0.50 * s, 0.25 * s, 0.088 * s, 0.024 * s, 0.0, 0.010 * s, glass_rim, 0.95, f)
    canvas.fill_rotated_rect(0.50 * s, 0.20 * s, 0.052 * s, 0.036 * s, 0.0, 0.008 * s, cork_wood, 1.0, f)
    # Overshot smudge beside bottle neck
    canvas.fill_capsule(0.60 * s, 0.32 * s, 0.66 * s, 0.30 * s, 0.016 * s, glass_rim, 0.90, f)
    _add_frame(3, "03_neck_cork_and_overshoot", "normal", False, False, False, "Add bottle neck, flared lip, cork stopper")

    # 4. Curved glass reflection arc
    canvas.fill_capsule(0.36 * s, 0.54 * s, 0.38 * s, 0.70 * s, 0.014 * s, specular, 0.82, f * 1.4)
    _add_frame(4, "04_glass_reflection_arc", "normal", False, False, False, "Add primary curved glass specular reflection")

    # 5. Thin meniscus line & tiny potion bubbles
    canvas.fill_capsule(0.34 * s, 0.56 * s, 0.66 * s, 0.56 * s, 0.003 * s, specular, 0.88, f)
    canvas.fill_ring(0.54 * s, 0.63 * s, 0.010 * s, 0.0, specular, 0.85, f)
    canvas.fill_ring(0.46 * s, 0.68 * s, 0.007 * s, 0.0, specular, 0.85, f)
    _add_frame(
        5, "05_thin_meniscus_and_bubbles", "thin_stroke", True, False, False,
        "Add thin liquid meniscus line and tiny bubbles (thin-stroke probe)"
    )

    # 6. Eraser stroke cleaning up the overshot smudge next to the bottle neck
    _erase_capsule_on_canvas(canvas, 0.59 * s, 0.32 * s, 0.67 * s, 0.30 * s, radius=0.024 * s, feather=f)
    _add_frame(
        6, "06_eraser_trim_neck_smudge", "eraser", True, True, False,
        "Erase overshot stroke outside bottle neck (eraser retention probe)"
    )

    # 7. Crisp final thin glass rim glint (pen-up)
    canvas.fill_capsule(0.59 * s, 0.51 * s, 0.64 * s, 0.59 * s, 0.0032 * s, specular, 0.96, f)
    _add_frame(
        7, "07_final_thin_glass_glint", "thin_stroke", True, False, True,
        "Add final thin glass shoulder glint before pen-up"
    )

    return StrokeHistorySequence(
        history_id="potion_bottle",
        project_id="project_beta",  # Distinct project with identical layer_01 (#93 isolation test!)
        layer_id="layer_01",
        width=size,
        height=size,
        prompt=(
            "stylized game asset illustration of a translucent cyan glass potion bottle "
            "filled with glowing emerald liquid and a carved cork stopper, crisp specular "
            "glass reflections, clean silhouette, studio lighting, isolated object"
        ),
        negative_prompt=DEFAULT_WOOD_METAL_NEGATIVE_PROMPT,
        frames=tuple(frames),
        pen_up_ms=frames[-1].timestamp_ms,
    )


def build_stroke_history(
    history_id: str,
    *,
    size: int = 512,
    stroke_interval_ms: float = 180.0,
) -> StrokeHistorySequence:
    """Build one of the 3 deterministic Issue #108 stroke histories."""
    if history_id == "wood_metal":
        return render_wood_metal_history(size=size, stroke_interval_ms=stroke_interval_ms)
    if history_id == "floral_lace":
        return render_floral_lace_history(size=size, stroke_interval_ms=stroke_interval_ms)
    if history_id == "potion_bottle":
        return render_potion_bottle_history(size=size, stroke_interval_ms=stroke_interval_ms)
    raise ValueError(
        f"Unknown history_id '{history_id}' (expected wood_metal, floral_lace, or potion_bottle)."
    )


# ---------------------------------------------------------------------------
# 6. Latest-Wins Frame Scheduler & A/B/C Replay Runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplaySchedulerConfig:
    """Parameters for deterministic Condition A / B / C stroke-history replay."""

    poll_interval_ms: float = 5000.0
    first_poll_at_ms: float = 5000.0
    transport_overhead_ms: float = 40.0
    # Optional deterministic latency overrides used only in unit tests for scheduling invariants
    simulated_gpu_ms_by_condition: Mapping[str, float] | None = None
    simulated_pen_up_gpu_ms: float | None = None


@dataclass(frozen=True)
class ReplayTrialMetrics:
    """Full per-trial telemetry record for one `(condition, history, trial)` replay."""

    condition: str
    history_id: str
    trial_index: int
    is_cold_trial: bool
    width: int
    height: int
    total_input_frames: int
    sent_during_stroke_frames: int
    displayed_frames: int
    dropped_frames: int
    edit_to_send_ms_samples: tuple[float, ...]
    edit_to_display_ms_samples: tuple[float, ...]
    send_to_display_ms_samples: tuple[float, ...]
    frame_staleness_ms_samples: tuple[float, ...]
    gpu_ms_samples: tuple[float, ...]
    pen_up_to_final_ms: float
    pen_up_final_gpu_ms: float
    displayed_fps: float
    peak_vram_mib: float
    cold_load_ms: float
    final_frame_missing_count: int
    cross_layer_leak_count: int
    stale_rollback_count: int
    last_during_stroke_rgb: bytes | None = field(repr=False, default=None)
    final_output_rgb: bytes | None = field(repr=False, default=None)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "history_id": self.history_id,
            "trial_index": self.trial_index,
            "is_cold_trial": self.is_cold_trial,
            "resolution": f"{self.width}x{self.height}",
            "total_input_frames": self.total_input_frames,
            "sent_during_stroke_frames": self.sent_during_stroke_frames,
            "displayed_frames": self.displayed_frames,
            "dropped_frames": self.dropped_frames,
            "edit_to_send_ms": summarize_samples(self.edit_to_send_ms_samples),
            "edit_to_display_ms": summarize_samples(self.edit_to_display_ms_samples),
            "send_to_display_ms": summarize_samples(self.send_to_display_ms_samples),
            "frame_staleness_ms": summarize_samples(self.frame_staleness_ms_samples),
            "gpu_ms": summarize_samples(self.gpu_ms_samples),
            "pen_up_to_final_ms": round(self.pen_up_to_final_ms, 3),
            "pen_up_final_gpu_ms": round(self.pen_up_final_gpu_ms, 3),
            "displayed_fps": round(self.displayed_fps, 3),
            "peak_vram_mib": round(self.peak_vram_mib, 2),
            "cold_load_ms": round(self.cold_load_ms, 3),
            "final_frame_missing_count": self.final_frame_missing_count,
            "cross_layer_leak_count": self.cross_layer_leak_count,
            "stale_rollback_count": self.stale_rollback_count,
        }


def _bytes_to_mib(num_bytes: int) -> float:
    return round(float(num_bytes) / (1024.0 * 1024.0), 2)


class LatestFrameReplayRunner:
    """Deterministic A / B / C stroke-replay harness over `SdxlStreamBatchEngine`.

    Runs:
      - `A_poll_5s`: 5-second polling interval baseline.
      - `B_low_latency_sdxl`: continuous latest-frame dispatch during active strokes
        (dropping superseded intermediate frames, zero queue buildup) + immediate
        high-detail `pen_up_final` handoff on stroke end.
      - `C_stream_batch`: identical latest-frame dispatch feeding `SdxlStreamBatchEngine`
        batched denoiser + immediate high-detail `pen_up_final` handoff on stroke end.

    Strictly verifies:
      - `final_frame_missing_count == 0`
      - `cross_layer_leak_count == 0` (resetting between projects/layers/trials)
      - `stale_rollback_count == 0` (monotonic `edit_revision` display guard)
    """

    def __init__(
        self,
        engine: SdxlStreamBatchEngine,
        scheduler_config: ReplaySchedulerConfig | None = None,
    ) -> None:
        self._engine = engine
        self._sched = scheduler_config or ReplaySchedulerConfig()

    def _effective_gpu_ms(self, condition: str, measured_ms: float, *, is_pen_up: bool) -> float:
        if is_pen_up and self._sched.simulated_pen_up_gpu_ms is not None:
            return float(self._sched.simulated_pen_up_gpu_ms)
        if (
            self._sched.simulated_gpu_ms_by_condition is not None
            and condition in self._sched.simulated_gpu_ms_by_condition
        ):
            return float(self._sched.simulated_gpu_ms_by_condition[condition])
        return float(measured_ms)

    def _to_frame_input(
        self,
        history: StrokeHistorySequence,
        fr: StrokeHistoryFrame,
        *,
        seed: int,
        strength: float,
    ) -> StreamFrameInput:
        return StreamFrameInput(
            rgb_bytes=fr.rgb_bytes,
            width=history.width,
            height=history.height,
            prompt=history.prompt,
            negative_prompt=history.negative_prompt,
            project_id=history.project_id,
            layer_id=history.layer_id,
            edit_revision=fr.edit_revision,
            settings_version=1,
            seed=seed,
            strength=strength,
            timestamp_ms=fr.timestamp_ms,
            is_pen_up=fr.is_pen_up,
            stroke_kind=fr.stroke_kind,
        )

    def replay_trial(
        self,
        history: StrokeHistorySequence,
        *,
        condition: str,
        trial_index: int = 1,
        is_cold_trial: bool = False,
        seed: int = 42,
        strength: float = 0.55,
    ) -> ReplayTrialMetrics:
        """Execute a single deterministic replay trial for one `(condition, history)`."""
        if condition not in ALL_REPLAY_CONDITIONS:
            raise ValueError(
                f"Unknown condition '{condition}' (expected one of {ALL_REPLAY_CONDITIONS})."
            )
        if not history.frames:
            raise ValueError("StrokeHistorySequence must contain at least one frame.")

        # Reset stream state at trial boundary to guarantee zero cross-trial/cross-layer bleed
        self._engine.reset_stream_state(reason=f"trial_start:{condition}:{history.history_id}")
        cold_load_ms = float(self._engine.load_info.get("cold_total_load_ms", 0.0))

        frames = history.frames
        edit_time_by_rev = {fr.edit_revision: fr.timestamp_ms for fr in frames}
        final_fr = frames[-1]
        transport_ms = float(self._sched.transport_overhead_ms)

        edit_to_send_samples: list[float] = []
        send_to_display_samples: list[float] = []
        staleness_samples: list[float] = []
        gpu_ms_samples: list[float] = []
        displayed_events: list[tuple[float, int, str, str]] = []  # (disp_ms, rev, proj, layer)

        peak_vram_bytes = 0
        dropped_frames = 0
        sent_during_stroke = 0
        cross_layer_leaks = 0
        stale_rollbacks = 0
        highest_displayed_rev = 0
        last_during_stroke_rgb: bytes | None = None
        final_output_rgb: bytes | None = None
        pen_up_to_final_ms = 0.0
        pen_up_final_gpu_ms = 0.0

        def _record_display(
            disp_time_ms: float,
            out: StreamFrameOutput,
        ) -> None:
            nonlocal cross_layer_leaks, stale_rollbacks, highest_displayed_rev
            if out.project_id != history.project_id or out.layer_id != history.layer_id:
                cross_layer_leaks += 1
                return
            if out.emitted_edit_revision < highest_displayed_rev:
                stale_rollbacks += 1
                return
            highest_displayed_rev = out.emitted_edit_revision
            displayed_events.append(
                (disp_time_ms, out.emitted_edit_revision, out.project_id, out.layer_id)
            )
            src_edit_ms = edit_time_by_rev.get(out.emitted_edit_revision, frames[0].timestamp_ms)
            staleness_samples.append(max(0.0, disp_time_ms - src_edit_ms))

        if condition == CONDITION_A_POLL_5S:
            # 5-second interval polling baseline
            poll_t = float(self._sched.first_poll_at_ms)
            interval = max(1.0, float(self._sched.poll_interval_ms))
            last_sent_rev = 0
            busy_until = 0.0
            max_stroke_t = final_fr.timestamp_ms

            while last_sent_rev < final_fr.edit_revision:
                # Find latest frame available by poll_t
                avail = [fr for fr in frames if fr.timestamp_ms <= poll_t]
                if avail and avail[-1].edit_revision > last_sent_rev and poll_t >= busy_until:
                    chosen = avail[-1]
                    skipped_between = sum(
                        1
                        for fr in avail[:-1]
                        if fr.edit_revision > last_sent_rev
                    )
                    dropped_frames += skipped_between
                    frame_in = self._to_frame_input(
                        history, chosen, seed=seed, strength=strength
                    )
                    out = self._engine.run_condition_b_frame(frame_in)
                    eff_gpu = self._effective_gpu_ms(condition, out.gpu_ms, is_pen_up=False)
                    send_to_disp = transport_ms + eff_gpu
                    disp_t = poll_t + send_to_disp

                    edit_to_send_samples.append(max(0.0, poll_t - chosen.timestamp_ms))
                    send_to_display_samples.append(send_to_disp)
                    gpu_ms_samples.append(eff_gpu)
                    peak_vram_bytes = max(peak_vram_bytes, out.peak_vram_bytes)
                    _record_display(disp_t, out)
                    last_sent_rev = chosen.edit_revision
                    busy_until = disp_t
                    if chosen.edit_revision == final_fr.edit_revision:
                        final_output_rgb = out.rgb_bytes
                        pen_up_to_final_ms = max(0.0, disp_t - history.pen_up_ms)
                        pen_up_final_gpu_ms = eff_gpu
                    else:
                        sent_during_stroke += 1
                        last_during_stroke_rgb = out.rgb_bytes
                poll_t += interval
                if poll_t > max_stroke_t + interval * 4.0:
                    break

        else:
            # Condition B (low-latency SDXL) and Condition C (StreamDiffusion Stream Batch)
            # Continuous latest-frame dispatch during active strokes + pen_up_final handoff
            during_frames = frames[:-1]
            now_free_ms = 0.0
            gpu_free_ms = 0.0
            last_sent_idx = -1
            pen_up_t = history.pen_up_ms

            if during_frames:
                while True:
                    next_candidates = [
                        i for i in range(last_sent_idx + 1, len(during_frames))
                    ]
                    if not next_candidates:
                        break
                    earliest_unseen_t = during_frames[next_candidates[0]].timestamp_ms
                    send_t = max(now_free_ms, earliest_unseen_t)
                    if send_t >= pen_up_t:
                        dropped_frames += len(next_candidates)
                        break

                    arrived_indices = [
                        i for i in next_candidates if during_frames[i].timestamp_ms <= send_t
                    ]
                    chosen_idx = arrived_indices[-1]
                    dropped_frames += len(arrived_indices) - 1
                    chosen = during_frames[chosen_idx]
                    frame_in = self._to_frame_input(
                        history, chosen, seed=seed, strength=strength
                    )

                    if condition == CONDITION_B_LOW_LATENCY_SDXL:
                        out = self._engine.run_condition_b_frame(frame_in)
                    else:
                        out = self._engine.process_frame(frame_in)

                    eff_gpu = self._effective_gpu_ms(condition, out.gpu_ms, is_pen_up=False)
                    send_to_disp = transport_ms + eff_gpu
                    disp_t = send_t + send_to_disp
                    gpu_done_t = send_t + eff_gpu

                    edit_to_send_samples.append(max(0.0, send_t - chosen.timestamp_ms))
                    gpu_ms_samples.append(eff_gpu)
                    peak_vram_bytes = max(peak_vram_bytes, out.peak_vram_bytes)
                    sent_during_stroke += 1

                    # Latest-wins preemption: if a mid-stroke frame is still in-flight at pen_up,
                    # cancel/supersede it so it never overwrites or delays pen_up_final out of order.
                    if disp_t <= pen_up_t:
                        send_to_display_samples.append(send_to_disp)
                        _record_display(disp_t, out)
                        last_during_stroke_rgb = out.rgb_bytes
                        gpu_free_ms = gpu_done_t
                    else:
                        dropped_frames += 1
                        if condition == CONDITION_B_LOW_LATENCY_SDXL and out.unet_calls > 1:
                            # Step-level cancellation frees GPU after current UNet step
                            step_residual = eff_gpu / float(out.unet_calls)
                            gpu_free_ms = min(gpu_done_t, pen_up_t + step_residual)
                        else:
                            gpu_free_ms = gpu_done_t
                        if last_during_stroke_rgb is None:
                            last_during_stroke_rgb = out.rgb_bytes

                    last_sent_idx = chosen_idx
                    now_free_ms = disp_t

            # Immediate pen_up_final high-detail preview on latest edit_revision
            final_in = self._to_frame_input(
                history, final_fr, seed=seed, strength=strength
            )
            final_out = self._engine.run_pen_up_final(final_in)
            eff_final_gpu = self._effective_gpu_ms(
                condition, final_out.gpu_ms, is_pen_up=True
            )
            pen_up_send_t = max(pen_up_t, gpu_free_ms)
            final_send_to_disp = transport_ms + eff_final_gpu
            final_disp_t = pen_up_send_t + final_send_to_disp

            edit_to_send_samples.append(max(0.0, pen_up_send_t - pen_up_t))
            send_to_display_samples.append(final_send_to_disp)
            gpu_ms_samples.append(eff_final_gpu)
            peak_vram_bytes = max(peak_vram_bytes, final_out.peak_vram_bytes)
            _record_display(final_disp_t, final_out)
            final_output_rgb = final_out.rgb_bytes
            pen_up_to_final_ms = max(0.0, final_disp_t - pen_up_t)
            pen_up_final_gpu_ms = eff_final_gpu

        # Compute exact edit_to_display_ms for every edit revision:
        # time from edit_t[r] until first displayed frame with emitted_edit_revision >= r
        edit_to_display_samples: list[float] = []
        for fr in frames:
            first_match = next(
                (disp_t for (disp_t, rev, _, _) in displayed_events if rev >= fr.edit_revision),
                None,
            )
            if first_match is not None:
                edit_to_display_samples.append(max(0.0, first_match - fr.timestamp_ms))

        # Verify final frame is displayed (final_frame_missing_count == 0)
        final_displayed = any(
            rev == final_fr.edit_revision for (_, rev, _, _) in displayed_events
        )
        final_missing = 0 if final_displayed else 1

        # Compute displayed_fps over active session span [0, final_display_time]
        total_span_s = max(
            1e-3,
            (
                displayed_events[-1][0]
                if displayed_events
                else max(1.0, history.pen_up_ms)
            )
            / 1000.0,
        )
        displayed_fps = len(displayed_events) / total_span_s

        return ReplayTrialMetrics(
            condition=condition,
            history_id=history.history_id,
            trial_index=trial_index,
            is_cold_trial=is_cold_trial,
            width=history.width,
            height=history.height,
            total_input_frames=len(frames),
            sent_during_stroke_frames=sent_during_stroke,
            displayed_frames=len(displayed_events),
            dropped_frames=dropped_frames,
            edit_to_send_ms_samples=tuple(round(v, 3) for v in edit_to_send_samples),
            edit_to_display_ms_samples=tuple(round(v, 3) for v in edit_to_display_samples),
            send_to_display_ms_samples=tuple(round(v, 3) for v in send_to_display_samples),
            frame_staleness_ms_samples=tuple(round(v, 3) for v in staleness_samples),
            gpu_ms_samples=tuple(round(v, 3) for v in gpu_ms_samples),
            pen_up_to_final_ms=round(pen_up_to_final_ms, 3),
            pen_up_final_gpu_ms=round(pen_up_final_gpu_ms, 3),
            displayed_fps=round(displayed_fps, 3),
            peak_vram_mib=_bytes_to_mib(peak_vram_bytes),
            cold_load_ms=round(cold_load_ms, 3),
            final_frame_missing_count=final_missing,
            cross_layer_leak_count=cross_layer_leaks,
            stale_rollback_count=stale_rollbacks,
            last_during_stroke_rgb=last_during_stroke_rgb,
            final_output_rgb=final_output_rgb,
        )

    def aggregate_trials(self, trials: Sequence[ReplayTrialMetrics]) -> dict[str, Any]:
        """Aggregate per-trial metrics into cold vs warm splits + overall median/p95."""
        if not trials:
            return {}

        def _agg(subset: Sequence[ReplayTrialMetrics]) -> dict[str, Any]:
            if not subset:
                return {"trial_count": 0}
            return {
                "trial_count": len(subset),
                "edit_to_send_ms": summarize_samples(
                    [v for t in subset for v in t.edit_to_send_ms_samples]
                ),
                "edit_to_display_ms": summarize_samples(
                    [v for t in subset for v in t.edit_to_display_ms_samples]
                ),
                "send_to_display_ms": summarize_samples(
                    [v for t in subset for v in t.send_to_display_ms_samples]
                ),
                "pen_up_to_final_ms": summarize_samples(
                    [t.pen_up_to_final_ms for t in subset]
                ),
                "frame_staleness_ms": summarize_samples(
                    [v for t in subset for v in t.frame_staleness_ms_samples]
                ),
                "displayed_fps": summarize_samples([t.displayed_fps for t in subset]),
                "dropped_frames": summarize_samples(
                    [float(t.dropped_frames) for t in subset]
                ),
                "gpu_ms": summarize_samples(
                    [v for t in subset for v in t.gpu_ms_samples]
                ),
                "peak_vram_mib": round(max(t.peak_vram_mib for t in subset), 2),
                "cold_load_ms": round(max(t.cold_load_ms for t in subset), 3),
                "final_frame_missing_count": sum(
                    t.final_frame_missing_count for t in subset
                ),
                "cross_layer_leak_count": sum(
                    t.cross_layer_leak_count for t in subset
                ),
                "stale_rollback_count": sum(t.stale_rollback_count for t in subset),
            }

        cold_trials = [t for t in trials if t.is_cold_trial]
        warm_trials = [t for t in trials if not t.is_cold_trial]
        return {
            "all_trials": _agg(trials),
            "cold_trials": _agg(cold_trials),
            "warm_trials": _agg(warm_trials),
            "per_trial": [t.to_summary_dict() for t in trials],
        }
