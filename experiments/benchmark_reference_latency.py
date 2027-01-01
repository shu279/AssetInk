#!/usr/bin/env python3
"""Controlled reproducible benchmark CLI for Issue #149 reference-image latency & isolation.

Reproduces and isolates the latency spike observed on NVIDIA A100 when adding a
reference image and continuing incremental strokes, while verifying strict
per-material spatial isolation and zero residual leak after replace/clear.

Compared tracks (identical model, resolution, layer, prompt, seed, steps,
guidance_scale, and strength across all tracks):
  1. `no_ref`                  : 0 reference images (1st call + N repeated strokes)
  2. `global_1ref`             : 1 global reference image (1st call + N repeated strokes)
  3. `material_1ref`           : 1 per-material reference image on 1 material (1st call + N repeated strokes)
  4. `multi_material_2ref`     : 2 adjacent materials with distinct reference images +
                                 unreferenced 3rd control region (bleed == 0.0 check)
  5. `replace_and_clear_cycle` : add ref A -> replace with ref B -> clear ref
                                 (0 residual leak check for both material and global refs)

Usage:
    # Fast CPU dry-run (verifies contracts, schemas, and 0-leak invariants; NOT real GPU timing):
    python3 experiments/benchmark_reference_latency.py --dry-run --output-dir /tmp/bench-149

    # Real NVIDIA A100/H100 CUDA benchmark (default 1024x1024, 10 repeated strokes):
    .venv-gpu/bin/python experiments/benchmark_reference_latency.py \
        --backend diffusers --device cuda --dtype bf16 --size 1024 --repeats 10 \
        --output-dir experiments/runs/issue149-ref-latency
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import functools
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Iterator, Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hf_revision import resolve_hf_commit_hash
from server.gpu_server import GpuServerRuntime, create_engine_from_config
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    InferenceEngineConfig,
    VALID_DTYPES,
    VALID_SILHOUETTE_MODES,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.material_reference import (
    DEFAULT_IP_ADAPTER_REPO,
    DEFAULT_IP_ADAPTER_SUBFOLDER,
    DEFAULT_IP_ADAPTER_WEIGHT,
)
from server.inference.presets import build_capabilities_from_presets, load_inference_presets
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage
from server.protocol import parse_generate_request

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_GPU_SIZE = 1024
DEFAULT_DRY_RUN_SIZE = 64
DEFAULT_REPEATS = 10
DEFAULT_SEED = 42
DEFAULT_REFERENCE_WEIGHT = 0.6
DEFAULT_LAYER_ID = "layer_01"
DEFAULT_GLOBAL_PROMPT = (
    "stylized game asset illustration, crisp clean lighting, detailed surface texture"
)
DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, flat shading, muddy colors"

TRACK_ORDER: tuple[str, ...] = (
    "no_ref",
    "global_1ref",
    "material_1ref",
    "multi_material_2ref",
    "replace_and_clear_cycle",
)

GRANULAR_TIMING_KEYS: tuple[str, ...] = (
    "ip_adapter_load_ms",
    "ip_adapter_attach_ms",
    "ip_adapter_encode_ms",
    "ip_adapter_detach_ms",
)

# Compact 5x7 uppercase ASCII glyph bitmap for pure-stdlib contact sheet labels
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
}


# ---------------------------------------------------------------------------
# Numeric, Git, and Provenance Helpers
# ---------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _normalize_optional_mb(value: Any) -> float | None:
    if _is_finite_number(value):
        return round(float(value), 2)
    return None


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return round(ordered[mid], 3)
    return round((ordered[mid - 1] + ordered[mid]) * 0.5, 3)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    clamped = max(0.0, min(100.0, float(pct)))
    rank = (clamped / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 3)
    frac = rank - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def _max_ms(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return round(max(float(v) for v in values), 3)


def _sum_ms(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return round(sum(float(v) for v in values), 3)


def _git_info() -> dict[str, Any]:
    sha = "unknown"
    dirty = False
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            sha = res.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status.returncode == 0:
            dirty = bool(status.stdout.strip())
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


def resolve_benchmark_revisions(
    *,
    backend: str,
    real_gpu_verified: bool,
    model_id: str,
    requested_revision: str | None = None,
    pipe: Any = None,
    meta_model_revision: str | None = None,
    lcm_lora_repo: str | None = None,
    lcm_lora_loaded: bool = False,
    taesdxl_repo: str | None = None,
    taesdxl_loaded: bool = False,
    taesdxl_vae: Any = None,
    ip_adapter_repo: str | None = DEFAULT_IP_ADAPTER_REPO,
    ip_adapter_subfolder: str | None = DEFAULT_IP_ADAPTER_SUBFOLDER,
    ip_adapter_weight: str | None = DEFAULT_IP_ADAPTER_WEIGHT,
    ip_adapter_loaded: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[str | None, dict[str, dict[str, Any]] | None]:
    """Resolve offline HF commit SHAs for base + auxiliary models on real GPU runs.

    Strictly returns `(None, None)` on CPU `--dry-run` / `--backend stub` so no
    Hugging Face or GPU provenance is fabricated.
    """
    if backend != "diffusers" or not real_gpu_verified:
        return None, None

    model_rev = resolve_hf_commit_hash(
        model_id,
        requested_revision=requested_revision,
        pipe=pipe,
        cache_dir=cache_dir,
    )
    if not model_rev and isinstance(meta_model_revision, str) and meta_model_revision.strip():
        model_rev = meta_model_revision.strip()

    lcm_rev = (
        resolve_hf_commit_hash(lcm_lora_repo, cache_dir=cache_dir)
        if (lcm_lora_repo and lcm_lora_loaded)
        else None
    )
    taesdxl_rev = (
        resolve_hf_commit_hash(taesdxl_repo, pipe=taesdxl_vae, cache_dir=cache_dir)
        if (taesdxl_repo and taesdxl_loaded)
        else None
    )
    ip_adapter_rev = (
        resolve_hf_commit_hash(ip_adapter_repo, cache_dir=cache_dir)
        if (ip_adapter_repo and ip_adapter_loaded)
        else None
    )

    aux: dict[str, dict[str, Any]] = {
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_lora_loaded),
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(taesdxl_loaded),
        },
        "ip_adapter": {
            "repo_id": ip_adapter_repo,
            "subfolder": ip_adapter_subfolder,
            "weight_name": ip_adapter_weight,
            "revision": str(ip_adapter_rev) if ip_adapter_rev else None,
            "loaded": bool(ip_adapter_loaded),
        },
    }
    return (str(model_rev) if model_rev else None), aux


# ---------------------------------------------------------------------------
# Deterministic Controlled Synthetic Fixtures (Pure Python Stdlib)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleMaterialFixture:
    width: int
    height: int
    frames: tuple[RgbaImage, ...]  # frames[0] = cold/1st, frames[1..] = incremental strokes
    mask_image: RgbaImage
    mask_weights: bytes
    bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class MultiMaterialFixture:
    width: int
    height: int
    frames: tuple[RgbaImage, ...]
    mat_a_mask_image: RgbaImage
    mat_a_mask_weights: bytes
    mat_a_bbox: tuple[int, int, int, int]
    mat_b_mask_image: RgbaImage
    mat_b_mask_weights: bytes
    mat_b_bbox: tuple[int, int, int, int]
    mat_ctrl_mask_image: RgbaImage
    mat_ctrl_mask_weights: bytes
    mat_ctrl_bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class ReferenceImageSet:
    ref_global: RgbaImage
    ref_mat_single: RgbaImage
    ref_multi_a: RgbaImage
    ref_multi_b: RgbaImage
    ref_cycle_a: RgbaImage
    ref_cycle_b: RgbaImage


def _clamp_u8(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 255.0:
        return 255
    return int(round(val))


def _mask_weights_to_rgba(weights: bytes, width: int, height: int) -> RgbaImage:
    buf = bytearray(width * height * 4)
    for i, w in enumerate(weights):
        if w > 0:
            off = i * 4
            buf[off] = 255
            buf[off + 1] = 255
            buf[off + 2] = 255
            buf[off + 3] = w
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _draw_stroke_segment(
    pixels: bytearray,
    width: int,
    height: int,
    mask_weights: bytes,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    rgb: tuple[int, int, int],
) -> None:
    """Draw a deterministic brushstroke strictly inside `mask_weights > 0` without altering alpha."""
    min_x = max(0, int(math.floor(min(x0, x1) - radius - 1)))
    max_x = min(width - 1, int(math.ceil(max(x0, x1) + radius + 1)))
    min_y = max(0, int(math.floor(min(y0, y1) - radius - 1)))
    max_y = min(height - 1, int(math.ceil(max(y0, y1) + radius + 1)))
    dx = x1 - x0
    dy = y1 - y0
    seg_len_sq = dx * dx + dy * dy
    r_sq = radius * radius
    sr, sg, sb = rgb

    for y in range(min_y, max_y + 1):
        row_off = y * width
        for x in range(min_x, max_x + 1):
            idx = row_off + x
            if mask_weights[idx] == 0:
                continue
            off = idx * 4
            if pixels[off + 3] == 0:
                continue
            if seg_len_sq > 1e-9:
                t = ((x - x0) * dx + (y - y0) * dy) / seg_len_sq
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            else:
                t = 0.0
            px = x0 + t * dx
            py = y0 + t * dy
            dist_sq = (x - px) ** 2 + (y - py) ** 2
            if dist_sq <= r_sq:
                pixels[off] = (pixels[off] + sr) // 2
                pixels[off + 1] = (pixels[off + 1] + sg) // 2
                pixels[off + 2] = (pixels[off + 2] + sb) // 2


def build_single_material_fixture(size: int, stroke_count: int) -> SingleMaterialFixture:
    """Build a deterministic single-material shield sketch + N incremental stroke frames."""
    if size < 32:
        raise ValueError(f"Canvas size must be >= 32, got {size}")
    if stroke_count < 1:
        raise ValueError(f"stroke_count must be >= 1, got {stroke_count}")

    w = h = int(size)
    x0 = max(2, int(round(w * 0.14)))
    x1 = min(w - 2, int(round(w * 0.86)))
    y0 = max(2, int(round(h * 0.14)))
    y1 = min(h - 2, int(round(h * 0.86)))
    corner_r = max(2.0, min(w, h) * 0.10)

    base_pixels = bytearray(w * h * 4)
    mask = bytearray(w * h)
    for y in range(y0, y1):
        row_off = y * w
        for x in range(x0, x1):
            # Rounded rectangle silhouette
            dx = 0.0
            if x < x0 + corner_r:
                dx = (x0 + corner_r) - x
            elif x > x1 - 1 - corner_r:
                dx = x - (x1 - 1 - corner_r)
            dy = 0.0
            if y < y0 + corner_r:
                dy = (y0 + corner_r) - y
            elif y > y1 - 1 - corner_r:
                dy = y - (y1 - 1 - corner_r)
            if dx * dx + dy * dy > corner_r * corner_r:
                continue

            idx = row_off + x
            mask[idx] = 255
            # Deterministic warm oak wood grain texture
            nx = (x - x0) / float(max(1, x1 - x0))
            ny = (y - y0) / float(max(1, y1 - y0))
            grain = math.sin(nx * 26.0 + math.sin(ny * 7.0) * 1.4) * 14.0
            shade = (0.5 - abs(nx - 0.5)) * 22.0 + (0.5 - ny) * 12.0
            off = idx * 4
            base_pixels[off] = _clamp_u8(152.0 + grain + shade)
            base_pixels[off + 1] = _clamp_u8(104.0 + grain * 0.7 + shade * 0.75)
            base_pixels[off + 2] = _clamp_u8(66.0 + grain * 0.45 + shade * 0.5)
            base_pixels[off + 3] = 255

    mask_bytes = bytes(mask)
    frames: list[RgbaImage] = [RgbaImage(width=w, height=h, pixels=bytes(base_pixels))]
    cur = bytearray(base_pixels)
    box_w = max(1, x1 - x0)
    box_h = max(1, y1 - y0)
    stroke_r = max(1.0, min(w, h) * 0.015)

    for s in range(1, stroke_count + 1):
        frac_y = 0.16 + ((s * 0.68) / float(max(1, stroke_count)))
        sx0 = x0 + box_w * (0.15 + ((s % 3) * 0.08))
        sx1 = x0 + box_w * (0.65 + ((s % 2) * 0.18))
        sy0 = y0 + box_h * frac_y
        sy1 = y0 + box_h * min(0.88, frac_y + 0.05)
        accent = (
            _clamp_u8(195 - (s * 7) % 55),
            _clamp_u8(142 + (s * 9) % 45),
            _clamp_u8(88 + (s * 11) % 40),
        )
        _draw_stroke_segment(
            cur,
            w,
            h,
            mask_bytes,
            x0=sx0,
            y0=sy0,
            x1=sx1,
            y1=sy1,
            radius=stroke_r,
            rgb=accent,
        )
        frames.append(RgbaImage(width=w, height=h, pixels=bytes(cur)))

    return SingleMaterialFixture(
        width=w,
        height=h,
        frames=tuple(frames),
        mask_image=_mask_weights_to_rgba(mask_bytes, w, h),
        mask_weights=mask_bytes,
        bbox=(x0, y0, x1, y1),
    )


def build_multi_material_fixture(size: int, stroke_count: int) -> MultiMaterialFixture:
    """Build a 3-region adjacent sketch (mat_wood, mat_metal, unreferenced mat_ctrl)."""
    if size < 32:
        raise ValueError(f"Canvas size must be >= 32, got {size}")
    if stroke_count < 1:
        raise ValueError(f"stroke_count must be >= 1, got {stroke_count}")

    w = h = int(size)
    x_left = max(2, int(round(w * 0.08)))
    x_right = min(w - 2, int(round(w * 0.92)))
    y_top = max(2, int(round(h * 0.16)))
    y_bot = min(h - 2, int(round(h * 0.84)))

    span = x_right - x_left
    x_split_1 = x_left + span // 3
    x_split_2 = x_left + (2 * span) // 3

    base_pixels = bytearray(w * h * 4)
    mask_a = bytearray(w * h)
    mask_b = bytearray(w * h)
    mask_ctrl = bytearray(w * h)

    for y in range(y_top, y_bot):
        row_off = y * w
        ny = (y - y_top) / float(max(1, y_bot - y_top))
        for x in range(x_left, x_right):
            idx = row_off + x
            off = idx * 4
            if x < x_split_1:
                mask_a[idx] = 255
                nx = (x - x_left) / float(max(1, x_split_1 - x_left))
                grain = math.sin(nx * 18.0 + ny * 5.0) * 12.0
                base_pixels[off] = _clamp_u8(154.0 + grain)
                base_pixels[off + 1] = _clamp_u8(102.0 + grain * 0.7)
                base_pixels[off + 2] = _clamp_u8(64.0 + grain * 0.4)
            elif x < x_split_2:
                mask_b[idx] = 255
                nx = (x - x_split_1) / float(max(1, x_split_2 - x_split_1))
                sheen = math.cos((nx - 0.5) * 9.0 + ny * 3.0) * 18.0
                base_pixels[off] = _clamp_u8(146.0 + sheen)
                base_pixels[off + 1] = _clamp_u8(154.0 + sheen)
                base_pixels[off + 2] = _clamp_u8(168.0 + sheen)
            else:
                mask_ctrl[idx] = 255
                nx = (x - x_split_2) / float(max(1, x_right - x_split_2))
                weave = math.sin(nx * 16.0) * math.cos(ny * 16.0) * 10.0
                base_pixels[off] = _clamp_u8(164.0 + weave)
                base_pixels[off + 1] = _clamp_u8(162.0 + weave)
                base_pixels[off + 2] = _clamp_u8(152.0 + weave)
            base_pixels[off + 3] = 255

    mask_a_bytes = bytes(mask_a)
    mask_b_bytes = bytes(mask_b)
    mask_ctrl_bytes = bytes(mask_ctrl)

    frames: list[RgbaImage] = [RgbaImage(width=w, height=h, pixels=bytes(base_pixels))]
    cur = bytearray(base_pixels)
    box_h = max(1, y_bot - y_top)
    stroke_r = max(1.0, min(w, h) * 0.014)

    for s in range(1, stroke_count + 1):
        frac_y = 0.18 + ((s * 0.64) / float(max(1, stroke_count)))
        sy = y_top + box_h * frac_y
        # Add subtle synchronized stroke inside mat_a and mat_b
        _draw_stroke_segment(
            cur,
            w,
            h,
            mask_a_bytes,
            x0=x_left + (x_split_1 - x_left) * 0.20,
            y0=sy,
            x1=x_left + (x_split_1 - x_left) * 0.80,
            y1=min(y_bot - 2, sy + box_h * 0.04),
            radius=stroke_r,
            rgb=(208, 150, 96),
        )
        _draw_stroke_segment(
            cur,
            w,
            h,
            mask_b_bytes,
            x0=x_split_1 + (x_split_2 - x_split_1) * 0.20,
            y0=sy,
            x1=x_split_1 + (x_split_2 - x_split_1) * 0.80,
            y1=min(y_bot - 2, sy + box_h * 0.04),
            radius=stroke_r,
            rgb=(210, 220, 232),
        )
        frames.append(RgbaImage(width=w, height=h, pixels=bytes(cur)))

    return MultiMaterialFixture(
        width=w,
        height=h,
        frames=tuple(frames),
        mat_a_mask_image=_mask_weights_to_rgba(mask_a_bytes, w, h),
        mat_a_mask_weights=mask_a_bytes,
        mat_a_bbox=(x_left, y_top, x_split_1, y_bot),
        mat_b_mask_image=_mask_weights_to_rgba(mask_b_bytes, w, h),
        mat_b_mask_weights=mask_b_bytes,
        mat_b_bbox=(x_split_1, y_top, x_split_2, y_bot),
        mat_ctrl_mask_image=_mask_weights_to_rgba(mask_ctrl_bytes, w, h),
        mat_ctrl_mask_weights=mask_ctrl_bytes,
        mat_ctrl_bbox=(x_split_2, y_top, x_right, y_bot),
    )


def _build_pattern_reference_image(
    size: int,
    *,
    base_rgb: tuple[int, int, int],
    accent_rgb: tuple[int, int, int],
    pattern: str,
) -> RgbaImage:
    w = h = int(size)
    buf = bytearray(w * h * 4)
    br, bg, bb = base_rgb
    ar, ag, ab = accent_rgb
    for y in range(h):
        ny = y / float(max(1, h - 1))
        row_off = y * w
        for x in range(w):
            nx = x / float(max(1, w - 1))
            if pattern == "swirl":
                val = 0.5 + 0.5 * math.sin((nx * 5.0 + ny * 3.0) * math.pi)
            elif pattern == "lattice":
                val = 1.0 if ((x // 6 + y // 6) % 2 == 0) else 0.15
            elif pattern == "chevron":
                val = 1.0 if (((x + abs((y % 16) - 8)) // 4) % 2 == 0) else 0.1
            elif pattern == "botanical":
                val = 0.5 + 0.5 * math.cos(nx * 14.0) * math.sin(ny * 14.0)
            elif pattern == "brocade":
                val = 0.5 + 0.5 * math.sin(nx * 18.0 + ny * 18.0) * math.cos(nx * 9.0)
            else:  # honeycomb
                val = 1.0 if (((x // 5) ^ (y // 5)) % 3 == 0) else 0.2
            off = (row_off + x) * 4
            buf[off] = _clamp_u8(br * (1.0 - val) + ar * val)
            buf[off + 1] = _clamp_u8(bg * (1.0 - val) + ag * val)
            buf[off + 2] = _clamp_u8(bb * (1.0 - val) + ab * val)
            buf[off + 3] = 255
    return RgbaImage(width=w, height=h, pixels=bytes(buf))


def build_reference_image_set(ref_size: int = 64) -> ReferenceImageSet:
    """Build 6 chromatically & structurally distinct opaque reference PNGs."""
    return ReferenceImageSet(
        ref_global=_build_pattern_reference_image(
            ref_size, base_rgb=(235, 168, 52), accent_rgb=(172, 92, 24), pattern="swirl"
        ),
        ref_mat_single=_build_pattern_reference_image(
            ref_size, base_rgb=(42, 162, 92), accent_rgb=(18, 92, 54), pattern="botanical"
        ),
        ref_multi_a=_build_pattern_reference_image(
            ref_size, base_rgb=(218, 44, 54), accent_rgb=(128, 16, 28), pattern="lattice"
        ),
        ref_multi_b=_build_pattern_reference_image(
            ref_size, base_rgb=(36, 118, 224), accent_rgb=(18, 52, 148), pattern="chevron"
        ),
        ref_cycle_a=_build_pattern_reference_image(
            ref_size, base_rgb=(178, 42, 198), accent_rgb=(88, 18, 128), pattern="brocade"
        ),
        ref_cycle_b=_build_pattern_reference_image(
            ref_size, base_rgb=(32, 196, 196), accent_rgb=(14, 106, 118), pattern="honeycomb"
        ),
    )


# ---------------------------------------------------------------------------
# Spatial Metrics, Bleed & Residual Leak Helpers
# ---------------------------------------------------------------------------


def _erode_mask_interior(mask: bytes, width: int, height: int, margin: int) -> bytes:
    """Erode binary mask (>0) by Chebyshev `margin` pixels to exclude seam feathering."""
    if margin <= 0:
        return bytes(255 if v > 0 else 0 for v in mask)
    out = bytearray(width * height)
    for y in range(margin, height - margin):
        row_off = y * width
        for x in range(margin, width - margin):
            if mask[row_off + x] == 0:
                continue
            ok = True
            for dy in range(-margin, margin + 1):
                ny_off = (y + dy) * width
                for dx in range(-margin, margin + 1):
                    if mask[ny_off + x + dx] == 0:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                out[row_off + x] = 255
    return bytes(out)


def compute_region_rgb_diff(
    img_a: RgbaImage,
    img_b: RgbaImage,
    mask: bytes | None = None,
) -> dict[str, Any]:
    """Compute exact mean L1 RGB difference and changed pixel count (optionally masked)."""
    if (img_a.width, img_a.height) != (img_b.width, img_b.height):
        raise ValueError(
            f"Image dimension mismatch: {img_a.width}x{img_a.height} vs {img_b.width}x{img_b.height}"
        )
    pa = img_a.pixels
    pb = img_b.pixels
    n = img_a.width * img_a.height
    total_l1 = 0
    changed_px = 0
    checked_px = 0

    for idx in range(n):
        if mask is not None and mask[idx] == 0:
            continue
        off = idx * 4
        if mask is None and pa[off + 3] == 0 and pb[off + 3] == 0:
            continue
        checked_px += 1
        dr = abs(pa[off] - pb[off])
        dg = abs(pa[off + 1] - pb[off + 1])
        db = abs(pa[off + 2] - pb[off + 2])
        if dr or dg or db:
            changed_px += 1
            total_l1 += dr + dg + db

    mean_l1 = round(total_l1 / float(checked_px * 3), 6) if checked_px > 0 else 0.0
    return {
        "mean_l1_rgb": mean_l1,
        "changed_pixels": changed_px,
        "checked_pixels": checked_px,
    }


def verify_alpha_invariance(inp: RgbaImage, out: RgbaImage) -> dict[str, int]:
    """Verify zero transparent background leakage and exact straight-alpha match."""
    if (inp.width, inp.height) != (out.width, out.height):
        raise ValueError("Input and output dimensions must match")
    pi = inp.pixels
    po = out.pixels
    transparent_bg_changed = 0
    alpha_mismatched = 0
    for off in range(0, len(pi), 4):
        ai = pi[off + 3]
        ao = po[off + 3]
        if ai != ao:
            alpha_mismatched += 1
        if ai == 0 and (po[off] != 0 or po[off + 1] != 0 or po[off + 2] != 0 or ao != 0):
            transparent_bg_changed += 1
    return {
        "transparent_bg_changed_pixels": transparent_bg_changed,
        "alpha_mismatched_pixels": alpha_mismatched,
    }


# ---------------------------------------------------------------------------
# Granular IP-Adapter Telemetry Extraction & Non-Invasive Pre-Cache Observer
# ---------------------------------------------------------------------------


def _mapping_from_timings_obj(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    to_dict = getattr(raw, "to_dict", None)
    if callable(to_dict):
        try:
            d = to_dict()
            if isinstance(d, Mapping):
                return dict(d)
        except Exception:
            pass
    extracted: dict[str, Any] = {}
    for attr in (
        "queue_ms",
        "preprocess_ms",
        "gpu_ms",
        "encode_ms",
        "total_ms",
        "ip_adapter_load_ms",
        "ip_adapter_attach_ms",
        "ip_adapter_encode_ms",
        "ip_adapter_detach_ms",
        "ip_adapter_cache_hit",
        "ip_adapter_cache_hits",
        "ip_adapter_cache_misses",
        "ip_adapter_load_count",
        "ip_adapter_embed_cache_entries",
        "ip_adapter_embed_cache_bytes",
        "generation_pass_count",
    ):
        if hasattr(raw, attr):
            val = getattr(raw, attr)
            if val is not None:
                extracted[attr] = val
    return extracted


def extract_adapter_telemetry(
    result: Any,
    *,
    wall_ms: float,
    hook_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract granular `ip_adapter_*` timings when available or compute wall-minus-GPU fallback.

    Seamlessly supports:
      - `opt-149-ip-cache` engines populating `result.timings` (or `applied_settings`)
        with `ip_adapter_load_ms`, `ip_adapter_attach_ms`, `ip_adapter_encode_ms`,
        `ip_adapter_detach_ms`, `ip_adapter_cache_hit`, `ip_adapter_load_count`,
        `ip_adapter_embed_cache_entries`, `ip_adapter_embed_cache_bytes`, and
        `generation_pass_count`.
      - Current `main` pre-cache `DiffusersInferenceEngine` and `StubInferenceEngine`
        via clean `wall_ms - gpu_ms` overhead fallback (plus optional pipe hook metrics).
    """
    raw_timings = _mapping_from_timings_obj(getattr(result, "timings", None))
    applied_raw = getattr(result, "applied_settings", None)
    applied: dict[str, Any] = dict(applied_raw) if isinstance(applied_raw, Mapping) else {}

    # Merge sources in descending priority:
    # 1. result.timings, 2. applied_settings["timings"], 3. applied_settings["ip_adapter_timings"], 4. applied_settings
    merged: dict[str, Any] = {}
    for layer in (
        applied,
        applied.get("ip_adapter_timings") if isinstance(applied.get("ip_adapter_timings"), Mapping) else {},
        applied.get("timings") if isinstance(applied.get("timings"), Mapping) else {},
        raw_timings,
    ):
        if isinstance(layer, Mapping):
            for k, v in layer.items():
                if v is not None:
                    merged[k] = v

    gpu_ms_raw = raw_timings.get("gpu_ms", getattr(result, "gpu_ms", 0.0))
    gpu_ms = round(max(0.0, float(gpu_ms_raw)), 3) if _is_finite_number(gpu_ms_raw) else 0.0

    # Use explicit total_ms from result.timings if supplied (e.g. GenerateResponse / mocked CUDA),
    # otherwise use measured wall_ms around engine.generate().
    if "total_ms" in raw_timings and _is_finite_number(raw_timings["total_ms"]):
        total_ms = round(max(0.0, float(raw_timings["total_ms"])), 3)
    else:
        total_ms = round(max(0.0, float(wall_ms)), 3)

    wall_minus_gpu_ms = round(max(0.0, total_ms - gpu_ms), 3)
    ref_applied = bool(applied.get("reference_image_applied", False))
    has_granular = any(
        k in merged and _is_finite_number(merged[k]) for k in GRANULAR_TIMING_KEYS
    )

    if has_granular:
        adapter_load_ms = (
            round(max(0.0, float(merged["ip_adapter_load_ms"])), 3)
            if _is_finite_number(merged.get("ip_adapter_load_ms"))
            else 0.0
        )
        adapter_attach_ms = (
            round(max(0.0, float(merged["ip_adapter_attach_ms"])), 3)
            if _is_finite_number(merged.get("ip_adapter_attach_ms"))
            else 0.0
        )
        adapter_encode_ms = (
            round(max(0.0, float(merged["ip_adapter_encode_ms"])), 3)
            if _is_finite_number(merged.get("ip_adapter_encode_ms"))
            else 0.0
        )
        adapter_detach_ms = (
            round(max(0.0, float(merged["ip_adapter_detach_ms"])), 3)
            if _is_finite_number(merged.get("ip_adapter_detach_ms"))
            else 0.0
        )
        adapter_overhead_ms = round(
            adapter_load_ms + adapter_attach_ms + adapter_encode_ms + adapter_detach_ms,
            3,
        )
        timing_source = "granular_result_timings"
    else:
        adapter_load_ms = (
            round(max(0.0, float(hook_stats.get("load_ms", 0.0))), 3)
            if hook_stats and _is_finite_number(hook_stats.get("load_ms"))
            else 0.0
        )
        adapter_attach_ms = (
            round(max(0.0, float(hook_stats.get("attach_ms", 0.0))), 3)
            if hook_stats and _is_finite_number(hook_stats.get("attach_ms"))
            else 0.0
        )
        adapter_encode_ms = (
            round(max(0.0, float(hook_stats.get("encode_ms", 0.0))), 3)
            if hook_stats and _is_finite_number(hook_stats.get("encode_ms"))
            else 0.0
        )
        adapter_detach_ms = (
            round(max(0.0, float(hook_stats.get("detach_ms", 0.0))), 3)
            if hook_stats and _is_finite_number(hook_stats.get("detach_ms"))
            else 0.0
        )
        adapter_overhead_ms = wall_minus_gpu_ms if ref_applied else 0.0
        timing_source = "wall_minus_gpu_fallback"

    # Load count
    if "ip_adapter_load_count" in merged and _is_finite_number(merged["ip_adapter_load_count"]):
        ip_adapter_load_count = int(merged["ip_adapter_load_count"])
    elif hook_stats and _is_finite_number(hook_stats.get("cumulative_load_count")):
        ip_adapter_load_count = int(hook_stats["cumulative_load_count"])
    else:
        ip_adapter_load_count = 0

    # Cache hit / miss telemetry
    cache_hit: bool | None = None
    cache_hits = 0
    cache_misses = 0
    if "ip_adapter_cache_hits" in merged or "ip_adapter_cache_misses" in merged:
        cache_hits = int(merged.get("ip_adapter_cache_hits", 0) or 0)
        cache_misses = int(merged.get("ip_adapter_cache_misses", 0) or 0)
        if cache_hits + cache_misses > 0:
            cache_hit = cache_hits > 0 and cache_misses == 0
    elif "ip_adapter_cache_hit" in merged and merged["ip_adapter_cache_hit"] is not None:
        raw_hit = merged["ip_adapter_cache_hit"]
        if isinstance(raw_hit, bool):
            cache_hit = raw_hit
        elif _is_finite_number(raw_hit):
            cache_hit = int(raw_hit) != 0
        if cache_hit is not None and ref_applied:
            cache_hits = 1 if cache_hit else 0
            cache_misses = 0 if cache_hit else 1

    embed_cache_entries = (
        int(merged["ip_adapter_embed_cache_entries"])
        if _is_finite_number(merged.get("ip_adapter_embed_cache_entries"))
        else 0
    )
    embed_cache_bytes = (
        int(merged["ip_adapter_embed_cache_bytes"])
        if _is_finite_number(merged.get("ip_adapter_embed_cache_bytes"))
        else 0
    )

    # Generation pass count
    if _is_finite_number(merged.get("generation_pass_count")):
        generation_pass_count = max(1, int(merged["generation_pass_count"]))
    elif _is_finite_number(applied.get("regional_pass_count")):
        generation_pass_count = max(1, int(applied["regional_pass_count"]))
    else:
        generation_pass_count = 1

    peak_alloc = _normalize_optional_mb(
        getattr(result, "peak_vram_allocated_mb", None)
        if getattr(result, "peak_vram_allocated_mb", None) is not None
        else applied.get("peak_vram_allocated_mb")
    )
    peak_resv = _normalize_optional_mb(
        getattr(result, "peak_vram_reserved_mb", None)
        if getattr(result, "peak_vram_reserved_mb", None) is not None
        else applied.get("peak_vram_reserved_mb")
    )

    return {
        "total_ms": total_ms,
        "gpu_ms": gpu_ms,
        "wall_minus_gpu_ms": wall_minus_gpu_ms,
        "adapter_load_ms": adapter_load_ms,
        "adapter_attach_ms": adapter_attach_ms,
        "adapter_encode_ms": adapter_encode_ms,
        "adapter_detach_ms": adapter_detach_ms,
        "adapter_overhead_ms": adapter_overhead_ms,
        "adapter_timing_source": timing_source,
        "ip_adapter_load_count": ip_adapter_load_count,
        "ip_adapter_cache_hit": cache_hit,
        "ip_adapter_cache_hits": cache_hits,
        "ip_adapter_cache_misses": cache_misses,
        "ip_adapter_embed_cache_entries": embed_cache_entries,
        "ip_adapter_embed_cache_bytes": embed_cache_bytes,
        "generation_pass_count": generation_pass_count,
        "peak_vram_allocated_mb": peak_alloc,
        "peak_vram_reserved_mb": peak_resv,
        "reference_image_applied": ref_applied,
        "reference_image_method": applied.get("reference_image_method"),
    }


class _PipeIpAdapterObserver:
    """Non-invasive observer measuring pipe.load/set_scale/unload_ip_adapter calls on pre-cache engines."""

    def __init__(self, pipe: Any | None) -> None:
        self._pipe = pipe
        self._originals: dict[str, tuple[bool, Any]] = {}
        self.cumulative_load_count: int = 0
        self._call_load_ms: float = 0.0
        self._call_attach_ms: float = 0.0
        self._call_detach_ms: float = 0.0
        self._call_loads: int = 0

    def reset_call(self) -> None:
        self._call_load_ms = 0.0
        self._call_attach_ms = 0.0
        self._call_detach_ms = 0.0
        self._call_loads = 0

    def snapshot_call(self) -> dict[str, Any]:
        return {
            "load_ms": round(self._call_load_ms, 3),
            "attach_ms": round(self._call_attach_ms, 3),
            "encode_ms": 0.0,
            "detach_ms": round(self._call_detach_ms, 3),
            "call_load_count": self._call_loads,
            "cumulative_load_count": self.cumulative_load_count,
        }

    @contextmanager
    def attach(self) -> Iterator["_PipeIpAdapterObserver"]:
        pipe = self._pipe
        if pipe is None:
            yield self
            return

        def _wrap(method_name: str, kind: str) -> None:
            orig = getattr(pipe, method_name, None)
            if not callable(orig):
                return

            @functools.wraps(orig)
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                try:
                    return orig(*args, **kwargs)
                finally:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if kind == "load":
                        self._call_load_ms += dt_ms
                        self._call_loads += 1
                        self.cumulative_load_count += 1
                    elif kind == "attach":
                        self._call_attach_ms += dt_ms
                    elif kind == "detach":
                        self._call_detach_ms += dt_ms

            try:
                pipe_dict = getattr(pipe, "__dict__", None)
                was_instance_attr = isinstance(pipe_dict, dict) and (method_name in pipe_dict)
                orig_raw = pipe_dict[method_name] if was_instance_attr else orig
                setattr(pipe, method_name, _wrapped)
                self._originals[method_name] = (was_instance_attr, orig_raw)
            except Exception:
                pass

        _wrap("load_ip_adapter", "load")
        _wrap("set_ip_adapter_scale", "attach")
        _wrap("unload_ip_adapter", "detach")
        try:
            yield self
        finally:
            for name, (was_instance_attr, orig_raw) in self._originals.items():
                try:
                    if was_instance_attr:
                        setattr(pipe, name, orig_raw)
                    else:
                        delattr(pipe, name)
                except Exception:
                    pass
            self._originals.clear()


# ---------------------------------------------------------------------------
# Payload Builders & Contact Sheet Rendering
# ---------------------------------------------------------------------------


def _build_reference_payload(ref_img: RgbaImage, *, mode: str, weight: float) -> dict[str, Any]:
    return {
        "image_png_base64": ref_img.to_base64(),
        "mode": mode,
        "weight": float(weight),
    }


def _build_single_material_payload(
    fixture: SingleMaterialFixture,
    *,
    frame_index: int,
    request_id: str,
    edit_revision: int,
    layer_id: str,
    mode: str,
    steps: int,
    strength: float,
    guidance_scale: float,
    seed: int,
    global_prompt: str,
    negative_prompt: str,
    global_ref: RgbaImage | None = None,
    material_ref: RgbaImage | None = None,
    material_ref_mode: str = "texture",
    reference_weight: float = DEFAULT_REFERENCE_WEIGHT,
) -> dict[str, Any]:
    frame = fixture.frames[frame_index]
    mat_entry: dict[str, Any] = {
        "id": "mat_wood",
        "name": "wood",
        "prompt": "carved oak wood texture",
        "color": "#986842",
        "opacity": 1.0,
        "mask_png_base64": fixture.mask_image.to_base64(),
    }
    if material_ref is not None:
        mat_entry["reference_image"] = _build_reference_payload(
            material_ref, mode=material_ref_mode, weight=reference_weight
        )

    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": layer_id,
        "edit_revision": edit_revision,
        "mode": mode,
        "image_png_base64": frame.to_base64(),
        "global_prompt": global_prompt,
        "negative_prompt": negative_prompt,
        "materials": [mat_entry],
        "settings": {
            "steps": int(steps),
            "strength": float(strength),
            "guidance_scale": float(guidance_scale),
            "seed": int(seed),
        },
    }
    if global_ref is not None:
        payload["reference_image"] = _build_reference_payload(
            global_ref, mode="style", weight=reference_weight
        )
    return payload


def _build_multi_material_payload(
    fixture: MultiMaterialFixture,
    *,
    frame_index: int,
    request_id: str,
    edit_revision: int,
    layer_id: str,
    mode: str,
    steps: int,
    strength: float,
    guidance_scale: float,
    seed: int,
    global_prompt: str,
    negative_prompt: str,
    mat_a_ref: RgbaImage | None,
    mat_b_ref: RgbaImage | None,
    reference_weight: float = DEFAULT_REFERENCE_WEIGHT,
) -> dict[str, Any]:
    frame = fixture.frames[frame_index]
    mat_a: dict[str, Any] = {
        "id": "mat_wood",
        "name": "wood",
        "prompt": "carved oak wood texture",
        "color": "#9A6640",
        "opacity": 1.0,
        "mask_png_base64": fixture.mat_a_mask_image.to_base64(),
    }
    if mat_a_ref is not None:
        mat_a["reference_image"] = _build_reference_payload(
            mat_a_ref, mode="texture", weight=reference_weight
        )

    mat_b: dict[str, Any] = {
        "id": "mat_metal",
        "name": "metal",
        "prompt": "brushed steel armor texture",
        "color": "#929AA8",
        "opacity": 1.0,
        "mask_png_base64": fixture.mat_b_mask_image.to_base64(),
    }
    if mat_b_ref is not None:
        mat_b["reference_image"] = _build_reference_payload(
            mat_b_ref, mode="pattern", weight=reference_weight
        )

    # Unreferenced 3rd control region: NEVER receives a reference image
    mat_ctrl: dict[str, Any] = {
        "id": "mat_ctrl",
        "name": "control",
        "prompt": "plain matte linen cloth",
        "color": "#A4A298",
        "opacity": 1.0,
        "mask_png_base64": fixture.mat_ctrl_mask_image.to_base64(),
    }

    return {
        "request_id": request_id,
        "layer_id": layer_id,
        "edit_revision": edit_revision,
        "mode": mode,
        "image_png_base64": frame.to_base64(),
        "global_prompt": global_prompt,
        "negative_prompt": negative_prompt,
        "materials": [mat_a, mat_b, mat_ctrl],
        "settings": {
            "steps": int(steps),
            "strength": float(strength),
            "guidance_scale": float(guidance_scale),
            "seed": int(seed),
        },
    }


def _resize_rgba_nearest(img: RgbaImage, dst_w: int, dst_h: int) -> RgbaImage:
    if img.width == dst_w and img.height == dst_h:
        return img
    src = img.pixels
    sw, sh = img.width, img.height
    out = bytearray(dst_w * dst_h * 4)
    for y in range(dst_h):
        sy = min(sh - 1, (y * sh) // dst_h)
        srow = sy * sw * 4
        drow = y * dst_w * 4
        for x in range(dst_w):
            sx = min(sw - 1, (x * sw) // dst_w)
            soff = srow + sx * 4
            doff = drow + x * 4
            out[doff : doff + 4] = src[soff : soff + 4]
    return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))


def _draw_text_5x7(
    buf: bytearray,
    img_w: int,
    img_h: int,
    x: int,
    y: int,
    text: str,
    rgb: tuple[int, int, int] = (32, 34, 38),
) -> None:
    r, g, b = rgb
    cursor = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, row_bits in enumerate(glyph):
            py = y + row_idx
            if not (0 <= py < img_h):
                continue
            for col_idx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                px = cursor + col_idx
                if 0 <= px < img_w:
                    off = (py * img_w + px) * 4
                    buf[off] = r
                    buf[off + 1] = g
                    buf[off + 2] = b
                    buf[off + 3] = 255
        cursor += 6


def build_contact_sheet(
    panels: Sequence[tuple[str, RgbaImage]],
    *,
    tile_size: int = 96,
) -> RgbaImage:
    """Compose labeled visual comparison panels over a clean light checkerboard."""
    if not panels:
        raise ValueError("panels must not be empty")
    pad = 8
    header_h = 18
    cols = len(panels)
    sheet_w = pad + cols * (tile_size + pad)
    sheet_h = pad + header_h + tile_size + pad
    buf = bytearray(sheet_w * sheet_h * 4)

    # Light studio background
    for i in range(0, len(buf), 4):
        buf[i] = 246
        buf[i + 1] = 247
        buf[i + 2] = 249
        buf[i + 3] = 255

    for idx, (label, img) in enumerate(panels):
        tx = pad + idx * (tile_size + pad)
        ty_head = pad
        ty_img = pad + header_h
        _draw_text_5x7(buf, sheet_w, sheet_h, tx + 2, ty_head + 5, label[:15])
        thumb = _resize_rgba_nearest(img, tile_size, tile_size)
        tp = thumb.pixels
        for y in range(tile_size):
            for x in range(tile_size):
                toff = (y * tile_size + x) * 4
                a = tp[toff + 3]
                chk = 236 if ((x // 8 + y // 8) % 2 == 0) else 222
                inv = 255 - a
                r = (tp[toff] * a + chk * inv + 127) // 255
                g = (tp[toff + 1] * a + chk * inv + 127) // 255
                b = (tp[toff + 2] * a + chk * inv + 127) // 255
                soff = ((ty_img + y) * sheet_w + (tx + x)) * 4
                buf[soff] = r
                buf[soff + 1] = g
                buf[soff + 2] = b
                buf[soff + 3] = 255

    return RgbaImage(width=sheet_w, height=sheet_h, pixels=bytes(buf))


# ---------------------------------------------------------------------------
# Track Aggregation & Core Benchmark Execution
# ---------------------------------------------------------------------------


def summarize_track_calls(
    *,
    track_id: str,
    description: str,
    first_call: Mapping[str, Any],
    warm_calls: Sequence[Mapping[str, Any]],
    has_reference: bool,
    no_ref_baseline: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute standardized per-track cold, warm, adapter breakdown, and VRAM summary stats."""
    all_calls: list[Mapping[str, Any]] = [first_call, *warm_calls]
    warm_pool: Sequence[Mapping[str, Any]] = warm_calls if warm_calls else (first_call,)

    first_total_ms = round(float(first_call["total_ms"]), 3)
    first_gpu_ms = round(float(first_call["gpu_ms"]), 3)

    warm_totals = [float(c["total_ms"]) for c in warm_pool]
    warm_gpus = [float(c["gpu_ms"]) for c in warm_pool]

    warm_median_total_ms = _median(warm_totals)
    warm_max_total_ms = _max_ms(warm_totals)
    warm_p95_total_ms = _percentile(warm_totals, 95.0)
    warm_median_gpu_ms = _median(warm_gpus)

    if no_ref_baseline is None:
        delta_vs_no_ref_ms = 0.0
        first_delta_vs_no_ref_ms = 0.0
    else:
        delta_vs_no_ref_ms = round(
            warm_median_total_ms - float(no_ref_baseline["warm_median_total_ms"]),
            3,
        )
        first_delta_vs_no_ref_ms = round(
            first_total_ms - float(no_ref_baseline["first_total_ms"]),
            3,
        )

    adapter_load_total_ms = _sum_ms([float(c["adapter_load_ms"]) for c in all_calls])
    adapter_attach_warm_ms = _median([float(c["adapter_attach_ms"]) for c in warm_pool])
    adapter_encode_warm_ms = _median([float(c["adapter_encode_ms"]) for c in warm_pool])
    adapter_detach_warm_ms = _median([float(c["adapter_detach_ms"]) for c in warm_pool])
    adapter_overhead_warm_ms = _median([float(c["adapter_overhead_ms"]) for c in warm_pool])

    adapter_breakdown = {
        "first": {
            "adapter_load_ms": round(float(first_call["adapter_load_ms"]), 3),
            "adapter_attach_ms": round(float(first_call["adapter_attach_ms"]), 3),
            "adapter_encode_ms": round(float(first_call["adapter_encode_ms"]), 3),
            "adapter_detach_ms": round(float(first_call["adapter_detach_ms"]), 3),
            "adapter_overhead_ms": round(float(first_call["adapter_overhead_ms"]), 3),
        },
        "warm_median": {
            "adapter_load_ms": _median([float(c["adapter_load_ms"]) for c in warm_pool]),
            "adapter_attach_ms": adapter_attach_warm_ms,
            "adapter_encode_ms": adapter_encode_warm_ms,
            "adapter_detach_ms": adapter_detach_warm_ms,
            "adapter_overhead_ms": adapter_overhead_warm_ms,
        },
        "total": {
            "adapter_load_ms": adapter_load_total_ms,
            "adapter_attach_ms": _sum_ms([float(c["adapter_attach_ms"]) for c in all_calls]),
            "adapter_encode_ms": _sum_ms([float(c["adapter_encode_ms"]) for c in all_calls]),
            "adapter_detach_ms": _sum_ms([float(c["adapter_detach_ms"]) for c in all_calls]),
            "adapter_overhead_ms": _sum_ms([float(c["adapter_overhead_ms"]) for c in all_calls]),
        },
    }

    ip_adapter_load_count = max(int(c["ip_adapter_load_count"]) for c in all_calls)
    first_load_before = int(first_call.get("ip_adapter_load_count_before", 0) or 0)
    track_ip_adapter_loads = max(0, ip_adapter_load_count - first_load_before)

    # Compute embed cache hit rate cleanly for reference-bearing calls
    if not has_reference:
        embed_cache_hit_rate: float | None = None
        warm_embed_cache_hit_rate: float | None = None
        total_hits = 0
        total_misses = 0
    else:
        ref_calls = [c for c in all_calls if c.get("reference_image_applied")]
        warm_ref_calls = [c for c in warm_pool if c.get("reference_image_applied")]

        def _hit_rate(pool: Sequence[Mapping[str, Any]]) -> tuple[float, int, int]:
            hits = 0
            misses = 0
            for rec in pool:
                ch = int(rec.get("ip_adapter_cache_hits", 0) or 0)
                cm = int(rec.get("ip_adapter_cache_misses", 0) or 0)
                if ch + cm > 0:
                    hits += ch
                    misses += cm
                elif rec.get("ip_adapter_cache_hit") is True:
                    hits += 1
                else:
                    misses += 1
            denom = hits + misses
            return (round(hits / float(denom), 4) if denom > 0 else 0.0), hits, misses

        embed_cache_hit_rate, total_hits, total_misses = _hit_rate(ref_calls)
        warm_embed_cache_hit_rate, _, _ = _hit_rate(warm_ref_calls)

    pass_counts = [int(c["generation_pass_count"]) for c in all_calls]
    warm_pass_counts = [int(c["generation_pass_count"]) for c in warm_pool]
    generation_pass_count = int(round(_median([float(p) for p in warm_pass_counts])))

    vram_allocs = [
        float(c["peak_vram_allocated_mb"])
        for c in all_calls
        if _is_finite_number(c.get("peak_vram_allocated_mb"))
    ]
    vram_resvs = [
        float(c["peak_vram_reserved_mb"])
        for c in all_calls
        if _is_finite_number(c.get("peak_vram_reserved_mb"))
    ]
    peak_vram_allocated_mb = round(max(vram_allocs), 2) if vram_allocs else None
    peak_vram_reserved_mb = round(max(vram_resvs), 2) if vram_resvs else None

    timing_sources = sorted({str(c["adapter_timing_source"]) for c in all_calls})
    timing_source = timing_sources[0] if len(timing_sources) == 1 else "mixed"

    summary: dict[str, Any] = {
        "track_id": track_id,
        "description": description,
        "has_reference": has_reference,
        "call_count": len(all_calls),
        "warm_count": len(warm_calls),
        "first_total_ms": first_total_ms,
        "first_gpu_ms": first_gpu_ms,
        "warm_median_total_ms": warm_median_total_ms,
        "warm_max_total_ms": warm_max_total_ms,
        "warm_p95_total_ms": warm_p95_total_ms,
        "warm_median_gpu_ms": warm_median_gpu_ms,
        "delta_vs_no_ref_ms": delta_vs_no_ref_ms,
        "first_delta_vs_no_ref_ms": first_delta_vs_no_ref_ms,
        "adapter_load_ms": adapter_load_total_ms,
        "adapter_attach_ms": adapter_attach_warm_ms,
        "adapter_encode_ms": adapter_encode_warm_ms,
        "adapter_detach_ms": adapter_detach_warm_ms,
        "adapter_overhead_ms": adapter_overhead_warm_ms,
        "adapter_breakdown": adapter_breakdown,
        "adapter_timing_source": timing_source,
        "ip_adapter_load_count": ip_adapter_load_count,
        "track_ip_adapter_loads": track_ip_adapter_loads,
        "embed_cache_hit_rate": embed_cache_hit_rate,
        "warm_embed_cache_hit_rate": warm_embed_cache_hit_rate,
        "embed_cache_hits": total_hits,
        "embed_cache_misses": total_misses,
        "generation_pass_count": generation_pass_count,
        "first_generation_pass_count": pass_counts[0],
        "max_generation_pass_count": max(pass_counts),
        "peak_vram_allocated_mb": peak_vram_allocated_mb,
        "peak_vram_reserved_mb": peak_vram_reserved_mb,
    }
    if extra:
        summary.update(extra)
    return summary


def run_reference_latency_benchmark(
    *,
    backend: str = "stub",
    device: str = "cpu",
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    model_revision: str | None = None,
    local_files_only: bool = False,
    silhouette_mode: str = "preserve",
    mode: str = "preview",
    size: int = DEFAULT_GPU_SIZE,
    repeats: int = DEFAULT_REPEATS,
    seed: int = DEFAULT_SEED,
    steps: int | None = None,
    strength: float | None = None,
    guidance_scale: float | None = None,
    global_prompt: str = DEFAULT_GLOBAL_PROMPT,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    reference_weight: float = DEFAULT_REFERENCE_WEIGHT,
    layer_id: str = DEFAULT_LAYER_ID,
    output_dir: str | Path | None = None,
    command_line: str = "",
    engine: Any | None = None,
    cache_dir: str | Path | None = None,
    compare_preload: bool = False,
) -> dict[str, Any]:
    """Execute the full Issue #149 controlled reference-image latency & isolation benchmark."""
    if backend not in ("stub", "diffusers"):
        raise ValueError(f"Unsupported backend '{backend}' (expected 'stub' or 'diffusers')")
    if silhouette_mode not in VALID_SILHOUETTE_MODES:
        raise ValueError(
            f"Unsupported silhouette_mode '{silhouette_mode}' "
            f"(expected one of {', '.join(VALID_SILHOUETTE_MODES)})"
        )
    if mode not in ("preview", "finish"):
        raise ValueError(f"Unsupported mode '{mode}' (expected 'preview' or 'finish')")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")
    if size < 32:
        raise ValueError(f"size must be >= 32, got {size}")
    if not (0.0 <= float(reference_weight) <= 1.0):
        raise ValueError(f"reference_weight must be within [0.0, 1.0], got {reference_weight}")

    effective_device = "cpu" if backend == "stub" else (device or "cuda")
    if backend == "diffusers" and not (
        effective_device == "cuda" or effective_device.startswith("cuda:")
    ):
        raise ValueError(
            f"Diffusers backend requires a CUDA device, got device='{effective_device}'"
        )

    presets = load_inference_presets()
    mode_preset = presets.preview if mode == "preview" else presets.finish
    fixed_steps = int(mode_preset.default_steps if steps is None else steps)
    fixed_strength = float(mode_preset.default_strength if strength is None else strength)
    fixed_guidance = float(
        mode_preset.default_guidance_scale if guidance_scale is None else guidance_scale
    )

    caps = build_capabilities_from_presets(
        presets,
        server_kind="gpu",
        mock_fault_injection=False,
        silhouette_mode=silhouette_mode,
    )
    config = InferenceEngineConfig(
        backend=backend,
        model_id=model_id,
        model_revision=model_revision,
        dtype=dtype,
        device=effective_device,
        local_files_only=local_files_only,
        silhouette_mode=silhouette_mode,
    )

    if engine is None:
        engine = (
            StubInferenceEngine(config)
            if backend == "stub"
            else DiffusersInferenceEngine(config)
        )

    meta = engine.load()
    real_gpu_verified = bool(getattr(meta, "real_gpu_verified", False)) and backend == "diffusers"
    execution_mode = "gpu_diffusers" if real_gpu_verified else "cpu_stub_dry_run"

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path("experiments/runs") / f"issue149-ref-latency-{ts}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (out_dir / "outputs").mkdir(parents=True, exist_ok=True)

    artifact_png_list: list[dict[str, Any]] = []
    artifact_by_path: dict[str, dict[str, Any]] = {}
    artifact_sha256: dict[str, str] = {}

    def _write_png(rel_path: str, img: RgbaImage, *, kind: str) -> str:
        png_bytes = img.to_png_bytes()
        target = out_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
        digest = hashlib.sha256(png_bytes).hexdigest()
        rec = {
            "path": rel_path,
            "sha256": digest,
            "width": img.width,
            "height": img.height,
            "kind": kind,
        }
        artifact_png_list.append(rec)
        artifact_by_path[rel_path] = rec
        artifact_sha256[rel_path] = digest
        return rel_path

    # Build deterministic fixtures & reference images
    single_fix = build_single_material_fixture(size=size, stroke_count=repeats)
    multi_fix = build_multi_material_fixture(size=size, stroke_count=repeats)
    refs = build_reference_image_set(ref_size=64)

    _write_png("inputs/sketch_single_stroke00.png", single_fix.frames[0], kind="input_sketch")
    _write_png("inputs/sketch_single_stroke_last.png", single_fix.frames[-1], kind="input_sketch")
    _write_png("inputs/sketch_3mat_stroke00.png", multi_fix.frames[0], kind="input_sketch")
    _write_png("inputs/ref_global.png", refs.ref_global, kind="reference_image")
    _write_png("inputs/ref_mat_single.png", refs.ref_mat_single, kind="reference_image")
    _write_png("inputs/ref_multi_a.png", refs.ref_multi_a, kind="reference_image")
    _write_png("inputs/ref_multi_b.png", refs.ref_multi_b, kind="reference_image")
    _write_png("inputs/ref_cycle_a.png", refs.ref_cycle_a, kind="reference_image")
    _write_png("inputs/ref_cycle_b.png", refs.ref_cycle_b, kind="reference_image")

    erode_margin = max(2, min(4, size // 16))
    mat_a_interior = _erode_mask_interior(
        multi_fix.mat_a_mask_weights, multi_fix.width, multi_fix.height, erode_margin
    )
    mat_b_interior = _erode_mask_interior(
        multi_fix.mat_b_mask_weights, multi_fix.width, multi_fix.height, erode_margin
    )
    mat_ctrl_interior = _erode_mask_interior(
        multi_fix.mat_ctrl_mask_weights, multi_fix.width, multi_fix.height, erode_margin
    )

    fixed_conditions_verified = True
    max_transparent_bg_changed = 0
    max_alpha_mismatched = 0
    all_vram_alloc: list[float] = []
    all_vram_resv: list[float] = []
    any_ip_adapter_used = False
    edit_rev_counter = 0
    last_seen_ip_load_count = 0

    observer = _PipeIpAdapterObserver(
        getattr(engine, "_pipe", None) if backend == "diffusers" else None
    )

    def _execute_call(
        payload: dict[str, Any],
        *,
        step_label: str,
        input_image: RgbaImage,
    ) -> tuple[RgbaImage, dict[str, Any]]:
        nonlocal fixed_conditions_verified, max_transparent_bg_changed
        nonlocal max_alpha_mismatched, any_ip_adapter_used, last_seen_ip_load_count

        req = parse_generate_request(payload, caps)
        if (
            req.image.width != size
            or req.image.height != size
            or req.layer_id != layer_id
            or req.mode != mode
            or req.global_prompt != global_prompt
            or req.negative_prompt != negative_prompt
            or req.settings.seed != seed
            or req.settings.steps != fixed_steps
            or abs(req.settings.strength - fixed_strength) > 1e-9
            or abs(req.settings.guidance_scale - fixed_guidance) > 1e-9
        ):
            fixed_conditions_verified = False

        load_count_before = last_seen_ip_load_count
        observer.reset_call()
        t0 = time.perf_counter()
        inf_out = engine.generate(req, cancel_event=threading.Event())
        wall_ms = (time.perf_counter() - t0) * 1000.0
        hook_stats = observer.snapshot_call() if backend == "diffusers" else None

        telemetry = extract_adapter_telemetry(inf_out, wall_ms=wall_ms, hook_stats=hook_stats)
        last_seen_ip_load_count = max(
            last_seen_ip_load_count, int(telemetry["ip_adapter_load_count"])
        )
        alpha_check = verify_alpha_invariance(input_image, inf_out.image)
        max_transparent_bg_changed = max(
            max_transparent_bg_changed, alpha_check["transparent_bg_changed_pixels"]
        )
        max_alpha_mismatched = max(
            max_alpha_mismatched, alpha_check["alpha_mismatched_pixels"]
        )
        if telemetry["peak_vram_allocated_mb"] is not None:
            all_vram_alloc.append(float(telemetry["peak_vram_allocated_mb"]))
        if telemetry["peak_vram_reserved_mb"] is not None:
            all_vram_resv.append(float(telemetry["peak_vram_reserved_mb"]))
        if (
            telemetry["ip_adapter_load_count"] > 0
            or (
                telemetry["reference_image_applied"]
                and telemetry["reference_image_method"] not in (None, "color_tone_baseline")
            )
        ):
            any_ip_adapter_used = True

        applied_settings = (
            dict(inf_out.applied_settings)
            if isinstance(getattr(inf_out, "applied_settings", None), Mapping)
            else {}
        )
        call_record: dict[str, Any] = {
            "step_label": step_label,
            "request_id": req.request_id,
            "layer_id": req.layer_id,
            "edit_revision": req.edit_revision,
            "mode": req.mode,
            "seed": req.settings.seed,
            "steps": req.settings.steps,
            "strength": req.settings.strength,
            "guidance_scale": req.settings.guidance_scale,
            "active_reference_sources": applied_settings.get("active_reference_sources"),
            "regional_conditioning_strategy": applied_settings.get(
                "regional_conditioning_strategy"
            ),
            "ip_adapter_load_count_before": load_count_before,
            **telemetry,
            **alpha_check,
        }
        return inf_out.image, call_record

    def _next_rev() -> int:
        nonlocal edit_rev_counter
        edit_rev_counter += 1
        return edit_rev_counter

    tracks: dict[str, Any] = {}
    contact_panels: list[tuple[str, RgbaImage]] = [("IN SINGLE", single_fix.frames[0])]

    with observer.attach():
        # -------------------------------------------------------------------
        # Track 1: no_ref (0 reference images: 1st call + N repeated strokes)
        # -------------------------------------------------------------------
        no_ref_calls: list[dict[str, Any]] = []
        no_ref_first_img: RgbaImage | None = None
        no_ref_last_img: RgbaImage | None = None
        for idx in range(repeats + 1):
            label = "first" if idx == 0 else f"warm_stroke_{idx:02d}"
            payload = _build_single_material_payload(
                single_fix,
                frame_index=idx,
                request_id=f"bench149-no_ref-{idx:02d}",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                global_ref=None,
                material_ref=None,
                reference_weight=reference_weight,
            )
            out_img, rec = _execute_call(
                payload, step_label=label, input_image=single_fix.frames[idx]
            )
            no_ref_calls.append(rec)
            if idx == 0:
                no_ref_first_img = out_img
            no_ref_last_img = out_img

        assert no_ref_first_img is not None and no_ref_last_img is not None
        no_ref_first_png = _write_png("outputs/no_ref_first.png", no_ref_first_img, kind="track_output")
        no_ref_last_png = _write_png("outputs/no_ref_warm_last.png", no_ref_last_img, kind="track_output")
        contact_panels.append(("NO REF", no_ref_first_img))

        no_ref_summary = summarize_track_calls(
            track_id="no_ref",
            description="0 reference images (cold/1st call + repeated incremental strokes)",
            first_call=no_ref_calls[0],
            warm_calls=no_ref_calls[1:],
            has_reference=False,
            no_ref_baseline=None,
            extra={
                "artifacts": {
                    "first_png": no_ref_first_png,
                    "warm_last_png": no_ref_last_png,
                },
            },
        )
        tracks["no_ref"] = {**no_ref_summary, "calls": no_ref_calls}

        # -------------------------------------------------------------------
        # Track 2: global_1ref (1 global ref: 1st call + N repeated strokes)
        # -------------------------------------------------------------------
        global_calls: list[dict[str, Any]] = []
        global_first_img: RgbaImage | None = None
        global_last_img: RgbaImage | None = None
        for idx in range(repeats + 1):
            label = "first_after_add_ref" if idx == 0 else f"warm_stroke_{idx:02d}"
            payload = _build_single_material_payload(
                single_fix,
                frame_index=idx,
                request_id=f"bench149-global_1ref-{idx:02d}",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                global_ref=refs.ref_global,
                material_ref=None,
                reference_weight=reference_weight,
            )
            out_img, rec = _execute_call(
                payload, step_label=label, input_image=single_fix.frames[idx]
            )
            global_calls.append(rec)
            if idx == 0:
                global_first_img = out_img
            global_last_img = out_img

        assert global_first_img is not None and global_last_img is not None
        global_first_png = _write_png(
            "outputs/global_1ref_first.png", global_first_img, kind="track_output"
        )
        global_last_png = _write_png(
            "outputs/global_1ref_warm_last.png", global_last_img, kind="track_output"
        )
        contact_panels.append(("GLOBAL 1REF", global_first_img))
        global_vs_noref = compute_region_rgb_diff(
            global_first_img, no_ref_first_img, single_fix.mask_weights
        )

        global_summary = summarize_track_calls(
            track_id="global_1ref",
            description="1 global reference image (1st call immediately after add + repeated strokes)",
            first_call=global_calls[0],
            warm_calls=global_calls[1:],
            has_reference=True,
            no_ref_baseline=no_ref_summary,
            extra={
                "effect_vs_no_ref_l1_rgb": global_vs_noref["mean_l1_rgb"],
                "artifacts": {
                    "first_png": global_first_png,
                    "warm_last_png": global_last_png,
                },
            },
        )
        tracks["global_1ref"] = {**global_summary, "calls": global_calls}

        # -------------------------------------------------------------------
        # Track 3: material_1ref (1 per-material ref on 1 material)
        # -------------------------------------------------------------------
        mat1_calls: list[dict[str, Any]] = []
        mat1_first_img: RgbaImage | None = None
        mat1_last_img: RgbaImage | None = None
        for idx in range(repeats + 1):
            label = "first_after_add_ref" if idx == 0 else f"warm_stroke_{idx:02d}"
            payload = _build_single_material_payload(
                single_fix,
                frame_index=idx,
                request_id=f"bench149-material_1ref-{idx:02d}",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                global_ref=None,
                material_ref=refs.ref_mat_single,
                material_ref_mode="texture",
                reference_weight=reference_weight,
            )
            out_img, rec = _execute_call(
                payload, step_label=label, input_image=single_fix.frames[idx]
            )
            mat1_calls.append(rec)
            if idx == 0:
                mat1_first_img = out_img
            mat1_last_img = out_img

        assert mat1_first_img is not None and mat1_last_img is not None
        mat1_first_png = _write_png(
            "outputs/material_1ref_first.png", mat1_first_img, kind="track_output"
        )
        mat1_last_png = _write_png(
            "outputs/material_1ref_warm_last.png", mat1_last_img, kind="track_output"
        )
        contact_panels.append(("MAT 1REF", mat1_first_img))
        mat1_vs_noref = compute_region_rgb_diff(
            mat1_first_img, no_ref_first_img, single_fix.mask_weights
        )

        mat1_summary = summarize_track_calls(
            track_id="material_1ref",
            description="1 per-material reference image on 1 material (1st call + repeated strokes)",
            first_call=mat1_calls[0],
            warm_calls=mat1_calls[1:],
            has_reference=True,
            no_ref_baseline=no_ref_summary,
            extra={
                "effect_vs_no_ref_l1_rgb": mat1_vs_noref["mean_l1_rgb"],
                "artifacts": {
                    "first_png": mat1_first_png,
                    "warm_last_png": mat1_last_png,
                },
            },
        )
        tracks["material_1ref"] = {**mat1_summary, "calls": mat1_calls}

        # -------------------------------------------------------------------
        # Track 4: multi_material_2ref (2 adjacent refs + unreferenced 3rd control region)
        # -------------------------------------------------------------------
        multi_calls: list[dict[str, Any]] = []
        multi_first_img: RgbaImage | None = None
        multi_last_img: RgbaImage | None = None
        for idx in range(repeats + 1):
            label = "first_after_add_2ref" if idx == 0 else f"warm_stroke_{idx:02d}"
            payload = _build_multi_material_payload(
                multi_fix,
                frame_index=idx,
                request_id=f"bench149-multi_material_2ref-{idx:02d}",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                mat_a_ref=refs.ref_multi_a,
                mat_b_ref=refs.ref_multi_b,
                reference_weight=reference_weight,
            )
            out_img, rec = _execute_call(
                payload, step_label=label, input_image=multi_fix.frames[idx]
            )
            multi_calls.append(rec)
            if idx == 0:
                multi_first_img = out_img
            multi_last_img = out_img

        assert multi_first_img is not None and multi_last_img is not None

        # Dedicated isolation probes on frame 0 (excluded from first/warm latency stats):
        # Probe BA swaps ref_multi_a <-> ref_multi_b while keeping mat_ctrl unreferenced.
        probe_ba_img, probe_ba_rec = _execute_call(
            _build_multi_material_payload(
                multi_fix,
                frame_index=0,
                request_id="bench149-multi_probe-ba",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                mat_a_ref=refs.ref_multi_b,
                mat_b_ref=refs.ref_multi_a,
                reference_weight=reference_weight,
            ),
            step_label="isolation_probe_swapped_ba",
            input_image=multi_fix.frames[0],
        )
        probe_noref_img, probe_noref_rec = _execute_call(
            _build_multi_material_payload(
                multi_fix,
                frame_index=0,
                request_id="bench149-multi_probe-noref",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                mat_a_ref=None,
                mat_b_ref=None,
                reference_weight=reference_weight,
            ),
            step_label="isolation_probe_noref",
            input_image=multi_fix.frames[0],
        )

        ctrl_bleed = compute_region_rgb_diff(multi_first_img, probe_ba_img, mat_ctrl_interior)
        ctrl_vs_noref = compute_region_rgb_diff(multi_first_img, probe_noref_img, mat_ctrl_interior)
        mat_a_effect = compute_region_rgb_diff(multi_first_img, probe_ba_img, mat_a_interior)
        mat_b_effect = compute_region_rgb_diff(multi_first_img, probe_ba_img, mat_b_interior)

        multi_first_png = _write_png(
            "outputs/multi_material_2ref_first.png", multi_first_img, kind="track_output"
        )
        multi_last_png = _write_png(
            "outputs/multi_material_2ref_warm_last.png", multi_last_img, kind="track_output"
        )
        multi_ba_png = _write_png(
            "outputs/multi_material_2ref_probe_ba.png", probe_ba_img, kind="bleed_probe"
        )
        multi_noref_png = _write_png(
            "outputs/multi_material_2ref_probe_noref.png", probe_noref_img, kind="bleed_probe"
        )
        contact_panels.append(("3MAT AB", multi_first_img))
        contact_panels.append(("3MAT BA", probe_ba_img))

        bleed_check = {
            "erode_margin_px": erode_margin,
            "control_region_id": "mat_ctrl",
            "control_region_bleed_l1_rgb": ctrl_bleed["mean_l1_rgb"],
            "control_region_bleed_changed_pixels": ctrl_bleed["changed_pixels"],
            "control_region_checked_pixels": ctrl_bleed["checked_pixels"],
            "control_region_vs_noref_l1_rgb": ctrl_vs_noref["mean_l1_rgb"],
            "control_region_vs_noref_changed_pixels": ctrl_vs_noref["changed_pixels"],
            "mat_a_ref_effect_l1_rgb": mat_a_effect["mean_l1_rgb"],
            "mat_b_ref_effect_l1_rgb": mat_b_effect["mean_l1_rgb"],
            "zero_bleed_passed": (
                ctrl_bleed["mean_l1_rgb"] == 0.0 and ctrl_bleed["changed_pixels"] == 0
            ),
            "probe_calls": [probe_ba_rec, probe_noref_rec],
        }
        multi_summary = summarize_track_calls(
            track_id="multi_material_2ref",
            description=(
                "2 adjacent materials with distinct references + unreferenced 3rd control region"
            ),
            first_call=multi_calls[0],
            warm_calls=multi_calls[1:],
            has_reference=True,
            no_ref_baseline=no_ref_summary,
            extra={
                "bleed_check": bleed_check,
                "artifacts": {
                    "first_png": multi_first_png,
                    "warm_last_png": multi_last_png,
                    "probe_ba_png": multi_ba_png,
                    "probe_noref_png": multi_noref_png,
                },
            },
        )
        tracks["multi_material_2ref"] = {**multi_summary, "calls": multi_calls}

        # -------------------------------------------------------------------
        # Track 5: replace_and_clear_cycle (add ref A -> replace ref B -> clear ref)
        # -------------------------------------------------------------------
        cycle_calls: list[dict[str, Any]] = []

        def _cycle_call(
            step_label: str,
            req_suffix: str,
            *,
            global_ref: RgbaImage | None = None,
            material_ref: RgbaImage | None = None,
            material_ref_mode: str = "texture",
            record_in_track: bool = True,
        ) -> tuple[RgbaImage, dict[str, Any]]:
            payload = _build_single_material_payload(
                single_fix,
                frame_index=0,
                request_id=f"bench149-cycle-{req_suffix}",
                edit_revision=_next_rev(),
                layer_id=layer_id,
                mode=mode,
                steps=fixed_steps,
                strength=fixed_strength,
                guidance_scale=fixed_guidance,
                seed=seed,
                global_prompt=global_prompt,
                negative_prompt=negative_prompt,
                global_ref=global_ref,
                material_ref=material_ref,
                material_ref_mode=material_ref_mode,
                reference_weight=reference_weight,
            )
            img, rec = _execute_call(
                payload, step_label=step_label, input_image=single_fix.frames[0]
            )
            if record_in_track:
                cycle_calls.append(rec)
            return img, rec

        cyc_base_img, cyc_base_rec = _cycle_call(
            "baseline_no_ref", "00-baseline", record_in_track=False
        )
        cyc_mat_a_img, _ = _cycle_call(
            "material_add_ref_a", "01-mat-add-a", material_ref=refs.ref_cycle_a, material_ref_mode="texture"
        )
        cyc_mat_b_img, _ = _cycle_call(
            "material_replace_ref_b", "02-mat-replace-b", material_ref=refs.ref_cycle_b, material_ref_mode="pattern"
        )
        cyc_mat_clr_img, cyc_mat_clr_rec = _cycle_call("material_clear_ref", "03-mat-clear")
        cyc_mat_clean_b_img, _ = _cycle_call(
            "material_clean_ref_b", "04-mat-clean-b", material_ref=refs.ref_cycle_b, material_ref_mode="pattern"
        )
        cyc_glb_a_img, _ = _cycle_call(
            "global_add_ref_a", "05-global-add-a", global_ref=refs.ref_cycle_a
        )
        cyc_glb_b_img, _ = _cycle_call(
            "global_replace_ref_b", "06-global-replace-b", global_ref=refs.ref_cycle_b
        )
        cyc_glb_clr_img, cyc_glb_clr_rec = _cycle_call("global_clear_ref", "07-global-clear")

        mat_a_vs_base = compute_region_rgb_diff(cyc_mat_a_img, cyc_base_img, single_fix.mask_weights)
        mat_b_vs_a = compute_region_rgb_diff(cyc_mat_b_img, cyc_mat_a_img, single_fix.mask_weights)
        mat_clr_vs_base = compute_region_rgb_diff(cyc_mat_clr_img, cyc_base_img)
        mat_clr_vs_session_noref = compute_region_rgb_diff(cyc_mat_clr_img, no_ref_first_img)
        mat_rep_b_vs_clean_b = compute_region_rgb_diff(cyc_mat_b_img, cyc_mat_clean_b_img)

        glb_a_vs_base = compute_region_rgb_diff(cyc_glb_a_img, cyc_base_img, single_fix.mask_weights)
        glb_b_vs_a = compute_region_rgb_diff(cyc_glb_b_img, cyc_glb_a_img, single_fix.mask_weights)
        glb_clr_vs_base = compute_region_rgb_diff(cyc_glb_clr_img, cyc_base_img)
        glb_clr_vs_session_noref = compute_region_rgb_diff(cyc_glb_clr_img, no_ref_first_img)

        cyc_base_png = _write_png("outputs/cycle_baseline_no_ref.png", cyc_base_img, kind="cycle_output")
        cyc_mat_a_png = _write_png("outputs/cycle_mat_add_ref_a.png", cyc_mat_a_img, kind="cycle_output")
        cyc_mat_b_png = _write_png("outputs/cycle_mat_replace_ref_b.png", cyc_mat_b_img, kind="cycle_output")
        cyc_mat_clr_png = _write_png("outputs/cycle_mat_clear_ref.png", cyc_mat_clr_img, kind="cycle_output")
        cyc_mat_clean_b_png = _write_png(
            "outputs/cycle_mat_clean_ref_b.png", cyc_mat_clean_b_img, kind="cycle_output"
        )
        cyc_glb_a_png = _write_png("outputs/cycle_global_add_ref_a.png", cyc_glb_a_img, kind="cycle_output")
        cyc_glb_b_png = _write_png(
            "outputs/cycle_global_replace_ref_b.png", cyc_glb_b_img, kind="cycle_output"
        )
        cyc_glb_clr_png = _write_png(
            "outputs/cycle_global_clear_ref.png", cyc_glb_clr_img, kind="cycle_output"
        )

        contact_panels.append(("CYC REF A", cyc_mat_a_img))
        contact_panels.append(("CYC REF B", cyc_mat_b_img))
        contact_panels.append(("CYC CLEAR", cyc_mat_clr_img))

        leak_check = {
            "baseline_call": cyc_base_rec,
            "material_add_a_vs_baseline_l1_rgb": mat_a_vs_base["mean_l1_rgb"],
            "material_replace_b_vs_a_l1_rgb": mat_b_vs_a["mean_l1_rgb"],
            "material_clear_vs_baseline_l1_rgb": mat_clr_vs_base["mean_l1_rgb"],
            "material_clear_vs_baseline_changed_pixels": mat_clr_vs_base["changed_pixels"],
            "material_clear_vs_session_noref_l1_rgb": mat_clr_vs_session_noref["mean_l1_rgb"],
            "material_clear_vs_session_noref_changed_pixels": mat_clr_vs_session_noref["changed_pixels"],
            "material_clear_reference_applied": bool(cyc_mat_clr_rec["reference_image_applied"]),
            "replace_b_vs_clean_b_l1_rgb": mat_rep_b_vs_clean_b["mean_l1_rgb"],
            "replace_b_vs_clean_b_changed_pixels": mat_rep_b_vs_clean_b["changed_pixels"],
            "global_add_a_vs_baseline_l1_rgb": glb_a_vs_base["mean_l1_rgb"],
            "global_replace_b_vs_a_l1_rgb": glb_b_vs_a["mean_l1_rgb"],
            "global_clear_vs_baseline_l1_rgb": glb_clr_vs_base["mean_l1_rgb"],
            "global_clear_vs_baseline_changed_pixels": glb_clr_vs_base["changed_pixels"],
            "global_clear_vs_session_noref_l1_rgb": glb_clr_vs_session_noref["mean_l1_rgb"],
            "global_clear_vs_session_noref_changed_pixels": glb_clr_vs_session_noref["changed_pixels"],
            "global_clear_reference_applied": bool(cyc_glb_clr_rec["reference_image_applied"]),
            "zero_residual_leak_passed": (
                mat_clr_vs_base["mean_l1_rgb"] == 0.0
                and mat_clr_vs_base["changed_pixels"] == 0
                and mat_clr_vs_session_noref["mean_l1_rgb"] == 0.0
                and mat_clr_vs_session_noref["changed_pixels"] == 0
                and not bool(cyc_mat_clr_rec["reference_image_applied"])
                and mat_rep_b_vs_clean_b["mean_l1_rgb"] == 0.0
                and mat_rep_b_vs_clean_b["changed_pixels"] == 0
                and glb_clr_vs_base["mean_l1_rgb"] == 0.0
                and glb_clr_vs_base["changed_pixels"] == 0
                and glb_clr_vs_session_noref["mean_l1_rgb"] == 0.0
                and glb_clr_vs_session_noref["changed_pixels"] == 0
                and not bool(cyc_glb_clr_rec["reference_image_applied"])
            ),
        }

        cycle_summary = summarize_track_calls(
            track_id="replace_and_clear_cycle",
            description="add ref A -> replace with ref B -> clear ref (material & global 0-leak check)",
            first_call=cycle_calls[0],  # material_add_ref_a (1st ref add in cycle)
            warm_calls=cycle_calls[1:],  # replace / clear / clean-b / global cycle steps
            has_reference=True,
            no_ref_baseline=no_ref_summary,
            extra={
                "leak_check": leak_check,
                "artifacts": {
                    "baseline_no_ref_png": cyc_base_png,
                    "mat_add_ref_a_png": cyc_mat_a_png,
                    "mat_replace_ref_b_png": cyc_mat_b_png,
                    "mat_clear_ref_png": cyc_mat_clr_png,
                    "mat_clean_ref_b_png": cyc_mat_clean_b_png,
                    "global_add_ref_a_png": cyc_glb_a_png,
                    "global_replace_ref_b_png": cyc_glb_b_png,
                    "global_clear_ref_png": cyc_glb_clr_png,
                },
            },
        )
        tracks["replace_and_clear_cycle"] = {**cycle_summary, "calls": cycle_calls}

    # Build visual comparison contact sheet
    sheet = build_contact_sheet(
        contact_panels,
        tile_size=min(128, max(64, size // 4)),
    )
    contact_sheet_png = _write_png("contact_sheet.png", sheet, kind="contact_sheet")

    # Resolve HF provenance AFTER executing reference tracks so IP-Adapter loaded state is known
    tiny_vae_mgr = getattr(engine, "_tiny_vae_mgr", None)
    tiny_vae_obj = getattr(tiny_vae_mgr, "tiny_vae", None) if tiny_vae_mgr is not None else None
    tiny_vae_loaded = bool(getattr(engine, "_tiny_vae_loaded", False))
    lcm_lora_repo = presets.preview.lcm_lora_repo if presets.preview.lcm_lora_enabled else None
    taesdxl_repo = config.preview_tiny_vae_repo if config.use_preview_tiny_vae else None
    ref_preset = presets.reference_style

    resolved_model_revision, auxiliary_model_revisions = resolve_benchmark_revisions(
        backend=backend,
        real_gpu_verified=real_gpu_verified,
        model_id=meta.model_id,
        requested_revision=model_revision,
        pipe=getattr(engine, "_pipe", None),
        meta_model_revision=getattr(meta, "model_revision", None),
        lcm_lora_repo=lcm_lora_repo,
        lcm_lora_loaded=bool(getattr(meta, "lcm_lora_loaded", False)),
        taesdxl_repo=taesdxl_repo,
        taesdxl_loaded=tiny_vae_loaded,
        taesdxl_vae=tiny_vae_obj,
        ip_adapter_repo=ref_preset.ip_adapter_repo,
        ip_adapter_subfolder=ref_preset.ip_adapter_subfolder,
        ip_adapter_weight=ref_preset.ip_adapter_weight,
        ip_adapter_loaded=bool(real_gpu_verified and any_ip_adapter_used),
        cache_dir=cache_dir,
    )

    overall_peak_alloc = round(max(all_vram_alloc), 2) if all_vram_alloc else None
    overall_peak_resv = round(max(all_vram_resv), 2) if all_vram_resv else None
    overall_ip_load_count = max(int(tracks[t]["ip_adapter_load_count"]) for t in TRACK_ORDER)

    reference_effect_passed = bool(
        float(global_summary["effect_vs_no_ref_l1_rgb"]) > 0.0
        and float(mat1_summary["effect_vs_no_ref_l1_rgb"]) > 0.0
        and float(bleed_check["mat_a_ref_effect_l1_rgb"]) > 0.0
        and float(bleed_check["mat_b_ref_effect_l1_rgb"]) > 0.0
        and float(leak_check["material_add_a_vs_baseline_l1_rgb"]) > 0.0
        and float(leak_check["material_replace_b_vs_a_l1_rgb"]) > 0.0
        and float(leak_check["global_add_a_vs_baseline_l1_rgb"]) > 0.0
        and float(leak_check["global_replace_b_vs_a_l1_rgb"]) > 0.0
    )

    all_leak_checks_passed = bool(
        bleed_check["zero_bleed_passed"]
        and leak_check["zero_residual_leak_passed"]
        and reference_effect_passed
        and max_transparent_bg_changed == 0
        and (max_alpha_mismatched == 0 if silhouette_mode == "preserve" else True)
    )
    all_invariants_passed = bool(
        fixed_conditions_verified and reference_effect_passed and all_leak_checks_passed
    )

    invariants: dict[str, Any] = {
        "fixed_conditions_verified": fixed_conditions_verified,
        "global_1ref_effect_vs_no_ref_l1_rgb": global_summary["effect_vs_no_ref_l1_rgb"],
        "material_1ref_effect_vs_no_ref_l1_rgb": mat1_summary["effect_vs_no_ref_l1_rgb"],
        "multi_material_control_bleed_l1_rgb": bleed_check["control_region_bleed_l1_rgb"],
        "multi_material_control_bleed_changed_pixels": bleed_check[
            "control_region_bleed_changed_pixels"
        ],
        "multi_material_mat_a_ref_effect_l1_rgb": bleed_check["mat_a_ref_effect_l1_rgb"],
        "multi_material_mat_b_ref_effect_l1_rgb": bleed_check["mat_b_ref_effect_l1_rgb"],
        "replace_clear_material_add_a_effect_l1_rgb": leak_check[
            "material_add_a_vs_baseline_l1_rgb"
        ],
        "replace_clear_material_replace_b_vs_a_l1_rgb": leak_check[
            "material_replace_b_vs_a_l1_rgb"
        ],
        "replace_clear_material_residual_l1_rgb": leak_check["material_clear_vs_baseline_l1_rgb"],
        "replace_clear_material_residual_changed_pixels": leak_check[
            "material_clear_vs_baseline_changed_pixels"
        ],
        "replace_clear_global_add_a_effect_l1_rgb": leak_check[
            "global_add_a_vs_baseline_l1_rgb"
        ],
        "replace_clear_global_replace_b_vs_a_l1_rgb": leak_check[
            "global_replace_b_vs_a_l1_rgb"
        ],
        "replace_clear_global_residual_l1_rgb": leak_check["global_clear_vs_baseline_l1_rgb"],
        "replace_clear_global_residual_changed_pixels": leak_check[
            "global_clear_vs_baseline_changed_pixels"
        ],
        "replace_b_vs_clean_b_residual_l1_rgb": leak_check["replace_b_vs_clean_b_l1_rgb"],
        "replace_b_vs_clean_b_residual_changed_pixels": leak_check[
            "replace_b_vs_clean_b_changed_pixels"
        ],
        "transparent_bg_max_changed_pixels": max_transparent_bg_changed,
        "alpha_max_mismatched_pixels": max_alpha_mismatched,
        "reference_effect_passed": reference_effect_passed,
        "all_leak_checks_passed": all_leak_checks_passed,
        "all_invariants_passed": all_invariants_passed,
    }

    summary_tracks: dict[str, dict[str, Any]] = {}
    for tid in TRACK_ORDER:
        t = tracks[tid]
        summary_tracks[tid] = {
            k: v
            for k, v in t.items()
            if k not in ("calls", "bleed_check", "leak_check", "artifacts")
        }

    fixed_conditions = {
        "model_id": meta.model_id,
        "canvas_size": {"width": size, "height": size},
        "layer_id": layer_id,
        "mode": mode,
        "steps": fixed_steps,
        "strength": fixed_strength,
        "guidance_scale": fixed_guidance,
        "seed": seed,
        "global_prompt": global_prompt,
        "negative_prompt": negative_prompt,
        "reference_weight": float(reference_weight),
        "repeats": repeats,
        "silhouette_mode": silhouette_mode,
    }

    gpu_device_name = (
        str(getattr(meta, "gpu_device_name", "NVIDIA CUDA GPU"))
        if real_gpu_verified
        else "CPU (stub backend - not real GPU)"
    )

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#149",
        "timestamp_utc": ts,
        "command_line": command_line,
        "execution_mode": execution_mode,
        "real_gpu_verified": real_gpu_verified,
        "disclaimer": (
            None
            if real_gpu_verified
            else (
                "CPU stub dry-run (--dry-run / --backend stub): verifies harness logic, "
                "telemetry schema, and 0-leak invariants only. NOT real GPU latency or VRAM."
            )
        ),
        "backend": backend,
        "device": effective_device,
        "dtype": dtype,
        "silhouette_mode": silhouette_mode,
        "model_id": meta.model_id,
        "model_revision": resolved_model_revision,
        "auxiliary_model_revisions": auxiliary_model_revisions,
        "gpu": {
            "available": bool(getattr(meta, "gpu_available", False)) if real_gpu_verified else False,
            "device": effective_device,
            "device_name": gpu_device_name,
            "gpu_policy_matched": (
                getattr(meta, "gpu_policy_matched", None) if real_gpu_verified else None
            ),
            "vram_total_mb": (
                _normalize_optional_mb(getattr(meta, "vram_total_mb", None))
                if real_gpu_verified
                else None
            ),
        },
        "gpu_device_name": gpu_device_name,
        "model_load_wall_ms": round(float(getattr(meta, "load_wall_ms", 0.0)), 3),
        "model_load_count": int(getattr(meta, "model_load_count", 1)),
        "fixed_conditions": fixed_conditions,
        "canvas_size": {"width": size, "height": size},
        "seed": seed,
        "repeats": repeats,
        "peak_vram_allocated_mb": overall_peak_alloc,
        "peak_vram_reserved_mb": overall_peak_resv,
        "summary": {
            "tracks": summary_tracks,
            "ip_adapter_load_count": overall_ip_load_count,
            "max_delta_vs_no_ref_ms": round(
                max(float(tracks[t]["delta_vs_no_ref_ms"]) for t in TRACK_ORDER), 3
            ),
            "material_1ref_warm_under_5000ms": bool(
                float(tracks["material_1ref"]["warm_median_total_ms"]) < 5000.0
            ),
            "peak_vram_allocated_mb": overall_peak_alloc,
            "peak_vram_reserved_mb": overall_peak_resv,
        },
        "tracks": tracks,
        "invariants": invariants,
        "artifacts": {
            "manifest_json": "manifest.json",
            "summary_md": "summary.md",
            "contact_sheet_png": contact_sheet_png,
            "png_files": artifact_png_list,
            "by_path": artifact_by_path,
            "sha256": artifact_sha256,
        },
        **_git_info(),
        "python_version": sys.version.split()[0],
    }

    if compare_preload:
        manifest["preload_comparison"] = measure_preload_comparison(
            config=config,
            caps=caps,
            single_fix=single_fix,
            material_ref=refs.ref_mat_single,
            layer_id=layer_id,
            mode=mode,
            steps=fixed_steps,
            strength=fixed_strength,
            guidance_scale=fixed_guidance,
            seed=seed,
            repeats=repeats,
            global_prompt=global_prompt,
            negative_prompt=negative_prompt,
            reference_weight=reference_weight,
        )

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary_md_text = render_summary_markdown(manifest)
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary_md_text, encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "manifest_json": str(manifest_path),
        "summary_md": str(summary_path),
        "manifest": manifest,
    }


def measure_preload_comparison(
    *,
    config: InferenceEngineConfig,
    caps: Mapping[str, Any],
    single_fix: Any,
    material_ref: RgbaImage,
    layer_id: str,
    mode: str,
    steps: int,
    strength: float,
    guidance_scale: float,
    seed: int,
    repeats: int,
    global_prompt: str,
    negative_prompt: str,
    reference_weight: float,
) -> dict[str, Any]:
    """Measure startup vs first-ref vs repeat-median latency for off/background/sync preload."""
    modes_out: dict[str, dict[str, Any]] = {}
    rev_counter = 10000

    for preload_mode in ("off", "background", "sync"):
        eng = create_engine_from_config(
            config,
            preload_ip_adapter=(preload_mode == "sync"),
        )
        runtime = GpuServerRuntime(
            eng,
            capabilities=dict(caps),
            preload_ip_adapter_mode=preload_mode,
            quiet=True,
        )
        t_start = time.perf_counter()
        runtime.start(load_sync=False)
        ready_status = runtime.wait_until_ready(timeout=300.0)
        startup_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        if ready_status != "ready":
            _, h_err = runtime.health_snapshot()
            runtime.shutdown()
            raise RuntimeError(
                f"Runtime failed to become ready in preload mode '{preload_mode}': {h_err}"
            )

        warmup_wait_ms = 0.0
        if preload_mode == "background":
            t_warm = time.perf_counter()
            runtime.wait_until_ip_adapter_preload_done(timeout=300.0)
            warmup_wait_ms = round((time.perf_counter() - t_warm) * 1000.0, 3)

        try:
            call_totals_ms: list[float] = []
            for idx in range(repeats + 1):
                rev_counter += 1
                payload = _build_single_material_payload(
                    single_fix,
                    frame_index=idx,
                    request_id=f"bench149-preload-{preload_mode}-{idx:02d}",
                    edit_revision=rev_counter,
                    layer_id=layer_id,
                    mode=mode,
                    steps=steps,
                    strength=strength,
                    guidance_scale=guidance_scale,
                    seed=seed,
                    global_prompt=global_prompt,
                    negative_prompt=negative_prompt,
                    global_ref=None,
                    material_ref=material_ref,
                    reference_weight=reference_weight,
                )
                t_req = time.perf_counter()
                req = parse_generate_request(payload, caps)
                preprocess_ms = (time.perf_counter() - t_req) * 1000.0
                resp, _ = runtime.submit_generate(
                    req,
                    preprocess_ms=preprocess_ms,
                    t_request_start=t_req,
                )
                call_totals_ms.append(round(float(resp.timings.total_ms), 3))

            _, health = runtime.health_snapshot()
            first_ms = call_totals_ms[0]
            repeat_med_ms = _median(call_totals_ms[1:])
            entry: dict[str, Any] = {
                "startup_ms": startup_ms,
                "repeat_median_ms": repeat_med_ms,
                "ip_adapter_preload_mode": health.get("ip_adapter_preload_mode", preload_mode),
                "ip_adapter_preload_state": health.get("ip_adapter_preload_state"),
                "ip_adapter_preload_ms": health.get("ip_adapter_preload_ms", 0.0),
                "ip_adapter_load_count": health.get("ip_adapter_load_count", 0),
            }
            if preload_mode == "background":
                entry["warmup_wait_ms"] = warmup_wait_ms
                entry["first_ref_after_warmup_ms"] = first_ms
                entry["total_to_first_ref_ms"] = round(
                    startup_ms + warmup_wait_ms + first_ms, 3
                )
            else:
                entry["first_ref_ms"] = first_ms
                entry["total_to_first_ref_ms"] = round(startup_ms + first_ms, 3)
            modes_out[preload_mode] = entry
        finally:
            runtime.shutdown()

    return {
        "modes": modes_out,
        "repeats": repeats,
    }


def _fmt_opt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "-"
    if isinstance(val, float):
        return f"{val:.3f}{suffix}"
    return f"{val}{suffix}"


def _fmt_rate(val: float | None) -> str:
    if val is None:
        return "-"
    return f"{val * 100.0:.1f}%"


def render_summary_markdown(manifest: Mapping[str, Any]) -> str:
    """Render reproducible Markdown report from a benchmark manifest."""
    fc = manifest["fixed_conditions"]
    inv = manifest["invariants"]
    tracks = manifest["tracks"]
    artifacts = manifest["artifacts"]
    aux = manifest.get("auxiliary_model_revisions")

    lines: list[str] = [
        "# Issue #149 Reference-Image Latency & Isolation Benchmark",
        "",
        f"- **Execution Mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{manifest['backend']}` on `{manifest['gpu_device_name']}` (`device={manifest['device']}`, `dtype={manifest['dtype']}`)",
        f"- **Model**: `{manifest['model_id']}` (`model_revision={manifest['model_revision']}`)",
        f"- **Fixed Conditions**: `{fc['canvas_size']['width']}x{fc['canvas_size']['height']}`, `layer={fc['layer_id']}`, `mode={fc['mode']}`, `steps={fc['steps']}`, `strength={fc['strength']}`, `guidance_scale={fc['guidance_scale']}`, `seed={fc['seed']}`, `repeats={fc['repeats']}`, `silhouette_mode={fc['silhouette_mode']}`",
        f"- **Peak VRAM (MB)**: allocated `{manifest['peak_vram_allocated_mb']}`, reserved `{manifest['peak_vram_reserved_mb']}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (dirty=`{manifest['git_dirty']}`)",
        f"- **Saved PNG Artifacts**: `{len(artifacts['png_files'])}` (contact sheet: `{artifacts['contact_sheet_png']}`)",
        "",
    ]

    if not manifest["real_gpu_verified"]:
        lines.extend(
            [
                "> [!NOTE]",
                "> This run executed with the CPU stub (`--dry-run` / `--backend stub`, `real_gpu_verified=False`).",
                "> It verifies benchmark contracts, schema completeness, and zero-leak invariants only — NOT real GPU latency or VRAM.",
                "> Run `--backend diffusers --device cuda --size 1024 --repeats 10` on NVIDIA A100/H100 for real performance numbers.",
                "",
            ]
        )

    if isinstance(aux, Mapping):
        lines.extend(
            [
                "## Auxiliary Model Revisions",
                "",
                "| Component | Repo ID | Loaded | Commit SHA |",
                "| --- | --- | --- | --- |",
            ]
        )
        for comp_name, info in aux.items():
            lines.append(
                f"| `{comp_name}` | `{info.get('repo_id')}` | `{info.get('loaded')}` | `{info.get('revision')}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## Per-Track Latency Summary",
            "",
            "| Track | First Total ms | First GPU ms | Warm Median ms | Warm P95 ms | Warm Max ms | Warm GPU ms | Delta vs `no_ref` ms | Passes | Peak VRAM MB |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tid in TRACK_ORDER:
        t = tracks[tid]
        lines.append(
            f"| `{tid}` | {t['first_total_ms']:.3f} | {t['first_gpu_ms']:.3f} | "
            f"{t['warm_median_total_ms']:.3f} | {t['warm_p95_total_ms']:.3f} | "
            f"{t['warm_max_total_ms']:.3f} | {t['warm_median_gpu_ms']:.3f} | "
            f"{t['delta_vs_no_ref_ms']:+.3f} | {t['generation_pass_count']} | "
            f"{_fmt_opt(t['peak_vram_allocated_mb'])} |"
        )
    lines.append("")

    lines.extend(
        [
            "## IP-Adapter Breakdown & Cache Telemetry",
            "",
            "| Track | Source | Load Count | Total Load ms | First Overhead ms | Warm Overhead ms | Warm Attach ms | Warm Encode ms | Warm Detach ms | Embed Cache Hit Rate |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tid in TRACK_ORDER:
        t = tracks[tid]
        first_ov = t["adapter_breakdown"]["first"]["adapter_overhead_ms"]
        lines.append(
            f"| `{tid}` | `{t['adapter_timing_source']}` | {t['ip_adapter_load_count']} | "
            f"{t['adapter_load_ms']:.3f} | {first_ov:.3f} | {t['adapter_overhead_ms']:.3f} | "
            f"{t['adapter_attach_ms']:.3f} | {t['adapter_encode_ms']:.3f} | "
            f"{t['adapter_detach_ms']:.3f} | {_fmt_rate(t['embed_cache_hit_rate'])} |"
        )
    lines.append("")

    lines.extend(
        [
            "## Isolation & Zero-Leak Invariants",
            "",
            "| Invariant | Measured | Target |",
            "| --- | ---: | ---: |",
            f"| Fixed conditions verified across all calls | `{inv['fixed_conditions_verified']}` | `True` |",
            f"| `global_1ref` effect vs `no_ref` L1 RGB | {inv['global_1ref_effect_vs_no_ref_l1_rgb']:.4f} | `> 0` |",
            f"| `material_1ref` effect vs `no_ref` L1 RGB | {inv['material_1ref_effect_vs_no_ref_l1_rgb']:.4f} | `> 0` |",
            f"| `multi_material_2ref` 3rd control region bleed L1 RGB | {inv['multi_material_control_bleed_l1_rgb']:.6f} | `0.0` |",
            f"| `multi_material_2ref` 3rd control region bleed changed px | {inv['multi_material_control_bleed_changed_pixels']} | `0` |",
            f"| `multi_material_2ref` mat A ref A vs B effect L1 RGB | {inv['multi_material_mat_a_ref_effect_l1_rgb']:.4f} | `> 0` |",
            f"| `multi_material_2ref` mat B ref B vs A effect L1 RGB | {inv['multi_material_mat_b_ref_effect_l1_rgb']:.4f} | `> 0` |",
            f"| `replace_and_clear_cycle` material add A vs baseline L1 RGB | {inv['replace_clear_material_add_a_effect_l1_rgb']:.4f} | `> 0` |",
            f"| `replace_and_clear_cycle` material replace B vs A L1 RGB | {inv['replace_clear_material_replace_b_vs_a_l1_rgb']:.4f} | `> 0` |",
            f"| `replace_and_clear_cycle` material clear vs baseline L1 RGB | {inv['replace_clear_material_residual_l1_rgb']:.6f} | `0.0` |",
            f"| `replace_and_clear_cycle` global add A vs baseline L1 RGB | {inv['replace_clear_global_add_a_effect_l1_rgb']:.4f} | `> 0` |",
            f"| `replace_and_clear_cycle` global replace B vs A L1 RGB | {inv['replace_clear_global_replace_b_vs_a_l1_rgb']:.4f} | `> 0` |",
            f"| `replace_and_clear_cycle` global clear vs baseline L1 RGB | {inv['replace_clear_global_residual_l1_rgb']:.6f} | `0.0` |",
            f"| `replace_and_clear_cycle` replace B vs clean B L1 RGB | {inv['replace_b_vs_clean_b_residual_l1_rgb']:.6f} | `0.0` |",
            f"| Transparent background (`A == 0`) max changed px | {inv['transparent_bg_max_changed_pixels']} | `0` |",
            f"| Alpha max mismatched px | {inv['alpha_max_mismatched_pixels']} | `0` |",
            f"| Reference effect non-zero across all tracks | `{inv['reference_effect_passed']}` | `True` |",
            f"| All leak checks passed | `{inv['all_leak_checks_passed']}` | `True` |",
            f"| All invariants passed | `{inv['all_invariants_passed']}` | `True` |",
            "",
        ]
    )

    preload_cmp = manifest.get("preload_comparison")
    if isinstance(preload_cmp, Mapping) and isinstance(preload_cmp.get("modes"), Mapping):
        modes_map = preload_cmp["modes"]
        lines.extend(
            [
                "## IP-Adapter Preload Mode Comparison (off vs background vs sync)",
                "",
                "| Mode | Startup ms | Warmup Wait ms | First Ref ms | Repeat Median ms | Total to First Ref ms | Preload State | Preload ms | IP Load Count |",
                "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for mname in ("off", "background", "sync"):
            minfo = modes_map.get(mname)
            if not isinstance(minfo, Mapping):
                continue
            first_key = (
                "first_ref_after_warmup_ms" if mname == "background" else "first_ref_ms"
            )
            lines.append(
                f"| `{mname}` | {float(minfo['startup_ms']):.3f} | "
                f"{_fmt_opt(minfo.get('warmup_wait_ms'))} | "
                f"{float(minfo[first_key]):.3f} | "
                f"{float(minfo['repeat_median_ms']):.3f} | "
                f"{float(minfo['total_to_first_ref_ms']):.3f} | "
                f"`{minfo.get('ip_adapter_preload_state')}` | "
                f"{_fmt_opt(minfo.get('ip_adapter_preload_ms'))} | "
                f"{minfo.get('ip_adapter_load_count', 0)} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Artifact Manifest (PNG SHA-256)",
            "",
            "| Path | Kind | Dimensions | SHA-256 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for item in artifacts["png_files"]:
        lines.append(
            f"| `{item['path']}` | `{item['kind']}` | `{item['width']}x{item['height']}` | `{item['sha256']}` |"
        )
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled reproducible benchmark for Issue #149 reference-image latency, "
            "IP-Adapter overhead breakdown, multi-material bleed, and replace/clear leak checks."
        )
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "diffusers"),
        default="stub",
        help="Inference backend: 'stub' (CPU dry-run) or 'diffusers' (NVIDIA A100/H100 CUDA).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast CPU stub verification (forces --backend stub --device cpu; defaults --size to 64).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Target device ('cpu' for stub, 'cuda' for diffusers).",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Diffusers dtype (default: bf16).",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_SDXL_MODEL_ID,
        help=f"SDXL model ID or local path (default: {DEFAULT_SDXL_MODEL_ID}).",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Optional requested Hugging Face revision/branch/commit SHA.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load Hugging Face weights strictly from local cache.",
    )
    parser.add_argument(
        "--silhouette-mode",
        choices=VALID_SILHOUETTE_MODES,
        default="preserve",
        help="Silhouette alpha policy (default: preserve).",
    )
    parser.add_argument(
        "--mode",
        choices=("preview", "finish"),
        default="preview",
        help="Fixed generation mode across all tracks (default: preview).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Square canvas resolution in px (default: 1024; 64 when --dry-run is set).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Number of repeated warm stroke edits after 1st call per track (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Fixed RNG seed across all tracks (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Fixed inference steps across all tracks (default: mode preset default).",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=None,
        help="Fixed img2img strength across all tracks (default: mode preset default).",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help="Fixed guidance scale across all tracks (default: mode preset default).",
    )
    parser.add_argument(
        "--reference-weight",
        type=float,
        default=DEFAULT_REFERENCE_WEIGHT,
        help=f"Fixed reference conditioning weight in [0.0, 1.0] (default: {DEFAULT_REFERENCE_WEIGHT}).",
    )
    parser.add_argument(
        "--layer-id",
        default=DEFAULT_LAYER_ID,
        help=f"Fixed layer_id across all tracks (default: {DEFAULT_LAYER_ID}).",
    )
    parser.add_argument(
        "--global-prompt",
        default=DEFAULT_GLOBAL_PROMPT,
        help="Fixed global prompt across all tracks.",
    )
    parser.add_argument(
        "--negative-prompt",
        default=DEFAULT_NEGATIVE_PROMPT,
        help="Fixed negative prompt across all tracks.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for manifest.json, summary.md, and PNG artifacts.",
    )
    parser.add_argument(
        "--compare-preload",
        action="store_true",
        help=(
            "Measure and compare IP-Adapter preload modes ('off', 'background', 'sync') "
            "including no-ref startup_ms, first_ref_ms / first_ref_after_warmup_ms, and repeat_median_ms."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backend = "stub" if args.dry_run else args.backend
    device = "cpu" if backend == "stub" else (args.device or "cuda")
    size = (
        int(args.size)
        if args.size is not None
        else (DEFAULT_DRY_RUN_SIZE if args.dry_run else DEFAULT_GPU_SIZE)
    )
    cmd_str = shlex.join([sys.executable, __file__, *(argv if argv is not None else sys.argv[1:])])

    try:
        result = run_reference_latency_benchmark(
            backend=backend,
            device=device,
            dtype=args.dtype,
            model_id=args.model_id,
            model_revision=args.model_revision,
            local_files_only=args.local_files_only,
            silhouette_mode=args.silhouette_mode,
            mode=args.mode,
            size=size,
            repeats=args.repeats,
            seed=args.seed,
            steps=args.steps,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            global_prompt=args.global_prompt,
            negative_prompt=args.negative_prompt,
            reference_weight=args.reference_weight,
            layer_id=args.layer_id,
            output_dir=args.output_dir,
            command_line=cmd_str,
            compare_preload=args.compare_preload,
        )
    except Exception as exc:
        print(f"[ERROR] Issue #149 reference latency benchmark failed: {exc}", file=sys.stderr)
        return 1

    tag = "[DRY-RUN CPU STUB]" if not result["manifest"]["real_gpu_verified"] else "[GPU DIFFUSERS]"
    print(f"{tag} Completed Issue #149 reference latency benchmark -> {result['output_dir']}")
    print(f"Manifest: {result['manifest_json']}")
    print(f"Summary:  {result['summary_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
