#!/usr/bin/env python3
"""Controlled reproducible 1-GPU vs 2-GPU FLUX 3 comparison CLI (Issue #159).

Implements the exact Issue #159 comparison plan comparing current single-GPU SDXL
against single-GPU and Dual-GPU (NVIDIA A100/H100) FLUX 3 Image Klein across all 3 canonical
AssetInk scenes, 3 global Style Reference conditions (NO per-material reference!),
3 seeds, and blinded qualitative export:

Fixtures:
  1. `apothecary_bottles_shelf` (#156): warm left-window evening apothecary,
     light-blue round glass bottle + emerald slender glass bottle + wooden shelf,
     plus cork stroke addition, lighting direction swap, and lasso isolation.
  2. `floral_lace_parasol` (#77/#76): pink floral lace canopy with transparent
     openwork holes & fine contours + brushed silver metal ribs + carved wood handle.
  3. `wood_metal_prop` (#48/#78): carved wood grip + polished brushed metal guard
     across a shared multi-stroke drawing history.

Global Style Reference conditions (strictly global-only, per #155/#156/#159):
  - `no_ref`: text-only (Global Prompt + Object Palette + hand-drawn layout/colors)
  - `with_global_ref`: Global Style Reference image A (warm storybook painterly style)
  - `replaced_global_ref`: replaced with Global Style Reference image B (cool crisp
    ink-and-watercolor style) verifying cache invalidation & zero residual bleed

Local GPU Tracks:
  - `sdxl_1gpu_baseline`: SDXL resident single-GPU baseline (sequential preview + finish)
  - `flux3_1gpu`: FLUX 3 Klein on 1 GPU (`gpu0` sequential preview / high-detail / finish)
  - `flux3_2gpu_concurrent`: FLUX 3 Klein on 2 GPUs (`gpu0` live preview + `gpu1`
    post-pen-up high-detail preview [`auto_commit=False`] & manual `finish` running
    concurrently while user keeps drawing!)
  - `flux3_2gpu_object_shard`: FLUX 3 Klein on 2 GPUs with `per_object_sharding`
    splitting independent objects across `gpu0` & `gpu1` with 0 px cross-object bleed

External API Comparison:
  - Kept strictly separate in `manifest["external_api_comparison"]` (default placeholder
    for `bfl/flux-3.1-image` with `external_transmission_blocked_by_default=True`,
    NEVER mixed into local GPU measurements and NEVER sending network traffic).

Usage:
    # Pre-flight read-only gated-repo access check (before booting any GPU VM):
    python3 -B experiments/compare_flux3_dual_gpu.py --check-access

    # Fast CPU dry-run verification (real_gpu_verified=False, zero GPU/network):
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/compare_flux3_dual_gpu.py \
        --dry-run --size 64 --seeds 42,101,202 \
        --output-dir /tmp/flux3-dual-dryrun

    # Real 2x GPU GCE comparison (in dedicated .venv-flux3):
    .venv-flux3/bin/python experiments/compare_flux3_dual_gpu.py \
        --backend diffusers --device cuda --dtype bf16 --size 1024 \
        --seeds 42,101,202 --output-dir experiments/runs/issue159-gpu-2gpu
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Sequence
import urllib.error
import urllib.request

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hf_revision import resolve_hf_commit_hash
from experiments.png_utils import sha256_file
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    VALID_DTYPES,
    InferenceEngine,
    InferenceEngineConfig,
    check_allowed_gpu_name,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.dual_gpu_scheduler import (
    DualGpuInferenceScheduler,
    DualGpuSchedulerConfig,
    ScheduledJobResult,
)
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    DEFAULT_FLUX3_PUP_MODEL_ID,
    VALID_FLUX3_CPU_OFFLOAD_MODES,
    Flux3EngineConfig,
    Flux3InferenceEngine,
    probe_flux3_runtime,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    ReferenceImageSpec,
)

DEFAULT_SIZE = 1024
DEFAULT_SEEDS: tuple[int, ...] = (42, 101, 202)
DEFAULT_BLIND_SEED = 15901

DEFAULT_FIXTURES: tuple[str, ...] = (
    "apothecary_bottles_shelf",
    "floral_lace_parasol",
    "wood_metal_prop",
)
VALID_FIXTURES: tuple[str, ...] = (
    "apothecary_bottles_shelf",
    "floral_lace_parasol",
    "wood_metal_prop",
    "single_material_baseline",
    "wood_metal_leather_prop",
)
VALID_REF_CONDITIONS: tuple[str, ...] = (
    "no_ref",
    "with_global_ref",
    "replaced_global_ref",
)
DEFAULT_TRACKS: tuple[str, ...] = (
    "sdxl_1gpu_baseline",
    "flux3_1gpu",
    "flux3_2gpu_concurrent",
    "flux3_2gpu_object_shard",
)
VALID_TRACKS: tuple[str, ...] = (
    "sdxl_1gpu_baseline",
    "flux3_1gpu",
    "flux3_1gpu_regional",
    "flux3_2gpu_concurrent",
    "flux3_2gpu_object_shard",
)
VALID_BACKENDS: tuple[str, ...] = ("dry-run", "stub", "diffusers", "flux3")
VALID_ASSET_VERDICTS: tuple[str, ...] = ("usable_as_is", "needs_touchup", "unusable")

DEFAULT_SDXL_LCM_LORA_REPO = "latent-consistency/lcm-lora-sdxl"
DEFAULT_SDXL_TINY_VAE_REPO = "madebyollin/taesdxl"
DEFAULT_SDXL_IP_ADAPTER_REPO = "h94/IP-Adapter"

# Minimal 5x7 uppercase bitmap font for zero-dependency blinded contact sheets
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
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
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


# ---------------------------------------------------------------------------
# Statistics & git provenance helpers
# ---------------------------------------------------------------------------


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return round(s[mid], 3)
    return round((s[mid - 1] + s[mid]) * 0.5, 3)


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return round(s[0], 3)
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(s[lo], 3)
    frac = rank - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 3)


def _summarize_latencies(values: Sequence[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "median_ms": _median(values),
        "p95_ms": _percentile(values, 95.0),
        "min_ms": round(min(values), 3) if values else None,
        "max_ms": round(max(values), 3) if values else None,
    }


def _summarize_material_count_bucket(
    wall_values: Sequence[float],
    gpu_values: Sequence[float],
    model_call_counts: Sequence[int],
    failure_count: int = 0,
) -> dict[str, Any]:
    summary = _summarize_latencies(wall_values)
    summary["gpu_median_ms"] = _median(gpu_values)
    summary["gpu_p95_ms"] = _percentile(gpu_values, 95.0)
    summary["model_call_count_mean"] = (
        round(sum(model_call_counts) / float(len(model_call_counts)), 3)
        if model_call_counts
        else None
    )
    summary["failure_count"] = int(failure_count)
    return summary


def _extract_model_call_count(res: ScheduledJobResult) -> int:
    if res.output is None:
        return 0
    applied = res.output.applied_settings or {}
    raw = applied.get("model_call_count", applied.get("regional_pass_count", 1))
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return 1


def _git_info() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    sha = "0" * 40
    dirty = False
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        dirty = bool(status.strip())
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


# ---------------------------------------------------------------------------
# Deterministic Issue #159 Fixture Generators (3 scenes + 2 global Style Refs)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SceneFixture:
    fixture_id: str
    label: str
    issue_ref: str
    global_prompt: str
    alt_lighting_prompt: str
    negative_prompt: str
    base_image: RgbaImage
    stroke_added_image: RgbaImage
    other_layer_image: RgbaImage
    materials: tuple[MaterialSpec, ...]
    lasso_mask_weights: bytes
    lace_hole_indices: tuple[int, ...] = ()


def _make_material(
    mat_id: str,
    name: str,
    prompt: str,
    hex_color: str,
    mask: bytes,
    w: int,
    h: int,
    opacity: float = 1.0,
) -> MaterialSpec:
    return MaterialSpec(
        id=mat_id,
        name=name,
        prompt=prompt,
        color=hex_color.upper(),
        palette_colors=(hex_color.upper(),),
        opacity=opacity,
        mask_image=mask_weights_to_rgba_image(w, h, mask),
        mask_weights=mask,
    )


def _fill_rect_rgba(
    buf: bytearray,
    mask: bytearray,
    w: int,
    h: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgba: tuple[int, int, int, int],
) -> None:
    r, g, b, a = rgba
    for y in range(max(0, y0), min(h, y1)):
        row = y * w
        for x in range(max(0, x0), min(w, x1)):
            idx = row + x
            o4 = idx * 4
            buf[o4] = r
            buf[o4 + 1] = g
            buf[o4 + 2] = b
            buf[o4 + 3] = a
            mask[idx] = 255


def _fill_circle_rgba(
    buf: bytearray,
    mask: bytearray,
    w: int,
    h: int,
    cx: float,
    cy: float,
    radius: float,
    rgba: tuple[int, int, int, int],
) -> None:
    r, g, b, a = rgba
    r2 = radius * radius
    for y in range(max(0, int(cy - radius - 1)), min(h, int(cy + radius + 2))):
        dy = (y + 0.5) - cy
        row = y * w
        for x in range(max(0, int(cx - radius - 1)), min(w, int(cx + radius + 2))):
            dx = (x + 0.5) - cx
            if dx * dx + dy * dy <= r2:
                idx = row + x
                o4 = idx * 4
                buf[o4] = r
                buf[o4 + 1] = g
                buf[o4 + 2] = b
                buf[o4 + 3] = a
                mask[idx] = 255


def build_apothecary_fixture(size: int) -> SceneFixture:
    """Issue #156/#159 apothecary scene: blue bottle + green bottle on brown wooden shelf."""
    w = h = size
    base_px = bytearray(w * h * 4)
    other_px = bytearray(w * h * 4)

    mask_blue = bytearray(w * h)
    mask_green = bytearray(w * h)
    mask_shelf = bytearray(w * h)

    # Disjoint wooden shelf across bottom band
    shelf_y0 = int(h * 0.72)
    shelf_y1 = int(h * 0.88)
    _fill_rect_rgba(
        base_px,
        mask_shelf,
        w,
        h,
        int(w * 0.08),
        shelf_y0,
        int(w * 0.92),
        shelf_y1,
        (139, 90, 43, 255),
    )

    # Disjoint light-blue round glass potion bottle on left above shelf
    blue_cx = w * 0.30
    blue_cy = h * 0.48
    blue_r = max(4.0, w * 0.14)
    _fill_circle_rgba(base_px, mask_blue, w, h, blue_cx, blue_cy, blue_r, (110, 205, 245, 255))

    # Disjoint green slender glass bottle on right above shelf
    _fill_rect_rgba(
        base_px,
        mask_green,
        w,
        h,
        int(w * 0.62),
        int(h * 0.24),
        int(w * 0.78),
        int(h * 0.66),
        (82, 183, 136, 255),
    )

    # Incremental stroke-added canvas: draw a warm cork stopper onto the blue bottle
    stroke_px = bytearray(base_px)
    cork_w = max(2, int(w * 0.06))
    cork_h = max(2, int(h * 0.08))
    cork_x0 = int(blue_cx - cork_w * 0.5)
    cork_y0 = max(1, int(blue_cy - blue_r - cork_h))
    _fill_rect_rgba(
        stroke_px,
        mask_blue,
        w,
        h,
        cork_x0,
        cork_y0,
        cork_x0 + cork_w,
        cork_y0 + cork_h,
        (186, 136, 84, 255),
    )

    # Separate untouched background/other layer (e.g., apothecary window frame)
    dummy_m = bytearray(w * h)
    _fill_rect_rgba(other_px, dummy_m, w, h, 2, 2, max(4, w // 6), max(4, h // 4), (245, 210, 145, 255))

    # Lasso covering ONLY left half (blue bottle) so right green bottle + right shelf stay untouched
    lasso = bytearray(w * h)
    for y in range(h):
        row = y * w
        for x in range(w // 2):
            lasso[row + x] = 255

    materials = (
        _make_material(
            "mat_bottle_blue",
            "水色の薬瓶",
            "丸いガラスの薬瓶。ガラスの厚みと窓の映り込み",
            "#6ECDF5",
            bytes(mask_blue),
            w,
            h,
            opacity=0.78,
        ),
        _make_material(
            "mat_bottle_green",
            "緑の薬瓶",
            "細長いガラスの薬瓶。ガラスの厚みと透け感",
            "#52B788",
            bytes(mask_green),
            w,
            h,
            opacity=0.80,
        ),
        _make_material(
            "mat_wood_shelf",
            "木の棚",
            "木目の流れがある茶色の木の棚",
            "#8B5A2B",
            bytes(mask_shelf),
            w,
            h,
            opacity=1.0,
        ),
    )

    return SceneFixture(
        fixture_id="apothecary_bottles_shelf",
        label="Apothecary Bottles & Wooden Shelf (#156)",
        issue_ref="#156/#159",
        global_prompt="夕方、左の窓から暖かい光が差し込む薬屋。手描き風のゲーム背景",
        alt_lighting_prompt="夜、右の窓から冷たい光が差し込む薬屋。手描き風のゲーム背景",
        negative_prompt="blurry, text, watermark",
        base_image=RgbaImage(width=w, height=h, pixels=bytes(base_px)),
        stroke_added_image=RgbaImage(width=w, height=h, pixels=bytes(stroke_px)),
        other_layer_image=RgbaImage(width=w, height=h, pixels=bytes(other_px)),
        materials=materials,
        lasso_mask_weights=bytes(lasso),
    )


def build_floral_lace_parasol_fixture(size: int) -> SceneFixture:
    """Issue #77/#76/#159 floral lace parasol with genuine transparent openwork holes."""
    w = h = size
    base_px = bytearray(w * h * 4)
    other_px = bytearray(w * h * 4)

    mask_lace = bytearray(w * h)
    mask_rib = bytearray(w * h)
    mask_handle = bytearray(w * h)
    lace_holes: list[int] = []

    # Upper pink floral lace canopy with genuine A==0 openwork holes & delicate border
    can_x0, can_x1 = int(w * 0.12), int(w * 0.88)
    can_y0, can_y1 = int(h * 0.10), int(h * 0.48)
    cell = max(6, w // 10)
    for y in range(can_y0, can_y1):
        row = y * w
        for x in range(can_x0, can_x1):
            idx = row + x
            # Carve regular interior openwork holes (true transparent A=0) inside canopy
            in_border = (
                x < can_x0 + 3 or x >= can_x1 - 3 or y < can_y0 + 3 or y >= can_y1 - 3
            )
            lx = (x - can_x0) % cell
            ly = (y - can_y0) % cell
            is_hole = (not in_border) and (2 <= lx <= max(2, cell // 2 - 1)) and (2 <= ly <= max(2, cell // 2 - 1))
            if is_hole:
                lace_holes.append(idx)
                continue
            o4 = idx * 4
            base_px[o4 : o4 + 4] = bytes((255, 212, 212, 255))
            mask_lace[idx] = 255

    # Disjoint silver metal rib bar below canopy
    rib_y0, rib_y1 = int(h * 0.52), int(h * 0.60)
    _fill_rect_rgba(
        base_px,
        mask_rib,
        w,
        h,
        int(w * 0.20),
        rib_y0,
        int(w * 0.80),
        rib_y1,
        (176, 184, 193, 255),
    )

    # Disjoint carved wooden handle at bottom center
    _fill_rect_rgba(
        base_px,
        mask_handle,
        w,
        h,
        int(w * 0.44),
        int(h * 0.64),
        int(w * 0.56),
        int(h * 0.92),
        (139, 90, 43, 255),
    )

    # Stroke-added canvas: add small lace scalloped edge accent
    stroke_px = bytearray(base_px)
    accent_y = min(h - 2, can_y1)
    for x in range(int(w * 0.22), int(w * 0.38)):
        idx = accent_y * w + x
        o4 = idx * 4
        stroke_px[o4 : o4 + 4] = bytes((255, 224, 228, 255))
        mask_lace[idx] = 255

    dummy_m = bytearray(w * h)
    _fill_rect_rgba(other_px, dummy_m, w, h, w - max(6, w // 6), 2, w - 2, max(6, h // 5), (210, 230, 250, 255))

    lasso = bytearray(w * h)
    for y in range(0, int(h * 0.50)):
        row = y * w
        for x in range(w):
            lasso[row + x] = 255

    materials = (
        _make_material(
            "mat_lace_canopy",
            "花柄レース",
            "美しいふんわりした花柄のレース。装飾感のある刺繍と透かし網目",
            "#FFD4D4",
            bytes(mask_lace),
            w,
            h,
            opacity=0.9,
        ),
        _make_material(
            "mat_parasol_rib",
            "金属骨組み",
            "磨かれた銀色の金属飾り",
            "#B0B8C1",
            bytes(mask_rib),
            w,
            h,
            opacity=1.0,
        ),
        _make_material(
            "mat_parasol_handle",
            "木の持ち手",
            "木目の流れがある木製の持ち手",
            "#8B5A2B",
            bytes(mask_handle),
            w,
            h,
            opacity=1.0,
        ),
    )

    return SceneFixture(
        fixture_id="floral_lace_parasol",
        label="Floral Lace Parasol (#77/#76)",
        issue_ref="#77/#76/#159",
        global_prompt="柔らかい午後の日差し、左から暖かい光、繊細なイラスト調のゲーム小物",
        alt_lighting_prompt="右から冷たい光、繊細なイラスト調のゲーム小物",
        negative_prompt="blurry, solid opaque fill, watermark",
        base_image=RgbaImage(width=w, height=h, pixels=bytes(base_px)),
        stroke_added_image=RgbaImage(width=w, height=h, pixels=bytes(stroke_px)),
        other_layer_image=RgbaImage(width=w, height=h, pixels=bytes(other_px)),
        materials=materials,
        lasso_mask_weights=bytes(lasso),
        lace_hole_indices=tuple(lace_holes),
    )


def build_wood_metal_prop_fixture(size: int) -> SceneFixture:
    """Issue #48/#78/#159 wood & metal prop fixture with disjoint regions."""
    w = h = size
    base_px = bytearray(w * h * 4)
    other_px = bytearray(w * h * 4)

    mask_wood = bytearray(w * h)
    mask_metal = bytearray(w * h)

    # Disjoint upper polished metal guard & crest
    _fill_rect_rgba(
        base_px,
        mask_metal,
        w,
        h,
        int(w * 0.16),
        int(h * 0.14),
        int(w * 0.84),
        int(h * 0.44),
        (176, 184, 193, 255),
    )

    # Disjoint lower carved wooden grip
    _fill_rect_rgba(
        base_px,
        mask_wood,
        w,
        h,
        int(w * 0.34),
        int(h * 0.50),
        int(w * 0.66),
        int(h * 0.90),
        (139, 90, 43, 255),
    )

    # Stroke-added canvas: fine highlight stroke on metal guard
    stroke_px = bytearray(base_px)
    _fill_rect_rgba(
        stroke_px,
        mask_metal,
        w,
        h,
        int(w * 0.24),
        int(h * 0.20),
        int(w * 0.46),
        int(h * 0.24) + 1,
        (230, 236, 244, 255),
    )

    dummy_m = bytearray(w * h)
    _fill_rect_rgba(other_px, dummy_m, w, h, 2, h - max(6, h // 5), max(6, w // 5), h - 2, (160, 140, 180, 255))

    lasso = bytearray(w * h)
    for y in range(int(h * 0.48), h):
        row = y * w
        for x in range(w):
            lasso[row + x] = 255

    materials = (
        _make_material(
            "mat_metal_guard",
            "金属飾り",
            "光沢のある磨かれた銀色の金属飾り",
            "#B0B8C1",
            bytes(mask_metal),
            w,
            h,
            opacity=1.0,
        ),
        _make_material(
            "mat_wood_grip",
            "木の持ち手",
            "木目の流れがはっきりした木製の持ち手",
            "#8B5A2B",
            bytes(mask_wood),
            w,
            h,
            opacity=1.0,
        ),
    )

    return SceneFixture(
        fixture_id="wood_metal_prop",
        label="Wood & Metal Prop (#48/#78)",
        issue_ref="#48/#78/#159",
        global_prompt="落ち着いた工房の照明、左から暖かい光、手描き風のゲーム装備小物",
        alt_lighting_prompt="右から冷たい光、手描き風のゲーム装備小物",
        negative_prompt="blurry, text, watermark",
        base_image=RgbaImage(width=w, height=h, pixels=bytes(base_px)),
        stroke_added_image=RgbaImage(width=w, height=h, pixels=bytes(stroke_px)),
        other_layer_image=RgbaImage(width=w, height=h, pixels=bytes(other_px)),
        materials=materials,
        lasso_mask_weights=bytes(lasso),
    )


def build_global_style_reference(variant: str, size: int = 64) -> ReferenceImageSpec:
    """Build deterministic Global Style Reference A (warm) or B (cool replaced)."""
    buf = bytearray(size * size * 4)
    for y in range(size):
        ny = y / float(max(1, size - 1))
        for x in range(size):
            nx = x / float(max(1, size - 1))
            o = (y * size + x) * 4
            if variant == "warm_storybook":
                r = int(215 + 30 * (1.0 - nx))
                g = int(155 + 45 * (1.0 - ny))
                b = int(95 + 25 * ny)
            else:  # "cool_watercolor"
                r = int(92 + 30 * nx)
                g = int(150 + 45 * (1.0 - ny))
                b = int(215 + 30 * (1.0 - nx))
            buf[o : o + 4] = bytes((min(255, r), min(255, g), min(255, b), 255))
    return ReferenceImageSpec(
        image=RgbaImage(width=size, height=size, pixels=bytes(buf)),
        mode="style",
        weight=0.6,
    )


def build_single_material_baseline_fixture(size: int) -> SceneFixture:
    """Issue #159 1-material baseline fixture: carved wooden prop."""
    w = h = size
    base_px = bytearray(w * h * 4)
    other_px = bytearray(w * h * 4)

    mask_wood = bytearray(w * h)

    # Carved wooden prop body (upper medallion + lower shaft, all 1 material)
    _fill_rect_rgba(
        base_px,
        mask_wood,
        w,
        h,
        int(w * 0.22),
        int(h * 0.16),
        int(w * 0.78),
        int(h * 0.50),
        (139, 90, 43, 255),
    )
    _fill_rect_rgba(
        base_px,
        mask_wood,
        w,
        h,
        int(w * 0.38),
        int(h * 0.50),
        int(w * 0.62),
        int(h * 0.88),
        (124, 78, 36, 255),
    )

    # Stroke-added canvas: carved wood highlight stroke inside the body
    stroke_px = bytearray(base_px)
    _fill_rect_rgba(
        stroke_px,
        mask_wood,
        w,
        h,
        int(w * 0.30),
        int(h * 0.24),
        int(w * 0.56),
        int(h * 0.30) + 1,
        (178, 128, 76, 255),
    )

    dummy_m = bytearray(w * h)
    _fill_rect_rgba(other_px, dummy_m, w, h, 2, 2, max(6, w // 5), max(6, h // 5), (170, 160, 145, 255))

    lasso = bytearray(w * h)
    for y in range(h):
        row = y * w
        for x in range(w // 2):
            lasso[row + x] = 255

    materials = (
        _make_material(
            "mat_carved_wood",
            "彫刻の木",
            "木目の流れと彫刻の立体感がある茶色の木製小物",
            "#8B5A2B",
            bytes(mask_wood),
            w,
            h,
            opacity=1.0,
        ),
    )

    return SceneFixture(
        fixture_id="single_material_baseline",
        label="Single-Material Carved Wood Baseline (#159)",
        issue_ref="#159",
        global_prompt="落ち着いた工房の照明、左から暖かい光、手描き風のゲーム小物",
        alt_lighting_prompt="右から冷たい光、手描き風のゲーム小物",
        negative_prompt="blurry, text, watermark",
        base_image=RgbaImage(width=w, height=h, pixels=bytes(base_px)),
        stroke_added_image=RgbaImage(width=w, height=h, pixels=bytes(stroke_px)),
        other_layer_image=RgbaImage(width=w, height=h, pixels=bytes(other_px)),
        materials=materials,
        lasso_mask_weights=bytes(lasso),
    )


def build_wood_metal_leather_prop_fixture(size: int) -> SceneFixture:
    """Issue #159 3-material prop: carved wood + brushed silver metal + stitched leather."""
    w = h = size
    base_px = bytearray(w * h * 4)
    other_px = bytearray(w * h * 4)

    mask_metal = bytearray(w * h)
    mask_wood = bytearray(w * h)
    mask_leather = bytearray(w * h)

    # Disjoint top brushed silver metal guard
    _fill_rect_rgba(
        base_px,
        mask_metal,
        w,
        h,
        int(w * 0.16),
        int(h * 0.10),
        int(w * 0.84),
        int(h * 0.32),
        (176, 184, 193, 255),
    )

    # Disjoint middle carved wooden body
    _fill_rect_rgba(
        base_px,
        mask_wood,
        w,
        h,
        int(w * 0.20),
        int(h * 0.36),
        int(w * 0.80),
        int(h * 0.60),
        (139, 90, 43, 255),
    )

    # Disjoint lower stitched leather grip/wrap
    _fill_rect_rgba(
        base_px,
        mask_leather,
        w,
        h,
        int(w * 0.32),
        int(h * 0.64),
        int(w * 0.68),
        int(h * 0.90),
        (107, 62, 38, 255),
    )

    # Stroke-added canvas: specular highlight stroke on the silver metal guard
    stroke_px = bytearray(base_px)
    _fill_rect_rgba(
        stroke_px,
        mask_metal,
        w,
        h,
        int(w * 0.24),
        int(h * 0.16),
        int(w * 0.48),
        int(h * 0.20) + 1,
        (232, 238, 245, 255),
    )

    dummy_m = bytearray(w * h)
    _fill_rect_rgba(other_px, dummy_m, w, h, 2, h - max(6, h // 5), max(6, w // 5), h - 2, (165, 150, 175, 255))

    # Left-half lasso spanning all 3 materials while keeping the right half untouched
    lasso = bytearray(w * h)
    for y in range(h):
        row = y * w
        for x in range(w // 2):
            lasso[row + x] = 255

    materials = (
        _make_material(
            "mat_metal_trim",
            "銀色の金属",
            "光沢のある磨かれた銀色の金属飾り",
            "#B0B8C1",
            bytes(mask_metal),
            w,
            h,
            opacity=1.0,
        ),
        _make_material(
            "mat_wood_body",
            "彫刻の木",
            "木目の流れがはっきりした茶色の彫刻木製パーツ",
            "#8B5A2B",
            bytes(mask_wood),
            w,
            h,
            opacity=1.0,
        ),
        _make_material(
            "mat_leather_wrap",
            "縫い目のある革",
            "シボと縫い目のある濃い茶色の革巻きグリップ",
            "#6B3E26",
            bytes(mask_leather),
            w,
            h,
            opacity=1.0,
        ),
    )

    return SceneFixture(
        fixture_id="wood_metal_leather_prop",
        label="Wood, Metal & Leather 3-Material Prop (#159)",
        issue_ref="#159",
        global_prompt="落ち着いた工房の照明、左から暖かい光、手描き風のゲーム装備小物",
        alt_lighting_prompt="右から冷たい光、手描き風のゲーム装備小物",
        negative_prompt="blurry, text, watermark",
        base_image=RgbaImage(width=w, height=h, pixels=bytes(base_px)),
        stroke_added_image=RgbaImage(width=w, height=h, pixels=bytes(stroke_px)),
        other_layer_image=RgbaImage(width=w, height=h, pixels=bytes(other_px)),
        materials=materials,
        lasso_mask_weights=bytes(lasso),
    )


def build_fixtures(fixture_ids: Sequence[str], size: int) -> dict[str, SceneFixture]:
    builders = {
        "apothecary_bottles_shelf": build_apothecary_fixture,
        "floral_lace_parasol": build_floral_lace_parasol_fixture,
        "wood_metal_prop": build_wood_metal_prop_fixture,
        "single_material_baseline": build_single_material_baseline_fixture,
        "wood_metal_leather_prop": build_wood_metal_leather_prop_fixture,
    }
    return {fid: builders[fid](size) for fid in fixture_ids}


# ---------------------------------------------------------------------------
# Pixel invariant checks & blind contact sheet rendering
# ---------------------------------------------------------------------------


def count_outside_mask_changes(
    original: RgbaImage,
    output: RgbaImage,
    mask_weights: bytes,
) -> int:
    op = original.pixels
    np = output.pixels
    changed = 0
    for i, mv in enumerate(mask_weights):
        if mv == 0:
            o4 = i * 4
            if op[o4 : o4 + 4] != np[o4 : o4 + 4]:
                changed += 1
    return changed


def count_transparent_hole_mismatches(
    output: RgbaImage,
    hole_indices: Sequence[int],
) -> int:
    px = output.pixels
    bad = 0
    for idx in hole_indices:
        o4 = idx * 4
        if px[o4 : o4 + 4] != b"\x00\x00\x00\x00":
            bad += 1
    return bad


def compute_mean_l1_rgba(img_a: RgbaImage, img_b: RgbaImage) -> float:
    pa = img_a.pixels
    pb = img_b.pixels
    if not pa:
        return 0.0
    total = sum(abs(a - b) for a, b in zip(pa, pb))
    return round(total / float(len(pa)), 4)


def _draw_text_5x7(
    buf: bytearray,
    img_w: int,
    img_h: int,
    text: str,
    x0: int,
    y0: int,
    rgb: tuple[int, int, int] = (235, 240, 248),
) -> None:
    cx = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            py = y0 + gy
            if py < 0 or py >= img_h:
                continue
            for gx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                px = cx + gx
                if 0 <= px < img_w:
                    o4 = (py * img_w + px) * 4
                    buf[o4] = rgb[0]
                    buf[o4 + 1] = rgb[1]
                    buf[o4 + 2] = rgb[2]
                    buf[o4 + 3] = 255
        cx += 6


def _resize_nearest_rgba(img: RgbaImage, target_w: int, target_h: int) -> RgbaImage:
    if img.width == target_w and img.height == target_h:
        return img
    src = img.pixels
    out = bytearray(target_w * target_h * 4)
    for y in range(target_h):
        sy = min(img.height - 1, (y * img.height) // target_h)
        srow = sy * img.width * 4
        drow = y * target_w * 4
        for x in range(target_w):
            sx = min(img.width - 1, (x * img.width) // target_w)
            out[drow + x * 4 : drow + x * 4 + 4] = src[srow + sx * 4 : srow + sx * 4 + 4]
    return RgbaImage(width=target_w, height=target_h, pixels=bytes(out))


def build_blind_contact_sheet(
    panels: Sequence[tuple[str, RgbaImage]],
    *,
    tile_size: int = 64,
    pad: int = 8,
    header_h: int = 16,
) -> RgbaImage:
    if not panels:
        return RgbaImage(width=tile_size, height=tile_size, pixels=b"\x1e\x24\x30\xff" * (tile_size * tile_size))
    cols = len(panels)
    sheet_w = pad + cols * (tile_size + pad)
    sheet_h = pad + header_h + tile_size + pad
    buf = bytearray(sheet_w * sheet_h * 4)
    # Dark slate background
    for i in range(0, len(buf), 4):
        buf[i : i + 4] = bytes((24, 30, 42, 255))

    for idx, (label, img) in enumerate(panels):
        tx = pad + idx * (tile_size + pad)
        ty = pad + header_h
        _draw_text_5x7(buf, sheet_w, sheet_h, label[:10], tx, pad + 3)
        thumb = _resize_nearest_rgba(img, tile_size, tile_size)
        tp = thumb.pixels
        for y in range(tile_size):
            for x in range(tile_size):
                so = (y * tile_size + x) * 4
                do = ((ty + y) * sheet_w + (tx + x)) * 4
                a = tp[so + 3]
                # Checkerboard behind transparent regions so lace holes are visible
                checker = 225 if (((x // 6) + (y // 6)) % 2 == 0) else 195
                inv = 255 - a
                buf[do] = (tp[so] * a + checker * inv + 127) // 255
                buf[do + 1] = (tp[so + 1] * a + checker * inv + 127) // 255
                buf[do + 2] = (tp[so + 2] * a + checker * inv + 127) // 255
                buf[do + 3] = 255

    return RgbaImage(width=sheet_w, height=sheet_h, pixels=bytes(buf))


def _build_mock_game_backdrop(width: int, height: int) -> RgbaImage:
    """Deterministic mock/provisional 2D game backdrop when no real screenshot is supplied."""
    buf = bytearray(width * height * 4)
    horizon_y = max(1, int(height * 0.58))
    for y in range(height):
        for x in range(width):
            o4 = (y * width + x) * 4
            if y < horizon_y:
                # Warm evening sky gradient
                t = y / float(horizon_y)
                r = int(68 + 54 * t)
                g = int(88 + 58 * t)
                b = int(124 + 38 * t)
            else:
                # Subtle tiled game floor
                tile = (((x // 8) + (y // 8)) % 2 == 0)
                base = 52 if tile else 44
                r = base + 12
                g = base + 8
                b = base
            buf[o4] = r
            buf[o4 + 1] = g
            buf[o4 + 2] = b
            buf[o4 + 3] = 255
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _blit_rgba_over(
    dst: bytearray,
    dst_w: int,
    dst_h: int,
    src: RgbaImage,
    dx: int,
    dy: int,
) -> None:
    sp = src.pixels
    for y in range(src.height):
        py = dy + y
        if py < 0 or py >= dst_h:
            continue
        for x in range(src.width):
            px = dx + x
            if px < 0 or px >= dst_w:
                continue
            so = (y * src.width + x) * 4
            do = (py * dst_w + px) * 4
            a = sp[so + 3]
            inv = 255 - a
            dst[do] = (sp[so] * a + dst[do] * inv + 127) // 255
            dst[do + 1] = (sp[so + 1] * a + dst[do + 1] * inv + 127) // 255
            dst[do + 2] = (sp[so + 2] * a + dst[do + 2] * inv + 127) // 255
            dst[do + 3] = 255


def build_asset_eval_panel(
    asset_img: RgbaImage,
    *,
    tile_size: int = 64,
    pad: int = 8,
    header_h: int = 16,
    game_bg_image: RgbaImage | None = None,
) -> RgbaImage:
    """Build 4-column evaluation panel:
    [Raw Generated | Post-Transparency on Light | Post-Transparency on Dark | Game-Size Display].
    Game-Size Display shows 1x + downscaled game-sprite preview on real or mock backdrop.
    """
    cols = 4
    panel_w = pad + cols * (tile_size + pad)
    panel_h = pad + header_h + tile_size + pad
    buf = bytearray(panel_w * panel_h * 4)
    for i in range(0, len(buf), 4):
        buf[i : i + 4] = bytes((24, 30, 42, 255))

    game_label = "GAME BG" if game_bg_image is not None else "MOCK GAME"
    headers = ("RAW GEN", "ON LIGHT", "ON DARK", game_label)
    thumb = _resize_nearest_rgba(asset_img, tile_size, tile_size)
    tp = thumb.pixels

    for col_idx, label in enumerate(headers):
        tx = pad + col_idx * (tile_size + pad)
        ty = pad + header_h
        _draw_text_5x7(buf, panel_w, panel_h, label[:10], tx, pad + 3)

        if col_idx == 0:
            # Raw generated RGB (alpha ignored / forced opaque so hidden halo/bg is visible)
            for y in range(tile_size):
                for x in range(tile_size):
                    so = (y * tile_size + x) * 4
                    do = ((ty + y) * panel_w + (tx + x)) * 4
                    buf[do] = tp[so]
                    buf[do + 1] = tp[so + 1]
                    buf[do + 2] = tp[so + 2]
                    buf[do + 3] = 255
        elif col_idx == 1:
            # Post-transparency over light surface
            for y in range(tile_size):
                for x in range(tile_size):
                    so = (y * tile_size + x) * 4
                    do = ((ty + y) * panel_w + (tx + x)) * 4
                    a = tp[so + 3]
                    bg = 244 if (((x // 6) + (y // 6)) % 2 == 0) else 226
                    inv = 255 - a
                    buf[do] = (tp[so] * a + bg * inv + 127) // 255
                    buf[do + 1] = (tp[so + 1] * a + bg * inv + 127) // 255
                    buf[do + 2] = (tp[so + 2] * a + bg * inv + 127) // 255
                    buf[do + 3] = 255
        elif col_idx == 2:
            # Post-transparency over dark surface
            for y in range(tile_size):
                for x in range(tile_size):
                    so = (y * tile_size + x) * 4
                    do = ((ty + y) * panel_w + (tx + x)) * 4
                    a = tp[so + 3]
                    bg = 26 if (((x // 6) + (y // 6)) % 2 == 0) else 38
                    inv = 255 - a
                    buf[do] = (tp[so] * a + bg * inv + 127) // 255
                    buf[do + 1] = (tp[so + 1] * a + bg * inv + 127) // 255
                    buf[do + 2] = (tp[so + 2] * a + bg * inv + 127) // 255
                    buf[do + 3] = 255
        else:
            # Game-Size Display: 1x + downscaled game-sprite preview on backdrop
            backdrop = (
                _resize_nearest_rgba(game_bg_image, tile_size, tile_size)
                if game_bg_image is not None
                else _build_mock_game_backdrop(tile_size, tile_size)
            )
            bp = backdrop.pixels
            for y in range(tile_size):
                for x in range(tile_size):
                    so = (y * tile_size + x) * 4
                    do = ((ty + y) * panel_w + (tx + x)) * 4
                    buf[do : do + 4] = bp[so : so + 4]

            # 1x-scaled main sprite (left/center) + downscaled game-sprite (bottom-right)
            main_sz = max(16, int(tile_size * 0.56))
            sprite_sz = max(12, tile_size // 4)
            main_sprite = _resize_nearest_rgba(asset_img, main_sz, main_sz)
            small_sprite = _resize_nearest_rgba(asset_img, sprite_sz, sprite_sz)
            _blit_rgba_over(buf, panel_w, panel_h, main_sprite, tx + 2, ty + max(2, (tile_size - main_sz) // 2))
            _blit_rgba_over(
                buf,
                panel_w,
                panel_h,
                small_sprite,
                tx + tile_size - sprite_sz - 2,
                ty + tile_size - sprite_sz - 2,
            )

    return RgbaImage(width=panel_w, height=panel_h, pixels=bytes(buf))


def count_alpha_fringe_pixels(img: RgbaImage) -> int:
    """Count fully transparent pixels (alpha == 0) that still carry non-zero RGB halo."""
    px = img.pixels
    fringe = 0
    for i in range(0, len(px), 4):
        if px[i + 3] == 0 and (px[i] != 0 or px[i + 1] != 0 or px[i + 2] != 0):
            fringe += 1
    return fringe


def classify_asset_verdict(
    *,
    status: str,
    accepted: bool,
    output_present: bool,
    outside_lasso_changed: int = 0,
    lace_hole_mismatches: int = 0,
    alpha_fringe_pixels: int = 0,
    touchup_reasons: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Classify an asset sample into usable_as_is | needs_touchup | unusable.

    `needs_touchup` is strictly NOT counted as a usable pass.
    """
    reasons: list[str] = []
    if status != "completed" or not accepted or not output_present:
        reasons.append(f"generation_not_accepted(status={status},accepted={accepted})")
    if outside_lasso_changed > 0:
        reasons.append(f"outside_lasso_changed_pixels={outside_lasso_changed}")
    if lace_hole_mismatches > 0:
        reasons.append(f"lace_transparent_hole_mismatches={lace_hole_mismatches}")
    if reasons:
        return "unusable", reasons

    if alpha_fringe_pixels > 0:
        reasons.append(f"alpha_fringe_pixels={alpha_fringe_pixels}")
    for r in touchup_reasons:
        if r:
            reasons.append(str(r))
    if reasons:
        return "needs_touchup", reasons

    return "usable_as_is", []


def summarize_verdict_ledger(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-asset verdicts across ALL samples (never cherry-picking).

    `usable_pass_count` counts ONLY `usable_as_is`; `needs_touchup` is excluded.
    """
    total = len(entries)
    usable_as_is = sum(1 for e in entries if e["verdict"] == "usable_as_is")
    needs_touchup = sum(1 for e in entries if e["verdict"] == "needs_touchup")
    unusable = sum(1 for e in entries if e["verdict"] == "unusable")

    by_subject: dict[str, dict[str, Any]] = {}
    for entry in entries:
        subj = str(entry["fixture_id"])
        bucket = by_subject.setdefault(
            subj,
            {
                "subject": subj,
                "total_samples": 0,
                "usable_as_is_count": 0,
                "needs_touchup_count": 0,
                "unusable_count": 0,
                "usable_pass_count": 0,
                "failures": [],
                "samples": [],
            },
        )
        bucket["total_samples"] += 1
        v = entry["verdict"]
        if v == "usable_as_is":
            bucket["usable_as_is_count"] += 1
            bucket["usable_pass_count"] += 1
        elif v == "needs_touchup":
            bucket["needs_touchup_count"] += 1
            bucket["failures"].append(
                {
                    "track_id": entry["track_id"],
                    "ref_condition": entry["ref_condition"],
                    "seed": entry["seed"],
                    "verdict": v,
                    "reasons": list(entry.get("reasons", [])),
                }
            )
        else:
            bucket["unusable_count"] += 1
            bucket["failures"].append(
                {
                    "track_id": entry["track_id"],
                    "ref_condition": entry["ref_condition"],
                    "seed": entry["seed"],
                    "verdict": v,
                    "reasons": list(entry.get("reasons", [])),
                }
            )
        bucket["samples"].append(entry)

    return {
        "schema_version": "1.0",
        "verdict_values": list(VALID_ASSET_VERDICTS),
        "needs_touchup_counts_as_pass": False,
        "total_samples": total,
        "usable_as_is_count": usable_as_is,
        "needs_touchup_count": needs_touchup,
        "unusable_count": unusable,
        "usable_pass_count": usable_as_is,
        "usable_pass_rate": round(usable_as_is / float(total), 4) if total > 0 else 0.0,
        "by_subject": by_subject,
        "entries": list(entries),
    }


def format_hardware_label(*, is_real_gpu: bool, gpu_device_name: str) -> str:
    """Return honest hardware label for report headings (never hardcode H100)."""
    if not is_real_gpu:
        return "CPU dry-run"
    cleaned = str(gpu_device_name or "").strip()
    return cleaned if cleaned else "CUDA GPU"


DEFAULT_HF_INDEX_CANDIDATES: tuple[str, ...] = (
    "modular_model_index.json",
    "model_index.json",
)
DEFAULT_HF_COMPANION_INDEX_CANDIDATES: tuple[str, ...] = (
    "config.json",
    "modular_model_index.json",
    "model_index.json",
)


def _resolve_hf_token() -> tuple[str | None, str | None]:
    """Resolve Hugging Face auth token from env vars or `hf auth login` storage.

    Returns `(token_value, safe_source_label)`. Never logs or prints the token.
    """
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        raw = os.environ.get(env_key)
        if raw and raw.strip():
            return raw.strip(), f"env:{env_key}"

    try:
        import huggingface_hub  # type: ignore[import-not-found]

        get_token_fn = getattr(huggingface_hub, "get_token", None)
        if callable(get_token_fn):
            hub_token = get_token_fn()
            if isinstance(hub_token, str) and hub_token.strip():
                return hub_token.strip(), "huggingface_hub"
    except Exception:
        pass

    candidate_paths: list[Path] = []
    explicit_path = os.environ.get("HF_TOKEN_PATH")
    if explicit_path and explicit_path.strip():
        candidate_paths.append(Path(explicit_path.strip()).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home and hf_home.strip():
        candidate_paths.append(Path(hf_home.strip()).expanduser() / "token")
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache and xdg_cache.strip():
        candidate_paths.append(Path(xdg_cache.strip()).expanduser() / "huggingface" / "token")
    candidate_paths.append(Path.home() / ".cache" / "huggingface" / "token")
    candidate_paths.append(Path.home() / ".huggingface" / "token")

    seen: set[Path] = set()
    for path in candidate_paths:
        if path in seen:
            continue
        seen.add(path)
        try:
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    cleaned = line.strip()
                    if cleaned:
                        return cleaned, "token_file"
        except OSError:
            continue
    return None, None


def _redact_token(text: str, token: str | None) -> str:
    """Replace any occurrence of the resolved HF token with `[REDACTED]`."""
    if not token:
        return text
    return text.replace(token, "[REDACTED]")


def _classify_hf_http_auth_error(
    *,
    model_id: str,
    code: int,
    x_err: str,
    token_present: bool,
    token_source: str | None,
    checked_files: Sequence[str],
    missing_files: Sequence[str],
    token_value: str | None = None,
) -> dict[str, Any]:
    safe_x_err = _redact_token(x_err, token_value)
    lower_err = safe_x_err.lower()
    is_gated = ("gated" in lower_err) or (code == 403)
    if is_gated:
        error_code = "GatedRepo"
    elif token_present:
        error_code = "AuthError"
    else:
        error_code = "AuthRequired"

    hint = (
        "Run `hf auth login` (or set a read-only HF_TOKEN) and ensure model terms are accepted on Hugging Face."
        if not token_present
        else "Verify your Hugging Face token is valid and model terms are accepted for this repository."
    )
    return {
        "accessible": False,
        "auth_ok": False,
        "file_found": False,
        "index_file": None,
        "pipeline_architecture": None,
        "http_status": code,
        "gated": is_gated or (code == 401 and not token_present),
        "error_code": error_code,
        "token_present": token_present,
        "token_source": token_source,
        "checked_files": list(checked_files),
        "missing_files": list(missing_files),
        "message": (
            f"Access denied (HTTP {code} {safe_x_err or error_code}) for '{model_id}'. {hint}"
        ),
    }


def probe_hf_model_access(
    model_id: str,
    *,
    timeout_s: float = 10.0,
    index_files: Sequence[str] = DEFAULT_HF_INDEX_CANDIDATES,
    auth_probe_file: str | None = "config.json",
) -> dict[str, Any]:
    """Read-only check whether a Hugging Face model repo and its index file are accessible.

    - Resolves credentials from `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`, `huggingface_hub.get_token()`,
      and `hf auth login` token files (`$HF_TOKEN_PATH`, `$HF_HOME/token`,
      `~/.cache/huggingface/token`, `~/.huggingface/token`) without ever logging secrets.
    - Supports both `modular_model_index.json` (FLUX 3 Image Klein) and legacy
      `model_index.json` (SDXL), plus `config.json` for companion models (`flux-3-image-klein-pup`).
    - Clearly distinguishes authentication/permission failures (`GatedRepo`, `AuthRequired`,
      `AuthError`) from missing repository (`RepoNotFound`) and missing index files on an
      accessible repository (`IndexFileMissing`).
    """
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return {
            "accessible": False,
            "auth_ok": False,
            "file_found": False,
            "index_file": None,
            "pipeline_architecture": None,
            "http_status": None,
            "gated": False,
            "error_code": "OfflineMode",
            "token_present": False,
            "token_source": None,
            "checked_files": [],
            "missing_files": [],
            "message": f"HF_HUB_OFFLINE is enabled; cannot probe remote access for '{model_id}'.",
        }

    token, token_source = _resolve_hf_token()
    token_present = bool(token)
    headers = {"User-Agent": "assetink-hf-access-probe/2.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    candidates = tuple(index_files) if index_files else DEFAULT_HF_INDEX_CANDIDATES
    checked_files: list[str] = []
    missing_files: list[str] = []

    def _head_file(filename: str) -> tuple[int | None, str, Exception | None]:
        url = f"https://huggingface.co/{model_id}/resolve/main/{filename}"
        req = urllib.request.Request(url, headers=headers, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                status = getattr(resp, "status", 200)
                return int(status) if status is not None else 200, "", None
        except urllib.error.HTTPError as exc:
            x_err = ""
            try:
                x_err = str(exc.headers.get("X-Error-Code") or exc.headers.get("x-error-code") or "")
            except Exception:
                x_err = ""
            return int(exc.code), x_err, exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return None, "", exc

    for filename in candidates:
        checked_files.append(filename)
        status, x_err, exc = _head_file(filename)
        if status is None:
            return {
                "accessible": False,
                "auth_ok": False,
                "file_found": False,
                "index_file": None,
                "pipeline_architecture": None,
                "http_status": None,
                "gated": False,
                "error_code": "NetworkError",
                "token_present": token_present,
                "token_source": token_source,
                "checked_files": checked_files,
                "missing_files": missing_files,
                "message": _redact_token(
                    f"Network error while probing '{model_id}' ({filename}): {exc}", token
                ),
            }
        if 200 <= status < 300:
            arch = (
                "modular"
                if filename == "modular_model_index.json"
                else ("diffusers" if filename == "model_index.json" else "transformers")
            )
            return {
                "accessible": True,
                "auth_ok": True,
                "file_found": True,
                "index_file": filename,
                "pipeline_architecture": arch,
                "http_status": status,
                "gated": False,
                "error_code": None,
                "token_present": token_present,
                "token_source": token_source,
                "checked_files": checked_files,
                "missing_files": missing_files,
                "message": f"Repository '{model_id}' is accessible (found '{filename}').",
            }
        if status in (401, 403):
            return _classify_hf_http_auth_error(
                model_id=model_id,
                code=status,
                x_err=x_err,
                token_present=token_present,
                token_source=token_source,
                checked_files=checked_files,
                missing_files=missing_files,
                token_value=token,
            )
        if status == 404:
            if "reponotfound" in x_err.lower():
                return {
                    "accessible": False,
                    "auth_ok": False,
                    "file_found": False,
                    "index_file": None,
                    "pipeline_architecture": None,
                    "http_status": 404,
                    "gated": False,
                    "error_code": "RepoNotFound",
                    "token_present": token_present,
                    "token_source": token_source,
                    "checked_files": checked_files,
                    "missing_files": missing_files,
                    "message": f"Repository '{model_id}' not found (HTTP 404 RepoNotFound).",
                }
            missing_files.append(filename)
            continue
        return {
            "accessible": False,
            "auth_ok": False,
            "file_found": False,
            "index_file": None,
            "pipeline_architecture": None,
            "http_status": status,
            "gated": False,
            "error_code": f"HTTPError_{status}",
            "token_present": token_present,
            "token_source": token_source,
            "checked_files": checked_files,
            "missing_files": missing_files,
            "message": f"HTTP {status} while probing '{model_id}' ({filename}).",
        }

    # All candidate index files returned 404 without RepoNotFound.
    # Probe repository access separately so auth errors vs missing files vs missing repo are unambiguous.
    if auth_probe_file and auth_probe_file not in candidates:
        p_status, p_x_err, p_exc = _head_file(auth_probe_file)
        if p_status is not None and 200 <= p_status < 300:
            return {
                "accessible": False,
                "auth_ok": True,
                "file_found": False,
                "index_file": None,
                "pipeline_architecture": None,
                "http_status": 404,
                "gated": False,
                "error_code": "IndexFileMissing",
                "token_present": token_present,
                "token_source": token_source,
                "checked_files": checked_files,
                "missing_files": missing_files,
                "message": (
                    f"Repository '{model_id}' is authorized and accessible ('{auth_probe_file}' OK), "
                    f"but expected pipeline index files are missing: {', '.join(missing_files)}."
                ),
            }
        if p_status in (401, 403):
            return _classify_hf_http_auth_error(
                model_id=model_id,
                code=p_status,
                x_err=p_x_err,
                token_present=token_present,
                token_source=token_source,
                checked_files=checked_files,
                missing_files=missing_files,
                token_value=token,
            )
        if p_status == 404 and "reponotfound" in p_x_err.lower():
            return {
                "accessible": False,
                "auth_ok": False,
                "file_found": False,
                "index_file": None,
                "pipeline_architecture": None,
                "http_status": 404,
                "gated": False,
                "error_code": "RepoNotFound",
                "token_present": token_present,
                "token_source": token_source,
                "checked_files": checked_files,
                "missing_files": missing_files,
                "message": f"Repository '{model_id}' not found (HTTP 404 RepoNotFound).",
            }
        if p_status is None and p_exc is not None:
            return {
                "accessible": False,
                "auth_ok": False,
                "file_found": False,
                "index_file": None,
                "pipeline_architecture": None,
                "http_status": None,
                "gated": False,
                "error_code": "NetworkError",
                "token_present": token_present,
                "token_source": token_source,
                "checked_files": checked_files,
                "missing_files": missing_files,
                "message": _redact_token(
                    f"Network error while verifying repository '{model_id}': {p_exc}", token
                ),
            }

    # Final disambiguation via Hub metadata API
    api_url = f"https://huggingface.co/api/models/{model_id}"
    api_req = urllib.request.Request(api_url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(api_req, timeout=timeout_s) as resp:
            api_status = int(getattr(resp, "status", 200) or 200)
            if 200 <= api_status < 300:
                return {
                    "accessible": False,
                    "auth_ok": True,
                    "file_found": False,
                    "index_file": None,
                    "pipeline_architecture": None,
                    "http_status": 404,
                    "gated": False,
                    "error_code": "IndexFileMissing",
                    "token_present": token_present,
                    "token_source": token_source,
                    "checked_files": checked_files,
                    "missing_files": missing_files,
                    "message": (
                        f"Repository '{model_id}' exists and metadata is accessible, "
                        f"but expected index files are missing: {', '.join(missing_files)}."
                    ),
                }
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        x_err = ""
        try:
            x_err = str(exc.headers.get("X-Error-Code") or exc.headers.get("x-error-code") or "")
        except Exception:
            x_err = ""
        if code in (401, 403):
            return _classify_hf_http_auth_error(
                model_id=model_id,
                code=code,
                x_err=x_err,
                token_present=token_present,
                token_source=token_source,
                checked_files=checked_files,
                missing_files=missing_files,
                token_value=token,
            )
    except (urllib.error.URLError, TimeoutError, OSError):
        pass

    return {
        "accessible": False,
        "auth_ok": False,
        "file_found": False,
        "index_file": None,
        "pipeline_architecture": None,
        "http_status": 404,
        "gated": False,
        "error_code": "RepoNotFound",
        "token_present": token_present,
        "token_source": token_source,
        "checked_files": checked_files,
        "missing_files": missing_files,
        "message": f"Repository '{model_id}' not found (HTTP 404).",
    }


def probe_flux3_access_bundle(
    flux3_model_id: str,
    *,
    pup_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Probe both the main FLUX 3 repo and its companion Prompt Upsampler repo."""
    main_res = probe_hf_model_access(flux3_model_id, timeout_s=timeout_s)
    result: dict[str, Any] = {"model_id": flux3_model_id, **main_res}
    companions: dict[str, Any] = {}

    cleaned_pup = (pup_model_id or "").strip()
    if main_res.get("accessible") and cleaned_pup and cleaned_pup != flux3_model_id:
        pup_res = probe_hf_model_access(
            cleaned_pup,
            timeout_s=timeout_s,
            index_files=DEFAULT_HF_COMPANION_INDEX_CANDIDATES,
            auth_probe_file=None,
        )
        companions["prompt_upsampler"] = {"model_id": cleaned_pup, **pup_res}
        if not pup_res.get("accessible"):
            result["accessible"] = False
            result["auth_ok"] = bool(main_res.get("auth_ok") and pup_res.get("auth_ok"))
            result["file_found"] = bool(main_res.get("file_found") and pup_res.get("file_found"))
            result["error_code"] = pup_res.get("error_code") or "CompanionModelInaccessible"
            result["http_status"] = pup_res.get("http_status")
            result["gated"] = bool(pup_res.get("gated"))
            result["message"] = (
                f"Main model '{flux3_model_id}' is accessible, but companion prompt upsampler "
                f"'{cleaned_pup}' failed access check: {pup_res.get('message')}"
            )

    if companions:
        result["companion_models"] = companions
    return result


# ---------------------------------------------------------------------------
# Engine factory & HF revision provenance helpers
# ---------------------------------------------------------------------------


def _build_track_scheduler(
    track_id: str,
    *,
    backend: str,
    device: str,
    dtype: str,
    flux3_model_id: str,
    flux3_pup_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID,
    flux3_enable_pup: bool = True,
    flux3_cpu_offload: str = "auto",
    sdxl_model_id: str,
    local_files_only: bool,
    step_delay_ms: int,
    concurrent_finish_delay_ms: int,
) -> DualGpuInferenceScheduler:
    is_gpu = backend in ("diffusers", "flux3")
    if track_id == "sdxl_1gpu_baseline":
        if is_gpu:
            eng0: InferenceEngine = DiffusersInferenceEngine(
                InferenceEngineConfig(
                    backend="diffusers",
                    model_id=sdxl_model_id,
                    dtype=dtype,
                    device=f"{device}:0" if device == "cuda" else device,
                    local_files_only=local_files_only,
                    interior_alpha_mode="auto",
                )
            )
        else:
            eng0 = StubInferenceEngine(
                InferenceEngineConfig(
                    backend="stub",
                    model_id=sdxl_model_id,
                    dtype=dtype,
                    device="cpu",
                    stub_step_delay_ms=step_delay_ms,
                    interior_alpha_mode="auto",
                )
            )
        return DualGpuInferenceScheduler(eng0, None)

    flux_backend = "flux3_diffusers" if is_gpu else "flux3_stub"
    dev0 = "cuda:0" if is_gpu else "cpu"
    dev1 = "cuda:1" if is_gpu else "cpu"

    gpu0_delay = (
        0
        if is_gpu
        else (
            max(step_delay_ms, max(2, concurrent_finish_delay_ms // 2))
            if track_id == "flux3_2gpu_object_shard"
            else step_delay_ms
        )
    )
    flux_strategy = (
        "regional_multidiffusion"
        if track_id == "flux3_1gpu_regional"
        else "single_pass_native"
    )
    eng0 = Flux3InferenceEngine(
        Flux3EngineConfig(
            backend=flux_backend,
            model_id=flux3_model_id,
            prompt_upsampler_model_id=flux3_pup_model_id,
            enable_prompt_upsampler=flux3_enable_pup,
            cpu_offload=flux3_cpu_offload,
            execution_strategy=flux_strategy,
            device=dev0,
            dtype=dtype,
            local_files_only=local_files_only,
            stub_step_delay_ms=gpu0_delay,
            gpu_slot_id="gpu0",
            interior_alpha_mode="auto",
        )
    )
    if track_id in ("flux3_1gpu", "flux3_1gpu_regional"):
        return DualGpuInferenceScheduler(eng0, None)

    # 2-GPU tracks: `flux3_2gpu_concurrent` and `flux3_2gpu_object_shard`
    # For CPU dry-run concurrency proof, use small deterministic delay on gpu1 finish
    # when step_delay_ms == 0 so gpu0 live preview deterministically overlaps gpu1!
    gpu1_delay = 0 if is_gpu else max(step_delay_ms, concurrent_finish_delay_ms)
    eng1 = Flux3InferenceEngine(
        Flux3EngineConfig(
            backend=flux_backend,
            model_id=flux3_model_id,
            prompt_upsampler_model_id=flux3_pup_model_id,
            enable_prompt_upsampler=flux3_enable_pup,
            cpu_offload=flux3_cpu_offload,
            execution_strategy=flux_strategy,
            device=dev1,
            dtype=dtype,
            local_files_only=local_files_only,
            stub_step_delay_ms=gpu1_delay,
            gpu_slot_id="gpu1",
            interior_alpha_mode="auto",
        )
    )
    return DualGpuInferenceScheduler(
        eng0,
        eng1,
        config=DualGpuSchedulerConfig(
            enable_per_object_sharding=(track_id == "flux3_2gpu_object_shard"),
        ),
    )


def resolve_provenance_revisions(
    *,
    backend: str,
    flux3_model_id: str,
    sdxl_model_id: str,
    flux3_pup_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID,
    loaded_revisions: dict[str, str | None] | None = None,
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Return `(model_revision, auxiliary_model_revisions)` — strictly `None` on CPU dry-run!"""
    if backend not in ("diffusers", "flux3"):
        return None, {
            "flux3_klein": {"repo_id": flux3_model_id, "model_revision": None},
            "flux3_pup": {"repo_id": flux3_pup_model_id, "model_revision": None},
            "sdxl_base": {"repo_id": sdxl_model_id, "model_revision": None},
            "sdxl_lcm_lora": {"repo_id": DEFAULT_SDXL_LCM_LORA_REPO, "model_revision": None},
            "sdxl_taesdxl": {"repo_id": DEFAULT_SDXL_TINY_VAE_REPO, "model_revision": None},
            "sdxl_ip_adapter": {"repo_id": DEFAULT_SDXL_IP_ADAPTER_REPO, "model_revision": None},
        }

    loaded = loaded_revisions or {}
    flux3_rev = loaded.get("flux3_klein") or resolve_hf_commit_hash(flux3_model_id)
    flux3_pup_rev = (
        loaded.get("flux3_pup")
        or (resolve_hf_commit_hash(flux3_pup_model_id) if flux3_pup_model_id else None)
    )
    sdxl_rev = loaded.get("sdxl_base") or resolve_hf_commit_hash(sdxl_model_id)
    return flux3_rev, {
        "flux3_klein": {"repo_id": flux3_model_id, "model_revision": flux3_rev},
        "flux3_pup": {"repo_id": flux3_pup_model_id, "model_revision": flux3_pup_rev},
        "sdxl_base": {"repo_id": sdxl_model_id, "model_revision": sdxl_rev},
        "sdxl_lcm_lora": {
            "repo_id": DEFAULT_SDXL_LCM_LORA_REPO,
            "model_revision": resolve_hf_commit_hash(DEFAULT_SDXL_LCM_LORA_REPO),
        },
        "sdxl_taesdxl": {
            "repo_id": DEFAULT_SDXL_TINY_VAE_REPO,
            "model_revision": resolve_hf_commit_hash(DEFAULT_SDXL_TINY_VAE_REPO),
        },
        "sdxl_ip_adapter": {
            "repo_id": DEFAULT_SDXL_IP_ADAPTER_REPO,
            "model_revision": resolve_hf_commit_hash(DEFAULT_SDXL_IP_ADAPTER_REPO),
        },
    }


def _make_generate_request(
    *,
    request_id: str,
    layer_id: str,
    edit_revision: int,
    mode: str,
    phase: str | None,
    stream_mode: str | None,
    image: RgbaImage,
    fixture: SceneFixture,
    global_prompt: str | None = None,
    reference_image: ReferenceImageSpec | None = None,
    region_mask_weights: bytes | None = None,
    seed: int = 42,
    steps: int = 4,
    strength: float = 0.55,
    guidance_scale: float = 1.5,
) -> GenerateRequest:
    return GenerateRequest(
        request_id=request_id,
        layer_id=layer_id,
        edit_revision=edit_revision,
        mode=mode,
        phase=phase,
        stream_mode=stream_mode,
        image=image,
        global_prompt=global_prompt if global_prompt is not None else fixture.global_prompt,
        negative_prompt=fixture.negative_prompt,
        materials=fixture.materials,
        region_mask_image=(
            mask_weights_to_rgba_image(image.width, image.height, region_mask_weights)
            if region_mask_weights is not None
            else None
        ),
        region_mask_weights=region_mask_weights,
        reference_image=reference_image,
        settings=GenerationSettings(
            steps=steps,
            strength=strength,
            guidance_scale=guidance_scale,
            seed=seed,
            interior_alpha_mode="auto",
        ),
    )


# ---------------------------------------------------------------------------
# Reliability Invariant Verification Suite (Issue #159 Acceptance Criteria)
# ---------------------------------------------------------------------------


def _run_reliability_invariant_suite(
    apothecary: SceneFixture,
    parasol: SceneFixture,
) -> dict[str, Any]:
    """Verify Issue #159 cancellation, out-of-order, project switch, failover & pixel invariants."""
    eng0 = Flux3InferenceEngine(
        Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0", stub_step_delay_ms=4)
    )
    eng1 = Flux3InferenceEngine(
        Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu1", stub_step_delay_ms=8)
    )

    outside_lasso_changed = 0
    other_layer_changed = 0
    uncommitted_base_changed = 0
    lace_hole_mismatches = 0
    stale_overwrites = 0
    project_leaks = 0
    failover_passed = False
    cancel_passed = False
    hd_auto_commit_flags: list[bool] = []

    base_before = bytes(apothecary.base_image.pixels)
    other_before = bytes(apothecary.other_layer_image.pixels)

    with DualGpuInferenceScheduler(eng0, eng1) as sched:
        # 1. Lasso protection & 0 px uncommitted base / other layer drift
        lasso_req = _make_generate_request(
            request_id="inv-lasso-01",
            layer_id="layer_main",
            edit_revision=1,
            mode="finish",
            phase=None,
            stream_mode=None,
            image=apothecary.base_image,
            fixture=apothecary,
            region_mask_weights=apothecary.lasso_mask_weights,
            steps=4,
        )
        lasso_res = sched.execute(lasso_req)
        assert lasso_res.output is not None
        outside_lasso_changed = count_outside_mask_changes(
            apothecary.base_image, lasso_res.output.image, apothecary.lasso_mask_weights
        )
        uncommitted_base_changed = sum(
            1
            for i in range(0, len(base_before), 4)
            if base_before[i : i + 4] != apothecary.base_image.pixels[i : i + 4]
        )
        other_layer_changed = sum(
            1
            for i in range(0, len(other_before), 4)
            if other_before[i : i + 4] != apothecary.other_layer_image.pixels[i : i + 4]
        )

        # 2. Lace openwork hole preservation on floral lace parasol
        lace_req = _make_generate_request(
            request_id="inv-lace-01",
            layer_id="layer_parasol",
            edit_revision=1,
            mode="finish",
            phase=None,
            stream_mode=None,
            image=parasol.base_image,
            fixture=parasol,
            steps=4,
        )
        lace_res = sched.execute(lace_req)
        assert lace_res.output is not None
        lace_hole_mismatches = count_transparent_hole_mismatches(
            lace_res.output.image, parasol.lace_hole_indices
        )

        # 3. High-detail preview auto_commit=False + out-of-order rejection
        h_old = sched.submit(
            _make_generate_request(
                request_id="inv-ooo-rev1",
                layer_id="layer_ooo",
                edit_revision=1,
                mode="preview",
                phase="pen_up_final",
                stream_mode="high_detail_preview",
                image=apothecary.base_image,
                fixture=apothecary,
                steps=6,
            )
        )
        h_new = sched.submit(
            _make_generate_request(
                request_id="inv-ooo-rev2",
                layer_id="layer_ooo",
                edit_revision=2,
                mode="preview",
                phase="stroke_stream",
                stream_mode=None,
                image=apothecary.stroke_added_image,
                fixture=apothecary,
                steps=2,
            )
        )
        r_new = h_new.wait()
        r_old = h_old.wait()
        hd_auto_commit_flags.append(r_old.auto_commit)
        if r_old.accepted or not r_new.accepted:
            stale_overwrites += 1

        # 4. Explicit cancellation
        h_cancel = sched.submit(
            _make_generate_request(
                request_id="inv-cancel-01",
                layer_id="layer_cancel",
                edit_revision=1,
                mode="finish",
                phase=None,
                stream_mode=None,
                image=apothecary.base_image,
                fixture=apothecary,
                steps=10,
            )
        )
        time.sleep(0.006)
        sched.cancel("inv-cancel-01")
        r_cancel = h_cancel.wait()
        cancel_passed = r_cancel.status == "cancelled" and not r_cancel.accepted

        # 5. Project-switch isolation fence
        h_proj = sched.submit(
            _make_generate_request(
                request_id="inv-proj-old",
                layer_id="layer_proj",
                edit_revision=1,
                mode="finish",
                phase=None,
                stream_mode=None,
                image=apothecary.base_image,
                fixture=apothecary,
                steps=8,
            )
        )
        sched.switch_project("project-B", session_id="session-B")
        r_proj = h_proj.wait()
        if r_proj.accepted or r_proj.status != "project_fenced":
            project_leaks += 1

        # 6. Single-GPU failover (stop gpu1, ensure finish reroutes cleanly to gpu0)
        sched.mark_gpu_unhealthy("gpu1", reason="simulated_h100_1_stop")
        r_failover = sched.execute(
            _make_generate_request(
                request_id="inv-failover-finish",
                layer_id="layer_failover",
                edit_revision=1,
                mode="finish",
                phase=None,
                stream_mode=None,
                image=apothecary.base_image,
                fixture=apothecary,
                steps=3,
            )
        )
        failover_passed = (
            r_failover.status == "completed"
            and r_failover.accepted
            and r_failover.gpu_id == "gpu0"
            and r_failover.failover_rerouted
        )

    return {
        "outside_lasso_changed_pixels": outside_lasso_changed,
        "other_layer_changed_pixels": other_layer_changed,
        "uncommitted_base_changed_pixels": uncommitted_base_changed,
        "lace_transparent_hole_mismatches": lace_hole_mismatches,
        "stale_response_overwrites": stale_overwrites,
        "project_switch_leaks": project_leaks,
        "cancellation_passed": cancel_passed,
        "single_gpu_failover_passed": failover_passed,
        "high_detail_preview_auto_commit": any(hd_auto_commit_flags),
        "all_invariants_passed": (
            outside_lasso_changed == 0
            and other_layer_changed == 0
            and uncommitted_base_changed == 0
            and lace_hole_mismatches == 0
            and stale_overwrites == 0
            and project_leaks == 0
            and cancel_passed
            and failover_passed
            and not any(hd_auto_commit_flags)
        ),
    }


# ---------------------------------------------------------------------------
# Main Controlled Comparison Runner
# ---------------------------------------------------------------------------


def build_blind_rubric(
    blind_ids: Sequence[str],
    fixtures: Sequence[str],
    ref_conditions: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Build strictly blinded qualitative review rubric (ZERO real track/model names!)."""
    criteria = [
        {"id": "detail_depiction", "label": "細部の描写 (Detail depiction, 1-5)"},
        {"id": "layout_fidelity", "label": "配置 (Layout & scale fidelity, 1-5)"},
        {"id": "base_color_preservation", "label": "基調色 (Base color fidelity, 1-5)"},
        {"id": "lighting_consistency", "label": "光源の一貫性 (Shared lighting cohesion, 1-5)"},
        {"id": "stroke_addition_stability", "label": "描き足し前後の安定性 (Incremental edit stability, 1-5)"},
        {"id": "preview_to_finish_consistency", "label": "プレビューから仕上げへの一貫性 (Preview->Finish consistency, 1-5)"},
    ]
    return {
        "schema_version": "1.0",
        "issue": "#159",
        "blinded": True,
        "fixtures": list(fixtures),
        "ref_conditions": list(ref_conditions),
        "seeds": list(seeds),
        "criteria": criteria,
        "tracks": [
            {
                "blind_id": bid,
                "scores": {
                    fid: {
                        rc: {c["id"]: None for c in criteria}
                        for rc in ref_conditions
                    }
                    for fid in fixtures
                },
                "notes": "",
            }
            for bid in blind_ids
        ],
    }


def run_flux3_dual_gpu_comparison(
    *,
    backend: str = "dry-run",
    device: str = "cpu",
    dtype: str = "bf16",
    size: int = 64,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    fixtures: Sequence[str] = DEFAULT_FIXTURES,
    ref_conditions: Sequence[str] = VALID_REF_CONDITIONS,
    tracks: Sequence[str] = DEFAULT_TRACKS,
    flux3_model_id: str = DEFAULT_FLUX3_MODEL_ID,
    flux3_pup_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID,
    flux3_enable_pup: bool = True,
    flux3_cpu_offload: str = "auto",
    sdxl_model_id: str = DEFAULT_SDXL_MODEL_ID,
    blind_seed: int = DEFAULT_BLIND_SEED,
    local_files_only: bool = False,
    step_delay_ms: int = 0,
    concurrent_finish_delay_ms: int = 6,
    game_bg_image: str | Path | None = None,
    output_dir: str | Path,
    command_line: str = "",
) -> dict[str, Any]:
    """Execute Issue #159 controlled comparison and emit manifest, summary, blind review & PNGs."""
    if size < 32 or size > 2048:
        raise ValueError(f"size must be in [32, 2048], got {size}")
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'")
    if dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported dtype '{dtype}'")
    if flux3_cpu_offload not in VALID_FLUX3_CPU_OFFLOAD_MODES:
        raise ValueError(f"Unsupported flux3_cpu_offload '{flux3_cpu_offload}'")

    is_real_gpu = backend in ("diffusers", "flux3")
    has_flux3_tracks = any("flux3" in t for t in tracks)
    if is_real_gpu:
        # Honest runtime & GPU check before writing anything
        if device.strip().lower() == "cpu":
            raise RuntimeError(
                "Real FLUX 3 / SDXL diffusers comparison requires CUDA on NVIDIA A100/H100 (got --device cpu)."
            )
        if backend == "flux3" or has_flux3_tracks:
            avail = probe_flux3_runtime(device="cuda:0")
            if not avail.ready:
                raise RuntimeError(
                    f"Cannot execute real CUDA FLUX 3 comparison: {avail.missing_reason} {avail.remediation or ''}".strip()
                )
            if any(t in ("flux3_2gpu_concurrent", "flux3_2gpu_object_shard") for t in tracks):
                if avail.cuda_device_count < 2:
                    raise RuntimeError(
                        f"2-GPU tracks require >= 2 CUDA GPUs, detected {avail.cuda_device_count}."
                    )
                avail1 = probe_flux3_runtime(device="cuda:1")
                if not avail1.ready:
                    raise RuntimeError(
                        f"Second GPU cuda:1 unavailable: {avail1.missing_reason}"
                    )
            if not local_files_only:
                access = probe_flux3_access_bundle(
                    flux3_model_id,
                    pup_model_id=flux3_pup_model_id if flux3_enable_pup else None,
                )
                if not access["accessible"]:
                    raise RuntimeError(
                        f"Pre-flight Hugging Face access check failed for '{flux3_model_id}': "
                        f"{access['error_code']} (HTTP {access['http_status']}): {access['message']}"
                    )

    game_bg_rgba: RgbaImage | None = None
    if game_bg_image is not None:
        bg_path = Path(game_bg_image)
        if not bg_path.is_file():
            raise FileNotFoundError(f"Game background image not found: {bg_path}")
        game_bg_rgba = RgbaImage.from_png_bytes(bg_path.read_bytes())
    game_backdrop_kind = "real_game_screenshot" if game_bg_rgba is not None else "mock_provisional_backdrop"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blinded_dir = out_dir / "blinded"
    blinded_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir = out_dir / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    execution_mode = "gpu_diffusers" if is_real_gpu else "dry_run"
    effective_device = device if is_real_gpu else "cpu"
    gpu_device_name = "CPU (stub dry-run - not real GPU)"
    gpu_policy_matched: str | None = None

    # Build deterministic fixtures & global Style References
    scene_map = build_fixtures(fixtures, size)
    ref_warm = build_global_style_reference("warm_storybook", size=min(64, size))
    ref_cool = build_global_style_reference("cool_watercolor", size=min(64, size))

    artifacts_index: dict[str, dict[str, Any]] = {}

    def _record_png(rel_path: str, img: RgbaImage) -> dict[str, Any]:
        full = out_dir / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        png_bytes = img.to_png_bytes()
        full.write_bytes(png_bytes)
        entry = {
            "path": rel_path,
            "sha256": hashlib.sha256(png_bytes).hexdigest(),
            "width": img.width,
            "height": img.height,
            "color_type": 6,
            "size_bytes": len(png_bytes),
        }
        artifacts_index[rel_path] = entry
        return entry

    # Save fixture inputs & global references
    for fid, scene in scene_map.items():
        _record_png(f"fixtures/{fid}_base.png", scene.base_image)
        _record_png(f"fixtures/{fid}_stroke_added.png", scene.stroke_added_image)
    _record_png("fixtures/global_style_ref_warm.png", ref_warm.image)
    _record_png("fixtures/global_style_ref_replaced_cool.png", ref_cool.image)

    # Deterministic blinded ID assignment (no real track/model names under blinded/)
    rng = random.Random(blind_seed)
    shuffled_tracks = list(tracks)
    rng.shuffle(shuffled_tracks)
    blind_labels = [f"track_{chr(ord('A') + i)}" for i in range(len(shuffled_tracks))]
    track_to_blind = dict(zip(shuffled_tracks, blind_labels))
    blind_to_track = {
        bid: {
            "track_id": tid,
            "model_id": sdxl_model_id if tid == "sdxl_1gpu_baseline" else flux3_model_id,
            "gpu_count": 2 if "2gpu" in tid else 1,
        }
        for tid, bid in track_to_blind.items()
    }

    loaded_revisions: dict[str, str | None] = {}
    track_reports: dict[str, Any] = {}
    all_request_correlations: dict[str, Any] = {}
    contact_panels: list[tuple[str, RgbaImage]] = []
    verdict_entries: list[dict[str, Any]] = []

    for track_id in tracks:
        blind_id = track_to_blind[track_id]
        sched = _build_track_scheduler(
            track_id,
            backend=backend,
            device=effective_device,
            dtype=dtype,
            flux3_model_id=flux3_model_id,
            flux3_pup_model_id=flux3_pup_model_id,
            flux3_enable_pup=flux3_enable_pup,
            flux3_cpu_offload=flux3_cpu_offload,
            sdxl_model_id=sdxl_model_id,
            local_files_only=local_files_only,
            step_delay_ms=step_delay_ms,
            concurrent_finish_delay_ms=concurrent_finish_delay_ms,
        )

        t_load0 = time.perf_counter()
        load_info = sched.start(load_sync=True)
        cold_load_ms = round((time.perf_counter() - t_load0) * 1000.0, 3)

        if is_real_gpu:
            g0 = load_info.get("gpu0", {})
            if g0.get("device"):
                gpu_device_name = str(g0["device"])
                try:
                    gpu_policy_matched = check_allowed_gpu_name(gpu_device_name)
                except Exception:
                    pass
            if track_id == "sdxl_1gpu_baseline":
                loaded_revisions["sdxl_base"] = g0.get("model_revision")
            else:
                loaded_revisions["flux3_klein"] = g0.get("model_revision")

        # Latency buckets separated by cold vs warm and normal vs during_finish
        cold_first_preview_ms: list[float] = []
        warm_first_preview_normal_ms: list[float] = []
        warm_first_preview_during_finish_ms: list[float] = []
        cold_high_detail_ms: list[float] = []
        warm_high_detail_ms: list[float] = []
        cold_finish_ms: list[float] = []
        warm_finish_ms: list[float] = []
        preview_ms_by_mat_count: dict[str, list[float]] = {}
        preview_gpu_ms_by_mat_count: dict[str, list[float]] = {}
        preview_calls_by_mat_count: dict[str, list[int]] = {}
        preview_failures_by_mat_count: dict[str, int] = {}
        finish_ms_by_mat_count: dict[str, list[float]] = {}
        finish_gpu_ms_by_mat_count: dict[str, list[float]] = {}
        finish_calls_by_mat_count: dict[str, list[int]] = {}
        finish_failures_by_mat_count: dict[str, int] = {}

        failure_count = 0
        cancelled_count = 0
        superseded_count = 0
        case_records: list[dict[str, Any]] = []
        first_preview_seen = False
        first_hd_seen = False
        first_finish_seen = False
        contact_sample_img: RgbaImage | None = None

        try:
            dispatch_mode = (
                "per_object_sharding"
                if track_id == "flux3_2gpu_object_shard"
                else "role_split"
            )
            for fid in fixtures:
                scene = scene_map[fid]
                for ref_cond in ref_conditions:
                    active_ref = (
                        None
                        if ref_cond == "no_ref"
                        else (ref_warm if ref_cond == "with_global_ref" else ref_cool)
                    )
                    for seed in seeds:
                        layer_id = f"layer_{fid}_{ref_cond}_s{seed}"
                        base_req_prefix = f"{track_id}:{fid}:{ref_cond}:s{seed}"

                        # Step A: Normal pen-up -> first live preview (rev 1)
                        req_live = _make_generate_request(
                            request_id=f"{base_req_prefix}:live_r1",
                            layer_id=layer_id,
                            edit_revision=1,
                            mode="preview",
                            phase="stroke_stream",
                            stream_mode=None,
                            image=scene.base_image,
                            fixture=scene,
                            reference_image=active_ref,
                            seed=seed,
                            steps=4,
                            strength=0.55,
                            guidance_scale=1.0 if "flux3" in track_id else 1.5,
                        )
                        res_live = sched.execute(req_live, dispatch_mode=dispatch_mode)
                        mat_bucket = str(len(scene.materials))
                        if res_live.status == "completed" and res_live.accepted:
                            preview_ms_by_mat_count.setdefault(mat_bucket, []).append(res_live.wall_ms)
                            if res_live.output is not None:
                                preview_gpu_ms_by_mat_count.setdefault(mat_bucket, []).append(
                                    res_live.output.gpu_ms
                                )
                                preview_calls_by_mat_count.setdefault(mat_bucket, []).append(
                                    _extract_model_call_count(res_live)
                                )
                            if not first_preview_seen:
                                cold_first_preview_ms.append(res_live.wall_ms)
                                first_preview_seen = True
                            else:
                                warm_first_preview_normal_ms.append(res_live.wall_ms)
                        elif res_live.status == "failed":
                            failure_count += 1
                            preview_failures_by_mat_count[mat_bucket] = (
                                preview_failures_by_mat_count.get(mat_bucket, 0) + 1
                            )
                        elif res_live.status == "cancelled":
                            cancelled_count += 1
                        elif res_live.status == "superseded":
                            superseded_count += 1

                        # Step B: Post-pen-up high-detail preview (rev 1, auto_commit=False)
                        req_hd = _make_generate_request(
                            request_id=f"{base_req_prefix}:hd_r1",
                            layer_id=layer_id,
                            edit_revision=1,
                            mode="preview",
                            phase="pen_up_final",
                            stream_mode="high_detail_preview",
                            image=scene.base_image,
                            fixture=scene,
                            reference_image=active_ref,
                            seed=seed,
                            steps=6 if not is_real_gpu else 8,
                            strength=0.58,
                            guidance_scale=2.0,
                        )
                        res_hd = sched.execute(req_hd, dispatch_mode=dispatch_mode)
                        if res_hd.status == "completed" and res_hd.accepted:
                            if not first_hd_seen:
                                cold_high_detail_ms.append(res_hd.wall_ms)
                                first_hd_seen = True
                            else:
                                warm_high_detail_ms.append(res_hd.wall_ms)
                        elif res_hd.status == "failed":
                            failure_count += 1

                        # Step C: Manual `finish` + concurrent stroke-added live preview (rev 2)!
                        req_finish = _make_generate_request(
                            request_id=f"{base_req_prefix}:finish_r1",
                            layer_id=layer_id,
                            edit_revision=1,
                            mode="finish",
                            phase=None,
                            stream_mode=None,
                            image=scene.base_image,
                            fixture=scene,
                            reference_image=active_ref,
                            seed=seed,
                            steps=6 if not is_real_gpu else 16,
                            strength=0.65,
                            guidance_scale=3.5 if "flux3" in track_id else 7.0,
                        )
                        req_live_during_finish = _make_generate_request(
                            request_id=f"{base_req_prefix}:live_during_finish_r2",
                            layer_id=layer_id,
                            edit_revision=2,
                            mode="preview",
                            phase="stroke_stream",
                            stream_mode=None,
                            image=scene.stroke_added_image,
                            fixture=scene,
                            reference_image=active_ref,
                            seed=seed,
                            steps=4,
                            strength=0.55,
                            guidance_scale=1.0 if "flux3" in track_id else 1.5,
                        )

                        h_finish = sched.submit(req_finish, dispatch_mode=dispatch_mode)
                        if track_id == "flux3_2gpu_concurrent" and not is_real_gpu:
                            # Ensure finish has entered gpu1 worker before submitting live preview on gpu0
                            time.sleep(0.004)
                        h_during = sched.submit(req_live_during_finish, dispatch_mode=dispatch_mode)

                        res_during = h_during.wait()
                        res_finish = h_finish.wait()

                        if res_finish.status == "completed" and res_finish.accepted:
                            finish_ms_by_mat_count.setdefault(mat_bucket, []).append(res_finish.wall_ms)
                            if res_finish.output is not None:
                                finish_gpu_ms_by_mat_count.setdefault(mat_bucket, []).append(
                                    res_finish.output.gpu_ms
                                )
                                finish_calls_by_mat_count.setdefault(mat_bucket, []).append(
                                    _extract_model_call_count(res_finish)
                                )
                            if not first_finish_seen:
                                cold_finish_ms.append(res_finish.wall_ms)
                                first_finish_seen = True
                            else:
                                warm_finish_ms.append(res_finish.wall_ms)
                        elif res_finish.status == "failed":
                            failure_count += 1
                            finish_failures_by_mat_count[mat_bucket] = (
                                finish_failures_by_mat_count.get(mat_bucket, 0) + 1
                            )

                        if res_during.status == "completed" and res_during.accepted:
                            warm_first_preview_during_finish_ms.append(res_during.wall_ms)
                        elif res_during.status == "failed":
                            failure_count += 1

                        # Save blinded output PNGs & 4-panel eval sheet for seed[0] of each fixture & ref_condition
                        blind_finish_rel: str | None = None
                        blind_preview_rel: str | None = None
                        eval_panel_rel: str | None = None
                        preview_to_finish_l1: float | None = None
                        if res_finish.output is not None and res_live.output is not None:
                            preview_to_finish_l1 = compute_mean_l1_rgba(
                                res_live.output.image, res_finish.output.image
                            )
                        if seed == seeds[0]:
                            if res_finish.output is not None:
                                blind_finish_rel = f"blinded/{blind_id}/{fid}_{ref_cond}_seed{seed}_finish.png"
                                _record_png(blind_finish_rel, res_finish.output.image)
                                eval_panel_img = build_asset_eval_panel(
                                    res_finish.output.image,
                                    tile_size=min(128, max(48, size)),
                                    game_bg_image=game_bg_rgba,
                                )
                                eval_panel_rel = f"blinded/{blind_id}/{fid}_{ref_cond}_seed{seed}_eval_panel.png"
                                _record_png(eval_panel_rel, eval_panel_img)
                                if contact_sample_img is None:
                                    contact_sample_img = res_finish.output.image
                            if res_during.output is not None:
                                blind_preview_rel = f"blinded/{blind_id}/{fid}_{ref_cond}_seed{seed}_live_preview.png"
                                _record_png(blind_preview_rel, res_during.output.image)

                        # Record per-asset verdict for ALL samples (never cherry-picking)
                        outside_changed = 0
                        hole_mismatches = 0
                        fringe_px = 0
                        if res_finish.output is not None:
                            outside_changed = count_outside_mask_changes(
                                scene.base_image,
                                res_finish.output.image,
                                scene.lasso_mask_weights,
                            )
                            if scene.lace_hole_indices:
                                hole_mismatches = count_transparent_hole_mismatches(
                                    res_finish.output.image,
                                    scene.lace_hole_indices,
                                )
                            fringe_px = count_alpha_fringe_pixels(res_finish.output.image)
                        verdict, verdict_reasons = classify_asset_verdict(
                            status=res_finish.status,
                            accepted=res_finish.accepted,
                            output_present=res_finish.output is not None,
                            outside_lasso_changed=outside_changed,
                            lace_hole_mismatches=hole_mismatches,
                            alpha_fringe_pixels=fringe_px,
                        )
                        verdict_entries.append(
                            {
                                "track_id": track_id,
                                "blind_id": blind_id,
                                "fixture_id": fid,
                                "ref_condition": ref_cond,
                                "seed": seed,
                                "request_id": res_finish.request_id,
                                "verdict": verdict,
                                "reasons": verdict_reasons,
                                "blinded_finish_png": blind_finish_rel,
                                "eval_panel_png": eval_panel_rel,
                            }
                        )

                        for res_obj in (res_live, res_hd, res_finish, res_during):
                            all_request_correlations[res_obj.request_id] = {
                                "track_id": track_id,
                                "blind_id": blind_id,
                                "fixture_id": fid,
                                "ref_condition": ref_cond,
                                "seed": seed,
                                "role": res_obj.role,
                                "gpu_id": res_obj.gpu_id,
                                "status": res_obj.status,
                                "accepted": res_obj.accepted,
                                "auto_commit": res_obj.auto_commit,
                                "wall_ms": res_obj.wall_ms,
                                "queue_wait_ms": res_obj.queue_wait_ms,
                                "trace": [tr.to_dict() for tr in res_obj.trace_records],
                            }

                        case_records.append(
                            {
                                "fixture_id": fid,
                                "ref_condition": ref_cond,
                                "seed": seed,
                                "live_preview_request_id": res_live.request_id,
                                "high_detail_request_id": res_hd.request_id,
                                "finish_request_id": res_finish.request_id,
                                "live_during_finish_request_id": res_during.request_id,
                                "high_detail_auto_commit": res_hd.auto_commit,
                                "finish_auto_commit": res_finish.auto_commit,
                                "preview_to_finish_l1_rgba": preview_to_finish_l1,
                                "material_count": len(scene.materials),
                                "live_preview_model_call_count": _extract_model_call_count(res_live),
                                "finish_model_call_count": _extract_model_call_count(res_finish),
                                "sharded": res_finish.sharded,
                                "shard_material_map": res_finish.shard_material_map,
                                "blinded_finish_png": blind_finish_rel,
                                "blinded_live_preview_png": blind_preview_rel,
                                "eval_panel_png": eval_panel_rel,
                                "verdict": verdict,
                                "verdict_reasons": verdict_reasons,
                            }
                        )

            concurrency = sched.compute_concurrency_report()
            health = sched.health_snapshot()
        finally:
            sched.shutdown()

        if contact_sample_img is not None:
            contact_panels.append((blind_id.upper().replace("_", " "), contact_sample_img))

        warm_all_first_preview = warm_first_preview_normal_ms + warm_first_preview_during_finish_ms
        all_mc_keys = sorted(
            set(preview_ms_by_mat_count.keys())
            | set(finish_ms_by_mat_count.keys())
            | set(preview_failures_by_mat_count.keys())
            | set(finish_failures_by_mat_count.keys()),
            key=int,
        )
        track_execution_strategy = (
            "regional_multidiffusion"
            if track_id in ("sdxl_1gpu_baseline", "flux3_1gpu_regional")
            else "single_pass_native"
        )
        track_reports[track_id] = {
            "track_id": track_id,
            "blind_id": blind_id,
            "model_id": sdxl_model_id if track_id == "sdxl_1gpu_baseline" else flux3_model_id,
            "execution_strategy": track_execution_strategy,
            "gpu_count": 2 if "2gpu" in track_id else 1,
            "cold_load_ms": cold_load_ms,
            "counts": {
                "cases": len(case_records),
                "total_requests": len(case_records) * 4,
                "failure_count": failure_count,
                "cancelled_count": cancelled_count,
                "superseded_count": superseded_count,
            },
            "latencies": {
                "pen_up_to_first_preview_cold": _summarize_latencies(cold_first_preview_ms),
                "pen_up_to_first_preview_warm_normal": _summarize_latencies(warm_first_preview_normal_ms),
                "pen_up_to_first_preview_warm_during_finish": _summarize_latencies(
                    warm_first_preview_during_finish_ms
                ),
                "pen_up_to_first_preview_warm": _summarize_latencies(warm_all_first_preview),
                "pen_up_to_high_detail_preview_cold": _summarize_latencies(cold_high_detail_ms),
                "pen_up_to_high_detail_preview_warm": _summarize_latencies(warm_high_detail_ms),
                "finish_cold": _summarize_latencies(cold_finish_ms),
                "finish_warm": _summarize_latencies(warm_finish_ms),
                "by_material_count": {
                    k: {
                        "preview": _summarize_material_count_bucket(
                            preview_ms_by_mat_count.get(k, []),
                            preview_gpu_ms_by_mat_count.get(k, []),
                            preview_calls_by_mat_count.get(k, []),
                            preview_failures_by_mat_count.get(k, 0),
                        ),
                        "finish": _summarize_material_count_bucket(
                            finish_ms_by_mat_count.get(k, []),
                            finish_gpu_ms_by_mat_count.get(k, []),
                            finish_calls_by_mat_count.get(k, []),
                            finish_failures_by_mat_count.get(k, 0),
                        ),
                    }
                    for k in all_mc_keys
                },
            },
            "per_gpu_vram_mb": {
                gid: {
                    "peak_allocated_mb": info["peak_vram_allocated_mb"] if is_real_gpu else None,
                    "peak_reserved_mb": info["peak_vram_reserved_mb"] if is_real_gpu else None,
                }
                for gid, info in health["gpus"].items()
            },
            "concurrency": concurrency,
            "cases": case_records,
        }

    # Build blinded contact sheet & blind review rubric (strictly separated from blind_key.json)
    sheet_img = build_blind_contact_sheet(contact_panels, tile_size=min(128, max(48, size)))
    _record_png("blinded/contact_sheet_blind.png", sheet_img)

    blind_rubric = build_blind_rubric(blind_labels, fixtures, ref_conditions, seeds)
    (blinded_dir / "blind_rubric.json").write_text(
        json.dumps(blind_rubric, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    blind_key = {
        "schema_version": "1.0",
        "issue": "#159",
        "blind_seed": blind_seed,
        "blind_ids": blind_labels,
        "blind_to_track": blind_to_track,
        "track_to_blind": track_to_blind,
    }
    (out_dir / "blind_key.json").write_text(
        json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    # Run reliability invariant verification suite
    inv_apothecary = scene_map.get("apothecary_bottles_shelf") or build_apothecary_fixture(size)
    inv_parasol = scene_map.get("floral_lace_parasol") or build_floral_lace_parasol_fixture(size)
    invariants = _run_reliability_invariant_suite(inv_apothecary, inv_parasol)

    model_revision, aux_revisions = resolve_provenance_revisions(
        backend=backend,
        flux3_model_id=flux3_model_id,
        sdxl_model_id=sdxl_model_id,
        flux3_pup_model_id=flux3_pup_model_id if flux3_enable_pup else None,
        loaded_revisions=loaded_revisions,
    )

    # Strictly separate External API placeholder (never mixed into local GPU tracks!)
    external_api_comparison = {
        "strictly_separate_from_h100_measurements": True,
        "external_transmission_blocked_by_default": True,
        "candidates": [
            {
                "candidate_id": "flux_3_1_image_api",
                "model_id": "bfl/flux-3.1-image",
                "provider": "Black Forest Labs External API",
                "status": "not_executed_placeholder",
                "h100_measured": False,
                "executed": False,
                "requires_license_check": True,
                "requires_approved_non_confidential_fixtures": True,
                "latencies": None,
                "notes": (
                    "Placeholder for Issue #159 finish-quality comparison. "
                    "Kept strictly separate from local GPU benchmarks; no prompt or "
                    "image data is transmitted externally."
                ),
            }
        ],
    }

    hardware_label = format_hardware_label(
        is_real_gpu=is_real_gpu,
        gpu_device_name=gpu_device_name,
    )
    verdict_ledger = summarize_verdict_ledger(verdict_entries)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#159 (parent #72)",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "command_line": command_line,
        "execution_mode": execution_mode,
        "real_gpu_verified": is_real_gpu,
        "hardware_label": hardware_label,
        "game_backdrop_kind": game_backdrop_kind,
        "disclaimer": (
            None
            if is_real_gpu
            else (
                "CPU stub dry-run ONLY (real_gpu_verified=False). Verifies Dual-GPU "
                "scheduling, concurrency overlap, failover, blinding, and RGBA/lasso "
                "invariants — NOT real GPU FLUX 3 image quality or GPU latency."
            )
        ),
        "backend": "stub" if not is_real_gpu else "diffusers",
        "device": effective_device,
        "dtype": dtype,
        "gpu_device_name": gpu_device_name,
        "gpu_policy_matched": gpu_policy_matched,
        "model_id": flux3_model_id,
        "model_revision": model_revision,
        "sdxl_model_id": sdxl_model_id,
        "auxiliary_model_revisions": aux_revisions,
        "config": {
            "size": size,
            "seeds": list(seeds),
            "fixtures": list(fixtures),
            "ref_conditions": list(ref_conditions),
            "tracks": list(tracks),
            "blind_seed": blind_seed,
            "per_material_reference_supported": False,
            "high_detail_preview_auto_commit": False,
            "game_bg_image": str(game_bg_image) if game_bg_image is not None else None,
        },
        "h100_tracks": track_reports,
        "verdict_ledger": verdict_ledger,
        "external_api_comparison": external_api_comparison,
        "invariants": invariants,
        "request_id_correlation": all_request_correlations,
        "artifacts": {
            "png_count": len(artifacts_index),
            "png_files": sorted(artifacts_index.keys()),
            "by_path": artifacts_index,
        },
        **_git_info(),
        "python_version": sys.version.split()[0],
    }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary_text = render_summary_markdown(manifest, tracks=tracks)
    (out_dir / "summary.md").write_text(summary_text, encoding="utf-8")

    return manifest


def render_summary_markdown(
    manifest: dict[str, Any],
    *,
    tracks: Sequence[str] | None = None,
) -> str:
    """Render reproducible summary.md using actual detected hardware labels (never hardcoded H100)."""
    is_real_gpu = bool(manifest.get("real_gpu_verified", False))
    execution_mode = manifest.get("execution_mode", "dry_run")
    gpu_device_name = str(manifest.get("gpu_device_name", "CPU"))
    hardware_label = str(
        manifest.get("hardware_label")
        or format_hardware_label(is_real_gpu=is_real_gpu, gpu_device_name=gpu_device_name)
    )
    dtype = manifest.get("dtype", "bf16")
    flux3_model_id = manifest.get("model_id", DEFAULT_FLUX3_MODEL_ID)
    model_revision = manifest.get("model_revision")
    sdxl_model_id = manifest.get("sdxl_model_id", DEFAULT_SDXL_MODEL_ID)
    cfg = manifest.get("config", {})
    size = cfg.get("size", DEFAULT_SIZE)
    seeds = cfg.get("seeds", [])
    ref_conditions = cfg.get("ref_conditions", [])
    track_reports = manifest.get("h100_tracks", {})
    ordered_tracks = list(tracks) if tracks is not None else list(track_reports.keys())
    invariants = manifest.get("invariants", {})
    verdict_ledger = manifest.get("verdict_ledger", {})
    game_backdrop_kind = manifest.get("game_backdrop_kind", "mock_provisional_backdrop")

    summary_lines = [
        f"# Issue #159 FLUX 3 & Dual-GPU ({hardware_label}) Controlled Comparison",
        "",
        f"- **Execution Mode**: `{execution_mode}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Hardware Label**: `{hardware_label}` (`device={gpu_device_name}`, `dtype={dtype}`)",
        f"- **FLUX 3 Model**: `{flux3_model_id}` (`model_revision={model_revision}`)",
        f"- **SDXL Baseline**: `{sdxl_model_id}`",
        f"- **Canvas**: `{size}x{size}` | **Seeds**: `{list(seeds)}` | **Ref Conditions**: `{list(ref_conditions)}`",
        f"- **Game-Size Backdrop**: `{game_backdrop_kind}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (dirty=`{manifest['git_dirty']}`)",
        "",
    ]
    if not is_real_gpu:
        summary_lines.extend(
            [
                "> [!NOTE]",
                "> CPU dry-run (`real_gpu_verified=False`): verifies Dual-GPU concurrency, "
                "failover, blinding, and pixel invariants only — not real GPU image quality or speed.",
                "",
            ]
        )

    summary_lines.extend(
        [
            f"## {hardware_label} Track Summary",
            "",
            "| Track | GPUs | Overlap Detected | Max Overlap (ms) | Warm Preview Med/p95 (ms) | Warm During-Finish Preview Med/p95 (ms) | Warm High-Detail Med/p95 (ms) | Warm Finish Med/p95 (ms) | Failures |",
            "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tid in ordered_tracks:
        tr = track_reports[tid]
        lat = tr["latencies"]
        conc = tr["concurrency"]
        summary_lines.append(
            f"| `{tid}` | {tr['gpu_count']} | `{conc['overlap_detected']}` | "
            f"{conc['max_overlap_ms']} | "
            f"{lat['pen_up_to_first_preview_warm_normal']['median_ms']}/{lat['pen_up_to_first_preview_warm_normal']['p95_ms']} | "
            f"{lat['pen_up_to_first_preview_warm_during_finish']['median_ms']}/{lat['pen_up_to_first_preview_warm_during_finish']['p95_ms']} | "
            f"{lat['pen_up_to_high_detail_preview_warm']['median_ms']}/{lat['pen_up_to_high_detail_preview_warm']['p95_ms']} | "
            f"{lat['finish_warm']['median_ms']}/{lat['finish_warm']['p95_ms']} | "
            f"{tr['counts']['failure_count']} |"
        )

    summary_lines.extend(
        [
            "",
            "## Latency & Model Calls by Material Count",
            "",
            "| Track | Materials | Mode | Samples | Model Calls (mean) | GPU Med/p95 (ms) | Wall Med/p95 (ms) | Failures |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for tid in ordered_tracks:
        tr = track_reports[tid]
        by_mc = tr.get("latencies", {}).get("by_material_count", {})
        for mc in sorted(by_mc.keys(), key=int):
            mc_entry = by_mc[mc]
            for mode_name in ("preview", "finish"):
                bucket = mc_entry.get(mode_name, {})
                summary_lines.append(
                    f"| `{tid}` | {mc} | `{mode_name}` | {bucket.get('count', 0)} | "
                    f"{bucket.get('model_call_count_mean')} | "
                    f"{bucket.get('gpu_median_ms')}/{bucket.get('gpu_p95_ms')} | "
                    f"{bucket.get('median_ms')}/{bucket.get('p95_ms')} | "
                    f"{bucket.get('failure_count', 0)} |"
                )

    summary_lines.extend(
        [
            "",
            "## Per-Asset Verdict Ledger (All Samples)",
            "",
            f"- **Total Samples**: `{verdict_ledger.get('total_samples', 0)}`",
            f"- **Usable As-Is (Pass)**: `{verdict_ledger.get('usable_as_is_count', 0)}` (`usable_pass_rate={verdict_ledger.get('usable_pass_rate', 0.0)}`)",
            f"- **Needs Touch-Up (Non-Pass)**: `{verdict_ledger.get('needs_touchup_count', 0)}` (`needs_touchup_counts_as_pass=False`)",
            f"- **Unusable**: `{verdict_ledger.get('unusable_count', 0)}`",
            "",
            "| Subject | Total | Usable As-Is (Pass) | Needs Touch-Up (Non-Pass) | Unusable | Failures |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for subj, sb in verdict_ledger.get("by_subject", {}).items():
        summary_lines.append(
            f"| `{subj}` | {sb['total_samples']} | {sb['usable_as_is_count']} | "
            f"{sb['needs_touchup_count']} | {sb['unusable_count']} | {len(sb['failures'])} |"
        )

    summary_lines.extend(
        [
            "",
            "## Reliability & Safety Invariants",
            "",
            f"- Outside-lasso changed pixels: `{invariants['outside_lasso_changed_pixels']}`",
            f"- Other-layer changed pixels: `{invariants['other_layer_changed_pixels']}`",
            f"- Uncommitted base changed pixels: `{invariants['uncommitted_base_changed_pixels']}`",
            f"- Lace openwork hole mismatches: `{invariants['lace_transparent_hole_mismatches']}`",
            f"- Stale out-of-order overwrites: `{invariants['stale_response_overwrites']}`",
            f"- Project-switch leaks: `{invariants['project_switch_leaks']}`",
            f"- Explicit cancellation passed: `{invariants['cancellation_passed']}`",
            f"- Single-GPU failover passed: `{invariants['single_gpu_failover_passed']}`",
            f"- High-detail preview auto_commit: `{invariants['high_detail_preview_auto_commit']}`",
            "",
            "## External API Comparison (Strictly Separate)",
            "",
            f"- `flux_3_1_image_api` (`bfl/flux-3.1-image`): `not_executed_placeholder` "
            f"(no external network transmission; excluded from `{hardware_label}` track metrics).",
            "",
        ]
    )
    return "\n".join(summary_lines)


def _parse_csv_list(raw: str, allowed: Sequence[str], label: str) -> tuple[str, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError(f"{label} must not be empty")
    for item in items:
        if item not in allowed:
            raise ValueError(f"Unsupported {label} '{item}' (expected subset of {list(allowed)})")
    return tuple(dict.fromkeys(items))


def _parse_seeds(raw: str) -> tuple[int, ...]:
    items = [part.strip() for part in raw.split(",") if part.strip()]
    if not items:
        raise ValueError("seeds must not be empty")
    return tuple(int(part) for part in items)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Issue #159 controlled 1-GPU vs 2-GPU FLUX 3 Image Klein comparison CLI."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic CPU stub dry-run (real_gpu_verified=False, zero GPU/network).",
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="dry-run",
        help="Execution backend: 'dry-run' / 'stub' (CPU) or 'diffusers' (CUDA A100/H100).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Execution device ('cpu' for dry-run/stub, 'cuda' for real A100/H100).",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Model precision dtype (default: bf16).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help="Square canvas size in pixels (default: 1024; e.g. 64 for fast CPU dry-run).",
    )
    parser.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated deterministic seeds (default: 42,101,202).",
    )
    parser.add_argument(
        "--fixtures",
        default=",".join(DEFAULT_FIXTURES),
        help=(
            f"Comma-separated fixtures (choices: {','.join(VALID_FIXTURES)}; "
            f"default: {','.join(DEFAULT_FIXTURES)})."
        ),
    )
    parser.add_argument(
        "--ref-conditions",
        default=",".join(VALID_REF_CONDITIONS),
        help=f"Comma-separated global Style Reference conditions (choices: {','.join(VALID_REF_CONDITIONS)}).",
    )
    parser.add_argument(
        "--tracks",
        default=",".join(DEFAULT_TRACKS),
        help=(
            f"Comma-separated comparison tracks (choices: {','.join(VALID_TRACKS)}; "
            f"default: {','.join(DEFAULT_TRACKS)})."
        ),
    )
    parser.add_argument(
        "--flux3-model-id",
        default=DEFAULT_FLUX3_MODEL_ID,
        help=f"FLUX 3 Hugging Face repo ID (default: {DEFAULT_FLUX3_MODEL_ID}).",
    )
    parser.add_argument(
        "--flux3-pup-model-id",
        default=DEFAULT_FLUX3_PUP_MODEL_ID,
        help=f"Companion FLUX 3 Prompt Upsampler repo ID (default: {DEFAULT_FLUX3_PUP_MODEL_ID}).",
    )
    parser.add_argument(
        "--flux3-disable-prompt-upsampler",
        action="store_true",
        default=False,
        help="Disable FLUX 3 Prompt Upsampler (flux-3-image-klein-pup) loading and access probe.",
    )
    parser.add_argument(
        "--flux3-cpu-offload",
        choices=VALID_FLUX3_CPU_OFFLOAD_MODES,
        default="auto",
        help="FLUX 3 ComponentsManager CPU offload policy: 'auto' (<48GB VRAM like A100 40GB), 'always', or 'never'.",
    )
    parser.add_argument(
        "--sdxl-model-id",
        default=DEFAULT_SDXL_MODEL_ID,
        help=f"SDXL baseline Hugging Face repo ID (default: {DEFAULT_SDXL_MODEL_ID}).",
    )
    parser.add_argument(
        "--blind-seed",
        type=int,
        default=DEFAULT_BLIND_SEED,
        help="Deterministic seed for blinded track ID shuffling.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Pass local_files_only=True when loading Hugging Face pipelines.",
    )
    parser.add_argument(
        "--step-delay-ms",
        type=int,
        default=0,
        help="Optional per-step delay in ms for CPU stub concurrency testing (default: 0).",
    )
    parser.add_argument(
        "--concurrent-finish-delay-ms",
        type=int,
        default=6,
        help="Per-step delay in ms on gpu1 stub during dry-run concurrent-overlap probe (default: 6).",
    )
    parser.add_argument(
        "--check-access",
        action="store_true",
        help="Read-only pre-flight check of Hugging Face gated-repo access for --flux3-model-id, then exit.",
    )
    parser.add_argument(
        "--game-bg-image",
        default=None,
        help="Optional PNG path for real game-world backdrop in Game-Size Display panels.",
    )
    parser.add_argument(
        "--output-dir",
        required=False,
        default=None,
        help="Directory to write manifest.json, summary.md, blinded/, blind_key.json, and PNGs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.check_access:
        pup_id = None if args.flux3_disable_prompt_upsampler else args.flux3_pup_model_id
        access = probe_flux3_access_bundle(args.flux3_model_id, pup_model_id=pup_id)
        print(json.dumps(access, ensure_ascii=False))
        return 0 if access["accessible"] else 2

    if not args.output_dir:
        parser.error("--output-dir is required unless --check-access is set")

    eff_backend = "dry-run" if args.dry_run else args.backend
    eff_device = "cpu" if eff_backend in ("dry-run", "stub") else args.device

    try:
        seeds = _parse_seeds(args.seeds)
        fixtures = _parse_csv_list(args.fixtures, VALID_FIXTURES, "fixtures")
        ref_conditions = _parse_csv_list(args.ref_conditions, VALID_REF_CONDITIONS, "ref_conditions")
        tracks = _parse_csv_list(args.tracks, VALID_TRACKS, "tracks")
        cmd_line = " ".join(
            shlex.quote(tok)
            for tok in [sys.executable, str(Path(__file__).name), *(argv if argv is not None else sys.argv[1:])]
        )
        manifest = run_flux3_dual_gpu_comparison(
            backend=eff_backend,
            device=eff_device,
            dtype=args.dtype,
            size=args.size,
            seeds=seeds,
            fixtures=fixtures,
            ref_conditions=ref_conditions,
            tracks=tracks,
            flux3_model_id=args.flux3_model_id,
            flux3_pup_model_id=None if args.flux3_disable_prompt_upsampler else args.flux3_pup_model_id,
            flux3_enable_pup=not args.flux3_disable_prompt_upsampler,
            flux3_cpu_offload=args.flux3_cpu_offload,
            sdxl_model_id=args.sdxl_model_id,
            blind_seed=args.blind_seed,
            local_files_only=args.local_files_only,
            step_delay_ms=max(0, args.step_delay_ms),
            concurrent_finish_delay_ms=max(0, args.concurrent_finish_delay_ms),
            game_bg_image=args.game_bg_image,
            output_dir=args.output_dir,
            command_line=cmd_line,
        )
    except Exception as exc:
        print(f"ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "status": "ok",
                "execution_mode": manifest["execution_mode"],
                "real_gpu_verified": manifest["real_gpu_verified"],
                "output_dir": str(Path(args.output_dir)),
                "png_count": manifest["artifacts"]["png_count"],
                "all_invariants_passed": manifest["invariants"]["all_invariants_passed"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
