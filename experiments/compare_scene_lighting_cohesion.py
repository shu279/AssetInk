#!/usr/bin/env python3
"""Reproducible Issue #156 comparison CLI: Global Prompt Scene Lighting & Cross-Layer Cohesion.

Evaluates Issue #156 ("素材別の Material Reference を廃止し、Global Prompt から光の当たり方や
同じ種類の物の質感を推測する") on a deterministic multi-layer apothecary fixture:
  - Layer 1 (`layer_shelf`): `木の棚` (wooden apothecary shelf, #9C6B3F)
  - Layer 2 (`layer_bottle_round`): `丸いガラスの薬瓶` (round teal glass potion bottle, #3FA9A6)
  - Layer 3 (`layer_bottle_tall`): `細長いガラスの薬瓶` (slender violet glass potion bottle, #7E6BC4)

Scenarios verified under identical sketch, object masks, and seed:
  a. `warm_left_no_ref`:
     Global Prompt = `夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景`,
     NO reference image. Verifies cross-layer glass cohesion, shared left-warm lighting
     across both glass bottles and the wooden shelf, and clear wood-vs-glass differentiation.
  b. `cool_right_no_ref`:
     Identical sketch, object descriptions, and seed; ONLY Global Prompt changed to
     `右から冷たい光が差し込む`. Verifies directional brightness/warmth reversal across
     both bottles and shelf while preserving painted base hues and placement.
  c. `single_bottle_frosted` + `single_bottle_frosted_lasso`:
     ONLY Bottle #2 changed to `すりガラス` (`すりガラスの細長いガラスの薬瓶`); Bottle #1
     remains clear transparent glass under the identical shared left-warm light. Also runs
     a lasso-scoped `finish` variant verifying strictly 0 changed pixels outside the lasso.
  d. `global_ref_replace_and_clear` (`global_ref_a`, `global_ref_b`, `global_ref_cleared`):
     Attaches Global Style Reference A -> replaces with Global Style Reference B -> clears
     reference on the same resident engine instance. Verifies distinct style modulation for
     A vs B, strictly 0 residual leak after clearing, and strictly 0 background leakage onto
     transparent pixels.

Backends:
  - `--dry-run` / `--backend stub` (CPU, zero GPU/network dependencies; sets
    `real_gpu_verified: false`, `device: "cpu"`, `model_revision: None`,
    `auxiliary_model_revisions: None`).
  - `--backend diffusers --device cuda` (NVIDIA A100/H100 only per AGENTS.md; sets
    `real_gpu_verified: true`, resolves HF `model_revision` & `auxiliary_model_revisions`
    via `experiments.hf_revision.resolve_hf_commit_hash`, measures CUDA Event latency &
    peak VRAM, isolates IP-Adapter inside `try/finally`).

Outputs under `--output-dir` (default `experiments/runs/issue156-scene-cohesion-<ts>/`):
  - `manifest.json` (with every generated PNG path + sha256 in `manifest["artifacts"]`)
  - `summary.md`
  - Input, reference, per-scenario PNGs, and `contact_sheet_scene_cohesion.png`
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Mapping, Protocol, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hf_revision import resolve_hf_commit_hash
from experiments.sdxl_baseline import (
    DEFAULT_MODEL_ID,
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_VALIDATION_ERROR,
    EnvironmentPolicyError,
    VALID_DTYPES,
    check_allowed_gpu_name,
)
from server.inference.base import (
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.material_reference import (
    DEFAULT_IP_ADAPTER_REPO,
    DEFAULT_IP_ADAPTER_SUBFOLDER,
    DEFAULT_IP_ADAPTER_WEIGHT,
    MaterialReferenceSpec,
    ResidentIpAdapterManager,
    ResolvedRegionReference,
    prepare_material_reference_isolation_guard,
)
from server.inference.regional import composite_regional_rgb
from server.inference import scene_cohesion as _scene_cohesion_mod
from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    SDXL_ROI_MIN_SIDE,
    SDXL_ROI_MULTIPLE,
    SceneCohesionPlan,
    SceneLightingProfile,
    SceneObjectInput,
    build_scene_cohesion_plan,
    composite_roi_patch_into_canvas,
    downsample_roi_patch_from_sdxl,
    extract_global_reference_cue,
    suppress_translucent_glass_interior_stain,
    upscale_roi_patch_for_sdxl,
)
from server.png_codec import RgbaImage

WARM_LEFT_GLOBAL_PROMPT = "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
COOL_RIGHT_GLOBAL_PROMPT = "右から冷たい光が差し込む"
DEFAULT_NEGATIVE_PROMPT = "text, watermark, signature, blurry, lowres, messy background"

DEFAULT_GLOBAL_REFERENCE_WEIGHT = 0.40
MAX_STYLE_GLOBAL_REFERENCE_WEIGHT = 0.42
DEFAULT_LIGHTING_PRIOR_STRENGTH = 0.22
LASSO_FROSTED_CONSISTENCY_MAX_L1 = 20.0

DEFAULT_LASSO_SWEEP_MARGINS_PX: tuple[int, ...] = (0, 16, 32, 48)
DEFAULT_LASSO_SWEEP_STRENGTHS: tuple[float, ...] = (0.45, 0.55, 0.65)
DEFAULT_LASSO_SWEEP_BASELINE_MARGIN_PX = 32
DEFAULT_LASSO_SWEEP_BASELINE_STRENGTH = 0.55

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_ZERO_TO_FF = b"\xff" + b"\x00" * 255
_EQ255_TO_FF = b"\x00" * 255 + b"\xff"
_SEMI_MASK_LUT = b"\x00" + b"\x01" * 254 + b"\x00"

BOTTLE_ROUND_ID = "mat_bottle_round"
BOTTLE_TALL_ID = "mat_bottle_tall"
WOOD_SHELF_ID = "mat_wood_shelf"

BOTTLE_ROUND_NAME = "丸いガラスの薬瓶"
BOTTLE_TALL_NAME = "細長いガラスの薬瓶"
BOTTLE_TALL_FROSTED_PROMPT = "すりガラスの細長いガラスの薬瓶"
WOOD_SHELF_NAME = "木の棚"

BOTTLE_ROUND_RGB = (63, 169, 166)   # #3FA9A6 vivid teal
BOTTLE_TALL_RGB = (126, 107, 196)   # #7E6BC4 dusty violet
WOOD_SHELF_RGB = (156, 107, 63)     # #9C6B3F warm medium wood

BOTTLE_ROUND_HEX = "#3FA9A6"
BOTTLE_TALL_HEX = "#7E6BC4"
WOOD_SHELF_HEX = "#9C6B3F"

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
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _git_info() -> dict[str, Any]:
    sha = "0" * 40
    dirty = False
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


# ---------------------------------------------------------------------------
# Deterministic Issue #156 Apothecary Multi-Layer Fixture & Reference Images
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ApothecaryFixture:
    """Deterministic multi-layer Issue #156 apothecary sketch and per-object masks."""

    size: int
    image: RgbaImage
    layer_bottle_round: RgbaImage
    layer_bottle_tall: RgbaImage
    layer_shelf: RgbaImage
    masks: dict[str, bytes]
    bboxes: dict[str, tuple[int, int, int, int]]
    lasso_bottle_tall_mask: bytes
    reference_a: MaterialReferenceSpec
    reference_b: MaterialReferenceSpec


def _merge_layers(width: int, height: int, layers: Sequence[RgbaImage]) -> RgbaImage:
    """Straight-alpha source-over merge across separate layers."""
    total = width * height
    out = bytearray(total * 4)
    for layer in layers:
        src = layer.pixels
        for i in range(0, total * 4, 4):
            sa = src[i + 3]
            if sa == 0:
                continue
            da = out[i + 3]
            if sa == 255 or da == 0:
                out[i] = src[i]
                out[i + 1] = src[i + 1]
                out[i + 2] = src[i + 2]
                out[i + 3] = sa
            else:
                inv = 255 - sa
                oa = sa + (da * inv + 127) // 255
                if oa > 0:
                    out[i] = (src[i] * sa * 255 + out[i] * da * inv + (oa * 255) // 2) // (oa * 255)
                    out[i + 1] = (src[i + 1] * sa * 255 + out[i + 1] * da * inv + (oa * 255) // 2) // (oa * 255)
                    out[i + 2] = (src[i + 2] * sa * 255 + out[i + 2] * da * inv + (oa * 255) // 2) // (oa * 255)
                    out[i + 3] = oa
    return RgbaImage(width=width, height=height, pixels=bytes(out))


def _masks_overlap(mask_a: bytes, mask_b: bytes) -> bool:
    """Return True iff at least one pixel has both `mask_a[i] > 0` and `mask_b[i] > 0`."""
    if len(mask_a) != len(mask_b):
        return True
    if not mask_a:
        return False
    a_bin = int.from_bytes(mask_a.translate(_NONZERO_TO_FF), "little")
    b_bin = int.from_bytes(mask_b.translate(_NONZERO_TO_FF), "little")
    return (a_bin & b_bin) != 0


def _intersect_masks(mask_a: bytes, mask_b: bytes) -> bytes:
    """Return `mask_a` zeroed everywhere `mask_b == 0`."""
    if len(mask_a) != len(mask_b):
        return mask_a
    keep_b = int.from_bytes(mask_b.translate(_NONZERO_TO_FF), "little")
    return (int.from_bytes(mask_a, "little") & keep_b).to_bytes(len(mask_a), "little")


def composite_rgba_with_mask(
    outside_image: RgbaImage,
    inside_image: RgbaImage,
    mask: bytes,
) -> RgbaImage:
    """Composite `inside_image` inside `mask > 0` over `outside_image` outside `mask == 0`.

    Guarantees:
    - Pixels where `mask == 0` stay byte-for-byte identical to `outside_image`.
    - Pixels where `mask == 255` stay byte-for-byte identical to `inside_image`.
    - Intermediate mask weights `1..254` smoothly blend RGBA channels.
    - Fully transparent output pixels (`A == 0`) stay canonical `(0, 0, 0, 0)`.
    """
    if outside_image.width != inside_image.width or outside_image.height != inside_image.height:
        raise ValueError(
            f"Image dimension mismatch: outside={outside_image.width}x{outside_image.height} "
            f"vs inside={inside_image.width}x{inside_image.height}"
        )
    w, h = outside_image.width, outside_image.height
    n = w * h
    if len(mask) != n:
        raise ValueError(f"mask length {len(mask)} does not match {w}x{h} ({n})")

    m_bytes = bytes(mask) if not isinstance(mask, bytes) else mask
    keep_out = int.from_bytes(m_bytes.translate(_ZERO_TO_FF), "little")
    keep_in = int.from_bytes(m_bytes.translate(_EQ255_TO_FF), "little")
    semi_bytes = m_bytes.translate(_SEMI_MASK_LUT)
    semi_count = semi_bytes.count(1)

    p_out = outside_image.pixels
    p_in = inside_image.pixels
    channels: list[bytearray] = []
    for ch_idx in range(4):
        oc = p_out[ch_idx::4]
        ic = p_in[ch_idx::4]
        merged = bytearray(
            ((int.from_bytes(oc, "little") & keep_out) | (int.from_bytes(ic, "little") & keep_in)).to_bytes(
                n, "little"
            )
        )
        if semi_count > 0:
            pos = semi_bytes.find(1, 0)
            while pos != -1:
                mv = m_bytes[pos]
                inv = 255 - mv
                merged[pos] = (oc[pos] * inv + ic[pos] * mv + 127) // 255
                pos = semi_bytes.find(1, pos + 1)
        channels.append(merged)

    alpha_bytes = bytes(channels[3])
    if b"\x00" in alpha_bytes:
        keep_alpha = int.from_bytes(alpha_bytes.translate(_NONZERO_TO_FF), "little")
        for ch_idx in range(3):
            channels[ch_idx] = bytearray(
                (int.from_bytes(bytes(channels[ch_idx]), "little") & keep_alpha).to_bytes(
                    n, "little"
                )
            )

    out = bytearray(n * 4)
    out[0::4] = channels[0]
    out[1::4] = channels[1]
    out[2::4] = channels[2]
    out[3::4] = channels[3]
    return RgbaImage(width=w, height=h, pixels=bytes(out))


def _fallback_apply_directional_lighting_sketch_hint(
    rgb_bytes: bytes,
    width: int,
    height: int,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]],
    lighting: SceneLightingProfile,
    *,
    strength: float = DEFAULT_LIGHTING_PRIOR_STRENGTH,
) -> bytes:
    """Pure-stdlib local fallback matching `scene_cohesion.apply_directional_lighting_sketch_hint`.

    Applies a gentle directional luminance + color-temperature ramp strictly inside
    masked object interiors when `lighting.direction_explicit` or
    `lighting.temperature_explicit` is True, leaving unmasked pixels byte-identical.
    """
    expected = width * height * 3
    if len(rgb_bytes) != expected:
        raise ValueError(
            f"rgb_bytes length {len(rgb_bytes)} does not match {width}x{height} RGB ({expected})"
        )
    if strength <= 0.0:
        return rgb_bytes
    if not (lighting.direction_explicit or lighting.temperature_explicit):
        return rgb_bytes
    if lighting.light_direction == "ambient" and lighting.light_temperature == "neutral":
        return rgb_bytes

    eff_strength = max(0.0, min(1.0, float(strength)))
    apply_dir = bool(lighting.direction_explicit and lighting.light_direction != "ambient")
    apply_temp = bool(
        lighting.temperature_explicit and lighting.light_temperature in ("warm", "cool")
    )
    if not apply_dir and not apply_temp:
        return rgb_bytes

    lx, ly = lighting.light_vector_2d
    lr, lg, lb = lighting.light_color_rgb
    out = bytearray(rgb_bytes)
    visited = bytearray(width * height)

    for oid, mask in masks.items():
        bbox = bboxes.get(oid)
        if not mask or not bbox or len(mask) != width * height:
            continue
        bx0, by0, bx1, by1 = bbox
        bx0 = max(0, min(width, bx0))
        by0 = max(0, min(height, by0))
        bx1 = max(bx0, min(width, bx1))
        by1 = max(by0, min(height, by1))
        bw = max(1, bx1 - bx0)
        bh = max(1, by1 - by0)

        for y in range(by0, by1):
            row = y * width
            ny = ((y - by0 + 0.5) / float(bh)) * 2.0 - 1.0
            for x in range(bx0, bx1):
                idx = row + x
                if mask[idx] == 0 or visited[idx]:
                    continue
                visited[idx] = 1
                nx = ((x - bx0 + 0.5) / float(bw)) * 2.0 - 1.0

                off3 = idx * 3
                r = float(rgb_bytes[off3])
                g = float(rgb_bytes[off3 + 1])
                b = float(rgb_bytes[off3 + 2])

                proj = 0.0
                if apply_dir:
                    proj = max(-1.0, min(1.0, nx * lx + ny * ly * 0.5))
                    luma_factor = 1.0 + proj * (eff_strength * 1.10)
                    r *= luma_factor
                    g *= luma_factor
                    b *= luma_factor

                if apply_temp:
                    lit_factor = (0.65 + 0.35 * proj) if apply_dir else 0.75
                    tint_mix = min(0.28, eff_strength * 0.50 * lit_factor)
                    r = r * (1.0 - tint_mix) + lr * tint_mix
                    g = g * (1.0 - tint_mix) + lg * tint_mix
                    b = b * (1.0 - tint_mix) + lb * tint_mix
                    delta_t = eff_strength * 24.0 * lit_factor
                    if lighting.light_temperature == "warm":
                        r += delta_t
                        b -= delta_t * 0.75
                    elif lighting.light_temperature == "cool":
                        r -= delta_t * 0.75
                        b += delta_t

                out[off3] = _clamp8(r)
                out[off3 + 1] = _clamp8(g)
                out[off3 + 2] = _clamp8(b)

    return bytes(out)


def apply_lighting_sketch_prior(
    rgb_bytes: bytes,
    width: int,
    height: int,
    masks: Mapping[str, bytes],
    bboxes: Mapping[str, tuple[int, int, int, int]],
    lighting: SceneLightingProfile,
    *,
    strength: float = DEFAULT_LIGHTING_PRIOR_STRENGTH,
    region_mask_weights: bytes | None = None,
) -> bytes:
    """Apply directional luminance + warmth sketch prior strictly inside object masks.

    Delegates to `server.inference.scene_cohesion.apply_directional_lighting_sketch_hint`
    when available, falling back seamlessly to `_fallback_apply_directional_lighting_sketch_hint`.
    When `region_mask_weights` is provided, restricts the prior to pixels inside the lasso
    so already-rendered objects outside the lasso are never double-lit.
    """
    if strength <= 0.0:
        return rgb_bytes
    if not (lighting.direction_explicit or lighting.temperature_explicit):
        return rgb_bytes
    if lighting.light_direction == "ambient" and lighting.light_temperature == "neutral":
        return rgb_bytes

    effective_masks: Mapping[str, bytes]
    if region_mask_weights is not None:
        scoped: dict[str, bytes] = {}
        for oid, m in masks.items():
            if not m or not _masks_overlap(m, region_mask_weights):
                continue
            scoped[oid] = _intersect_masks(m, region_mask_weights)
        if not scoped:
            return rgb_bytes
        effective_masks = scoped
    else:
        effective_masks = masks

    fn = getattr(_scene_cohesion_mod, "apply_directional_lighting_sketch_hint", None)
    if callable(fn):
        return fn(
            rgb_bytes,
            width,
            height,
            effective_masks,
            bboxes,
            lighting,
            strength=strength,
        )
    return _fallback_apply_directional_lighting_sketch_hint(
        rgb_bytes,
        width,
        height,
        effective_masks,
        bboxes,
        lighting,
        strength=strength,
    )


def build_global_reference_image(
    variant: str,
    size: int = 64,
    *,
    weight: float = DEFAULT_GLOBAL_REFERENCE_WEIGHT,
) -> MaterialReferenceSpec:
    """Build deterministic Global Style Reference A or B with distinct border backgrounds.

    Uses strict InstantStyle `style`-only mode at a calibrated conservative default weight
    (`0.40`) and clean organic painterly brushwork washes (warm golden brushwork for A vs
    cool blue-slate painterly wash for B) with ZERO geometric chevron or stripe motifs,
    while keeping distinct outer borders (dark forest green for A, vivid magenta for B) to
    prove 0-pixel background leak onto the transparent apothecary canvas.
    """
    if variant not in ("A", "B"):
        raise ValueError(f"Unsupported reference variant {variant!r}; expected 'A' or 'B'")

    eff_weight = float(weight)
    rec_fn = getattr(_scene_cohesion_mod, "recommended_global_reference_weight", None)
    if callable(rec_fn):
        eff_weight = float(rec_fn(eff_weight, mode="style"))
    else:
        eff_weight = max(0.0, min(MAX_STYLE_GLOBAL_REFERENCE_WEIGHT, eff_weight))

    px = bytearray(size * size * 4)
    border = max(4, size // 6)
    inner_span = float(max(1, size - 2 * border))
    for y in range(size):
        v = ((y - border + 0.5) / inner_span) * 2.0 - 1.0
        for x in range(size):
            off = (y * size + x) * 4
            in_border = x < border or x >= size - border or y < border or y >= size - border
            if variant == "A":
                if in_border:
                    # Distinct dark forest-green border background (must never leak!)
                    r, g, b = 20, 82, 36
                else:
                    # Warm golden-amber painterly brushwork palette (organic, zero geometric stripes)
                    u = ((x - border + 0.5) / inner_span) * 2.0 - 1.0
                    grad = -0.35 * u - 0.25 * v
                    glow = max(0.0, 1.0 - math.hypot(u + 0.25, v + 0.20) * 0.75)
                    brush = (
                        math.sin(u * 2.1 + 0.7 * math.cos(v * 1.9))
                        * math.cos(v * 2.3 - 0.6 * math.sin(u * 1.7))
                        * 10.0
                    )
                    grain = (((x * 19 + y * 37) & 15) - 7.5) * 0.45
                    r = _clamp8(216.0 + 18.0 * grad + 22.0 * glow + brush * 0.9 + grain)
                    g = _clamp8(158.0 + 16.0 * grad + 18.0 * glow + brush * 0.7 + grain * 0.8)
                    b = _clamp8(90.0 + 10.0 * grad + 8.0 * glow + brush * 0.4 + grain * 0.6)
            else:
                if in_border:
                    # Distinct bright magenta border background (must never leak!)
                    r, g, b = 216, 28, 192
                else:
                    # Cool blue-slate painterly wash (organic, zero diagonal chevrons/stripes)
                    u = ((x - border + 0.5) / inner_span) * 2.0 - 1.0
                    grad = 0.35 * u - 0.25 * v
                    bloom = max(0.0, 1.0 - math.hypot(u - 0.25, v + 0.15) * 0.75)
                    wash = (
                        math.cos(u * 1.9 - 0.6 * math.sin(v * 2.1))
                        * math.sin(v * 1.8 + 0.7 * math.cos(u * 1.5))
                        * 10.0
                    )
                    grain = (((x * 23 + y * 41) & 15) - 7.5) * 0.45
                    r = _clamp8(88.0 + 12.0 * grad + 10.0 * bloom + wash * 0.5 + grain * 0.6)
                    g = _clamp8(136.0 + 16.0 * grad + 16.0 * bloom + wash * 0.7 + grain * 0.8)
                    b = _clamp8(204.0 + 18.0 * grad + 20.0 * bloom + wash * 0.9 + grain)
            px[off] = r
            px[off + 1] = g
            px[off + 2] = b
            px[off + 3] = 255
    return MaterialReferenceSpec(
        image=RgbaImage(width=size, height=size, pixels=bytes(px)),
        mode="style",
        weight=eff_weight,
    )


def render_apothecary_fixture(size: int = 256) -> ApothecaryFixture:
    """Render the deterministic Issue #156 apothecary scene at `size x size`.

    - Wooden shelf across lower canvas (`layer_shelf`)
    - Round teal glass potion bottle on the left (`layer_bottle_round`)
    - Slender elongated violet glass potion bottle on the right (`layer_bottle_tall`)
    - Canonical transparent background (`A == 0` -> `(0, 0, 0, 0)`)
    - Disjoint lasso mask enclosing strictly Bottle #2 (`mat_bottle_tall`)
    """
    if size < 64 or size > 2048:
        raise ValueError(f"size must be in [64, 2048], got {size}")

    w = h = size
    total = w * h
    shelf_px = bytearray(total * 4)
    round_px = bytearray(total * 4)
    tall_px = bytearray(total * 4)
    mask_shelf = bytearray(total)
    mask_round = bytearray(total)
    mask_tall = bytearray(total)
    mask_lasso_tall = bytearray(total)

    # Shelf geometry (lower horizontal wooden plank)
    sx0, sx1 = int(round(0.08 * w)), int(round(0.92 * w))
    sy0, sy1 = int(round(0.67 * h)), int(round(0.83 * h))

    # Round bottle geometry (left of shelf, resting at y == sy0)
    r_cx = 0.30 * w
    r_cy = 0.52 * h
    r_rad = 0.145 * w
    r_neck_hw = 0.042 * w
    r_neck_y0 = 0.30 * h
    r_neck_y1 = 0.42 * h

    # Tall slender bottle geometry (right of shelf, resting at y == sy0)
    t_cx = 0.69 * w
    t_body_hw = 0.072 * w
    t_body_y0 = 0.29 * h
    t_body_y1 = float(sy0)
    t_neck_hw = 0.032 * w
    t_neck_y0 = 0.17 * h
    t_neck_y1 = 0.31 * h

    # Lasso tightly enclosing Bottle #2 only (disjoint from Bottle #1 and Shelf!)
    lasso_x0 = max(0, int(math.floor(t_cx - t_body_hw - 0.03 * w)))
    lasso_x1 = min(w, int(math.ceil(t_cx + t_body_hw + 0.03 * w)))
    lasso_y0 = max(0, int(math.floor(t_neck_y0 - 0.03 * h)))
    lasso_y1 = min(sy0, int(math.ceil(t_body_y1)))

    for y in range(h):
        row = y * w
        for x in range(w):
            idx = row + x
            off4 = idx * 4

            # Lasso mask for Bottle #2
            if lasso_x0 <= x < lasso_x1 and lasso_y0 <= y < lasso_y1:
                mask_lasso_tall[idx] = 255

            # Layer 1: Wooden shelf
            if sx0 <= x < sx1 and sy0 <= y < sy1:
                grain = math.sin(y * 0.55 + math.sin(x * 0.06) * 2.2) * 7.0
                shelf_px[off4] = _clamp8(WOOD_SHELF_RGB[0] + grain)
                shelf_px[off4 + 1] = _clamp8(WOOD_SHELF_RGB[1] + grain * 0.8)
                shelf_px[off4 + 2] = _clamp8(WOOD_SHELF_RGB[2] + grain * 0.6)
                shelf_px[off4 + 3] = 255
                mask_shelf[idx] = 255

            # Layer 2: Round teal glass potion bottle (body + neck, resting on shelf)
            in_round_body = (
                y < sy0
                and ((x - r_cx) ** 2 + (y - r_cy) ** 2) <= (r_rad * r_rad)
            )
            in_round_neck = (
                abs(x - r_cx) <= r_neck_hw and r_neck_y0 <= y <= r_neck_y1
            )
            if in_round_body or in_round_neck:
                # Flat neutral painted base stroke (lighting applied later by renderer!)
                subtle = ((x * 7 + y * 13) % 7) - 3
                round_px[off4] = _clamp8(BOTTLE_ROUND_RGB[0] + subtle)
                round_px[off4 + 1] = _clamp8(BOTTLE_ROUND_RGB[1] + subtle)
                round_px[off4 + 2] = _clamp8(BOTTLE_ROUND_RGB[2] + subtle)
                round_px[off4 + 3] = 255
                mask_round[idx] = 255

            # Layer 3: Slender elongated violet glass potion bottle (body + neck)
            in_tall_body = (
                t_body_y0 <= y < t_body_y1
                and abs(x - t_cx) <= t_body_hw * (1.0 - 0.14 * max(0.0, (t_body_y0 + 0.06 * h - y) / max(1.0, 0.06 * h)))
            )
            in_tall_neck = (
                abs(x - t_cx) <= t_neck_hw and t_neck_y0 <= y <= t_neck_y1
            )
            if in_tall_body or in_tall_neck:
                subtle = ((x * 11 + y * 5) % 7) - 3
                tall_px[off4] = _clamp8(BOTTLE_TALL_RGB[0] + subtle)
                tall_px[off4 + 1] = _clamp8(BOTTLE_TALL_RGB[1] + subtle)
                tall_px[off4 + 2] = _clamp8(BOTTLE_TALL_RGB[2] + subtle)
                tall_px[off4 + 3] = 255
                mask_tall[idx] = 255

    layer_shelf = RgbaImage(width=w, height=h, pixels=bytes(shelf_px))
    layer_round = RgbaImage(width=w, height=h, pixels=bytes(round_px))
    layer_tall = RgbaImage(width=w, height=h, pixels=bytes(tall_px))
    merged = _merge_layers(w, h, (layer_shelf, layer_round, layer_tall))

    def _mask_bbox(mask: bytes) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = w, h, 0, 0
        for yy in range(h):
            r = yy * w
            for xx in range(w):
                if mask[r + xx] > 0:
                    if xx < x0:
                        x0 = xx
                    if yy < y0:
                        y0 = yy
                    if xx + 1 > x1:
                        x1 = xx + 1
                    if yy + 1 > y1:
                        y1 = yy + 1
        return (x0, y0, x1, y1)

    return ApothecaryFixture(
        size=size,
        image=merged,
        layer_bottle_round=layer_round,
        layer_bottle_tall=layer_tall,
        layer_shelf=layer_shelf,
        masks={
            BOTTLE_ROUND_ID: bytes(mask_round),
            BOTTLE_TALL_ID: bytes(mask_tall),
            WOOD_SHELF_ID: bytes(mask_shelf),
        },
        bboxes={
            BOTTLE_ROUND_ID: _mask_bbox(bytes(mask_round)),
            BOTTLE_TALL_ID: _mask_bbox(bytes(mask_tall)),
            WOOD_SHELF_ID: _mask_bbox(bytes(mask_shelf)),
        },
        lasso_bottle_tall_mask=bytes(mask_lasso_tall),
        reference_a=build_global_reference_image("A", size=min(128, max(64, size // 2))),
        reference_b=build_global_reference_image("B", size=min(128, max(64, size // 2))),
    )


def build_default_apothecary_objects(*, bottle_tall_frosted: bool = False) -> tuple[SceneObjectInput, ...]:
    """Return the 3 cross-layer apothecary objects from Issue #156."""
    return (
        SceneObjectInput(
            object_id=BOTTLE_ROUND_ID,
            name=BOTTLE_ROUND_NAME,
            prompt="",
            color=BOTTLE_ROUND_HEX,
            layer_id="layer_bottle_round",
            painted_rgb=BOTTLE_ROUND_RGB,
        ),
        SceneObjectInput(
            object_id=BOTTLE_TALL_ID,
            name=BOTTLE_TALL_NAME,
            prompt=BOTTLE_TALL_FROSTED_PROMPT if bottle_tall_frosted else "",
            color=BOTTLE_TALL_HEX,
            layer_id="layer_bottle_tall",
            painted_rgb=BOTTLE_TALL_RGB,
        ),
        SceneObjectInput(
            object_id=WOOD_SHELF_ID,
            name=WOOD_SHELF_NAME,
            prompt="",
            color=WOOD_SHELF_HEX,
            layer_id="layer_shelf",
            painted_rgb=WOOD_SHELF_RGB,
        ),
    )


# ---------------------------------------------------------------------------
# Backend protocol & CPU Stub / Resident Diffusers CUDA implementations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderPassResult:
    image: RgbaImage
    gpu_ms: float
    wall_ms: float
    timing_method: str
    peak_vram_allocated_mb: float | None
    peak_vram_reserved_mb: float | None
    steps_executed: int
    ip_adapter_active: bool = False
    ip_adapter_cleaned_up: bool = True


class SceneCohesionBackend(Protocol):
    @property
    def backend_name(self) -> str: ...

    @property
    def real_gpu_verified(self) -> bool: ...

    @property
    def device(self) -> str: ...

    @property
    def gpu_device_name(self) -> str: ...

    @property
    def gpu_policy_matched(self) -> str | None: ...

    @property
    def model_revision(self) -> str | None: ...

    @property
    def auxiliary_model_revisions(self) -> dict[str, Any] | None: ...

    @property
    def ip_adapter_cleanup_verified(self) -> bool: ...

    def load(self) -> None: ...

    def render_scene(
        self,
        base_image: RgbaImage,
        masks: dict[str, bytes],
        bboxes: dict[str, tuple[int, int, int, int]],
        plan: SceneCohesionPlan,
        *,
        seed: int,
        steps: int,
        strength: float,
        guidance_scale: float,
        mode: str = "preview",
        global_reference: MaterialReferenceSpec | None = None,
        region_mask_weights: bytes | None = None,
        preserve_outside_image: RgbaImage | None = None,
        lighting_prior_strength: float = DEFAULT_LIGHTING_PRIOR_STRENGTH,
    ) -> RenderPassResult: ...


class StubSceneCohesionBackend:
    """Deterministic zero-dependency CPU lighting & material cohesion renderer.

    Strictly driven by `SceneCohesionPlan` (`light_vector_2d`, `light_color_rgb`,
    object `category`, `overrides_applied`, `base_color_rgb`, and optional
    `global_reference`). Holds zero mutable state across calls so clearing a
    global reference produces byte-for-byte identical results to no-ref baseline.
    """

    def __init__(self) -> None:
        self._loaded = False

    @property
    def backend_name(self) -> str:
        return "stub"

    @property
    def real_gpu_verified(self) -> bool:
        return False

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def gpu_device_name(self) -> str:
        return "CPU (stub dry-run - not real GPU)"

    @property
    def gpu_policy_matched(self) -> str | None:
        return None

    @property
    def model_revision(self) -> str | None:
        return None

    @property
    def auxiliary_model_revisions(self) -> dict[str, Any] | None:
        return None

    @property
    def ip_adapter_cleanup_verified(self) -> bool:
        return True

    def load(self) -> None:
        self._loaded = True

    def render_scene(
        self,
        base_image: RgbaImage,
        masks: dict[str, bytes],
        bboxes: dict[str, tuple[int, int, int, int]],
        plan: SceneCohesionPlan,
        *,
        seed: int,
        steps: int,
        strength: float,
        guidance_scale: float,
        mode: str = "preview",
        global_reference: MaterialReferenceSpec | None = None,
        region_mask_weights: bytes | None = None,
        preserve_outside_image: RgbaImage | None = None,
        lighting_prior_strength: float = DEFAULT_LIGHTING_PRIOR_STRENGTH,
    ) -> RenderPassResult:
        t0 = time.perf_counter()
        w, h = base_image.width, base_image.height
        src_rgb = bytearray(composite_rgba_over_rgb(base_image, (255, 255, 255)))
        out_rgb = bytearray(src_rgb)

        lx, ly = plan.lighting.light_vector_2d
        lz = 0.55
        l_norm = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
        lx, ly, lz = lx / l_norm, ly / l_norm, lz / l_norm
        # Blinn-Phong half-vector for view = (0, 0, 1)
        hx, hy, hz = lx, ly, lz + 1.0
        h_norm = math.sqrt(hx * hx + hy * hy + hz * hz) or 1.0
        hx, hy, hz = hx / h_norm, hy / h_norm, hz / h_norm

        lr, lg, lb = plan.lighting.light_color_rgb
        ref_cue = extract_global_reference_cue(global_reference)
        ref_tint = ref_cue.dominant_rgb if ref_cue is not None else None
        ref_weight = (ref_cue.weight * 0.24) if ref_cue is not None else 0.0
        ref_hash_byte = int(ref_cue.digest[:2], 16) if ref_cue is not None else 0

        hardness_scale = {"crisp": 1.18, "medium": 1.0, "soft": 0.80}[plan.lighting.light_hardness]
        shadow_scale = {"deep": 0.56, "medium": 0.68, "soft": 0.78}[plan.lighting.shadow_depth]

        for oid, obj_cond in plan.objects.items():
            mask = masks.get(oid)
            bbox = bboxes.get(oid)
            if not mask or not bbox:
                continue
            bx0, by0, bx1, by1 = bbox
            bw = max(1, bx1 - bx0)
            bh = max(1, by1 - by0)
            category = obj_cond.category
            is_frosted = "frosted" in obj_cond.overrides_applied
            is_matte = "matte" in obj_cond.overrides_applied
            base_r, base_g, base_b = obj_cond.profile.base_color_rgb or (160, 160, 160)

            for y in range(by0, by1):
                row = y * w
                ny = ((y - by0 + 0.5) / float(bh)) * 2.0 - 1.0
                for x in range(bx0, bx1):
                    idx = row + x
                    if mask[idx] == 0:
                        continue
                    nx = ((x - bx0 + 0.5) / float(bw)) * 2.0 - 1.0

                    if category == "glass":
                        # Cylindrical/spherical bottle normal
                        z_sq = max(0.08, 1.0 - 0.85 * nx * nx - 0.15 * ny * ny)
                        nz = math.sqrt(z_sq)
                        ndotl = max(0.0, nx * lx + ny * ly + nz * lz)
                        ndoth = max(0.0, nx * hx + ny * hy + nz * hz)

                        if is_frosted:
                            # Frosted glass: soft wide diffused highlight + micro-grain scatter
                            spec = (ndoth ** 4.0) * 0.24 * hardness_scale
                            diffuse = shadow_scale + (1.0 - shadow_scale) * (0.35 + 0.65 * ndotl)
                            # Deterministic fine frosted grain stipple
                            stipple = (((x * 37 + y * 91 + seed * 17) & 31) - 15.5) * 0.55
                            tint_mix = 0.26 * ndotl + 0.14
                            r = base_r * diffuse * (1.0 - tint_mix) + lr * (tint_mix + spec) + stipple
                            g = base_g * diffuse * (1.0 - tint_mix) + lg * (tint_mix + spec) + stipple
                            b = base_b * diffuse * (1.0 - tint_mix) + lb * (tint_mix + spec) + stipple
                        else:
                            # Clear glass: crisp narrow window specular band + rim refraction
                            spec = (ndoth ** 26.0) * 0.92 * hardness_scale
                            rim = (1.0 - nz) * 0.22 * (0.35 + 0.65 * ndotl)
                            diffuse = shadow_scale + (1.0 - shadow_scale) * (0.28 + 0.72 * ndotl)
                            tint_mix = 0.24 * ndotl + 0.08
                            r = base_r * diffuse * (1.0 - tint_mix) + lr * (tint_mix + spec + rim)
                            g = base_g * diffuse * (1.0 - tint_mix) + lg * (tint_mix + spec + rim)
                            b = base_b * diffuse * (1.0 - tint_mix) + lb * (tint_mix + spec + rim)
                    elif category == "wood":
                        # Flat wooden shelf with gentle horizontal falloff + soft organic grain
                        dir_grad = 0.5 + 0.5 * (nx * lx + ny * ly * 0.25)
                        dir_grad = max(0.0, min(1.0, dir_grad))
                        grain = math.sin(y * 0.65 + math.sin(x * 0.07) * 2.5) * 9.0
                        diffuse = (shadow_scale + 0.06) + (1.0 - shadow_scale) * 0.62 * dir_grad
                        spec = 0.0 if is_matte else (dir_grad ** 3.0) * 0.05
                        tint_mix = 0.22 * dir_grad + 0.06
                        r = (base_r + grain) * diffuse * (1.0 - tint_mix) + lr * (tint_mix + spec)
                        g = (base_g + grain * 0.8) * diffuse * (1.0 - tint_mix) + lg * (tint_mix + spec)
                        b = (base_b + grain * 0.55) * diffuse * (1.0 - tint_mix) + lb * (tint_mix + spec)
                    else:
                        dir_grad = max(0.0, min(1.0, 0.5 + 0.5 * (nx * lx + ny * ly)))
                        diffuse = shadow_scale + (1.0 - shadow_scale) * dir_grad
                        tint_mix = 0.20 * dir_grad + 0.05
                        r = base_r * diffuse * (1.0 - tint_mix) + lr * tint_mix
                        g = base_g * diffuse * (1.0 - tint_mix) + lg * tint_mix
                        b = base_b * diffuse * (1.0 - tint_mix) + lb * tint_mix

                    # Optional Global Style Reference modulation (strictly foreground-only, zero bg leak)
                    if ref_tint is not None and ref_weight > 0.0:
                        brush = math.sin((x + ref_hash_byte) * 0.14 + y * 0.09) * 10.0 * ref_weight
                        r = r * (1.0 - ref_weight) + ref_tint[0] * ref_weight + brush
                        g = g * (1.0 - ref_weight) + ref_tint[1] * ref_weight + brush
                        b = b * (1.0 - ref_weight) + ref_tint[2] * ref_weight + brush

                    off3 = idx * 3
                    out_rgb[off3] = _clamp8(r)
                    out_rgb[off3 + 1] = _clamp8(g)
                    out_rgb[off3 + 2] = _clamp8(b)

        outside_base = preserve_outside_image if preserve_outside_image is not None else base_image
        final_rgba = compose_output_rgba(outside_base, bytes(out_rgb), region_mask_weights)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        eff_steps = max(1, int(round(steps * strength)))
        return RenderPassResult(
            image=final_rgba,
            gpu_ms=0.0,
            wall_ms=wall_ms,
            timing_method="perf_counter_stub",
            peak_vram_allocated_mb=None,
            peak_vram_reserved_mb=None,
            steps_executed=eff_steps,
            ip_adapter_active=global_reference is not None,
            ip_adapter_cleaned_up=True,
        )


def _canonical_device_str(device: Any) -> str:
    if device is None:
        return ""
    raw = str(device).strip().lower()
    if raw == "cuda:0":
        return "cuda"
    return raw


def _canonical_dtype_str(dtype: Any) -> str:
    if dtype is None:
        return ""
    raw = str(dtype).strip().lower()
    if raw in ("bf16", "bfloat16", "torch.bfloat16", "c10::bfloat16"):
        return "bf16"
    if raw in ("fp16", "float16", "half", "torch.float16", "c10::half"):
        return "fp16"
    if raw in ("fp32", "float32", "float", "torch.float32"):
        return "fp32"
    return raw


def _tensor_is_floating(tensor: Any) -> bool:
    is_fp_fn = getattr(tensor, "is_floating_point", None)
    if callable(is_fp_fn):
        try:
            return bool(is_fp_fn())
        except Exception:
            pass
    dt = _canonical_dtype_str(getattr(tensor, "dtype", None))
    if not dt:
        return True
    if any(tok in dt for tok in ("int", "uint", "long", "short", "byte", "bool")):
        return False
    return True


def _module_matches_device_dtype(
    mod: Any,
    *,
    device: Any | None,
    torch_dtype: Any | None,
) -> bool:
    """Return True iff `mod` and all inspected parameters / floating-point buffers match `(device, torch_dtype)`."""
    target_dev = _canonical_device_str(device) if device is not None else ""
    target_dt = _canonical_dtype_str(torch_dtype) if torch_dtype is not None else ""
    if not target_dev and not target_dt:
        return True

    checked_dev = False
    checked_dt = False

    mod_dev = getattr(mod, "device", None)
    mod_dt = getattr(mod, "dtype", None)
    if mod_dev is not None:
        checked_dev = True
        if target_dev and _canonical_device_str(mod_dev) != target_dev:
            return False
    if mod_dt is not None:
        checked_dt = True
        if target_dt and _canonical_dtype_str(mod_dt) != target_dt:
            return False

    params_fn = getattr(mod, "parameters", None)
    if callable(params_fn):
        try:
            for param in params_fn():
                p_dev = getattr(param, "device", None)
                if p_dev is not None:
                    checked_dev = True
                    if target_dev and _canonical_device_str(p_dev) != target_dev:
                        return False
                if _tensor_is_floating(param):
                    p_dt = getattr(param, "dtype", None)
                    if p_dt is not None:
                        checked_dt = True
                        if target_dt and _canonical_dtype_str(p_dt) != target_dt:
                            return False
        except Exception:
            return False

    buffers_fn = getattr(mod, "buffers", None)
    if callable(buffers_fn):
        try:
            for buf in buffers_fn():
                b_dev = getattr(buf, "device", None)
                if b_dev is not None:
                    checked_dev = True
                    if target_dev and _canonical_device_str(b_dev) != target_dev:
                        return False
                if _tensor_is_floating(buf):
                    b_dt = getattr(buf, "dtype", None)
                    if b_dt is not None:
                        checked_dt = True
                        if target_dt and _canonical_dtype_str(b_dt) != target_dt:
                            return False
        except Exception:
            return False

    if target_dev and not checked_dev:
        return False
    if target_dt and not checked_dt:
        return False
    return True


def _move_module_to_device_dtype(
    mod: Any,
    *,
    device: Any | None,
    torch_dtype: Any | None,
    force: bool = False,
) -> Any:
    """Move/cast a Diffusers pipeline, `nn.Module`, or tensor to `(device, torch_dtype)`."""
    if mod is None or (device is None and torch_dtype is None):
        return mod
    to_fn = getattr(mod, "to", None)
    if not callable(to_fn):
        return mod
    if not force and _module_matches_device_dtype(mod, device=device, torch_dtype=torch_dtype):
        return mod

    to_kwargs: dict[str, Any] = {}
    if device is not None:
        to_kwargs["device"] = device
    if torch_dtype is not None:
        to_kwargs["dtype"] = torch_dtype
    try:
        moved = to_fn(**to_kwargs)
    except TypeError:
        if device is not None and torch_dtype is not None:
            try:
                moved = to_fn(device, torch_dtype)
            except TypeError:
                moved = to_fn(device)
        elif device is not None:
            moved = to_fn(device)
        else:
            moved = to_fn(torch_dtype)
    return moved if moved is not None else mod


class DiffusersSceneCohesionBackend:
    """Resident SDXL CUDA backend for Issue #156 with strict A100/H100 policy & IP-Adapter guard."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        requested_revision: str | None = None,
        dtype: str = "bf16",
        device: str = "cuda",
        local_files_only: bool = False,
        ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO,
        ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
        ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
        cache_dir: str | Path | None = None,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        if dtype not in VALID_DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {VALID_DTYPES}")
        self._model_id = model_id
        self._requested_revision = requested_revision
        self._dtype = dtype
        self._device = device
        self._local_files_only = local_files_only
        self._ip_adapter_repo = ip_adapter_repo
        self._ip_adapter_subfolder = ip_adapter_subfolder
        self._ip_adapter_weight = ip_adapter_weight
        self._cache_dir = cache_dir
        self._torch_mod = torch_module
        self._diffusers_mod = diffusers_module
        self._pil_mod = pil_image_module

        self._pipe: Any = None
        self._torch_dtype: Any = None
        self._gpu_device_name: str = ""
        self._gpu_policy_matched: str | None = None
        self._resolved_model_revision: str | None = None
        self._ip_adapter_mgr: ResidentIpAdapterManager | None = None
        self._ip_adapter_used: bool = False
        self._ip_adapter_cleanup_ok: bool = True

    @property
    def backend_name(self) -> str:
        return "diffusers"

    @property
    def real_gpu_verified(self) -> bool:
        return self._pipe is not None and self._gpu_policy_matched is not None

    @property
    def device(self) -> str:
        return self._device

    @property
    def gpu_device_name(self) -> str:
        return self._gpu_device_name

    @property
    def gpu_policy_matched(self) -> str | None:
        return self._gpu_policy_matched

    @property
    def model_revision(self) -> str | None:
        return self._resolved_model_revision

    @property
    def auxiliary_model_revisions(self) -> dict[str, Any] | None:
        if not self.real_gpu_verified:
            return None
        ip_rev = resolve_hf_commit_hash(
            self._ip_adapter_repo,
            cache_dir=self._cache_dir,
        )
        return {
            "ip_adapter": {
                "repo_id": self._ip_adapter_repo,
                "subfolder": self._ip_adapter_subfolder,
                "weight_name": self._ip_adapter_weight,
                "revision": str(ip_rev) if ip_rev else None,
                "loaded": bool(self._ip_adapter_used),
            }
        }

    @property
    def ip_adapter_cleanup_verified(self) -> bool:
        return self._ip_adapter_cleanup_ok

    def _import_deps(self) -> tuple[Any, Any, Any]:
        torch_mod = self._torch_mod
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentPolicyError(
                    "PyTorch is not installed; cannot run --backend diffusers --device cuda."
                ) from exc
            self._torch_mod = torch_mod

        diffusers_mod = self._diffusers_mod
        if diffusers_mod is None:
            try:
                import diffusers as diffusers_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentPolicyError(
                    "diffusers is not installed; cannot run --backend diffusers --device cuda."
                ) from exc
            self._diffusers_mod = diffusers_mod

        pil_mod = self._pil_mod
        if pil_mod is None:
            try:
                from PIL import Image as pil_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentPolicyError(
                    "Pillow is not installed; cannot run --backend diffusers --device cuda."
                ) from exc
            self._pil_mod = pil_mod

        return torch_mod, diffusers_mod, pil_mod

    def load(self) -> None:
        torch_mod, diffusers_mod, _ = self._import_deps()
        if not self._device.startswith("cuda"):
            raise EnvironmentPolicyError(
                f"--backend diffusers requires --device cuda on NVIDIA A100/H100 (got {self._device!r})."
            )
        if not torch_mod.cuda.is_available():
            raise EnvironmentPolicyError(
                "CUDA is unavailable on this host. Real Diffusers runs require NVIDIA A100 or H100."
            )
        dev_name = str(torch_mod.cuda.get_device_name(0))
        self._gpu_policy_matched = check_allowed_gpu_name(dev_name)
        self._gpu_device_name = dev_name

        # Enable TF32 matmul on A100/H100 (matching DiffusersInferenceEngine)
        cuda_backend = getattr(getattr(torch_mod, "backends", None), "cuda", None)
        if cuda_backend is not None and hasattr(cuda_backend, "matmul"):
            cuda_backend.matmul.allow_tf32 = True

        dtype_map = {
            "bf16": getattr(torch_mod, "bfloat16", None),
            "fp16": getattr(torch_mod, "float16", None),
            "fp32": getattr(torch_mod, "float32", None),
        }
        self._torch_dtype = dtype_map[self._dtype]

        load_kwargs: dict[str, Any] = {
            "torch_dtype": self._torch_dtype,
            "local_files_only": self._local_files_only,
        }
        if self._requested_revision:
            load_kwargs["revision"] = self._requested_revision
        if self._dtype in ("bf16", "fp16"):
            load_kwargs["variant"] = "fp16"

        pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained(
            self._model_id,
            **load_kwargs,
        )
        # Explicitly cast ALL base components (incl. text_encoder_2 loaded from fp16 variant) to torch_dtype.
        pipe = _move_module_to_device_dtype(
            pipe,
            device=self._device,
            torch_dtype=self._torch_dtype,
            force=True,
        )
        for comp_name in ("unet", "vae", "text_encoder", "text_encoder_2", "image_encoder"):
            comp = getattr(pipe, comp_name, None)
            if comp is not None:
                moved_comp = _move_module_to_device_dtype(
                    comp,
                    device=self._device,
                    torch_dtype=self._torch_dtype,
                )
                if moved_comp is not comp:
                    setattr(pipe, comp_name, moved_comp)
        if hasattr(pipe, "set_progress_bar_config"):
            pipe.set_progress_bar_config(disable=True)

        self._pipe = pipe
        self._ip_adapter_mgr = ResidentIpAdapterManager(torch_module=torch_mod)
        self._ip_adapter_mgr.bind_pipeline(pipe, torch_module=torch_mod)
        self._resolved_model_revision = resolve_hf_commit_hash(
            self._model_id,
            requested_revision=self._requested_revision,
            pipe=pipe,
            cache_dir=self._cache_dir,
        )

    def _align_ip_adapter_components(self, pipe: Any) -> None:
        """Explicitly align all IP-Adapter modules (`image_encoder`, `unet.encoder_hid_proj`,
        and UNet `attn_processors`) to `(self._device, self._torch_dtype)`.

        Prevents `RuntimeError: expected mat1 and mat2 to have the same dtype, but got:
        c10::Half != c10::BFloat16` on A100/H100 when `h94/IP-Adapter` loads `fp16`
        weights (`ip-adapter_sdxl.bin` / `image_encoder`) onto a `bf16` SDXL UNet.
        """
        if pipe is None or (self._device is None and self._torch_dtype is None):
            return

        img_enc = getattr(pipe, "image_encoder", None)
        if img_enc is not None:
            moved_enc = _move_module_to_device_dtype(
                img_enc,
                device=self._device,
                torch_dtype=self._torch_dtype,
            )
            if moved_enc is not img_enc:
                pipe.image_encoder = moved_enc

        unet = getattr(pipe, "unet", None)
        if unet is None:
            return

        ip_proj = getattr(unet, "encoder_hid_proj", None)
        if ip_proj is not None:
            moved_proj = _move_module_to_device_dtype(
                ip_proj,
                device=self._device,
                torch_dtype=self._torch_dtype,
            )
            if moved_proj is not ip_proj:
                unet.encoder_hid_proj = moved_proj
                ip_proj = moved_proj
            proj_layers = getattr(ip_proj, "image_projection_layers", None)
            if proj_layers is not None and not isinstance(proj_layers, (str, bytes)):
                try:
                    for idx, layer in enumerate(proj_layers):
                        moved_layer = _move_module_to_device_dtype(
                            layer,
                            device=self._device,
                            torch_dtype=self._torch_dtype,
                        )
                        if moved_layer is not layer and isinstance(proj_layers, list):
                            proj_layers[idx] = moved_layer
                except TypeError:
                    pass

        attn_procs = getattr(unet, "attn_processors", None)
        if isinstance(attn_procs, Mapping):
            moved_by_id: dict[int, Any] = {}
            updated_procs: dict[str, Any] = {}
            any_replaced = False
            for name, proc in attn_procs.items():
                pid = id(proc)
                if pid not in moved_by_id:
                    moved_proc = _move_module_to_device_dtype(
                        proc,
                        device=self._device,
                        torch_dtype=self._torch_dtype,
                    )
                    moved_by_id[pid] = moved_proc
                    if moved_proc is not proc:
                        any_replaced = True
                updated_procs[name] = moved_by_id[pid]
            if (
                any_replaced
                and hasattr(unet, "set_attn_processor")
                and callable(unet.set_attn_processor)
            ):
                unet.set_attn_processor(updated_procs)

    def _align_ip_adapter_kwargs(self, ip_kw: dict[str, Any]) -> dict[str, Any]:
        """Ensure pre-encoded `ip_adapter_image_embeds` tensors match `(self._device, self._torch_dtype)`."""
        if not ip_kw or "ip_adapter_image_embeds" not in ip_kw:
            return ip_kw
        embeds = ip_kw["ip_adapter_image_embeds"]
        if embeds is None:
            return ip_kw
        aligned = dict(ip_kw)
        if isinstance(embeds, list):
            aligned["ip_adapter_image_embeds"] = [
                _move_module_to_device_dtype(
                    item,
                    device=self._device,
                    torch_dtype=self._torch_dtype,
                )
                for item in embeds
            ]
        elif isinstance(embeds, tuple):
            aligned["ip_adapter_image_embeds"] = tuple(
                _move_module_to_device_dtype(
                    item,
                    device=self._device,
                    torch_dtype=self._torch_dtype,
                )
                for item in embeds
            )
        else:
            aligned["ip_adapter_image_embeds"] = _move_module_to_device_dtype(
                embeds,
                device=self._device,
                torch_dtype=self._torch_dtype,
            )
        return aligned

    @staticmethod
    def _pipe_accepts_kwarg(pipe: Any, name: str) -> bool:
        try:
            sig = inspect.signature(pipe.__call__)
        except (TypeError, ValueError):
            return False
        if name in sig.parameters:
            return True
        return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    def render_scene(
        self,
        base_image: RgbaImage,
        masks: dict[str, bytes],
        bboxes: dict[str, tuple[int, int, int, int]],
        plan: SceneCohesionPlan,
        *,
        seed: int,
        steps: int,
        strength: float,
        guidance_scale: float,
        mode: str = "preview",
        global_reference: MaterialReferenceSpec | None = None,
        region_mask_weights: bytes | None = None,
        preserve_outside_image: RgbaImage | None = None,
        lighting_prior_strength: float = DEFAULT_LIGHTING_PRIOR_STRENGTH,
    ) -> RenderPassResult:
        if self._pipe is None:
            raise RuntimeError("DiffusersSceneCohesionBackend.load() must be called before render_scene().")
        torch_mod, _, pil_mod = self._import_deps()
        pipe = self._pipe

        t0 = time.perf_counter()
        bg_rgb = (255, 255, 255)
        rgb_in = composite_rgba_over_rgb(base_image, bg_rgb)
        if lighting_prior_strength > 0.0:
            rgb_in = apply_lighting_sketch_prior(
                rgb_in,
                base_image.width,
                base_image.height,
                masks,
                bboxes,
                plan.lighting,
                strength=lighting_prior_strength,
                region_mask_weights=region_mask_weights,
            )
        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(rgb_in, base_image.width, base_image.height, 8)
        pil_in = pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb)

        supports_ip = (
            self._pipe_accepts_kwarg(pipe, "ip_adapter_image")
            or self._pipe_accepts_kwarg(pipe, "ip_adapter_image_embeds")
        )
        guard = (
            prepare_material_reference_isolation_guard(
                pipe if supports_ip else None,
                ip_adapter_repo=self._ip_adapter_repo,
                ip_adapter_subfolder=self._ip_adapter_subfolder,
                ip_adapter_weight=self._ip_adapter_weight,
                method="instantstyle",
                pil_image_module=pil_mod,
                background_rgb=bg_rgb,
                device=self._device,
                torch_dtype=self._torch_dtype,
                local_files_only=self._local_files_only,
                resident_manager=self._ip_adapter_mgr,
                do_cfg=(guidance_scale > 1.0),
                num_images_per_prompt=1,
                dtype_key=self._dtype,
                torch_module=torch_mod,
            )
            if global_reference is not None
            else None
        )
        if guard is None and self._ip_adapter_mgr is not None and self._ip_adapter_mgr.is_attached:
            self._ip_adapter_mgr.detach(pipe)

        torch_mod.cuda.synchronize(0)
        torch_mod.cuda.reset_peak_memory_stats(0)
        start_ev = torch_mod.cuda.Event(enable_timing=True)
        end_ev = torch_mod.cuda.Event(enable_timing=True)

        total_gpu_ms = 0.0
        total_steps = 0
        ip_active = False
        cleaned_up = True

        def _invoke_one(prompt_text: str, neg_text: str, ip_kw: dict[str, Any]) -> bytes:
            nonlocal total_gpu_ms, total_steps
            gen = torch_mod.Generator(device=self._device).manual_seed(seed)
            call_kw: dict[str, Any] = {
                "prompt": prompt_text,
                "image": pil_in,
                "strength": strength,
                "num_inference_steps": steps,
                "guidance_scale": guidance_scale,
                "generator": gen,
            }
            if neg_text and guidance_scale > 1.0:
                call_kw["negative_prompt"] = neg_text
            if ip_kw:
                call_kw.update(ip_kw)
            start_ev.record()
            with torch_mod.inference_mode():
                result = pipe(**call_kw)
            end_ev.record()
            torch_mod.cuda.synchronize(0)
            total_gpu_ms += float(start_ev.elapsed_time(end_ev))
            total_steps += max(1, int(round(steps * strength)))
            out_pil = result.images[0]
            if hasattr(out_pil, "convert"):
                out_pil = out_pil.convert("RGB")
            return crop_rgb(out_pil.tobytes(), pad_w, pad_h, base_image.width, base_image.height)

        active_object_items = [
            (oid, obj_cond, m)
            for oid, obj_cond in plan.objects.items()
            for m in (masks.get(oid),)
            if m and (region_mask_weights is None or _masks_overlap(m, region_mask_weights))
        ]

        regional_passes: list[tuple[bytes, bytes]] = []
        if guard is not None and global_reference is not None:
            resolved_ref = ResolvedRegionReference(
                region_id="unassigned",
                source="global",
                reference=global_reference,
                warning=None,
            )
            ip_was_loaded = False
            try:
                if (
                    supports_ip
                    and self._ip_adapter_mgr is not None
                    and not self._ip_adapter_mgr.is_loaded
                ):
                    resident_supported, _ = self._ip_adapter_mgr.ensure_loaded(
                        pipe,
                        ip_adapter_repo=self._ip_adapter_repo,
                        ip_adapter_subfolder=self._ip_adapter_subfolder,
                        ip_adapter_weight=self._ip_adapter_weight,
                        device=self._device,
                        torch_dtype=self._torch_dtype,
                        local_files_only=self._local_files_only,
                    )
                    if resident_supported:
                        self._align_ip_adapter_components(pipe)

                with guard.isolate(resolved_ref) as ctx:
                    if guard._pipe is not None:
                        pipe = guard._pipe
                        self._pipe = pipe
                    if ctx.ip_adapter_loaded:
                        self._align_ip_adapter_components(pipe)
                        self._ip_adapter_used = True
                        ip_was_loaded = True
                    ip_kw = self._align_ip_adapter_kwargs(ctx.call_kwargs())
                    ip_active = bool(ctx.active)
                    for _, obj_cond, m in active_object_items:
                        reg_rgb = _invoke_one(
                            obj_cond.compiled_prompt,
                            obj_cond.compiled_negative_prompt,
                            ip_kw,
                        )
                        regional_passes.append((m, reg_rgb))
            finally:
                if self._ip_adapter_mgr is not None and self._ip_adapter_mgr.is_attached:
                    self._ip_adapter_mgr.detach(pipe)
            cleaned_up = bool(ctx.cleaned_up) and (not ip_was_loaded or guard.cleanup_count >= 1)
            self._ip_adapter_cleanup_ok = self._ip_adapter_cleanup_ok and cleaned_up
        else:
            for _, obj_cond, m in active_object_items:
                reg_rgb = _invoke_one(
                    obj_cond.compiled_prompt,
                    obj_cond.compiled_negative_prompt,
                    {},
                )
                regional_passes.append((m, reg_rgb))

        merged_rgb = composite_regional_rgb(
            base_image.width,
            base_image.height,
            regional_passes,
            fallback_rgb=rgb_in,
            feather_radius=1,
        )
        outside_base = preserve_outside_image if preserve_outside_image is not None else base_image
        final_rgba = compose_output_rgba(outside_base, merged_rgb, region_mask_weights)
        final_rgba = suppress_translucent_glass_interior_stain(
            final_rgba,
            masks,
            bboxes,
            plan,
            region_mask_weights=region_mask_weights,
        )

        peak_alloc_mb = round(int(torch_mod.cuda.max_memory_allocated(0)) / (1024.0 * 1024.0), 2)
        peak_resv_mb = round(int(torch_mod.cuda.max_memory_reserved(0)) / (1024.0 * 1024.0), 2)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        gc.collect()

        return RenderPassResult(
            image=final_rgba,
            gpu_ms=round(total_gpu_ms, 3),
            wall_ms=wall_ms,
            timing_method="cuda_event",
            peak_vram_allocated_mb=peak_alloc_mb,
            peak_vram_reserved_mb=peak_resv_mb,
            steps_executed=total_steps,
            ip_adapter_active=ip_active,
            ip_adapter_cleaned_up=cleaned_up,
        )


# ---------------------------------------------------------------------------
# Quantitative metrics & invariants
# ---------------------------------------------------------------------------


def measure_object_lighting_metrics(
    image: RgbaImage,
    mask: bytes,
    bbox: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Measure directional brightness, warmth (R-B), specular peak ratio, mean RGB & centroid."""
    w = image.width
    px = image.pixels
    bx0, by0, bx1, by1 = bbox
    mid_x = 0.5 * (bx0 + bx1)

    left_luma_sum = right_luma_sum = 0.0
    left_warm_sum = right_warm_sum = 0.0
    left_n = right_n = 0
    r_sum = g_sum = b_sum = 0.0
    cx_sum = cy_sum = 0.0
    lumas: list[float] = []
    total_n = 0

    for y in range(by0, by1):
        row = y * w
        for x in range(bx0, bx1):
            idx = row + x
            if mask[idx] == 0:
                continue
            off = idx * 4
            if px[off + 3] == 0:
                continue
            r, g, b = float(px[off]), float(px[off + 1]), float(px[off + 2])
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            warm = r - b
            lumas.append(luma)
            r_sum += r
            g_sum += g
            b_sum += b
            cx_sum += float(x)
            cy_sum += float(y)
            total_n += 1
            if (x + 0.5) < mid_x:
                left_luma_sum += luma
                left_warm_sum += warm
                left_n += 1
            else:
                right_luma_sum += luma
                right_warm_sum += warm
                right_n += 1

    if total_n == 0:
        return {
            "pixel_count": 0,
            "mean_rgb": [0.0, 0.0, 0.0],
            "centroid": [0.0, 0.0],
            "left_mean_luma": 0.0,
            "right_mean_luma": 0.0,
            "left_minus_right_luma": 0.0,
            "mean_warmth_r_minus_b": 0.0,
            "left_warmth_r_minus_b": 0.0,
            "right_warmth_r_minus_b": 0.0,
            "p98_minus_p50_luma": 0.0,
            "specular_peak_ratio": 0.0,
        }

    lumas.sort()
    p50 = lumas[int(0.50 * (len(lumas) - 1))]
    p98 = lumas[int(0.98 * (len(lumas) - 1))]
    left_luma = left_luma_sum / float(max(1, left_n))
    right_luma = right_luma_sum / float(max(1, right_n))
    left_warm = left_warm_sum / float(max(1, left_n))
    right_warm = right_warm_sum / float(max(1, right_n))
    mean_rgb = [round(r_sum / total_n, 2), round(g_sum / total_n, 2), round(b_sum / total_n, 2)]

    return {
        "pixel_count": total_n,
        "mean_rgb": mean_rgb,
        "centroid": [round(cx_sum / total_n, 3), round(cy_sum / total_n, 3)],
        "left_mean_luma": round(left_luma, 3),
        "right_mean_luma": round(right_luma, 3),
        "left_minus_right_luma": round(left_luma - right_luma, 3),
        "mean_warmth_r_minus_b": round((r_sum - b_sum) / total_n, 3),
        "left_warmth_r_minus_b": round(left_warm, 3),
        "right_warmth_r_minus_b": round(right_warm, 3),
        "p98_minus_p50_luma": round(p98 - p50, 3),
        "specular_peak_ratio": round(p98 / max(1.0, p50), 4),
    }


def _rgb_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return round(
        math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2),
        3,
    )


def _euclid_2d(a: Sequence[float], b: Sequence[float]) -> float:
    return round(math.hypot(a[0] - b[0], a[1] - b[1]), 4)


def compute_region_l1_rgba(
    img_a: RgbaImage,
    img_b: RgbaImage,
    mask: bytes | None = None,
) -> tuple[float, int]:
    """Return `(mean_per_channel_l1, changed_pixel_count)` over `mask > 0` (or whole canvas)."""
    pa, pb = img_a.pixels, img_b.pixels
    n = img_a.width * img_a.height
    l1_sum = 0
    changed = 0
    counted = 0
    for i in range(n):
        if mask is not None and mask[i] == 0:
            continue
        off = i * 4
        diff = (
            abs(pa[off] - pb[off])
            + abs(pa[off + 1] - pb[off + 1])
            + abs(pa[off + 2] - pb[off + 2])
            + abs(pa[off + 3] - pb[off + 3])
        )
        if diff > 0:
            changed += 1
            l1_sum += diff
        counted += 1
    return (round(l1_sum / float(max(1, counted * 4)), 4), changed)


def check_alpha_and_bg_invariants(reference_input: RgbaImage, output: RgbaImage) -> dict[str, int]:
    """Verify canonical transparent background `(0,0,0,0)` and exact straight alpha preservation."""
    pi, po = reference_input.pixels, output.pixels
    transparent_bg_changed = 0
    alpha_mismatched = 0
    for i in range(0, len(pi), 4):
        ia = pi[i + 3]
        oa = po[i + 3]
        if ia != oa:
            alpha_mismatched += 1
        if ia == 0 and (po[i] != 0 or po[i + 1] != 0 or po[i + 2] != 0 or oa != 0):
            transparent_bg_changed += 1
    return {
        "transparent_bg_changed_pixels": transparent_bg_changed,
        "alpha_mismatched_pixels": alpha_mismatched,
    }


def count_changed_outside_mask(base: RgbaImage, output: RgbaImage, lasso_mask: bytes) -> int:
    """Count pixels where `lasso_mask == 0` whose RGBA differs from `base`."""
    pb, po = base.pixels, output.pixels
    changed = 0
    for i, mv in enumerate(lasso_mask):
        if mv != 0:
            continue
        off = i * 4
        if (
            pb[off] != po[off]
            or pb[off + 1] != po[off + 1]
            or pb[off + 2] != po[off + 2]
            or pb[off + 3] != po[off + 3]
        ):
            changed += 1
    return changed


def measure_bottle_banding_metrics(
    image: RgbaImage,
    mask: bytes,
    bbox: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Measure interior vertical-banding / dark-cleft smoothness across horizontal scanlines."""
    w, h = image.width, image.height
    px = image.pixels
    bx0 = max(0, int(bbox[0]))
    by0 = max(0, int(bbox[1]))
    bx1 = min(w, int(bbox[2]))
    by1 = min(h, int(bbox[3]))

    min_drops: list[float] = []
    mean_adj_grads: list[float] = []
    max_adj_grads: list[float] = []
    all_lumas: list[float] = []

    for y in range(by0, by1):
        row = y * w
        row_lumas: list[float] = []
        for x in range(bx0, bx1):
            idx = row + x
            if mask[idx] == 0:
                continue
            off = idx * 4
            if px[off + 3] == 0:
                continue
            luma = 0.299 * px[off] + 0.587 * px[off + 1] + 0.114 * px[off + 2]
            row_lumas.append(luma)
            all_lumas.append(luma)

        if len(row_lumas) < 3:
            continue

        row_mean = sum(row_lumas) / float(len(row_lumas))
        row_min = min(row_lumas)
        min_drops.append(row_mean - row_min)
        adj_diffs = [abs(row_lumas[i + 1] - row_lumas[i]) for i in range(len(row_lumas) - 1)]
        mean_adj_grads.append(sum(adj_diffs) / float(len(adj_diffs)))
        max_adj_grads.append(max(adj_diffs))

    if not all_lumas or not min_drops:
        return {
            "scanline_count": 0,
            "mean_min_luma_drop": 0.0,
            "max_min_luma_drop": 0.0,
            "mean_adjacent_luma_grad": 0.0,
            "max_adjacent_luma_grad": 0.0,
            "min_interior_luma": 0.0,
            "luma_std": 0.0,
        }

    mean_all = sum(all_lumas) / float(len(all_lumas))
    var_all = sum((v - mean_all) ** 2 for v in all_lumas) / float(len(all_lumas))
    return {
        "scanline_count": len(min_drops),
        "mean_min_luma_drop": round(sum(min_drops) / float(len(min_drops)), 3),
        "max_min_luma_drop": round(max(min_drops), 3),
        "mean_adjacent_luma_grad": round(sum(mean_adj_grads) / float(len(mean_adj_grads)), 3),
        "max_adjacent_luma_grad": round(max(max_adj_grads), 3),
        "min_interior_luma": round(min(all_lumas), 3),
        "luma_std": round(math.sqrt(var_all), 3),
    }


def _crop_rgba(img: RgbaImage, crop_box: tuple[int, int, int, int]) -> RgbaImage:
    cx0, cy0, cx1, cy1 = crop_box
    cw = cx1 - cx0
    ch = cy1 - cy0
    src = img.pixels
    sw = img.width
    out = bytearray(cw * ch * 4)
    row_bytes = cw * 4
    for dy in range(ch):
        src_off = ((cy0 + dy) * sw + cx0) * 4
        dst_off = dy * row_bytes
        out[dst_off : dst_off + row_bytes] = src[src_off : src_off + row_bytes]
    return RgbaImage(width=cw, height=ch, pixels=bytes(out))


def _crop_mask(mask: bytes, width: int, crop_box: tuple[int, int, int, int]) -> bytes:
    cx0, cy0, cx1, cy1 = crop_box
    cw = cx1 - cx0
    ch = cy1 - cy0
    out = bytearray(cw * ch)
    for dy in range(ch):
        src_off = (cy0 + dy) * width + cx0
        dst_off = dy * cw
        out[dst_off : dst_off + cw] = mask[src_off : src_off + cw]
    return bytes(out)


def _clip_bbox_to_crop(
    bbox: tuple[int, int, int, int],
    crop_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int] | None:
    cx0, cy0, cx1, cy1 = crop_box
    ix0 = max(bbox[0], cx0)
    iy0 = max(bbox[1], cy0)
    ix1 = min(bbox[2], cx1)
    iy1 = min(bbox[3], cy1)
    if ix1 <= ix0 or iy1 <= iy0:
        return None
    return (ix0 - cx0, iy0 - cy0, ix1 - cx0, iy1 - cy0)


def _paste_rgba_crop_with_mask(
    base: RgbaImage,
    crop_out: RgbaImage,
    crop_box: tuple[int, int, int, int],
    full_lasso_mask: bytes,
) -> RgbaImage:
    """Paste `crop_out` back into `base` strictly where `full_lasso_mask > 0` with zero alpha drift."""
    return composite_roi_patch_into_canvas(base, crop_out, crop_box, full_lasso_mask)


# ---------------------------------------------------------------------------
# Pure-Python Contact Sheet Renderer
# ---------------------------------------------------------------------------


def _draw_text_rgba(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    text: str,
    color: tuple[int, int, int] = (240, 244, 248),
) -> None:
    cursor_x = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            py = y0 + gy
            if not (0 <= py < height):
                continue
            for gx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                px = cursor_x + gx
                if 0 <= px < width:
                    off = (py * width + px) * 4
                    buf[off] = color[0]
                    buf[off + 1] = color[1]
                    buf[off + 2] = color[2]
                    buf[off + 3] = 255
        cursor_x += 6


def build_contact_sheet(
    panels: Sequence[tuple[str, RgbaImage]],
    *,
    tile_size: int = 160,
    cols: int = 4,
    pad: int = 10,
    header_h: int = 22,
) -> RgbaImage:
    """Assemble labeled RGBA panels into a deterministic checkerboard-backed contact sheet."""
    count = len(panels)
    cols = max(1, min(cols, count))
    rows = (count + cols - 1) // cols
    sheet_w = pad + cols * (tile_size + pad)
    sheet_h = pad + rows * (header_h + tile_size + pad)
    out = bytearray(sheet_w * sheet_h * 4)

    # Fill dark slate canvas background
    for i in range(0, len(out), 4):
        out[i] = 28
        out[i + 1] = 32
        out[i + 2] = 40
        out[i + 3] = 255

    for idx, (label, img) in enumerate(panels):
        r_idx = idx // cols
        c_idx = idx % cols
        tx0 = pad + c_idx * (tile_size + pad)
        ty0 = pad + r_idx * (header_h + tile_size + pad)
        _draw_text_rgba(out, sheet_w, sheet_h, tx0 + 2, ty0 + 6, label[: max(1, tile_size // 6)])

        img_y0 = ty0 + header_h
        src = img.pixels
        sw, sh = img.width, img.height
        for dy in range(tile_size):
            sy = min(sh - 1, (dy * sh) // tile_size)
            dst_y = img_y0 + dy
            for dx in range(tile_size):
                sx = min(sw - 1, (dx * sw) // tile_size)
                soff = (sy * sw + sx) * 4
                sr, sg, sb, sa = src[soff], src[soff + 1], src[soff + 2], src[soff + 3]
                # Light neutral checkerboard behind transparent pixels
                bg = 232 if ((dx // 8 + dy // 8) % 2 == 0) else 208
                if sa == 255:
                    rr, rg, rb = sr, sg, sb
                elif sa == 0:
                    rr, rg, rb = bg, bg, bg
                else:
                    inv = 255 - sa
                    rr = (sr * sa + bg * inv + 127) // 255
                    rg = (sg * sa + bg * inv + 127) // 255
                    rb = (sb * sa + bg * inv + 127) // 255
                doff = (dst_y * sheet_w + (tx0 + dx)) * 4
                out[doff] = rr
                out[doff + 1] = rg
                out[doff + 2] = rb
                out[doff + 3] = 255

    return RgbaImage(width=sheet_w, height=sheet_h, pixels=bytes(out))


# ---------------------------------------------------------------------------
# Issue #156 Mac-Codex Lasso Context & Strength Sweep
# ---------------------------------------------------------------------------


def _run_lasso_context_sweep(
    *,
    runner: SceneCohesionBackend,
    fixture: ApothecaryFixture,
    base_scene: RgbaImage,
    plan_sweep: SceneCohesionPlan,
    seed: int,
    steps: int,
    guidance_scale: float,
    lighting_prior_strength: float,
    mode: str,
    save_png_fn: Any,
) -> dict[str, Any]:
    """Compare full-bottle finish vs cropped lasso finish across context margins & strengths."""
    w, h = fixture.size, fixture.size
    lasso_mask = fixture.lasso_bottle_tall_mask
    bottle_bbox = fixture.bboxes[BOTTLE_TALL_ID]
    bottle_mask = fixture.masks[BOTTLE_TALL_ID]
    lasso_seed_image = composite_rgba_with_mask(base_scene, fixture.image, lasso_mask)
    sweep_steps = max(steps, 12 if mode == "finish" else steps)

    margins = DEFAULT_LASSO_SWEEP_MARGINS_PX
    strengths = DEFAULT_LASSO_SWEEP_STRENGTHS
    base_margin = DEFAULT_LASSO_SWEEP_BASELINE_MARGIN_PX
    base_strength = DEFAULT_LASSO_SWEEP_BASELINE_STRENGTH

    # 1. Full-bottle finish baselines at each strength (full canvas, sketch/prompt/seed fixed)
    full_conditions: list[dict[str, Any]] = []
    full_by_strength: dict[float, RgbaImage] = {}
    for s_val in strengths:
        res_full = runner.render_scene(
            fixture.image,
            fixture.masks,
            fixture.bboxes,
            plan_sweep,
            seed=seed,
            steps=sweep_steps,
            strength=s_val,
            guidance_scale=guidance_scale,
            mode="finish",
            global_reference=None,
            lighting_prior_strength=lighting_prior_strength,
        )
        full_by_strength[s_val] = res_full.image
        s_tag = f"{int(round(s_val * 100)):03d}"
        cond_id = f"full_s{s_tag}"
        art = save_png_fn(f"lasso_sweep_{cond_id}_png", f"sweep_{cond_id}.png", res_full.image)
        alpha_inv = check_alpha_and_bg_invariants(fixture.image, res_full.image)
        full_conditions.append(
            {
                "condition_id": cond_id,
                "kind": "full_bottle_finish",
                "strength": s_val,
                "context_margin_px": None,
                "output_png": art["path"],
                "output_sha256": art["sha256"],
                "wall_ms": res_full.wall_ms,
                "gpu_ms": res_full.gpu_ms,
                **alpha_inv,
                "banding_metrics": measure_bottle_banding_metrics(
                    res_full.image, bottle_mask, bottle_bbox
                ),
                "object_metrics": measure_object_lighting_metrics(
                    res_full.image, bottle_mask, bottle_bbox
                ),
            }
        )

    # 2. One-factor-at-a-time cropped lasso matrix:
    #    - Sweep context margin (0, 16, 32, 48) at baseline strength 0.55
    #    - Sweep generation strength (0.45, 0.55, 0.65) at baseline margin 32
    ofat_matrix: list[tuple[str, int, float]] = [
        ("margin", m_px, base_strength) for m_px in margins
    ]
    for s_val in strengths:
        if abs(s_val - base_strength) > 1e-6:
            ofat_matrix.append(("strength", base_margin, s_val))

    bx0, by0, bx1, by1 = bottle_bbox
    cropped_conditions: list[dict[str, Any]] = []
    cropped_images: dict[tuple[int, float], RgbaImage] = {}
    max_outside_changed = 0

    for axis, m_px, s_val in ofat_matrix:
        crop_box = (
            max(0, bx0 - m_px),
            max(0, by0 - m_px),
            min(w, bx1 + m_px),
            min(h, by1 + m_px),
        )
        cw = crop_box[2] - crop_box[0]
        ch = crop_box[3] - crop_box[1]
        crop_seed = _crop_rgba(lasso_seed_image, crop_box)
        crop_preserve = _crop_rgba(base_scene, crop_box)
        crop_lasso = _crop_mask(lasso_mask, w, crop_box)
        crop_masks: dict[str, bytes] = {}
        crop_bboxes: dict[str, tuple[int, int, int, int]] = {}
        for oid, omask in fixture.masks.items():
            cbox = _clip_bbox_to_crop(fixture.bboxes[oid], crop_box)
            if cbox is None:
                continue
            cmask = _crop_mask(omask, w, crop_box)
            if any(cmask):
                crop_masks[oid] = cmask
                crop_bboxes[oid] = cbox

        upscaled_roi = upscale_roi_patch_for_sdxl(
            crop_seed,
            crop_masks=crop_masks,
            crop_bboxes=crop_bboxes,
            region_mask_weights=crop_lasso,
            preserve_outside_image=crop_preserve,
        )
        roi_plan = upscaled_roi.plan

        res_crop = runner.render_scene(
            upscaled_roi.image,
            upscaled_roi.masks,
            upscaled_roi.bboxes,
            plan_sweep,
            seed=seed,
            steps=sweep_steps,
            strength=s_val,
            guidance_scale=guidance_scale,
            mode="finish",
            global_reference=None,
            region_mask_weights=upscaled_roi.region_mask_weights,
            preserve_outside_image=upscaled_roi.preserve_outside_image,
            lighting_prior_strength=lighting_prior_strength,
        )
        downsampled_crop = downsample_roi_patch_from_sdxl(res_crop.image, roi_plan)
        full_out = composite_roi_patch_into_canvas(
            base_scene, downsampled_crop, crop_box, lasso_mask
        )
        cropped_images[(m_px, s_val)] = full_out

        outside_changed = count_changed_outside_mask(base_scene, full_out, lasso_mask)
        max_outside_changed = max(max_outside_changed, outside_changed)
        alpha_inv = check_alpha_and_bg_invariants(base_scene, full_out)
        vs_full_l1, vs_full_px = compute_region_l1_rgba(
            full_by_strength[s_val], full_out, bottle_mask
        )

        s_tag = f"{int(round(s_val * 100)):03d}"
        cond_id = f"crop_m{m_px}_s{s_tag}"
        art = save_png_fn(f"lasso_sweep_{cond_id}_png", f"sweep_{cond_id}.png", full_out)
        cropped_conditions.append(
            {
                "condition_id": cond_id,
                "kind": "cropped_lasso_finish",
                "sweep_axis": (
                    "margin+strength_baseline"
                    if (m_px == base_margin and abs(s_val - base_strength) <= 1e-6)
                    else axis
                ),
                "context_margin_px": m_px,
                "strength": s_val,
                "crop_box": list(crop_box),
                "crop_size": [cw, ch],
                "upscaled_content_size": [roi_plan.upscaled_w, roi_plan.upscaled_h],
                "sdxl_input_size": [roi_plan.sdxl_w, roi_plan.sdxl_h],
                "roi_upscale_factor": round(roi_plan.scale_x, 4),
                "roi_upscale_plan": roi_plan.to_dict(),
                "output_png": art["path"],
                "output_sha256": art["sha256"],
                "outside_lasso_changed_pixels": outside_changed,
                "vs_full_bottle_inside_l1": vs_full_l1,
                "vs_full_bottle_inside_changed_pixels": vs_full_px,
                "wall_ms": res_crop.wall_ms,
                "gpu_ms": res_crop.gpu_ms,
                **alpha_inv,
                "banding_metrics": measure_bottle_banding_metrics(
                    full_out, bottle_mask, bottle_bbox
                ),
                "object_metrics": measure_object_lighting_metrics(
                    full_out, bottle_mask, bottle_bbox
                ),
            }
        )

    # 3. Side-by-side zoomed contact sheet around the tall bottle for visual stripe inspection
    inspect_pad = max(margins)
    inspect_box = (
        max(0, bx0 - inspect_pad),
        max(0, by0 - inspect_pad),
        min(w, bx1 + inspect_pad),
        min(h, by1 + inspect_pad),
    )
    sheet_panels: list[tuple[str, RgbaImage]] = [
        ("BASE SCENE", _crop_rgba(base_scene, inspect_box)),
    ]
    for s_val in strengths:
        sheet_panels.append(
            (f"FULL S:{s_val:.2f}", _crop_rgba(full_by_strength[s_val], inspect_box))
        )
    for m_px in margins:
        sheet_panels.append(
            (
                f"CROP M:{m_px} S:{base_strength:.2f}",
                _crop_rgba(cropped_images[(m_px, base_strength)], inspect_box),
            )
        )
    for s_val in strengths:
        if abs(s_val - base_strength) > 1e-6:
            sheet_panels.append(
                (
                    f"CROP M:{base_margin} S:{s_val:.2f}",
                    _crop_rgba(cropped_images[(base_margin, s_val)], inspect_box),
                )
            )

    sweep_sheet = build_contact_sheet(
        sheet_panels,
        tile_size=min(224, max(128, w // 2)),
        cols=5,
    )
    sheet_art = save_png_fn(
        "lasso_context_sweep_sheet_png",
        "lasso_context_sweep_sheet.png",
        sweep_sheet,
    )

    return {
        "enabled": True,
        "target_object_id": BOTTLE_TALL_ID,
        "fixed_conditions": {
            "prompt": WARM_LEFT_GLOBAL_PROMPT,
            "compiled_prompt": plan_sweep.global_compiled_prompt,
            "seed": seed,
            "steps": sweep_steps,
            "guidance_scale": guidance_scale,
            "lighting_prior_strength": lighting_prior_strength,
            "baseline_margin_px": base_margin,
            "baseline_strength": base_strength,
        },
        "context_margins_px": list(margins),
        "strengths": list(strengths),
        "inspection_crop_box": list(inspect_box),
        "contact_sheet_png": sheet_art,
        "all_cropped_outside_lasso_zero": bool(max_outside_changed == 0),
        "max_outside_lasso_changed_pixels": max_outside_changed,
        "all_cropped_sdxl_friendly": all(
            c["sdxl_input_size"][0] >= SDXL_ROI_MIN_SIDE
            and c["sdxl_input_size"][1] >= SDXL_ROI_MIN_SIDE
            and c["sdxl_input_size"][0] % SDXL_ROI_MULTIPLE == 0
            and c["sdxl_input_size"][1] % SDXL_ROI_MULTIPLE == 0
            for c in cropped_conditions
        ),
        "full_bottle_conditions": full_conditions,
        "cropped_lasso_conditions": cropped_conditions,
    }


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


def run_scene_lighting_cohesion_comparison(
    *,
    backend: str = "stub",
    device: str = "cpu",
    dtype: str = "bf16",
    model_id: str = DEFAULT_MODEL_ID,
    model_revision: str | None = None,
    local_files_only: bool = False,
    size: int = 256,
    seed: int = 42,
    steps: int = 8,
    strength: float = 0.55,
    guidance_scale: float = 5.0,
    lighting_prior_strength: float = DEFAULT_LIGHTING_PRIOR_STRENGTH,
    mode: str = "preview",
    lasso_context_sweep: bool = False,
    output_dir: str | Path | None = None,
    command_line: str = "",
    backend_instance: SceneCohesionBackend | None = None,
) -> dict[str, Any]:
    """Run all Issue #156 scenarios and write `manifest.json`, `summary.md`, and PNG artifacts."""
    if size < 64 or size > 2048:
        raise ValueError(f"size must be in [64, 2048], got {size}")
    if steps < 1 or steps > 100:
        raise ValueError(f"steps must be in [1, 100], got {steps}")
    if not (0.05 <= strength <= 1.0):
        raise ValueError(f"strength must be in [0.05, 1.0], got {strength}")
    if not (0.0 <= lighting_prior_strength <= 1.0):
        raise ValueError(
            f"lighting_prior_strength must be in [0.0, 1.0], got {lighting_prior_strength}"
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        Path(output_dir)
        if output_dir
        else Path("experiments/runs") / f"issue156-scene-cohesion-{ts}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    runner: SceneCohesionBackend
    if backend_instance is not None:
        runner = backend_instance
    elif backend == "stub":
        runner = StubSceneCohesionBackend()
    elif backend == "diffusers":
        runner = DiffusersSceneCohesionBackend(
            model_id=model_id,
            requested_revision=model_revision,
            dtype=dtype,
            device=device,
            local_files_only=local_files_only,
        )
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'stub' or 'diffusers'")

    runner.load()

    fixture = render_apothecary_fixture(size=size)
    objs_clear = build_default_apothecary_objects(bottle_tall_frosted=False)
    objs_frosted = build_default_apothecary_objects(bottle_tall_frosted=True)

    artifacts: dict[str, dict[str, Any]] = {}

    def _save_png(artifact_key: str, filename: str, img: RgbaImage) -> dict[str, Any]:
        png_bytes = img.to_png_bytes()
        (out_dir / filename).write_bytes(png_bytes)
        entry = {
            "path": filename,
            "sha256": hashlib.sha256(png_bytes).hexdigest(),
            "width": img.width,
            "height": img.height,
        }
        artifacts[artifact_key] = entry
        return entry

    _save_png("input_fixture_png", "input_apothecary_sketch.png", fixture.image)
    _save_png("reference_a_png", "input_global_reference_a.png", fixture.reference_a.image)
    _save_png("reference_b_png", "input_global_reference_b.png", fixture.reference_b.image)

    # Build cohesion plans for all Issue #156 scenarios
    plan_warm_left = build_scene_cohesion_plan(
        WARM_LEFT_GLOBAL_PROMPT,
        objs_clear,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        global_reference=None,
    )
    plan_cool_right = build_scene_cohesion_plan(
        COOL_RIGHT_GLOBAL_PROMPT,
        objs_clear,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        global_reference=None,
    )
    plan_frosted = build_scene_cohesion_plan(
        WARM_LEFT_GLOBAL_PROMPT,
        objs_frosted,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        global_reference=None,
    )
    plan_ref_a = build_scene_cohesion_plan(
        WARM_LEFT_GLOBAL_PROMPT,
        objs_clear,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        global_reference=fixture.reference_a,
    )
    plan_ref_b = build_scene_cohesion_plan(
        WARM_LEFT_GLOBAL_PROMPT,
        objs_clear,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        global_reference=fixture.reference_b,
    )
    plan_ref_cleared = build_scene_cohesion_plan(
        WARM_LEFT_GLOBAL_PROMPT,
        objs_clear,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        global_reference=None,
    )

    # Execute scenarios sequentially on the SAME resident backend instance
    res_warm_left = runner.render_scene(
        fixture.image,
        fixture.masks,
        fixture.bboxes,
        plan_warm_left,
        seed=seed,
        steps=steps,
        strength=strength,
        guidance_scale=guidance_scale,
        mode=mode,
        global_reference=None,
        lighting_prior_strength=lighting_prior_strength,
    )
    res_cool_right = runner.render_scene(
        fixture.image,
        fixture.masks,
        fixture.bboxes,
        plan_cool_right,
        seed=seed,
        steps=steps,
        strength=strength,
        guidance_scale=guidance_scale,
        mode=mode,
        global_reference=None,
        lighting_prior_strength=lighting_prior_strength,
    )
    res_frosted = runner.render_scene(
        fixture.image,
        fixture.masks,
        fixture.bboxes,
        plan_frosted,
        seed=seed,
        steps=steps,
        strength=strength,
        guidance_scale=guidance_scale,
        mode=mode,
        global_reference=None,
        lighting_prior_strength=lighting_prior_strength,
    )
    # Composite clean unshaded sketch inside the lasso mask over `res_warm_left.image`
    # so `LASSO B2` never double-amplifies glossy clear-glass contrast while preserving
    # `res_warm_left.image` with strictly 0 changed pixels outside `lasso_bottle_tall_mask`.
    lasso_seed_image = composite_rgba_with_mask(
        res_warm_left.image,
        fixture.image,
        fixture.lasso_bottle_tall_mask,
    )
    res_frosted_lasso = runner.render_scene(
        lasso_seed_image,
        fixture.masks,
        fixture.bboxes,
        plan_frosted,
        seed=seed,
        steps=max(steps, 12 if mode == "finish" else steps),
        strength=strength,
        guidance_scale=guidance_scale,
        mode="finish",
        global_reference=None,
        region_mask_weights=fixture.lasso_bottle_tall_mask,
        preserve_outside_image=res_warm_left.image,
        lighting_prior_strength=lighting_prior_strength,
    )
    # Scenario (d): Global Style Reference A -> replaced with B -> cleared (no residual leak!)
    res_ref_a = runner.render_scene(
        fixture.image,
        fixture.masks,
        fixture.bboxes,
        plan_ref_a,
        seed=seed,
        steps=steps,
        strength=strength,
        guidance_scale=guidance_scale,
        mode=mode,
        global_reference=fixture.reference_a,
        lighting_prior_strength=lighting_prior_strength,
    )
    res_ref_b = runner.render_scene(
        fixture.image,
        fixture.masks,
        fixture.bboxes,
        plan_ref_b,
        seed=seed,
        steps=steps,
        strength=strength,
        guidance_scale=guidance_scale,
        mode=mode,
        global_reference=fixture.reference_b,
        lighting_prior_strength=lighting_prior_strength,
    )
    res_ref_cleared = runner.render_scene(
        fixture.image,
        fixture.masks,
        fixture.bboxes,
        plan_ref_cleared,
        seed=seed,
        steps=steps,
        strength=strength,
        guidance_scale=guidance_scale,
        mode=mode,
        global_reference=None,
        lighting_prior_strength=lighting_prior_strength,
    )

    scenario_items: tuple[tuple[str, str, str, RenderPassResult, SceneCohesionPlan, RgbaImage], ...] = (
        ("warm_left_no_ref", "WARM LEFT", "out_warm_left_no_ref.png", res_warm_left, plan_warm_left, fixture.image),
        ("cool_right_no_ref", "COOL RIGHT", "out_cool_right_no_ref.png", res_cool_right, plan_cool_right, fixture.image),
        ("single_bottle_frosted", "FROSTED B2", "out_single_bottle_frosted.png", res_frosted, plan_frosted, fixture.image),
        ("single_bottle_frosted_lasso", "LASSO B2", "out_single_bottle_frosted_lasso.png", res_frosted_lasso, plan_frosted, res_warm_left.image),
        ("global_ref_a", "REF A", "out_global_ref_a.png", res_ref_a, plan_ref_a, fixture.image),
        ("global_ref_b", "REF B", "out_global_ref_b.png", res_ref_b, plan_ref_b, fixture.image),
        ("global_ref_cleared", "REF CLEARED", "out_global_ref_cleared.png", res_ref_cleared, plan_ref_cleared, fixture.image),
    )

    scenarios_manifest: dict[str, Any] = {}
    panels: list[tuple[str, RgbaImage]] = [("INPUT SKETCH", fixture.image)]
    vram_allocs: list[float] = []
    vram_resvs: list[float] = []

    for s_key, panel_label, fname, res, plan, ref_base in scenario_items:
        art = _save_png(f"{s_key}_png", fname, res.image)
        panels.append((panel_label, res.image))
        alpha_inv = check_alpha_and_bg_invariants(ref_base, res.image)
        obj_metrics = {
            oid: measure_object_lighting_metrics(res.image, fixture.masks[oid], fixture.bboxes[oid])
            for oid in (BOTTLE_ROUND_ID, BOTTLE_TALL_ID, WOOD_SHELF_ID)
        }
        if res.peak_vram_allocated_mb is not None:
            vram_allocs.append(res.peak_vram_allocated_mb)
        if res.peak_vram_reserved_mb is not None:
            vram_resvs.append(res.peak_vram_reserved_mb)
        scenarios_manifest[s_key] = {
            "output_png": art["path"],
            "output_sha256": art["sha256"],
            "wall_ms": res.wall_ms,
            "gpu_ms": res.gpu_ms,
            "timing_method": res.timing_method,
            "peak_vram_allocated_mb": res.peak_vram_allocated_mb,
            "peak_vram_reserved_mb": res.peak_vram_reserved_mb,
            "steps_executed": res.steps_executed,
            "ip_adapter_active": res.ip_adapter_active,
            "ip_adapter_cleaned_up": res.ip_adapter_cleaned_up,
            **alpha_inv,
            "object_metrics": obj_metrics,
            "scene_cohesion": plan.to_applied_settings(),
        }

    # Build side-by-side contact sheet and register in artifacts
    sheet = build_contact_sheet(
        panels,
        tile_size=min(192, max(96, size // 2)),
        cols=4,
    )
    _save_png("contact_sheet_png", "contact_sheet_scene_cohesion.png", sheet)

    # -----------------------------------------------------------------------
    # Controlled pairwise comparisons across all 4 Issue #156 requirements
    # -----------------------------------------------------------------------
    m_warm = scenarios_manifest["warm_left_no_ref"]["object_metrics"]
    m_cool = scenarios_manifest["cool_right_no_ref"]["object_metrics"]
    m_frost = scenarios_manifest["single_bottle_frosted"]["object_metrics"]
    m_lasso = scenarios_manifest["single_bottle_frosted_lasso"]["object_metrics"]

    # (a) & (b): Directional lighting reversal & warmth shift + base-hue & placement preservation
    directional_shift: dict[str, Any] = {}
    base_colors = {
        BOTTLE_ROUND_ID: BOTTLE_ROUND_RGB,
        BOTTLE_TALL_ID: BOTTLE_TALL_RGB,
        WOOD_SHELF_ID: WOOD_SHELF_RGB,
    }
    for oid in (BOTTLE_ROUND_ID, BOTTLE_TALL_ID, WOOD_SHELF_ID):
        warm_lr = m_warm[oid]["left_minus_right_luma"]
        cool_lr = m_cool[oid]["left_minus_right_luma"]
        warm_t = m_warm[oid]["mean_warmth_r_minus_b"]
        cool_t = m_cool[oid]["mean_warmth_r_minus_b"]
        # Base hue fidelity: distance to own painted base RGB vs closest sibling RGB
        own_rgb = base_colors[oid]
        other_rgbs = [rgb for k, rgb in base_colors.items() if k != oid]
        warm_dist_own = _rgb_distance(m_warm[oid]["mean_rgb"], own_rgb)
        warm_dist_other = min(_rgb_distance(m_warm[oid]["mean_rgb"], o) for o in other_rgbs)
        cool_dist_own = _rgb_distance(m_cool[oid]["mean_rgb"], own_rgb)
        cool_dist_other = min(_rgb_distance(m_cool[oid]["mean_rgb"], o) for o in other_rgbs)
        directional_shift[oid] = {
            "warm_left_minus_right_luma": warm_lr,
            "cool_left_minus_right_luma": cool_lr,
            "direction_reversed": bool(warm_lr > 0.0 and cool_lr < 0.0),
            "warm_mean_r_minus_b": warm_t,
            "cool_mean_r_minus_b": cool_t,
            "warmth_shift_delta": round(warm_t - cool_t, 3),
            "temperature_shifted_cooler": bool(warm_t > cool_t),
            "centroid_drift_px": _euclid_2d(m_warm[oid]["centroid"], m_cool[oid]["centroid"]),
            "warm_base_hue_preserved": bool(warm_dist_own < warm_dist_other),
            "cool_base_hue_preserved": bool(cool_dist_own < cool_dist_other),
        }

    # (a) Material differentiation: clear glass bottles vs wooden shelf specular contrast
    glass_vs_wood_differentiation = {
        "bottle_round_specular_peak_ratio": m_warm[BOTTLE_ROUND_ID]["specular_peak_ratio"],
        "bottle_tall_specular_peak_ratio": m_warm[BOTTLE_TALL_ID]["specular_peak_ratio"],
        "wood_shelf_specular_peak_ratio": m_warm[WOOD_SHELF_ID]["specular_peak_ratio"],
        "bottle_round_p98_minus_p50": m_warm[BOTTLE_ROUND_ID]["p98_minus_p50_luma"],
        "bottle_tall_p98_minus_p50": m_warm[BOTTLE_TALL_ID]["p98_minus_p50_luma"],
        "wood_shelf_p98_minus_p50": m_warm[WOOD_SHELF_ID]["p98_minus_p50_luma"],
        "both_glass_more_specular_than_wood": bool(
            m_warm[BOTTLE_ROUND_ID]["p98_minus_p50_luma"] > m_warm[WOOD_SHELF_ID]["p98_minus_p50_luma"]
            and m_warm[BOTTLE_TALL_ID]["p98_minus_p50_luma"] > m_warm[WOOD_SHELF_ID]["p98_minus_p50_luma"]
        ),
    }

    # (c) Frosted override isolation + lasso finish 0-px outside invariance
    frosted_b2_l1, frosted_b2_px = compute_region_l1_rgba(
        res_warm_left.image, res_frosted.image, fixture.masks[BOTTLE_TALL_ID]
    )
    frosted_b1_l1, frosted_b1_px = compute_region_l1_rgba(
        res_warm_left.image, res_frosted.image, fixture.masks[BOTTLE_ROUND_ID]
    )
    frosted_shelf_l1, frosted_shelf_px = compute_region_l1_rgba(
        res_warm_left.image, res_frosted.image, fixture.masks[WOOD_SHELF_ID]
    )
    outside_lasso_changed = count_changed_outside_mask(
        res_warm_left.image, res_frosted_lasso.image, fixture.lasso_bottle_tall_mask
    )
    inside_lasso_l1, inside_lasso_changed = compute_region_l1_rgba(
        res_warm_left.image, res_frosted_lasso.image, fixture.masks[BOTTLE_TALL_ID]
    )
    lasso_frosted_consistency_l1, lasso_frosted_consistency_changed = compute_region_l1_rgba(
        res_frosted.image, res_frosted_lasso.image, fixture.masks[BOTTLE_TALL_ID]
    )
    frosted_comparison = {
        "bottle_tall_frosted_vs_clear_l1": frosted_b2_l1,
        "bottle_tall_changed_pixels": frosted_b2_px,
        "bottle_round_untouched_l1": frosted_b1_l1,
        "bottle_round_changed_pixels": frosted_b1_px,
        "wood_shelf_untouched_l1": frosted_shelf_l1,
        "wood_shelf_changed_pixels": frosted_shelf_px,
        "bottle_tall_clear_p98_minus_p50": m_warm[BOTTLE_TALL_ID]["p98_minus_p50_luma"],
        "bottle_tall_frosted_p98_minus_p50": m_frost[BOTTLE_TALL_ID]["p98_minus_p50_luma"],
        "bottle_tall_lasso_p98_minus_p50": m_lasso[BOTTLE_TALL_ID]["p98_minus_p50_luma"],
        "frosted_more_diffused_than_clear": bool(
            m_frost[BOTTLE_TALL_ID]["p98_minus_p50_luma"] < m_warm[BOTTLE_TALL_ID]["p98_minus_p50_luma"]
        ),
        "shared_lighting_preserved": bool(
            plan_frosted.lighting.light_direction == plan_warm_left.lighting.light_direction
            and plan_frosted.lighting.light_temperature == plan_warm_left.lighting.light_temperature
        ),
        "lasso_finish_outside_changed_pixels": outside_lasso_changed,
        "lasso_finish_inside_bottle_tall_l1": inside_lasso_l1,
        "lasso_finish_inside_bottle_tall_changed_pixels": inside_lasso_changed,
        "lasso_frosted_consistency_l1": lasso_frosted_consistency_l1,
        "lasso_frosted_consistency_changed_pixels": lasso_frosted_consistency_changed,
        "lasso_frosted_no_contrast_blowout": bool(
            lasso_frosted_consistency_l1 <= LASSO_FROSTED_CONSISTENCY_MAX_L1
        ),
    }

    # (d) Global Style Reference A -> replaced with B -> cleared (zero residual & zero bg leak)
    ref_a_vs_base_l1, ref_a_vs_base_px = compute_region_l1_rgba(res_warm_left.image, res_ref_a.image)
    ref_b_vs_base_l1, ref_b_vs_base_px = compute_region_l1_rgba(res_warm_left.image, res_ref_b.image)
    ref_a_vs_b_l1, ref_a_vs_b_px = compute_region_l1_rgba(res_ref_a.image, res_ref_b.image)
    cleared_vs_base_l1, cleared_vs_base_px = compute_region_l1_rgba(res_warm_left.image, res_ref_cleared.image)
    global_ref_comparison = {
        "ref_a_vs_no_ref_l1": ref_a_vs_base_l1,
        "ref_a_vs_no_ref_changed_pixels": ref_a_vs_base_px,
        "ref_b_vs_no_ref_l1": ref_b_vs_base_l1,
        "ref_b_vs_no_ref_changed_pixels": ref_b_vs_base_px,
        "ref_a_vs_ref_b_l1": ref_a_vs_b_l1,
        "ref_a_vs_ref_b_changed_pixels": ref_a_vs_b_px,
        "cleared_vs_no_ref_l1": cleared_vs_base_l1,
        "cleared_vs_no_ref_changed_pixels": cleared_vs_base_px,
        "zero_residual_leak_after_clear": bool(cleared_vs_base_px == 0 and cleared_vs_base_l1 == 0.0),
        "ref_a_transparent_bg_changed_pixels": scenarios_manifest["global_ref_a"]["transparent_bg_changed_pixels"],
        "ref_b_transparent_bg_changed_pixels": scenarios_manifest["global_ref_b"]["transparent_bg_changed_pixels"],
        "cleared_transparent_bg_changed_pixels": scenarios_manifest["global_ref_cleared"]["transparent_bg_changed_pixels"],
        "ip_adapter_cleanup_verified": bool(runner.ip_adapter_cleanup_verified),
    }

    # Aggregate invariants
    all_plans = (
        plan_warm_left,
        plan_cool_right,
        plan_frosted,
        plan_ref_a,
        plan_ref_b,
        plan_ref_cleared,
    )
    invariants = {
        "all_prompts_within_clip_77_tokens": all(p.all_within_clip_budget for p in all_plans),
        "max_transparent_bg_changed_pixels": max(
            s["transparent_bg_changed_pixels"] for s in scenarios_manifest.values()
        ),
        "max_alpha_mismatched_pixels": max(
            s["alpha_mismatched_pixels"] for s in scenarios_manifest.values()
        ),
        "lasso_outside_changed_pixels": outside_lasso_changed,
        "lasso_frosted_consistency_l1": lasso_frosted_consistency_l1,
        "lasso_frosted_no_contrast_blowout": frosted_comparison["lasso_frosted_no_contrast_blowout"],
        "zero_residual_ref_leak_after_clear": global_ref_comparison["zero_residual_leak_after_clear"],
        "ip_adapter_cleanup_verified": bool(runner.ip_adapter_cleanup_verified),
        "all_objects_direction_reversed_warm_to_cool": all(
            d["direction_reversed"] for d in directional_shift.values()
        ),
        "all_objects_temperature_shifted_cooler": all(
            d["temperature_shifted_cooler"] for d in directional_shift.values()
        ),
        "all_objects_base_hue_preserved": all(
            d["warm_base_hue_preserved"] and d["cool_base_hue_preserved"]
            for d in directional_shift.values()
        ),
        "max_centroid_drift_px": max(d["centroid_drift_px"] for d in directional_shift.values()),
        "both_glass_more_specular_than_wood": glass_vs_wood_differentiation["both_glass_more_specular_than_wood"],
        "frosted_more_diffused_than_clear": frosted_comparison["frosted_more_diffused_than_clear"],
    }

    sweep_result: dict[str, Any] | None = None
    if lasso_context_sweep:
        sweep_result = _run_lasso_context_sweep(
            runner=runner,
            fixture=fixture,
            base_scene=res_warm_left.image,
            plan_sweep=plan_warm_left,
            seed=seed,
            steps=steps,
            guidance_scale=guidance_scale,
            lighting_prior_strength=lighting_prior_strength,
            mode=mode,
            save_png_fn=_save_png,
        )
        invariants["lasso_context_sweep_max_outside_changed_pixels"] = sweep_result[
            "max_outside_lasso_changed_pixels"
        ]
        invariants["lasso_context_sweep_all_zero_outside"] = sweep_result[
            "all_cropped_outside_lasso_zero"
        ]
        invariants["lasso_context_sweep_all_sdxl_friendly"] = sweep_result[
            "all_cropped_sdxl_friendly"
        ]

    execution_mode = "dry_run" if runner.backend_name == "stub" else "gpu_diffusers"
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#156 (parent #72)",
        "timestamp_utc": ts,
        "command_line": command_line,
        "execution_mode": execution_mode,
        "real_gpu_verified": bool(runner.real_gpu_verified),
        "backend": runner.backend_name,
        "device": runner.device,
        "dtype": dtype if runner.backend_name == "diffusers" else None,
        "model_id": model_id if runner.backend_name == "diffusers" else None,
        "model_revision": runner.model_revision,
        "auxiliary_model_revisions": runner.auxiliary_model_revisions,
        "gpu_device_name": runner.gpu_device_name,
        "gpu_policy_matched": runner.gpu_policy_matched,
        "peak_vram_allocated_mb": max(vram_allocs) if vram_allocs else None,
        "peak_vram_reserved_mb": max(vram_resvs) if vram_resvs else None,
        "canvas_size": {"width": fixture.size, "height": fixture.size},
        "seed": seed,
        "steps": steps,
        "strength": strength,
        "guidance_scale": guidance_scale,
        "lighting_prior_strength": lighting_prior_strength,
        "mode": mode,
        "clip_token_budget": CLIP_MAX_TOKENS,
        **_git_info(),
        "python_version": sys.version.split()[0],
        "artifacts": artifacts,
        "invariants": invariants,
        "comparisons": {
            "warm_left_vs_cool_right": directional_shift,
            "glass_vs_wood_differentiation": glass_vs_wood_differentiation,
            "single_bottle_frosted_and_lasso": frosted_comparison,
            "global_ref_replace_and_clear": global_ref_comparison,
        },
        "scenarios": scenarios_manifest,
    }
    if sweep_result is not None:
        manifest["lasso_context_sweep"] = sweep_result

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Render concise, reproducible summary.md
    disclaimer = (
        "> [!NOTE]\n"
        "> Executed in CPU stub dry-run mode (`real_gpu_verified=False`). "
        "Validates scene lighting parsing, cross-layer category cohesion, CLIP 77-token budgets, "
        "directional lighting physics, lasso invariance, and reference isolation without GPU.\n"
        if not manifest["real_gpu_verified"]
        else f"> [!IMPORTANT]\n> Executed on real GPU `{manifest['gpu_device_name']}` (`real_gpu_verified=True`).\n"
    )
    summary_lines = [
        "# Issue #156 Scene Lighting & Cross-Layer Category Cohesion Comparison",
        "",
        disclaimer,
        f"- **Execution Mode**: `{execution_mode}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{runner.backend_name}` on `{runner.gpu_device_name}` (`device={runner.device}`)",
        f"- **Model / Revision**: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- **Auxiliary Model Revisions**: `{json.dumps(manifest['auxiliary_model_revisions'], ensure_ascii=False)}`",
        f"- **Canvas / Seed / Steps**: `{fixture.size}x{fixture.size}`, `seed={seed}`, `steps={steps}`, `strength={strength}`, `lighting_prior_strength={lighting_prior_strength}`",
        f"- **Peak VRAM (MB)**: allocated=`{manifest['peak_vram_allocated_mb']}`, reserved=`{manifest['peak_vram_reserved_mb']}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (`dirty={manifest['git_dirty']}`)",
        f"- **Contact Sheet**: `{artifacts['contact_sheet_png']['path']}` (`sha256={artifacts['contact_sheet_png']['sha256'][:12]}...`)",
        "",
        "## Directional Lighting & Warmth Shift (`warm_left_no_ref` vs `cool_right_no_ref`)",
        "",
        "| Object | Warm L-R Luma | Cool L-R Luma | Reversed | Warm R-B | Cool R-B | Centroid Drift (px) | Hue Preserved |",
        "| --- | ---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for oid, rec in directional_shift.items():
        summary_lines.append(
            f"| `{oid}` | {rec['warm_left_minus_right_luma']:+.2f} | {rec['cool_left_minus_right_luma']:+.2f} | "
            f"`{rec['direction_reversed']}` | {rec['warm_mean_r_minus_b']:+.2f} | {rec['cool_mean_r_minus_b']:+.2f} | "
            f"{rec['centroid_drift_px']:.3f} | `{rec['warm_base_hue_preserved'] and rec['cool_base_hue_preserved']}` |"
        )
    summary_lines.extend(
        [
            "",
            "## Key Invariants",
            "",
            f"- All prompts within CLIP {CLIP_MAX_TOKENS}-token budget: `{invariants['all_prompts_within_clip_77_tokens']}`",
            f"- Transparent background changed pixels (max across all scenarios): `{invariants['max_transparent_bg_changed_pixels']}`",
            f"- Straight alpha mismatched pixels (max across all scenarios): `{invariants['max_alpha_mismatched_pixels']}`",
            f"- Frosted lasso finish outside-lasso changed pixels: `{invariants['lasso_outside_changed_pixels']}`",
            f"- Frosted lasso vs full frosted consistency inside Bottle #2 (L1): `{invariants['lasso_frosted_consistency_l1']:.4f}` (`no_contrast_blowout={invariants['lasso_frosted_no_contrast_blowout']}`)",
            f"- Global Reference A -> B -> Clear zero residual leak: `{invariants['zero_residual_ref_leak_after_clear']}`",
            f"- IP-Adapter try/finally cleanup verified: `{invariants['ip_adapter_cleanup_verified']}`",
            "",
        ]
    )
    if sweep_result is not None:
        summary_lines.extend(
            [
                "## Lasso Context & Strength Sweep (`--lasso-context-sweep`)",
                "",
                f"- **Contact Sheet**: `{sweep_result['contact_sheet_png']['path']}` (`sha256={sweep_result['contact_sheet_png']['sha256'][:12]}...`)",
                f"- **All Cropped Outside-Lasso == 0 px**: `{sweep_result['all_cropped_outside_lasso_zero']}` (`max={sweep_result['max_outside_lasso_changed_pixels']}`)",
                f"- **All Cropped ROI Upscaled to SDXL-Friendly >= {SDXL_ROI_MIN_SIDE}px (x{SDXL_ROI_MULTIPLE})**: `{sweep_result['all_cropped_sdxl_friendly']}`",
                "",
                "| Condition | Axis | Margin (px) | SDXL Input | Strength | Outside Diff (px) | Vs Full L1 | Mean Min-Luma Drop | Max Min-Luma Drop | Max Adj Grad |",
                "| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for rec in sweep_result["full_bottle_conditions"]:
            bm = rec["banding_metrics"]
            summary_lines.append(
                f"| `{rec['condition_id']}` | `full` | `-` | `{fixture.size}x{fixture.size}` | {rec['strength']:.2f} | `0` | `0.000` | "
                f"{bm['mean_min_luma_drop']:.2f} | {bm['max_min_luma_drop']:.2f} | {bm['max_adjacent_luma_grad']:.2f} |"
            )
        for rec in sweep_result["cropped_lasso_conditions"]:
            bm = rec["banding_metrics"]
            sdxl_sz = f"{rec['sdxl_input_size'][0]}x{rec['sdxl_input_size'][1]}"
            summary_lines.append(
                f"| `{rec['condition_id']}` | `{rec['sweep_axis']}` | {rec['context_margin_px']} | `{sdxl_sz}` | {rec['strength']:.2f} | "
                f"`{rec['outside_lasso_changed_pixels']}` | {rec['vs_full_bottle_inside_l1']:.3f} | "
                f"{bm['mean_min_luma_drop']:.2f} | {bm['max_min_luma_drop']:.2f} | {bm['max_adjacent_luma_grad']:.2f} |"
            )
        summary_lines.append("")

    (out_dir / "summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible Issue #156 controlled comparison CLI: Global Prompt scene lighting "
            "inference, cross-layer object-category cohesion, frosted override + lasso finish, "
            "and Global Style Reference replace/clear isolation."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run fast deterministic CPU stub verification (forces --backend stub --device cpu).",
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "diffusers"),
        default="stub",
        help="Inference backend: 'stub' (CPU) or 'diffusers' (CUDA A100/H100). Default: stub.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Execution device ('cpu' for stub, 'cuda' for diffusers). Default: cpu.",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Torch dtype for --backend diffusers. Default: bf16.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face SDXL model repo ID or local path. Default: {DEFAULT_MODEL_ID}.",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Optional Hugging Face model revision/branch/commit SHA.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Restrict Diffusers model loading strictly to local Hugging Face cache.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=256,
        help="Square canvas size in pixels (64..2048). Default: 256.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed shared across all scenarios. Default: 42.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=8,
        help="Diffusion step count per pass. Default: 8.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.55,
        help="Img2img denoise strength (0.05..1.0). Default: 0.55.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=5.0,
        help="Classifier-free guidance scale. Default: 5.0.",
    )
    parser.add_argument(
        "--lighting-prior-strength",
        type=float,
        default=DEFAULT_LIGHTING_PRIOR_STRENGTH,
        help=(
            "Strength (0.0..1.0) of the directional luminance + warmth sketch prior applied "
            "strictly inside object masks before img2img when lighting direction or temperature "
            f"is explicit (0.0 disables). Default: {DEFAULT_LIGHTING_PRIOR_STRENGTH}."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("preview", "finish"),
        default="preview",
        help="Base generation mode label. Default: preview.",
    )
    parser.add_argument(
        "--lasso-context-sweep",
        action="store_true",
        help=(
            "Run the Issue #156 full-bottle vs cropped-lasso one-factor-at-a-time "
            "context-margin & generation-strength sweep, writing lasso_context_sweep_sheet.png "
            "and banding metrics to manifest.json & summary.md."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for manifest.json, summary.md, and PNG artifacts.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    backend = "stub" if args.dry_run else args.backend
    device = "cpu" if args.dry_run else args.device

    if backend == "diffusers" and not str(device).startswith("cuda"):
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_type": "EnvironmentPolicyError",
                    "message": "--backend diffusers requires --device cuda on NVIDIA A100/H100.",
                }
            ),
            file=sys.stderr,
        )
        return EXIT_ENV_POLICY_ERROR

    cmd_str = " ".join(shlex.quote(a) for a in ([sys.argv[0], *(argv if argv is not None else sys.argv[1:])]))

    try:
        manifest = run_scene_lighting_cohesion_comparison(
            backend=backend,
            device=device,
            dtype=args.dtype,
            model_id=args.model_id,
            model_revision=args.model_revision,
            local_files_only=args.local_files_only,
            size=args.size,
            seed=args.seed,
            steps=args.steps,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            lighting_prior_strength=args.lighting_prior_strength,
            mode=args.mode,
            lasso_context_sweep=args.lasso_context_sweep,
            output_dir=args.output_dir,
            command_line=cmd_str,
        )
    except EnvironmentPolicyError as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_type": "EnvironmentPolicyError",
                    "message": str(exc),
                }
            ),
            file=sys.stderr,
        )
        return EXIT_ENV_POLICY_ERROR
    except ValueError as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_type": "ValidationError",
                    "message": str(exc),
                }
            ),
            file=sys.stderr,
        )
        return EXIT_VALIDATION_ERROR
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            ),
            file=sys.stderr,
        )
        return EXIT_RUNTIME_ERROR

    print(
        json.dumps(
            {
                "status": "ok",
                "execution_mode": manifest["execution_mode"],
                "real_gpu_verified": manifest["real_gpu_verified"],
                "backend": manifest["backend"],
                "device": manifest["device"],
                "model_revision": manifest["model_revision"],
                "auxiliary_model_revisions": manifest["auxiliary_model_revisions"],
                "artifacts_count": len(manifest["artifacts"]),
                "invariants": manifest["invariants"],
            },
            ensure_ascii=False,
        )
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
