#!/usr/bin/env python3
"""Reproducible 512x512 3-material Japanese prompt benchmark & pipeline audit (Issues #72/#73).

Reproduces the exact Issue #72/#73 scenario:
- 512x512 straight-alpha transparent RGBA layer with 3 strictly disjoint materials:
  1. `mat_wood`  (#8B5A2B): carved wooden body
  2. `mat_metal` (#B0B8C1): brushed metallic fitting
  3. `mat_lace`  (#FFD4D4): pale pink decorative lace band
- `global_prompt=""`, `negative_prompt=""`, no reference image, fixed seed (`seed=42`).
- Compares:
  1. `three_mat_jp_raw_floral_lace`: raw Japanese `"美しいふんわりしたレース。装飾感のある花柄がある。"`
  2. `three_mat_jp_translated_floral_lace`: same Japanese translated via `prompt_i18n`
  3. `three_mat_en_floral_lace`: hand-written English floral lace equivalent
  4. `three_mat_jp_translated_plain_cloth`: `"無地のピンクの布"` translated via `prompt_i18n`
  5. `three_mat_en_plain_cloth`: hand-written English plain pink cloth control
  6. `single_mat_jp_translated_floral_lace`: single-material (pink band only) floral lace
  7. `single_mat_jp_translated_plain_cloth`: single-material (pink band only) plain cloth

Evaluates both `preview` and `finish` modes (configurable via `--modes`), records
full `applied_settings` (`active_material_ids`, `material_prompts_applied`,
`regional_conditioning_strategy`), `prompt_i18n` translation mappings, per-region
floral-vs-plain contrast, interior wood/metal cross-bleed (`0` on interior),
high-frequency edge/texture energy inside the lace band, single-vs-3-material delta,
and writes side-by-side contact sheets (with 2x zoomed lace crops), `manifest.json`,
and `summary.md`.

Usage:
    # Zero-dependency CPU verification (pipeline & prompt_i18n audit, NOT GPU quality):
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/verify_jp_materials.py \
        --backend stub --output-dir experiments/runs/issue73-cpu-dryrun

    # Real NVIDIA A100/H100 quality & contrast comparison:
    .venv-gpu/bin/python experiments/verify_jp_materials.py \
        --backend diffusers --device cuda --dtype bf16 \
        --output-dir experiments/runs/issue73-a100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hf_revision import resolve_hf_commit_hash
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    InferenceEngineConfig,
    VALID_DTYPES,
    VALID_SILHOUETTE_MODES,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.presets import build_capabilities_from_presets, load_inference_presets
from server.inference.prompt_i18n import TranslatedPrompt, translate_prompt_to_english
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import parse_generate_request

# Exact Issue #72 / #73 reproduction prompts
JP_LACE_FLORAL_PROMPT = "美しいふんわりしたレース。装飾感のある花柄がある。"
JP_LACE_PLAIN_PROMPT = "無地のピンクの布"
JP_WOOD_PROMPT = "温かみのある木目。自然な色むらと繊維。"
JP_METAL_PROMPT = "光沢のある金属。周囲の映り込みと縁のハイライト。"

EN_LACE_FLORAL_PROMPT = (
    "exquisite delicate translucent pink lace fabric, soft airy ruffled trim, "
    "ornate decorative floral embroidery pattern, fine openwork thread weave"
)
EN_LACE_PLAIN_PROMPT = "plain solid unpatterned pink woven cloth fabric, smooth uniform surface"
EN_WOOD_PROMPT = "warm carved cedar wood grain, natural organic color variation, fine wood fibers"
EN_METAL_PROMPT = (
    "polished brushed silver metal fitting, crisp ambient metallic reflections, "
    "beveled specular rim highlights"
)

WOOD_HEX = "#8B5A2B"
METAL_HEX = "#B0B8C1"
LACE_HEX = "#FFD4D4"

# Minimal 5x7 bitmap font for zero-dependency contact sheet labels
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
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


@dataclass(frozen=True)
class ThreeMaterialIssue72Fixture:
    """Deterministic 512x512 (or custom-size) wood + metal + pink lace band fixture."""

    width: int
    height: int
    image_3mat: RgbaImage
    image_lace_only: RgbaImage
    wood_mask: bytes
    metal_mask: bytes
    lace_mask: bytes
    wood_bbox: tuple[int, int, int, int]
    metal_bbox: tuple[int, int, int, int]
    lace_bbox: tuple[int, int, int, int]


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    label: str
    single_material: bool
    wood_prompt_raw: str
    metal_prompt_raw: str
    lace_prompt_raw: str
    apply_i18n: bool


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def build_issue72_three_material_fixture(size: int = 512) -> ThreeMaterialIssue72Fixture:
    """Build the deterministic Issue #72/#73 wood + metal + #FFD4D4 pink lace band asset.

    Layout inside `(size, size)` transparent canvas (normalized transparent background):
    - Rounded asset silhouette from x in [12%, 88%], y in [14%, 86%]:
      - Upper/left panel (`y < 48%` and `x < 56%`, plus upper body): `mat_wood` (`#8B5A2B`)
      - Right/lower metal clasp & trim (`y < 48%` and `x >= 56%`, plus lower base `y >= 72%`): `mat_metal` (`#B0B8C1`)
      - Full-width horizontal pink decorative band (`48% <= y < 72%`): `mat_lace` (`#FFD4D4`)
    - All three material masks are strictly mutually disjoint (`wood & metal == 0`,
      `wood & lace == 0`, `metal & lace == 0`) and cover 100% of opaque/semi-opaque silhouette pixels.
    - Outer boundary has crisp 1.5px straight-alpha anti-aliasing (`1 <= A <= 254`).
    """
    if size < 64 or size > 4096:
        raise ValueError(f"size must be in [64, 4096], got {size}")

    w = h = size
    x0 = int(round(w * 0.12))
    x1 = int(round(w * 0.88))
    y0 = int(round(h * 0.14))
    y1 = int(round(h * 0.86))
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    half_w = (x1 - x0) * 0.5
    half_h = (y1 - y0) * 0.5
    corner_r = max(4.0, size * 0.06)

    split_x = int(round(w * 0.56))
    band_y0 = int(round(h * 0.48))
    band_y1 = int(round(h * 0.72))

    pixels_3 = bytearray(w * h * 4)
    pixels_lace = bytearray(w * h * 4)
    wood_mask = bytearray(w * h)
    metal_mask = bytearray(w * h)
    lace_mask = bytearray(w * h)

    wood_min_x, wood_min_y, wood_max_x, wood_max_y = w, h, -1, -1
    metal_min_x, metal_min_y, metal_max_x, metal_max_y = w, h, -1, -1
    lace_min_x, lace_min_y, lace_max_x, lace_max_y = w, h, -1, -1

    for y in range(h):
        dy = y + 0.5 - cy
        qy = abs(dy) - max(0.0, half_h - corner_r)
        for x in range(w):
            dx = x + 0.5 - cx
            qx = abs(dx) - max(0.0, half_w - corner_r)
            out_d = math.hypot(qx if qx > 0.0 else 0.0, qy if qy > 0.0 else 0.0)
            in_d = min(max(qx, qy), 0.0)
            sdf = out_d + in_d - corner_r

            if sdf >= 1.0:
                continue
            alpha = 255 if sdf <= -0.5 else _clamp8((1.0 - sdf) / 1.5 * 255.0)
            if alpha <= 0:
                continue

            px = y * w + x
            off = px * 4
            # Mild rough brush-like shading so the sketch matches a hand-painted flat-ish rough
            nx = (x - x0) / max(1.0, float(x1 - x0))
            ny = (y - y0) / max(1.0, float(y1 - y0))
            shade = 0.94 + 0.12 * (1.0 - abs(nx - 0.45))

            if band_y0 <= y < band_y1:
                # Pale pink band (#FFD4D4 = 255, 212, 212)
                r = _clamp8(255 * min(1.0, shade))
                g = _clamp8(212 * shade)
                b = _clamp8(212 * shade)
                lace_mask[px] = 255
                pixels_lace[off] = r
                pixels_lace[off + 1] = g
                pixels_lace[off + 2] = b
                pixels_lace[off + 3] = alpha
                if x < lace_min_x:
                    lace_min_x = x
                if y < lace_min_y:
                    lace_min_y = y
                if x > lace_max_x:
                    lace_max_x = x
                if y > lace_max_y:
                    lace_max_y = y
            elif y < band_y0 and x < split_x:
                # Warm wood (#8B5A2B = 139, 90, 43)
                grain = 1.0 + 0.03 * math.sin(ny * 28.0)
                r = _clamp8(139 * shade * grain)
                g = _clamp8(90 * shade * grain)
                b = _clamp8(43 * shade * grain)
                wood_mask[px] = 255
                if x < wood_min_x:
                    wood_min_x = x
                if y < wood_min_y:
                    wood_min_y = y
                if x > wood_max_x:
                    wood_max_x = x
                if y > wood_max_y:
                    wood_max_y = y
            else:
                # Brushed metal (#B0B8C1 = 176, 184, 193)
                sheen = 1.0 + 0.05 * math.cos((nx - 0.7) * 8.0)
                r = _clamp8(176 * shade * sheen)
                g = _clamp8(184 * shade * sheen)
                b = _clamp8(193 * shade * sheen)
                metal_mask[px] = 255
                if x < metal_min_x:
                    metal_min_x = x
                if y < metal_min_y:
                    metal_min_y = y
                if x > metal_max_x:
                    metal_max_x = x
                if y > metal_max_y:
                    metal_max_y = y

            pixels_3[off] = r
            pixels_3[off + 1] = g
            pixels_3[off + 2] = b
            pixels_3[off + 3] = alpha

    return ThreeMaterialIssue72Fixture(
        width=w,
        height=h,
        image_3mat=RgbaImage(width=w, height=h, pixels=bytes(pixels_3)),
        image_lace_only=RgbaImage(width=w, height=h, pixels=bytes(pixels_lace)),
        wood_mask=bytes(wood_mask),
        metal_mask=bytes(metal_mask),
        lace_mask=bytes(lace_mask),
        wood_bbox=(wood_min_x, wood_min_y, wood_max_x + 1, wood_max_y + 1),
        metal_bbox=(metal_min_x, metal_min_y, metal_max_x + 1, metal_max_y + 1),
        lace_bbox=(lace_min_x, lace_min_y, lace_max_x + 1, lace_max_y + 1),
    )


def build_default_conditions() -> tuple[ConditionSpec, ...]:
    """Return the 7 controlled Issue #73 comparison conditions."""
    return (
        ConditionSpec(
            name="three_mat_jp_raw_floral_lace",
            label="3MAT JP RAW LACE",
            single_material=False,
            wood_prompt_raw=JP_WOOD_PROMPT,
            metal_prompt_raw=JP_METAL_PROMPT,
            lace_prompt_raw=JP_LACE_FLORAL_PROMPT,
            apply_i18n=False,
        ),
        ConditionSpec(
            name="three_mat_jp_translated_floral_lace",
            label="3MAT JP I18N LACE",
            single_material=False,
            wood_prompt_raw=JP_WOOD_PROMPT,
            metal_prompt_raw=JP_METAL_PROMPT,
            lace_prompt_raw=JP_LACE_FLORAL_PROMPT,
            apply_i18n=True,
        ),
        ConditionSpec(
            name="three_mat_en_floral_lace",
            label="3MAT EN LACE",
            single_material=False,
            wood_prompt_raw=EN_WOOD_PROMPT,
            metal_prompt_raw=EN_METAL_PROMPT,
            lace_prompt_raw=EN_LACE_FLORAL_PROMPT,
            apply_i18n=False,
        ),
        ConditionSpec(
            name="three_mat_jp_translated_plain_cloth",
            label="3MAT JP I18N PLAIN",
            single_material=False,
            wood_prompt_raw=JP_WOOD_PROMPT,
            metal_prompt_raw=JP_METAL_PROMPT,
            lace_prompt_raw=JP_LACE_PLAIN_PROMPT,
            apply_i18n=True,
        ),
        ConditionSpec(
            name="three_mat_en_plain_cloth",
            label="3MAT EN PLAIN",
            single_material=False,
            wood_prompt_raw=EN_WOOD_PROMPT,
            metal_prompt_raw=EN_METAL_PROMPT,
            lace_prompt_raw=EN_LACE_PLAIN_PROMPT,
            apply_i18n=False,
        ),
        ConditionSpec(
            name="single_mat_jp_translated_floral_lace",
            label="1MAT JP I18N LACE",
            single_material=True,
            wood_prompt_raw="",
            metal_prompt_raw="",
            lace_prompt_raw=JP_LACE_FLORAL_PROMPT,
            apply_i18n=True,
        ),
        ConditionSpec(
            name="single_mat_jp_translated_plain_cloth",
            label="1MAT JP I18N PLAIN",
            single_material=True,
            wood_prompt_raw="",
            metal_prompt_raw="",
            lace_prompt_raw=JP_LACE_PLAIN_PROMPT,
            apply_i18n=True,
        ),
    )


def build_generate_payload(
    fixture: ThreeMaterialIssue72Fixture,
    condition: ConditionSpec,
    *,
    mode: str,
    seed: int,
    steps: int | None = None,
    strength: float | None = None,
    guidance_scale: float | None = None,
    request_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Build a canonical `/generate` payload matching Issue #72/#73 (blank global/neg/no ref)."""
    translations: dict[str, dict[str, Any]] = {}

    def _resolve(mat_id: str, raw_prompt: str) -> str:
        t: TranslatedPrompt = (
            translate_prompt_to_english(raw_prompt)
            if condition.apply_i18n
            else TranslatedPrompt(original=raw_prompt, english=raw_prompt, translated=False, matched_terms=())
        )
        translations[mat_id] = t.to_dict()
        return t.english

    lace_mask_b64 = mask_weights_to_rgba_image(
        fixture.width, fixture.height, fixture.lace_mask
    ).to_base64()

    materials: list[dict[str, Any]] = []
    if not condition.single_material:
        wood_mask_b64 = mask_weights_to_rgba_image(
            fixture.width, fixture.height, fixture.wood_mask
        ).to_base64()
        metal_mask_b64 = mask_weights_to_rgba_image(
            fixture.width, fixture.height, fixture.metal_mask
        ).to_base64()
        materials.append(
            {
                "id": "mat_wood",
                "name": "Wood",
                "prompt": _resolve("mat_wood", condition.wood_prompt_raw),
                "color": WOOD_HEX,
                "palette_colors": [WOOD_HEX],
                "opacity": 1.0,
                "mask_png_base64": wood_mask_b64,
            }
        )
        materials.append(
            {
                "id": "mat_metal",
                "name": "Metal",
                "prompt": _resolve("mat_metal", condition.metal_prompt_raw),
                "color": METAL_HEX,
                "palette_colors": [METAL_HEX],
                "opacity": 1.0,
                "mask_png_base64": metal_mask_b64,
            }
        )

    materials.append(
        {
            "id": "mat_lace",
            "name": "Lace",
            "prompt": _resolve("mat_lace", condition.lace_prompt_raw),
            "color": LACE_HEX,
            "palette_colors": [LACE_HEX],
            "opacity": 1.0,
            "mask_png_base64": lace_mask_b64,
        }
    )

    input_image = fixture.image_lace_only if condition.single_material else fixture.image_3mat
    settings: dict[str, Any] = {"seed": seed}
    if steps is not None:
        settings["steps"] = steps
    if strength is not None:
        settings["strength"] = strength
    if guidance_scale is not None:
        settings["guidance_scale"] = guidance_scale

    payload: dict[str, Any] = {
        "request_id": request_id or f"i73-{mode}-{condition.name}",
        "layer_id": "layer_01",
        "edit_revision": 37,
        "mode": mode,
        "image_png_base64": input_image.to_base64(),
        "global_prompt": "",
        "negative_prompt": "",
        "materials": materials,
        "region_mask_png_base64": None,
        "reference_image": None,
        "settings": settings,
    }
    return payload, translations


def _erode_mask_interior(mask: bytes, width: int, height: int, margin: int = 2) -> bytes:
    """Exclude pixels within `margin` px of mask boundary so seam feathering doesn't confound interior bleed."""
    if margin <= 0:
        return mask
    out = bytearray(width * height)
    for y in range(margin, height - margin):
        row_off = y * width
        for x in range(margin, width - margin):
            px = row_off + x
            if mask[px] == 0:
                continue
            inside = True
            for dy in range(-margin, margin + 1):
                r = (y + dy) * width
                for dx in range(-margin, margin + 1):
                    if mask[r + x + dx] == 0:
                        inside = False
                        break
                if not inside:
                    break
            if inside:
                out[px] = 255
    return bytes(out)


def compute_region_mean_l1_rgb(
    img_a: RgbaImage,
    img_b: RgbaImage,
    mask: bytes,
) -> tuple[float, int]:
    """Mean per-pixel RGB L1 diff between `img_a` and `img_b` inside `mask`."""
    pa = img_a.pixels
    pb = img_b.pixels
    total = 0
    count = 0
    for px, w in enumerate(mask):
        if w > 0:
            off = px * 4
            total += abs(pa[off] - pb[off]) + abs(pa[off + 1] - pb[off + 1]) + abs(pa[off + 2] - pb[off + 2])
            count += 1
    return (round(total / count, 4) if count > 0 else 0.0), count


def compute_region_edge_energy(img: RgbaImage, mask: bytes) -> float:
    """Mean local RGB gradient magnitude inside `mask` (proxy for fine weave / floral pattern detail)."""
    w, h = img.width, img.height
    p = img.pixels
    acc = 0.0
    count = 0
    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            px = row + x
            if mask[px] == 0 or mask[px + 1] == 0 or mask[px + w] == 0:
                continue
            o = px * 4
            ox = (px + 1) * 4
            oy = (px + w) * 4
            gx = abs(p[ox] - p[o]) + abs(p[ox + 1] - p[o + 1]) + abs(p[ox + 2] - p[o + 2])
            gy = abs(p[oy] - p[o]) + abs(p[oy + 1] - p[o + 1]) + abs(p[oy + 2] - p[o + 2])
            acc += (gx + gy) / 6.0
            count += 1
    return round(acc / count, 4) if count > 0 else 0.0


def verify_alpha_invariance(inp: RgbaImage, out: RgbaImage) -> dict[str, int]:
    """Verify exact straight-alpha preservation and zero transparent background bleed."""
    transparent_bg_changed = 0
    alpha_mismatched = 0
    pi = inp.pixels
    po = out.pixels
    for off in range(0, len(pi), 4):
        if po[off + 3] != pi[off + 3]:
            alpha_mismatched += 1
        if pi[off + 3] == 0 and po[off : off + 4] != b"\x00\x00\x00\x00":
            transparent_bg_changed += 1
    return {
        "transparent_bg_changed_pixels": transparent_bg_changed,
        "alpha_mismatched_pixels": alpha_mismatched,
    }


def render_mask_diagnostic_overlay(fixture: ThreeMaterialIssue72Fixture) -> RgbaImage:
    """Render visual semantic mask overlay (wood=amber, metal=cyan, lace=magenta) for inspection."""
    w, h = fixture.width, fixture.height
    out = bytearray(fixture.image_3mat.pixels)
    tints = (
        (fixture.wood_mask, (217, 119, 6)),
        (fixture.metal_mask, (14, 165, 233)),
        (fixture.lace_mask, (236, 72, 153)),
    )
    for mask, (tr, tg, tb) in tints:
        for px, mv in enumerate(mask):
            if mv > 0:
                off = px * 4
                out[off] = (out[off] + tr) // 2
                out[off + 1] = (out[off + 1] + tg) // 2
                out[off + 2] = (out[off + 2] + tb) // 2
    return RgbaImage(width=w, height=h, pixels=bytes(out))


def _composite_over_checker(img: RgbaImage) -> bytes:
    """Composite straight-alpha RGBA onto light checkerboard RGB for readable contact sheets."""
    w, h = img.width, img.height
    src = img.pixels
    out = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            px = y * w + x
            s = px * 4
            d = px * 3
            a = src[s + 3]
            bg = 244 if ((x // 8 + y // 8) % 2 == 0) else 226
            if a == 255:
                out[d] = src[s]
                out[d + 1] = src[s + 1]
                out[d + 2] = src[s + 2]
            elif a == 0:
                out[d] = bg
                out[d + 1] = bg
                out[d + 2] = bg
            else:
                inv = 255 - a
                out[d] = (src[s] * a + bg * inv + 127) // 255
                out[d + 1] = (src[s + 1] * a + bg * inv + 127) // 255
                out[d + 2] = (src[s + 2] * a + bg * inv + 127) // 255
    return bytes(out)


def _resize_rgb_nearest(rgb: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    out = bytearray(dst_w * dst_h * 3)
    for y in range(dst_h):
        sy = min(src_h - 1, (y * src_h) // dst_h)
        srow = sy * src_w * 3
        drow = y * dst_w * 3
        for x in range(dst_w):
            sx = min(src_w - 1, (x * src_w) // dst_w)
            s = srow + sx * 3
            d = drow + x * 3
            out[d : d + 3] = rgb[s : s + 3]
    return bytes(out)


def _crop_rgb_box(rgb: bytes, width: int, height: int, box: tuple[int, int, int, int]) -> tuple[bytes, int, int]:
    x0, y0, x1, y1 = box
    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(x0 + 1, min(width, x1))
    y1 = max(y0 + 1, min(height, y1))
    cw, ch = x1 - x0, y1 - y0
    out = bytearray(cw * ch * 3)
    for row in range(ch):
        src_off = ((y0 + row) * width + x0) * 3
        dst_off = row * cw * 3
        out[dst_off : dst_off + cw * 3] = rgb[src_off : src_off + cw * 3]
    return bytes(out), cw, ch


def _draw_label_rgb(buf: bytearray, buf_w: int, buf_h: int, x0: int, y0: int, text: str) -> None:
    cursor_x = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            py = y0 + gy
            if not (0 <= py < buf_h):
                continue
            for gx, bit in enumerate(row_bits):
                px = cursor_x + gx
                if bit == "1" and 0 <= px < buf_w:
                    off = (py * buf_w + px) * 3
                    buf[off] = 24
                    buf[off + 1] = 28
                    buf[off + 2] = 36
        cursor_x += 6


def build_contact_sheet(
    panels: Sequence[tuple[str, RgbaImage]],
    *,
    lace_bbox: tuple[int, int, int, int],
    tile_size: int = 192,
) -> RgbaImage:
    """Build a 2-row contact sheet: top row full view, bottom row zoomed pink lace crop."""
    n = len(panels)
    if n == 0:
        raise ValueError("panels must not be empty")
    pad = 8
    header_h = 20
    crop_h = max(64, tile_size // 2)
    total_w = pad + n * (tile_size + pad)
    total_h = pad + header_h + tile_size + pad + crop_h + pad

    rgb = bytearray(b"\xf8\xfa\xfc" * (total_w * total_h))

    for i, (label, img) in enumerate(panels):
        tx = pad + i * (tile_size + pad)
        _draw_label_rgb(rgb, total_w, total_h, tx + 2, pad + 6, label[: (tile_size // 6)])

        comp = _composite_over_checker(img)
        thumb = _resize_rgb_nearest(comp, img.width, img.height, tile_size, tile_size)
        ty = pad + header_h
        for row in range(tile_size):
            dst = ((ty + row) * total_w + tx) * 3
            src = row * tile_size * 3
            rgb[dst : dst + tile_size * 3] = thumb[src : src + tile_size * 3]

        cropped, cw, ch = _crop_rgb_box(comp, img.width, img.height, lace_bbox)
        zoom = _resize_rgb_nearest(cropped, cw, ch, tile_size, crop_h)
        cy = ty + tile_size + pad
        for row in range(crop_h):
            dst = ((cy + row) * total_w + tx) * 3
            src = row * tile_size * 3
            rgb[dst : dst + tile_size * 3] = zoom[src : src + tile_size * 3]

    rgba = bytearray(total_w * total_h * 4)
    rgba[0::4] = rgb[0::3]
    rgba[1::4] = rgb[1::3]
    rgba[2::4] = rgb[2::3]
    rgba[3::4] = b"\xff" * (total_w * total_h)
    return RgbaImage(width=total_w, height=total_h, pixels=bytes(rgba))


def _git_info() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    sha = "unknown"
    dirty = None
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        )
        dirty = bool(status.strip())
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


def _normalize_optional_mb(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    return None


def resolve_auxiliary_model_revisions(
    *,
    backend: str,
    lcm_lora_repo: str | None,
    taesdxl_repo: str | None,
    lcm_lora_loaded: bool = False,
    taesdxl_loaded: bool = False,
    taesdxl_vae: Any = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve offline Hugging Face commit SHAs for auxiliary repos under `diffusers`.

    Stays strictly `None` under CPU stub / `--dry-run` so no GPU/HF provenance is fabricated.
    """
    is_diffusers = backend == "diffusers"
    lcm_rev = (
        resolve_hf_commit_hash(lcm_lora_repo, cache_dir=cache_dir)
        if (is_diffusers and lcm_lora_repo and lcm_lora_loaded)
        else None
    )
    taesdxl_rev = (
        resolve_hf_commit_hash(taesdxl_repo, pipe=taesdxl_vae, cache_dir=cache_dir)
        if (is_diffusers and taesdxl_repo and taesdxl_loaded)
        else None
    )
    return {
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_lora_loaded) if is_diffusers else False,
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(taesdxl_loaded) if is_diffusers else False,
        },
    }


def run_jp_materials_verification(
    *,
    backend: str = "stub",
    device: str = "cpu",
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    local_files_only: bool = False,
    silhouette_mode: str = "preserve",
    size: int = 512,
    seed: int = 42,
    modes: Sequence[str] = ("preview", "finish"),
    output_dir: str | Path | None = None,
    command_line: str = "",
) -> dict[str, Any]:
    """Execute the full #72/#73 3-material Japanese prompt benchmark and write artifacts."""
    if silhouette_mode not in VALID_SILHOUETTE_MODES:
        raise ValueError(
            f"Unsupported silhouette_mode '{silhouette_mode}' "
            f"(expected one of {', '.join(VALID_SILHOUETTE_MODES)})"
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(output_dir) if output_dir else Path("experiments/runs") / f"issue73-jp-materials-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    presets = load_inference_presets()
    caps = build_capabilities_from_presets(
        presets,
        server_kind="gpu",
        mock_fault_injection=False,
        silhouette_mode=silhouette_mode,
    )
    config = InferenceEngineConfig(
        backend=backend,
        model_id=model_id,
        dtype=dtype,
        device=device,
        local_files_only=local_files_only,
        silhouette_mode=silhouette_mode,
    )
    engine: Any = (
        StubInferenceEngine(config)
        if backend == "stub"
        else DiffusersInferenceEngine(config)
    )
    meta = engine.load()

    resolved_model_revision = meta.model_revision
    if backend == "diffusers" and not resolved_model_revision:
        resolved_model_revision = resolve_hf_commit_hash(
            meta.model_id,
            pipe=getattr(engine, "_pipe", None),
        )

    tiny_vae_mgr = getattr(engine, "_tiny_vae_mgr", None)
    tiny_vae_obj = getattr(tiny_vae_mgr, "tiny_vae", None) if tiny_vae_mgr is not None else None
    tiny_vae_loaded = bool(getattr(engine, "_tiny_vae_loaded", False))
    lcm_lora_repo = presets.preview.lcm_lora_repo if presets.preview.lcm_lora_enabled else None
    taesdxl_repo = config.preview_tiny_vae_repo if config.use_preview_tiny_vae else None
    auxiliary_model_revisions = resolve_auxiliary_model_revisions(
        backend=backend,
        lcm_lora_repo=lcm_lora_repo,
        taesdxl_repo=taesdxl_repo,
        lcm_lora_loaded=bool(getattr(meta, "lcm_lora_loaded", False)),
        taesdxl_loaded=tiny_vae_loaded,
        taesdxl_vae=tiny_vae_obj,
    )

    fixture = build_issue72_three_material_fixture(size=size)
    (out_dir / "input_sketch_3mat.png").write_bytes(fixture.image_3mat.to_png_bytes())
    (out_dir / "input_masks_overlay.png").write_bytes(
        render_mask_diagnostic_overlay(fixture).to_png_bytes()
    )

    erode_margin = max(1, min(3, size // 64))
    wood_interior = _erode_mask_interior(fixture.wood_mask, fixture.width, fixture.height, erode_margin)
    metal_interior = _erode_mask_interior(fixture.metal_mask, fixture.width, fixture.height, erode_margin)
    lace_interior = _erode_mask_interior(fixture.lace_mask, fixture.width, fixture.height, erode_margin)

    conditions = build_default_conditions()
    mode_results: dict[str, Any] = {}
    all_vram_alloc: list[float] = []
    all_vram_resv: list[float] = []

    for mode in modes:
        outputs_by_name: dict[str, RgbaImage] = {}
        cond_records: list[dict[str, Any]] = []
        mode_vram_alloc: list[float] = []
        mode_vram_resv: list[float] = []
        panels: list[tuple[str, RgbaImage]] = [("INPUT SKETCH", fixture.image_3mat)]

        for cond in conditions:
            payload, translations = build_generate_payload(
                fixture,
                cond,
                mode=mode,
                seed=seed,
            )
            req = parse_generate_request(payload, caps)
            t0 = time.perf_counter()
            inf_out = engine.generate(req, cancel_event=threading.Event())
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            out_path = out_dir / f"out_{mode}_{cond.name}.png"
            out_path.write_bytes(inf_out.image.to_png_bytes())
            outputs_by_name[cond.name] = inf_out.image
            panels.append((cond.label, inf_out.image))

            inp_img = fixture.image_lace_only if cond.single_material else fixture.image_3mat
            alpha_check = verify_alpha_invariance(inp_img, inf_out.image)
            edge_energy = compute_region_edge_energy(inf_out.image, lace_interior)
            peak_alloc_mb = _normalize_optional_mb(inf_out.peak_vram_allocated_mb)
            peak_resv_mb = _normalize_optional_mb(inf_out.peak_vram_reserved_mb)
            if peak_alloc_mb is not None:
                mode_vram_alloc.append(peak_alloc_mb)
                all_vram_alloc.append(peak_alloc_mb)
            if peak_resv_mb is not None:
                mode_vram_resv.append(peak_resv_mb)
                all_vram_resv.append(peak_resv_mb)

            cond_records.append(
                {
                    "name": cond.name,
                    "label": cond.label,
                    "single_material": cond.single_material,
                    "apply_i18n": cond.apply_i18n,
                    "request_id": payload["request_id"],
                    "output_png": out_path.name,
                    "gpu_ms": round(inf_out.gpu_ms, 3),
                    "wall_ms": wall_ms,
                    "peak_vram_allocated_mb": peak_alloc_mb,
                    "peak_vram_reserved_mb": peak_resv_mb,
                    "steps_executed": inf_out.steps_executed,
                    "lace_interior_edge_energy": edge_energy,
                    "prompt_translations": translations,
                    "applied_settings": inf_out.applied_settings,
                    **alpha_check,
                }
            )

        # Pairwise controlled comparisons (identical wood/metal prompts, input, masks, seed)
        comparisons: dict[str, Any] = {}

        def _compare(key: str, name_a: str, name_b: str, *, include_wood_metal: bool = True) -> None:
            if name_a not in outputs_by_name or name_b not in outputs_by_name:
                return
            img_a = outputs_by_name[name_a]
            img_b = outputs_by_name[name_b]
            lace_l1, lace_px = compute_region_mean_l1_rgb(img_a, img_b, lace_interior)
            entry: dict[str, Any] = {
                "condition_a": name_a,
                "condition_b": name_b,
                "lace_interior_mean_l1_rgb": lace_l1,
                "lace_interior_pixels": lace_px,
            }
            if include_wood_metal:
                wood_l1, wood_px = compute_region_mean_l1_rgb(img_a, img_b, wood_interior)
                metal_l1, metal_px = compute_region_mean_l1_rgb(img_a, img_b, metal_interior)
                entry["wood_interior_drift_l1_rgb"] = wood_l1
                entry["wood_interior_pixels"] = wood_px
                entry["metal_interior_drift_l1_rgb"] = metal_l1
                entry["metal_interior_pixels"] = metal_px
            comparisons[key] = entry

        _compare(
            "jp_i18n_floral_vs_plain_3mat",
            "three_mat_jp_translated_floral_lace",
            "three_mat_jp_translated_plain_cloth",
        )
        _compare(
            "en_floral_vs_plain_3mat",
            "three_mat_en_floral_lace",
            "three_mat_en_plain_cloth",
        )
        _compare(
            "jp_raw_vs_jp_i18n_floral_3mat",
            "three_mat_jp_raw_floral_lace",
            "three_mat_jp_translated_floral_lace",
        )
        _compare(
            "jp_i18n_vs_en_floral_3mat",
            "three_mat_jp_translated_floral_lace",
            "three_mat_en_floral_lace",
        )
        _compare(
            "single_vs_3mat_floral_lace",
            "single_mat_jp_translated_floral_lace",
            "three_mat_jp_translated_floral_lace",
            include_wood_metal=False,
        )
        _compare(
            "single_mat_floral_vs_plain",
            "single_mat_jp_translated_floral_lace",
            "single_mat_jp_translated_plain_cloth",
            include_wood_metal=False,
        )

        sheet = build_contact_sheet(
            panels,
            lace_bbox=fixture.lace_bbox,
            tile_size=min(192, max(96, size // 2)),
        )
        sheet_path = out_dir / f"contact_sheet_{mode}.png"
        sheet_path.write_bytes(sheet.to_png_bytes())

        mode_results[mode] = {
            "contact_sheet_png": sheet_path.name,
            "peak_vram_allocated_mb": max(mode_vram_alloc) if mode_vram_alloc else None,
            "peak_vram_reserved_mb": max(mode_vram_resv) if mode_vram_resv else None,
            "conditions": cond_records,
            "comparisons": comparisons,
        }

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#73 (parent #72)",
        "timestamp_utc": ts,
        "command_line": command_line,
        "execution_mode": "cpu_stub_dry_run" if backend == "stub" else "gpu_diffusers",
        "real_gpu_verified": bool(meta.real_gpu_verified),
        "backend": backend,
        "device": device,
        "dtype": dtype,
        "silhouette_mode": silhouette_mode,
        "model_id": meta.model_id,
        "model_revision": resolved_model_revision,
        "auxiliary_model_revisions": auxiliary_model_revisions,
        "gpu_device_name": meta.gpu_device_name,
        "peak_vram_allocated_mb": max(all_vram_alloc) if all_vram_alloc else None,
        "peak_vram_reserved_mb": max(all_vram_resv) if all_vram_resv else None,
        "canvas_size": {"width": fixture.width, "height": fixture.height},
        "seed": seed,
        "global_prompt": "",
        "negative_prompt": "",
        "reference_image": None,
        "erode_margin_px": erode_margin,
        "fixture_bboxes": {
            "mat_wood": list(fixture.wood_bbox),
            "mat_metal": list(fixture.metal_bbox),
            "mat_lace": list(fixture.lace_bbox),
        },
        **_git_info(),
        "python_version": sys.version.split()[0],
        "modes": mode_results,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        "# Issue #73 Japanese Material Prompt Verification Summary",
        "",
        f"- Backend: `{backend}` (`execution_mode={manifest['execution_mode']}`, `real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- Silhouette mode: `{silhouette_mode}` | Model: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- Peak VRAM (MB): allocated `{manifest['peak_vram_allocated_mb']}`, reserved `{manifest['peak_vram_reserved_mb']}`",
        f"- Canvas: `{fixture.width}x{fixture.height}`, `seed={seed}`, `global_prompt=\"\"`, `negative_prompt=\"\"`, `reference_image=null`",
        f"- Git SHA: `{manifest['git_sha']}`",
        "",
    ]
    for mode, mdata in mode_results.items():
        summary_lines.append(f"## Mode: `{mode}` (`{mdata['contact_sheet_png']}`)")
        summary_lines.append("")
        summary_lines.append(
            "| Condition | Active Materials | Strategy | Lace Edge Energy | GPU ms | Peak VRAM MB | Alpha/BG Errors |"
        )
        summary_lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        for rec in mdata["conditions"]:
            aset = rec["applied_settings"]
            errs = rec["transparent_bg_changed_pixels"] + rec["alpha_mismatched_pixels"]
            vram_str = (
                f"{rec['peak_vram_allocated_mb']:.2f}"
                if rec["peak_vram_allocated_mb"] is not None
                else "-"
            )
            summary_lines.append(
                f"| `{rec['name']}` | `{','.join(aset.get('active_material_ids', []))}` | "
                f"`{aset.get('regional_conditioning_strategy', '-')}` | "
                f"{rec['lace_interior_edge_energy']:.3f} | {rec['gpu_ms']:.2f} | {vram_str} | {errs} |"
            )
        summary_lines.append("")
        summary_lines.append("| Comparison | Lace Interior L1 | Wood Interior Drift | Metal Interior Drift |")
        summary_lines.append("| --- | ---: | ---: | ---: |")
        for ckey, cval in mdata["comparisons"].items():
            w_str = f"{cval['wood_interior_drift_l1_rgb']:.4f}" if "wood_interior_drift_l1_rgb" in cval else "-"
            m_str = f"{cval['metal_interior_drift_l1_rgb']:.4f}" if "metal_interior_drift_l1_rgb" in cval else "-"
            summary_lines.append(
                f"| `{ckey}` | {cval['lace_interior_mean_l1_rgb']:.4f} | {w_str} | {m_str} |"
            )
        summary_lines.append("")

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "manifest_json": str(manifest_path),
        "summary_md": str(summary_path),
        "manifest": manifest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify Issue #72/#73 3-material Japanese prompts (floral lace vs plain cloth)."
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "diffusers"),
        default="stub",
        help="Inference backend: 'stub' (CPU dry-run) or 'diffusers' (A100/H100 CUDA).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --backend stub --device cpu.",
    )
    parser.add_argument("--device", default=None, help="Target device ('cpu' for stub, 'cuda' for diffusers).")
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Diffusers dtype (default: bf16).")
    parser.add_argument("--model-id", default=DEFAULT_SDXL_MODEL_ID, help="SDXL model ID or local path.")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF weights strictly from cache.")
    parser.add_argument(
        "--silhouette-mode",
        choices=("preserve", "refine"),
        default="preserve",
        help="Silhouette alpha policy for InferenceEngineConfig (default: preserve).",
    )
    parser.add_argument("--size", type=int, default=512, help="Square canvas size in px (default: 512).")
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed (default: 42).")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("preview", "finish"),
        default=["preview", "finish"],
        help="Modes to evaluate (default: preview finish).",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory for PNGs, manifest.json, summary.md.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backend = "stub" if args.dry_run else args.backend
    device = args.device or ("cpu" if backend == "stub" else "cuda")
    cmd_str = shlex.join([sys.executable, __file__, *(argv if argv is not None else sys.argv[1:])])

    result = run_jp_materials_verification(
        backend=backend,
        device=device,
        dtype=args.dtype,
        model_id=args.model_id,
        local_files_only=args.local_files_only,
        silhouette_mode=args.silhouette_mode,
        size=args.size,
        seed=args.seed,
        modes=args.modes,
        output_dir=args.output_dir,
        command_line=cmd_str,
    )
    tag = "[DRY-RUN CPU STUB]" if backend == "stub" else "[GPU DIFFUSERS]"
    print(f"{tag} Completed Issue #73 verification -> {result['output_dir']}")
    print(f"Manifest: {result['manifest_json']}")
    print(f"Summary:  {result['summary_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
