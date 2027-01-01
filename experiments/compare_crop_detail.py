#!/usr/bin/env python3
"""Reproducible comparison benchmark for Issue #76 (Small-Region Crop-Upscale-Detail).

Compares whole-canvas img2img against selective small-region crop-upscale-detail
& inward-feathered compositing (`server/inference/crop_detail.py`) on:
1. The exact Issue #76 deterministic test fixture (`512x512` or `1024x1024`):
   - Wide lace band (`area_ratio > 0.20`, stays on whole-canvas path)
   - Narrow lace band (identical lace material prompt, small area ratio)
   - Canvas-edge-touching narrow lace trim (`x == 0`, strict canvas clamping)
   - Two spatially separated small metal fittings in one material mask
     (top-left & bottom-right; component splitting prevents canvas-wide bbox)
   - Anti-aliased straight-alpha silhouette over canonical transparent background
2. Lasso-scoped refinement (`region_mask_weights` covering narrow band + Fitting B):
   verifies 0 changed pixels outside lasso, 0 transparent bleed, exact straight alpha.
3. Stroke-addition replay stability:
   adds an unrelated stroke on the cloth outside existing ROIs and verifies 0 changed
   pixels across all unrelated material regions and 0 pre-commit mutation of `base_image`.
4. Issue #48 adjacent wood/metal boundary comparison (optional, enabled by default):
   reuses `render_adjacent_wood_metal_1024` + `compute_seam_discontinuity_metrics`
   with a small metal clasp abutting the wood/metal seam, verifying 0 bleed into wood.

Supports:
- `--dry-run` / `--backend stub` on CPU (zero third-party dependencies; marks
  `real_gpu_verified=false` and validates pipeline control, geometry, invariants,
  and resolution pixel-budget math).
- `--backend diffusers --device cuda` on NVIDIA A100/H100 (enforces AGENTS.md GPU
  policy, runs resident SDXL img2img with identical prompt/seed/strength, records
  CUDA Event timings and peak VRAM MiB, and marks `real_gpu_verified=true`).

Outputs under `experiments/runs/<run_id>/`:
- `manifest.json`
- `summary.md`
- `input_fixture.png`, `whole_canvas.png`, `crop_detail.png`, `crop_detail_lasso.png`
- `contact_sheet_crop_detail.png` (Input | Whole-Canvas | Crop-Detail + zoomed insets)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from typing import Any, Protocol, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hf_revision import resolve_hf_commit_hash
from experiments.png_utils import (
    sha256_file,
    write_png_file,
)
from experiments.sdxl_baseline import (
    DEFAULT_MODEL_ID,
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_VALIDATION_ERROR,
    EnvironmentPolicyError,
    VALID_DTYPES,
    VALID_SCHEDULERS,
    _collect_environment_info,
    bytes_to_mib,
    check_allowed_gpu_name,
)
from server.inference.base import (
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.crop_detail import (
    CropDetailMaterial,
    CropRoiPlan,
    crop_detail_backends,
    run_crop_detail_refinement,
)
from server.inference.latent_multidiffusion import (
    compute_seam_discontinuity_metrics,
    render_adjacent_wood_metal_1024,
)
from server.png_codec import RgbaImage

CLIP_MAX_TOKENS = 77
DEFAULT_LCM_LORA_REPO = "latent-consistency/lcm-lora-sdxl"
DEFAULT_TAESDXL_REPO = "madebyollin/taesdxl"
_CLIP_TOKEN_CHUNK_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]")

DEFAULT_GLOBAL_PROMPT = (
    "stylized game asset, painterly shading, studio lighting, clean silhouette"
)
DEFAULT_NEGATIVE_PROMPT = (
    "text, watermark, signature, photographic, blurry, lowres, deformed, busy background"
)
DEFAULT_CLOTH_PROMPT = (
    "matte plum woven wool panel, subtle fabric folds"
)
DEFAULT_LACE_PROMPT = (
    "ivory floral lace embroidery band, fine thread weave, scalloped floral trim"
)
DEFAULT_METAL_PROMPT = (
    "antique brushed brass metal clasp, beveled specular edge, engraved filigree"
)


def estimate_clip_token_count(text: str) -> int:
    """Deterministic conservative upper-bound CLIP BPE token count (including BOS + EOS).

    Splits words and punctuation like OpenAI CLIP's regex tokenizer, adds +2 for
    `<|startoftext|>` and `<|endoftext|>`, and conservatively splits long alphabetic
    words (`len >= 8`) into `ceil(len / 6)` BPE subword pieces so prompts well below
    `CLIP_MAX_TOKENS` (77) never suffer silent CLIP-L / OpenCLIP-G truncation.
    """
    cleaned = text.strip()
    if not cleaned:
        return 2
    parts = _CLIP_TOKEN_CHUNK_RE.findall(cleaned)
    total = 2  # <|startoftext|> + <|endoftext|>
    for part in parts:
        if part.isalpha() and len(part) >= 8:
            total += max(1, (len(part) + 5) // 6)
        else:
            total += 1
    return total


def _box_overlap_pixels(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> int:
    ox = max(0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    oy = max(0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    return ox * oy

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
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _rect_box(size: int, fx0: float, fy0: float, fx1: float, fy1: float) -> tuple[int, int, int, int]:
    x0 = max(0, min(size, int(round(fx0 * size))))
    y0 = max(0, min(size, int(round(fy0 * size))))
    x1 = max(x0 + 1, min(size, int(round(fx1 * size))))
    y1 = max(y0 + 1, min(size, int(round(fy1 * size))))
    return (x0, y0, x1, y1)


@dataclass(frozen=True)
class CropDetailFixture:
    """Deterministic Issue #76 test fixture containing wide/narrow/edge bands & separated fittings."""

    size: int
    image: RgbaImage
    materials: tuple[CropDetailMaterial, ...]
    detail_materials: tuple[CropDetailMaterial, ...]
    lasso_mask: bytes
    region_masks: dict[str, bytes]
    region_boxes: dict[str, tuple[int, int, int, int]]
    unrelated_stroke_box: tuple[int, int, int, int]
    global_prompt: str = DEFAULT_GLOBAL_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT


def render_crop_detail_fixture(size: int = 512) -> CropDetailFixture:
    """Render the deterministic Issue #76 test fixture at `size x size` (e.g. 512 or 1024).

    Contains:
    - Opaque garment cloth panel with crisp anti-aliased outer silhouette (`1 <= A <= 254`)
      and canonical transparent background (`A == 0`, `(0, 0, 0, 0)`).
    - `mat_lace_wide`: wide lace band (`area_ratio ~ 0.238 > 0.20`), same prompt as narrow band.
    - `mat_lace_narrow`: narrow horizontal lace band (`height ~ 5%`, `area_ratio ~ 0.025`).
    - `mat_lace_edge`: narrow vertical lace trim touching `x == 0` strictly (`area_ratio ~ 0.017`).
    - `mat_metal_fittings`: TWO spatially separated brass fittings (top-left & bottom-right)
      in one shared material mask so component splitting is directly exercised.
    - `lasso_mask`: selects strictly `mat_lace_narrow` + Fitting B (excluding Fitting A,
      wide band, edge band, and cloth outside lasso).
    """
    if size < 64 or size > 4096:
        raise ValueError(f"Fixture size must be between 64 and 4096, got {size}")

    w = size
    h = size
    total = w * h

    # Geometry boxes (all proportional to size so 128/256/512/1024 match structurally)
    # Garment silhouette touches x == 0 along the left trim edge so mat_lace_edge touches canvas edge!
    cloth_x0 = 0
    cloth_x1 = max(1, int(round(0.94 * size)))
    cloth_y0 = max(1, int(round(0.04 * size)))
    cloth_y1 = max(cloth_y0 + 1, int(round(0.94 * size)))

    wide_box = _rect_box(size, 0.16, 0.10, 0.86, 0.44)      # 0.70 * 0.34 = 0.238 > 0.20
    narrow_box = _rect_box(size, 0.24, 0.56, 0.74, 0.61)    # 0.50 * 0.05 = 0.025 <= 0.20
    edge_box = (
        0,
        max(cloth_y0 + 2, int(round(0.46 * size))),
        max(6, int(round(0.055 * size))),
        min(cloth_y1 - 2, int(round(0.76 * size))),
    )  # touches x == 0 strictly, ~0.0165 area ratio
    fit_a_box = _rect_box(size, 0.06, 0.06, 0.13, 0.13)     # top-left fitting (~0.49%)
    fit_b_box = _rect_box(size, 0.80, 0.80, 0.88, 0.88)     # bottom-right fitting (~0.64%)
    # Unrelated stroke box on top-right cloth strictly outside wide_box AND every ROI's
    # squared context_pad crop_bbox (edge_box, narrow_box, fit_a, fit_b) across all sizes.
    stroke_box = _rect_box(size, 0.875, 0.05, 0.935, 0.12)

    # Lasso covers narrow band + Fitting B only (strictly disjoint from wide, edge, Fitting A)
    lasso_narrow_box = _rect_box(size, 0.20, 0.52, 0.78, 0.65)
    lasso_fit_b_box = _rect_box(size, 0.76, 0.76, 0.92, 0.92)

    rgba = bytearray(total * 4)
    m_cloth = bytearray(total)
    m_wide = bytearray(total)
    m_narrow = bytearray(total)
    m_edge = bytearray(total)
    m_fit_a = bytearray(total)
    m_fit_b = bytearray(total)
    m_fittings = bytearray(total)
    m_lasso = bytearray(total)

    def _in_box(x: int, y: int, box: tuple[int, int, int, int]) -> bool:
        return box[0] <= x < box[2] and box[1] <= y < box[3]

    feather = max(1.0, size / 256.0)
    inv_s = 1.0 / float(size)

    for y in range(h):
        row = y * w
        ny = (y + 0.5) * inv_s
        for x in range(w):
            nx = (x + 0.5) * inv_s
            # Signed distance to garment silhouette:
            # Left edge is flush with x == 0 (for edge-touching band),
            # top/right/bottom have soft anti-aliased edges against transparent background!
            d_right = (x + 0.5) - float(cloth_x1)
            d_top = float(cloth_y0) - (y + 0.5)
            d_bot = (y + 0.5) - float(cloth_y1)
            sdf = max(d_right, d_top, d_bot)

            if sdf >= feather:
                continue

            if sdf <= -feather:
                alpha = 255
            else:
                cov = (feather - sdf) / (2.0 * feather)
                alpha = max(1, min(254, int(round(cov * 255.0))))

            # Shared top-left directional illumination across entire asset
            light = 1.08 - 0.16 * nx - 0.18 * ny

            idx = row + x
            in_wide = _in_box(x, y, wide_box)
            in_narrow = _in_box(x, y, narrow_box)
            in_edge = _in_box(x, y, edge_box)
            in_fit_a = _in_box(x, y, fit_a_box)
            in_fit_b = _in_box(x, y, fit_b_box)

            if in_fit_a or in_fit_b:
                bx0, by0, bx1, by1 = fit_a_box if in_fit_a else fit_b_box
                u = (x - bx0 + 0.5) / float(max(1, bx1 - bx0))
                v = (y - by0 + 0.5) / float(max(1, by1 - by0))
                bevel = 1.0 + 0.18 * ((1.0 - u) + (1.0 - v) - 1.0)
                r = 186.0 * light * bevel
                g = 152.0 * light * bevel
                b = 88.0 * light * bevel
                m_fittings[idx] = 255
                if in_fit_a:
                    m_fit_a[idx] = 255
                else:
                    m_fit_b[idx] = 255
            elif in_wide or in_narrow or in_edge:
                r = 228.0 * light
                g = 220.0 * light
                b = 204.0 * light
                if in_wide:
                    m_wide[idx] = 255
                elif in_narrow:
                    m_narrow[idx] = 255
                else:
                    m_edge[idx] = 255
            else:
                fold = 1.0 + 0.05 * math.sin(nx * 14.0 + ny * 4.0)
                r = 78.0 * light * fold
                g = 64.0 * light * fold
                b = 88.0 * light * fold
                m_cloth[idx] = 255

            off = idx * 4
            rgba[off] = _clamp8(r)
            rgba[off + 1] = _clamp8(g)
            rgba[off + 2] = _clamp8(b)
            rgba[off + 3] = alpha

            if _in_box(x, y, lasso_narrow_box) or _in_box(x, y, lasso_fit_b_box):
                m_lasso[idx] = 255

    # Also mark lasso area over background/all pixels inside lasso boxes
    for y in range(h):
        row = y * w
        for x in range(w):
            if _in_box(x, y, lasso_narrow_box) or _in_box(x, y, lasso_fit_b_box):
                m_lasso[row + x] = 255

    mat_cloth = CropDetailMaterial(
        material_id="mat_cloth",
        name="Cloth Base",
        prompt=DEFAULT_CLOTH_PROMPT,
        color="#4E4058",
        mask_weights=bytes(m_cloth),
    )
    mat_lace_wide = CropDetailMaterial(
        material_id="mat_lace_wide",
        name="Wide Lace Band",
        prompt=DEFAULT_LACE_PROMPT,
        color="#E4DCCC",
        mask_weights=bytes(m_wide),
    )
    mat_lace_narrow = CropDetailMaterial(
        material_id="mat_lace_narrow",
        name="Narrow Lace Band",
        prompt=DEFAULT_LACE_PROMPT,
        color="#E4DCCC",
        mask_weights=bytes(m_narrow),
    )
    mat_lace_edge = CropDetailMaterial(
        material_id="mat_lace_edge",
        name="Edge Lace Trim",
        prompt=DEFAULT_LACE_PROMPT,
        color="#E4DCCC",
        mask_weights=bytes(m_edge),
    )
    mat_metal_fittings = CropDetailMaterial(
        material_id="mat_metal_fittings",
        name="Small Brass Fittings",
        prompt=DEFAULT_METAL_PROMPT,
        color="#BA9858",
        mask_weights=bytes(m_fittings),
    )

    all_detail = bytearray(total)
    for i in range(total):
        if m_narrow[i] or m_edge[i] or m_fittings[i]:
            all_detail[i] = 255

    return CropDetailFixture(
        size=size,
        image=RgbaImage(width=w, height=h, pixels=bytes(rgba)),
        materials=(mat_cloth, mat_lace_wide, mat_lace_narrow, mat_lace_edge, mat_metal_fittings),
        detail_materials=(mat_lace_wide, mat_lace_narrow, mat_lace_edge, mat_metal_fittings),
        lasso_mask=bytes(m_lasso),
        region_masks={
            "base_cloth": bytes(m_cloth),
            "wide_band": bytes(m_wide),
            "narrow_band": bytes(m_narrow),
            "edge_band": bytes(m_edge),
            "fitting_a": bytes(m_fit_a),
            "fitting_b": bytes(m_fit_b),
            "fittings_combined": bytes(m_fittings),
            "small_detail_union": bytes(all_detail),
        },
        region_boxes={
            "wide_band": wide_box,
            "narrow_band": narrow_box,
            "edge_band": edge_box,
            "fitting_a": fit_a_box,
            "fitting_b": fit_b_box,
        },
        unrelated_stroke_box=stroke_box,
    )


def apply_unrelated_stroke(image: RgbaImage, stroke_box: tuple[int, int, int, int]) -> RgbaImage:
    """Paint a deterministic new brush stroke inside `stroke_box` without mutating `image`."""
    w, h = image.width, image.height
    x0, y0, x1, y1 = stroke_box
    buf = bytearray(image.pixels)
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    rx = max(1.0, (x1 - x0) * 0.5)
    ry = max(1.0, (y1 - y0) * 0.5)
    for y in range(max(0, y0), min(h, y1)):
        row = y * w
        for x in range(max(0, x0), min(w, x1)):
            dx = (x + 0.5 - cx) / rx
            dy = (y + 0.5 - cy) / ry
            if dx * dx + dy * dy <= 1.0:
                off = (row + x) * 4
                if buf[off + 3] > 0:
                    buf[off] = 210
                    buf[off + 1] = 88
                    buf[off + 2] = 112
    return RgbaImage(width=w, height=h, pixels=bytes(buf))


# ---------------------------------------------------------------------------
# Inference backends: deterministic CPU stub & resident A100/H100 Diffusers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationPassStats:
    rgb_bytes: bytes
    gpu_ms: float
    wall_ms: float
    timing_method: str
    peak_vram_allocated_mb: float | None
    peak_vram_reserved_mb: float | None


class CropDetailBackend(Protocol):
    execution_mode: str
    real_gpu_verified: bool
    device_name: str

    def load(self) -> dict[str, Any]: ...

    def stylize_rgb(
        self,
        image: RgbaImage,
        *,
        prompt: str,
        negative_prompt: str,
        seed: int,
        strength: float,
        steps: int,
        guidance_scale: float,
    ) -> GenerationPassStats: ...


class StubCropDetailBackend:
    """Deterministic CPU stub backend synthesizing generation-space micro-patterns.

    Important: `--dry-run` / `--backend stub` validates geometry, coordinate alignment,
    mask/lasso invariance, stroke stability, and resolution scaling math only. It does
    NOT verify real SDXL perceptual quality or GPU latency (`real_gpu_verified=False`).
    """

    def __init__(self, *, execution_mode: str = "dry_run") -> None:
        self.execution_mode = execution_mode
        self.real_gpu_verified = False
        self.device_name = "CPU (deterministic stub - not real GPU)"

    def load(self) -> dict[str, Any]:
        return {
            "backend": "stub",
            "execution_mode": self.execution_mode,
            "real_gpu_verified": False,
            "device_name": self.device_name,
            "model_id": "stub-crop-detail-v1",
            "model_revision": None,
            "lcm_lora_loaded": False,
            "taesdxl_loaded": False,
            "load_wall_ms": 0.0,
        }

    def stylize_rgb(
        self,
        image: RgbaImage,
        *,
        prompt: str,
        negative_prompt: str,
        seed: int,
        strength: float,
        steps: int,
        guidance_scale: float,
    ) -> GenerationPassStats:
        t0 = time.perf_counter()
        w, h = image.width, image.height
        rgb_in = composite_rgba_over_rgb(image, (255, 255, 255))
        digest = hashlib.sha256(
            f"{prompt}|{negative_prompt}|{seed}|{strength:.4f}|{steps}|{guidance_scale:.3f}".encode(
                "utf-8"
            )
        ).digest()

        lower = prompt.lower()
        is_lace = "lace" in lower or "embroidery" in lower or "weave" in lower
        is_metal = "metal" in lower or "brass" in lower or "steel" in lower or "clasp" in lower
        phase_x = (digest[0] / 255.0) * math.tau
        phase_y = (digest[1] / 255.0) * math.tau
        tint = tuple(((digest[2 + c] / 255.0) - 0.5) * 18.0 * strength for c in range(3))

        # Precompute 1D trig tables in generation-pixel coordinates so pattern feature
        # frequency is fixed in generation-space pixels (demonstrating why upscaled
        # crops resolve fine weave/floral/bevel details that vanish at whole-canvas scale).
        if is_lace:
            # Fine floral medallions + diagonal thread crossings (period ~16 gen-px)
            freq_weave = math.tau / 14.0
            freq_petal = math.tau / 28.0
            sin_wx = [math.sin(x * freq_weave + phase_x) for x in range(w)]
            cos_wy = [math.cos(y * freq_weave + phase_y) for y in range(h)]
            sin_px = [math.sin(x * freq_petal + phase_x * 0.5) for x in range(w)]
            sin_py = [math.sin(y * freq_petal + phase_y * 0.5) for y in range(h)]
            amp = 42.0 * strength
            out = bytearray(w * h * 3)
            for y in range(h):
                cwy = cos_wy[y]
                spy = sin_py[y]
                row_off = y * w * 3
                for x in range(w):
                    weave = sin_wx[x] * cwy
                    floral = sin_px[x] * spy
                    delta = (0.55 * weave + 0.45 * floral) * amp
                    o = row_off + x * 3
                    out[o] = _clamp8(rgb_in[o] + delta + tint[0])
                    out[o + 1] = _clamp8(rgb_in[o + 1] + delta * 0.96 + tint[1])
                    out[o + 2] = _clamp8(rgb_in[o + 2] + delta * 0.88 + tint[2])
        elif is_metal:
            # Crisp specular rim highlights + fine engraved filigree ridges
            freq_eng = math.tau / 12.0
            cos_ex = [math.cos(x * freq_eng + phase_x) for x in range(w)]
            sin_ey = [math.sin(y * freq_eng + phase_y) for y in range(h)]
            inv_w = 1.0 / float(max(1, w - 1))
            inv_h = 1.0 / float(max(1, h - 1))
            amp = 48.0 * strength
            out = bytearray(w * h * 3)
            for y in range(h):
                ny = y * inv_h
                sey = sin_ey[y]
                row_off = y * w * 3
                for x in range(w):
                    nx = x * inv_w
                    # Diagonal anisotropic metallic sheen + fine filigree crest
                    sheen = math.exp(-((nx + ny - 0.85) ** 2) * 18.0) * 34.0 * strength
                    filigree = (cos_ex[x] * sey) * amp * 0.45
                    delta = sheen + filigree
                    o = row_off + x * 3
                    out[o] = _clamp8(rgb_in[o] + delta + tint[0])
                    out[o + 1] = _clamp8(rgb_in[o + 1] + delta * 0.94 + tint[1])
                    out[o + 2] = _clamp8(rgb_in[o + 2] + delta * 0.78 + tint[2])
        else:
            # Subtle base cloth weave
            freq_c = math.tau / 18.0
            sin_cx = [math.sin(x * freq_c + phase_x) for x in range(w)]
            cos_cy = [math.cos(y * freq_c + phase_y) for y in range(h)]
            amp = 16.0 * strength
            out = bytearray(w * h * 3)
            for y in range(h):
                ccy = cos_cy[y]
                row_off = y * w * 3
                for x in range(w):
                    delta = sin_cx[x] * ccy * amp
                    o = row_off + x * 3
                    out[o] = _clamp8(rgb_in[o] + delta + tint[0])
                    out[o + 1] = _clamp8(rgb_in[o + 1] + delta + tint[1])
                    out[o + 2] = _clamp8(rgb_in[o + 2] + delta + tint[2])

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationPassStats(
            rgb_bytes=bytes(out),
            gpu_ms=round(wall_ms, 3),
            wall_ms=round(wall_ms, 3),
            timing_method="perf_counter_stub",
            peak_vram_allocated_mb=None,
            peak_vram_reserved_mb=None,
        )


class DiffusersCropDetailBackend:
    """Resident SDXL img2img backend for NVIDIA A100/H100 (AGENTS.md compliant)."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        model_revision: str | None = None,
        dtype: str = "bf16",
        scheduler: str = "euler",
        device: str = "cuda",
        local_files_only: bool = False,
    ) -> None:
        if device != "cuda":
            raise EnvironmentPolicyError(
                f"DiffusersCropDetailBackend requires --device cuda on A100/H100, got '{device}'."
            )
        self.model_id = model_id
        self.model_revision = model_revision
        self.dtype = dtype
        self.scheduler = scheduler
        self.device = device
        self.local_files_only = local_files_only
        self.execution_mode = "diffusers_cuda"
        self.real_gpu_verified = True
        self.device_name = "unloaded"
        self._torch: Any = None
        self._pil_image: Any = None
        self._pipe: Any = None

    def load(self) -> dict[str, Any]:
        import torch  # type: ignore[import-not-found]
        import diffusers  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            raise EnvironmentPolicyError("CUDA is not available; cannot run diffusers backend.")
        dev_name = str(torch.cuda.get_device_name(0))
        policy_token = check_allowed_gpu_name(dev_name)
        self.device_name = dev_name

        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        torch_dtype = dtype_map[self.dtype]

        t0 = time.perf_counter()
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "variant": "fp16" if self.dtype in ("bf16", "fp16") else None,
            "use_safetensors": True,
            "local_files_only": self.local_files_only,
        }
        if self.model_revision:
            load_kwargs["revision"] = self.model_revision
        pipe = diffusers.StableDiffusionXLImg2ImgPipeline.from_pretrained(
            self.model_id,
            **load_kwargs,
        )
        sched_map = {
            "euler": diffusers.EulerDiscreteScheduler,
            "euler_a": diffusers.EulerAncestralDiscreteScheduler,
            "dpmpp_2m": diffusers.DPMSolverMultistepScheduler,
            "dpmpp_2m_karras": diffusers.DPMSolverMultistepScheduler,
            "ddim": diffusers.DDIMScheduler,
        }
        sched_cls = sched_map.get(self.scheduler, diffusers.EulerDiscreteScheduler)
        sched_kwargs: dict[str, Any] = {}
        if self.scheduler == "dpmpp_2m_karras":
            sched_kwargs["use_karras_sigmas"] = True
        pipe.scheduler = sched_cls.from_config(pipe.scheduler.config, **sched_kwargs)
        pipe = pipe.to(device=self.device, dtype=torch_dtype)
        pipe.set_progress_bar_config(disable=True)
        load_ms = (time.perf_counter() - t0) * 1000.0
        resolved_revision = resolve_hf_commit_hash(
            self.model_id,
            requested_revision=self.model_revision,
            pipe=pipe,
        )

        self._torch = torch
        self._pil_image = Image
        self._pipe = pipe
        return {
            "backend": "diffusers",
            "execution_mode": self.execution_mode,
            "real_gpu_verified": True,
            "device_name": dev_name,
            "gpu_policy_matched": policy_token,
            "model_id": self.model_id,
            "model_revision": str(resolved_revision) if resolved_revision else None,
            "lcm_lora_loaded": False,
            "taesdxl_loaded": False,
            "dtype": self.dtype,
            "scheduler": self.scheduler,
            "load_wall_ms": round(load_ms, 3),
        }

    def stylize_rgb(
        self,
        image: RgbaImage,
        *,
        prompt: str,
        negative_prompt: str,
        seed: int,
        strength: float,
        steps: int,
        guidance_scale: float,
    ) -> GenerationPassStats:
        assert self._torch is not None and self._pipe is not None and self._pil_image is not None
        torch = self._torch
        rgb_in = composite_rgba_over_rgb(image, (255, 255, 255))
        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(rgb_in, image.width, image.height, 8)
        pil_in = self._pil_image.frombytes("RGB", (pad_w, pad_h), padded_rgb)

        torch.cuda.reset_peak_memory_stats(0)
        torch.cuda.synchronize(0)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        gen = torch.Generator(device=self.device).manual_seed(int(seed))

        ev_start.record()
        with torch.inference_mode():
            result = self._pipe(
                prompt=prompt,
                negative_prompt=negative_prompt if guidance_scale > 1.0 else None,
                image=pil_in,
                num_inference_steps=int(steps),
                strength=float(strength),
                guidance_scale=float(guidance_scale),
                generator=gen,
            )
        ev_end.record()
        torch.cuda.synchronize(0)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        gpu_ms = float(ev_start.elapsed_time(ev_end))
        peak_alloc = bytes_to_mib(int(torch.cuda.max_memory_allocated(0)))
        peak_res = bytes_to_mib(int(torch.cuda.max_memory_reserved(0)))

        out_pil = result.images[0].convert("RGB")
        if out_pil.size != (pad_w, pad_h):
            out_pil = out_pil.resize((pad_w, pad_h), resample=self._pil_image.Resampling.LANCZOS)
        cropped = crop_rgb(out_pil.tobytes(), pad_w, pad_h, image.width, image.height)
        gc.collect()
        return GenerationPassStats(
            rgb_bytes=cropped,
            gpu_ms=round(gpu_ms, 3),
            wall_ms=round(wall_ms, 3),
            timing_method="cuda_event",
            peak_vram_allocated_mb=round(peak_alloc, 2),
            peak_vram_reserved_mb=round(peak_res, 2),
        )


# ---------------------------------------------------------------------------
# Quantitative metrics (detail energy, seam jump, invariance, stability)
# ---------------------------------------------------------------------------


def compute_region_detail_energy(image: RgbaImage, mask: bytes) -> dict[str, float | int]:
    """Measure mean horizontal+vertical RGB gradient magnitude inside `mask`."""
    w, h = image.width, image.height
    px = image.pixels
    grad_sum = 0.0
    count = 0
    for y in range(h - 1):
        row = y * w
        next_row = (y + 1) * w
        for x in range(w - 1):
            i = row + x
            if mask[i] == 0:
                continue
            r_idx = i + 1
            d_idx = next_row + x
            if mask[r_idx] == 0 or mask[d_idx] == 0:
                continue
            o = i * 4
            if px[o + 3] == 0:
                continue
            or_ = r_idx * 4
            od = d_idx * 4
            gx = abs(px[o] - px[or_]) + abs(px[o + 1] - px[or_ + 1]) + abs(px[o + 2] - px[or_ + 2])
            gy = abs(px[o] - px[od]) + abs(px[o + 1] - px[od + 1]) + abs(px[o + 2] - px[od + 2])
            grad_sum += (gx + gy) * 0.5
            count += 1
    return {
        "interior_sample_count": count,
        "mean_l1_gradient": round(grad_sum / count, 3) if count else 0.0,
    }


def compute_mask_boundary_seam_metrics(image: RgbaImage, mask: bytes) -> dict[str, float | int]:
    """Measure RGB gradient right across a mask's opaque boundary vs nearby interior."""
    w, h = image.width, image.height
    px = image.pixels
    cross_diffs: list[int] = []
    interior_diffs: list[int] = []

    for y in range(h):
        row = y * w
        for x in range(w):
            i = row + x
            if mask[i] == 0:
                continue
            oi = i * 4
            if px[oi + 3] == 0:
                continue
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    ni = ny * w + nx
                    on = ni * 4
                    if px[on + 3] == 0:
                        continue
                    diff = (
                        abs(px[oi] - px[on])
                        + abs(px[oi + 1] - px[on + 1])
                        + abs(px[oi + 2] - px[on + 2])
                    )
                    if mask[ni] == 0:
                        cross_diffs.append(diff)
                    else:
                        interior_diffs.append(diff)

    cross_mean = (sum(cross_diffs) / len(cross_diffs)) if cross_diffs else 0.0
    int_mean = (sum(interior_diffs) / len(interior_diffs)) if interior_diffs else 0.0
    ratio = (cross_mean / int_mean) if int_mean > 1e-6 else 0.0
    return {
        "boundary_pair_count": len(cross_diffs),
        "cross_boundary_mean_l1_rgb": round(cross_mean, 3),
        "interior_mean_l1_rgb": round(int_mean, 3),
        "seam_ratio": round(ratio, 4),
    }


def compute_invariance_metrics(
    reference: RgbaImage,
    candidate: RgbaImage,
    *,
    allowed_change_mask: bytes,
    region_mask_weights: bytes | None = None,
) -> dict[str, int]:
    """Verify strict 0-pixel invariants outside mask, outside lasso, transparent bg, and alpha."""
    if reference.width != candidate.width or reference.height != candidate.height:
        raise ValueError("Reference and candidate dimensions must match")
    n = reference.width * reference.height
    ref_px = reference.pixels
    cand_px = candidate.pixels

    outside_material_changed = 0
    outside_lasso_changed = 0
    transparent_bg_changed = 0
    alpha_mismatches = 0
    inside_allowed_changed = 0

    for i in range(n):
        o = i * 4
        ra = ref_px[o + 3]
        ca = cand_px[o + 3]
        if ra != ca:
            alpha_mismatches += 1
        if ra == 0:
            if cand_px[o : o + 4] != ref_px[o : o + 4] or cand_px[o : o + 4] != b"\x00\x00\x00\x00":
                transparent_bg_changed += 1
            continue
        changed = cand_px[o : o + 4] != ref_px[o : o + 4]
        if region_mask_weights is not None and region_mask_weights[i] == 0:
            if changed:
                outside_lasso_changed += 1
        if allowed_change_mask[i] == 0:
            if changed:
                outside_material_changed += 1
        else:
            if changed:
                inside_allowed_changed += 1

    return {
        "outside_material_changed_pixels": outside_material_changed,
        "outside_lasso_changed_pixels": outside_lasso_changed,
        "transparent_bg_changed_pixels": transparent_bg_changed,
        "alpha_mismatched_pixels": alpha_mismatches,
        "inside_allowed_changed_pixels": inside_allowed_changed,
    }


def compute_mask_pixel_drift(img_a: RgbaImage, img_b: RgbaImage, mask: bytes) -> dict[str, float | int]:
    """Measure pixel drift between two outputs restricted strictly to `mask > 0`."""
    n = img_a.width * img_a.height
    pa = img_a.pixels
    pb = img_b.pixels
    changed = 0
    checked = 0
    l1_sum = 0
    for i in range(n):
        if mask[i] == 0:
            continue
        checked += 1
        o = i * 4
        if pa[o : o + 4] != pb[o : o + 4]:
            changed += 1
            l1_sum += (
                abs(pa[o] - pb[o])
                + abs(pa[o + 1] - pb[o + 1])
                + abs(pa[o + 2] - pb[o + 2])
                + abs(pa[o + 3] - pb[o + 3])
            )
    return {
        "checked_pixels": checked,
        "changed_pixels": changed,
        "mean_l1": round(l1_sum / checked, 6) if checked else 0.0,
    }


# ---------------------------------------------------------------------------
# Dependency-free contact sheet renderer
# ---------------------------------------------------------------------------


def _draw_text_rgb(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    text: str,
    *,
    color: tuple[int, int, int] = (240, 240, 245),
    scale: int = 2,
) -> None:
    cx = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                for sy in range(scale):
                    py = y0 + gy * scale + sy
                    if py < 0 or py >= height:
                        continue
                    for sx in range(scale):
                        px = cx + gx * scale + sx
                        if 0 <= px < width:
                            o = (py * width + px) * 3
                            buf[o] = color[0]
                            buf[o + 1] = color[1]
                            buf[o + 2] = color[2]
        cx += 6 * scale


def _render_rgb_panel_on_checker(img: RgbaImage) -> bytes:
    """Render RGBA image over a light neutral checkerboard for visual inspection."""
    w, h = img.width, img.height
    src = img.pixels
    out = bytearray(w * h * 3)
    for y in range(h):
        row = y * w
        ty = (y >> 3) & 1
        for x in range(w):
            i = row + x
            o4 = i * 4
            o3 = i * 3
            a = src[o4 + 3]
            bg = 236 if (((x >> 3) & 1) ^ ty) == 0 else 214
            if a == 255:
                out[o3] = src[o4]
                out[o3 + 1] = src[o4 + 1]
                out[o3 + 2] = src[o4 + 2]
            elif a == 0:
                out[o3] = bg
                out[o3 + 1] = bg
                out[o3 + 2] = bg
            else:
                inv = 255 - a
                out[o3] = (src[o4] * a + bg * inv + 127) // 255
                out[o3 + 1] = (src[o4 + 1] * a + bg * inv + 127) // 255
                out[o3 + 2] = (src[o4 + 2] * a + bg * inv + 127) // 255
    return bytes(out)


def _crop_and_zoom_nearest_rgb(
    rgb: bytes,
    src_w: int,
    src_h: int,
    box: tuple[int, int, int, int],
    dst_w: int,
    dst_h: int,
) -> bytes:
    x0, y0, x1, y1 = box
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    out = bytearray(dst_w * dst_h * 3)
    for dy in range(dst_h):
        sy = min(src_h - 1, y0 + int((dy + 0.5) * bh / dst_h))
        for dx in range(dst_w):
            sx = min(src_w - 1, x0 + int((dx + 0.5) * bw / dst_w))
            so = (sy * src_w + sx) * 3
            do = (dy * dst_w + dx) * 3
            out[do : do + 3] = rgb[so : so + 3]
    return bytes(out)


def write_comparison_contact_sheet(
    path: Path,
    *,
    input_img: RgbaImage,
    whole_img: RgbaImage,
    crop_img: RgbaImage,
    narrow_box: tuple[int, int, int, int],
    fitting_box: tuple[int, int, int, int],
) -> None:
    """Write a 2-row comparison contact sheet: full frames on row 1, zoomed narrow+fitting insets on row 2."""
    panel_w = min(256, input_img.width)
    panel_h = min(256, input_img.height)
    pad = 12
    header_h = 26
    inset_h = max(96, panel_h // 2)

    cols = 3
    sheet_w = pad + cols * (panel_w + pad)
    sheet_h = pad + (header_h + panel_h + pad) + (header_h + inset_h + pad)
    canvas = bytearray([26, 28, 34] * (sheet_w * sheet_h))

    panels = [
        ("INPUT SKETCH", _render_rgb_panel_on_checker(input_img)),
        ("WHOLE CANVAS", _render_rgb_panel_on_checker(whole_img)),
        ("CROP UPSCALE DETAIL", _render_rgb_panel_on_checker(crop_img)),
    ]

    def _blit(src_rgb: bytes, sw: int, sh: int, dx0: int, dy0: int) -> None:
        src_row = sw * 3
        dst_row = sheet_w * 3
        for y in range(sh):
            d = (dy0 + y) * dst_row + dx0 * 3
            s = y * src_row
            canvas[d : d + src_row] = src_rgb[s : s + src_row]

    for col_idx, (label, panel_rgb) in enumerate(panels):
        px0 = pad + col_idx * (panel_w + pad)
        py0 = pad
        _draw_text_rgb(canvas, sheet_w, sheet_h, px0 + 2, py0 + 6, label, scale=2)
        thumb = _crop_and_zoom_nearest_rgb(
            panel_rgb,
            input_img.width,
            input_img.height,
            (0, 0, input_img.width, input_img.height),
            panel_w,
            panel_h,
        )
        _blit(thumb, panel_w, panel_h, px0, py0 + header_h)

        # Row 2: left half = zoomed narrow lace band, right half = zoomed small brass fitting
        iy0 = pad + header_h + panel_h + pad
        _draw_text_rgb(canvas, sheet_w, sheet_h, px0 + 2, iy0 + 6, "ZOOM: LACE / FITTING", scale=1)
        half_w = (panel_w - 4) // 2
        nb_zoom = _crop_and_zoom_nearest_rgb(
            panel_rgb, input_img.width, input_img.height, narrow_box, half_w, inset_h
        )
        fb_zoom = _crop_and_zoom_nearest_rgb(
            panel_rgb, input_img.width, input_img.height, fitting_box, panel_w - half_w - 4, inset_h
        )
        _blit(nb_zoom, half_w, inset_h, px0, iy0 + header_h)
        _blit(fb_zoom, panel_w - half_w - 4, inset_h, px0 + half_w + 4, iy0 + header_h)

    write_png_file(path, sheet_w, sheet_h, bytes(canvas), color_type=2)


# ---------------------------------------------------------------------------
# Main benchmark orchestrator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CropDetailBenchmarkConfig:
    size: int = 512
    mode: str = "finish"  # "finish" | "preview"
    backend: str = "stub"  # "stub" | "diffusers"
    device: str = "cpu"  # "cpu" | "cuda"
    dry_run: bool = False
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    dtype: str = "bf16"
    scheduler: str = "euler"
    local_files_only: bool = False
    seed: int = 42
    strength: float = 0.60
    steps: int = 24
    guidance_scale: float = 7.0
    min_area_ratio: float = 0.0
    max_area_ratio: float = 0.20
    context_pad_ratio: float = 0.35
    min_pad_px: int = 24
    target_crop_size: int = 512
    max_components: int = 4
    feather_px: int = 3
    include_wood_metal: bool = True
    output_dir: Path | None = None
    run_id: str | None = None


def _git_metadata() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return {"commit": sha, "branch": branch, "dirty": bool(status)}
    except Exception:
        return {"commit": "unknown", "branch": "unknown", "dirty": None}


def _compose_material_prompt(global_prompt: str, mat_prompt: str) -> str:
    g = global_prompt.strip()
    m = mat_prompt.strip()
    if g and m:
        return f"{g}, {m}"
    return g or m or "clean stylized game asset illustration"


def resolve_crop_detail_model_revision(
    *,
    backend_name: str,
    real_gpu_verified: bool,
    model_id: str,
    requested_revision: str | None = None,
    load_info: dict[str, Any] | None = None,
    pipe: Any = None,
    cache_dir: str | Path | None = None,
) -> str | None:
    """Resolve base SDXL commit SHA on real Diffusers/CUDA runs (strictly None on CPU stub/dry-run)."""
    if backend_name != "diffusers" or not real_gpu_verified:
        return None
    if isinstance(load_info, dict):
        from_info = load_info.get("model_revision")
        if isinstance(from_info, str) and from_info.strip():
            return from_info.strip()
    rev = resolve_hf_commit_hash(
        model_id,
        requested_revision=requested_revision,
        pipe=pipe,
        cache_dir=cache_dir,
    )
    return str(rev) if rev else None


def resolve_crop_detail_auxiliary_revisions(
    *,
    backend_name: str,
    real_gpu_verified: bool,
    lcm_lora_repo: str | None = DEFAULT_LCM_LORA_REPO,
    lcm_lora_revision: str | None = None,
    lcm_lora_loaded: bool = False,
    taesdxl_repo: str | None = DEFAULT_TAESDXL_REPO,
    taesdxl_loaded: bool = False,
    taesdxl_vae: Any = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve auxiliary HF commit SHAs (`lcm_lora_sdxl`, `taesdxl`) on real Diffusers/CUDA runs.

    Stays strictly `None` (`loaded=False`) on CPU `--dry-run` / `--backend stub`, and keeps
    `revision=None` for any auxiliary repo not loaded in the run.
    """
    is_real_diffusers = backend_name == "diffusers" and bool(real_gpu_verified)
    lcm_rev = (
        resolve_hf_commit_hash(
            lcm_lora_repo,
            requested_revision=lcm_lora_revision,
            cache_dir=cache_dir,
        )
        if (is_real_diffusers and lcm_lora_repo and lcm_lora_loaded)
        else None
    )
    taesdxl_rev = (
        resolve_hf_commit_hash(
            taesdxl_repo,
            pipe=taesdxl_vae,
            cache_dir=cache_dir,
        )
        if (is_real_diffusers and taesdxl_repo and taesdxl_loaded)
        else None
    )
    return {
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_lora_loaded) if is_real_diffusers else False,
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(taesdxl_loaded) if is_real_diffusers else False,
        },
    }


def run_crop_detail_comparison(
    config: CropDetailBenchmarkConfig,
    *,
    backend: CropDetailBackend | None = None,
    command_line: str | None = None,
) -> dict[str, Any]:
    """Execute the full Issue #76 comparison suite and write manifest + summary + PNGs."""
    t_suite_0 = time.perf_counter()

    if backend is None:
        if config.dry_run or config.backend == "stub":
            exec_mode = "dry_run" if config.dry_run else "stub"
            backend = StubCropDetailBackend(execution_mode=exec_mode)
        else:
            backend = DiffusersCropDetailBackend(
                model_id=config.model_id,
                model_revision=config.model_revision,
                dtype=config.dtype,
                scheduler=config.scheduler,
                device=config.device,
                local_files_only=config.local_files_only,
            )

    load_info = backend.load()
    effective_backend_name = str(load_info.get("backend", config.backend))
    resolved_model_id = str(load_info.get("model_id", config.model_id))
    resolved_model_revision = resolve_crop_detail_model_revision(
        backend_name=effective_backend_name,
        real_gpu_verified=bool(backend.real_gpu_verified),
        model_id=config.model_id,
        requested_revision=config.model_revision,
        load_info=load_info,
        pipe=getattr(backend, "_pipe", None),
    )
    tiny_vae_mgr = getattr(backend, "_tiny_vae_mgr", None)
    tiny_vae_obj = getattr(tiny_vae_mgr, "tiny_vae", None) if tiny_vae_mgr is not None else None
    auxiliary_model_revisions = resolve_crop_detail_auxiliary_revisions(
        backend_name=effective_backend_name,
        real_gpu_verified=bool(backend.real_gpu_verified),
        lcm_lora_repo=load_info.get("lcm_lora_repo", DEFAULT_LCM_LORA_REPO),
        lcm_lora_revision=load_info.get("lcm_lora_revision"),
        lcm_lora_loaded=bool(load_info.get("lcm_lora_loaded", False)),
        taesdxl_repo=load_info.get("taesdxl_repo", DEFAULT_TAESDXL_REPO),
        taesdxl_loaded=bool(load_info.get("taesdxl_loaded", False)),
        taesdxl_vae=tiny_vae_obj,
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = config.run_id or f"crop_detail_{ts}_{config.size}_{config.mode}_{backend.execution_mode}"
    out_dir = config.output_dir or (Path(__file__).resolve().parent / "runs" / run_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build deterministic #76 fixture
    fixture = render_crop_detail_fixture(size=config.size)
    original_base_snapshot = bytes(fixture.image.pixels)

    # Pass 1: Whole-canvas baseline (per-material passes composited at whole-canvas scale with fixed prompt/seed/strength)
    whole_prompt = _compose_material_prompt(
        fixture.global_prompt,
        f"{DEFAULT_CLOTH_PROMPT}, {DEFAULT_LACE_PROMPT}, {DEFAULT_METAL_PROMPT}",
    )
    whole_stats = backend.stylize_rgb(
        fixture.image,
        prompt=whole_prompt,
        negative_prompt=fixture.negative_prompt,
        seed=config.seed,
        strength=config.strength,
        steps=config.steps,
        guidance_scale=config.guidance_scale,
    )
    whole_rgba = compose_output_rgba(fixture.image, whole_stats.rgb_bytes)

    # Pass 2: Small-region crop-upscale-detail refinement on top of whole-canvas output
    crop_gpu_ms_list: list[float] = []
    crop_vram_alloc_list: list[float] = []
    crop_vram_res_list: list[float] = []

    def _gen_crop(
        crop_img: RgbaImage,
        _crop_mask: bytes,
        _roi: CropRoiPlan,
        material: CropDetailMaterial,
    ) -> bytes:
        stats = backend.stylize_rgb(
            crop_img,
            prompt=_compose_material_prompt(fixture.global_prompt, material.prompt),
            negative_prompt=fixture.negative_prompt,
            seed=config.seed,
            strength=config.strength,
            steps=config.steps,
            guidance_scale=config.guidance_scale,
        )
        crop_gpu_ms_list.append(stats.gpu_ms)
        if stats.peak_vram_allocated_mb is not None:
            crop_vram_alloc_list.append(stats.peak_vram_allocated_mb)
        if stats.peak_vram_reserved_mb is not None:
            crop_vram_res_list.append(stats.peak_vram_reserved_mb)
        return stats.rgb_bytes

    crop_result = run_crop_detail_refinement(
        whole_rgba,
        fixture.detail_materials,
        _gen_crop,
        min_area_ratio=config.min_area_ratio,
        max_area_ratio=config.max_area_ratio,
        context_pad_ratio=config.context_pad_ratio,
        min_pad_px=config.min_pad_px,
        target_crop_size=config.target_crop_size,
        max_components=config.max_components,
        feather_px=config.feather_px,
    )
    crop_rgba = crop_result.image

    # Pass 3: Lasso-scoped crop-detail refinement directly over fixture.image
    def _gen_crop_stateless(
        crop_img: RgbaImage,
        _crop_mask: bytes,
        _roi: CropRoiPlan,
        material: CropDetailMaterial,
    ) -> bytes:
        return backend.stylize_rgb(
            crop_img,
            prompt=_compose_material_prompt(fixture.global_prompt, material.prompt),
            negative_prompt=fixture.negative_prompt,
            seed=config.seed,
            strength=config.strength,
            steps=config.steps,
            guidance_scale=config.guidance_scale,
        ).rgb_bytes

    lasso_result = run_crop_detail_refinement(
        fixture.image,
        fixture.detail_materials,
        _gen_crop_stateless,
        region_mask_weights=fixture.lasso_mask,
        min_area_ratio=config.min_area_ratio,
        max_area_ratio=config.max_area_ratio,
        context_pad_ratio=config.context_pad_ratio,
        min_pad_px=config.min_pad_px,
        target_crop_size=config.target_crop_size,
        max_components=config.max_components,
        feather_px=config.feather_px,
    )
    lasso_rgba = lasso_result.image

    # Pass 4: Stroke-addition replay stability (before vs after adding unrelated cloth stroke)
    before_stroke_res = run_crop_detail_refinement(
        fixture.image,
        fixture.detail_materials,
        _gen_crop_stateless,
        min_area_ratio=config.min_area_ratio,
        max_area_ratio=config.max_area_ratio,
        context_pad_ratio=config.context_pad_ratio,
        min_pad_px=config.min_pad_px,
        target_crop_size=config.target_crop_size,
        max_components=config.max_components,
        feather_px=config.feather_px,
    )
    with_stroke_base = apply_unrelated_stroke(fixture.image, fixture.unrelated_stroke_box)
    after_stroke_res = run_crop_detail_refinement(
        with_stroke_base,
        fixture.detail_materials,
        _gen_crop_stateless,
        min_area_ratio=config.min_area_ratio,
        max_area_ratio=config.max_area_ratio,
        context_pad_ratio=config.context_pad_ratio,
        min_pad_px=config.min_pad_px,
        target_crop_size=config.target_crop_size,
        max_components=config.max_components,
        feather_px=config.feather_px,
    )

    # Verify original base image was NEVER mutated in place
    base_image_mutated = fixture.image.pixels != original_base_snapshot

    # Compute per-region detail & seam metrics (whole-canvas vs crop-detail)
    region_comparison: dict[str, Any] = {}
    for reg_name in ("wide_band", "narrow_band", "edge_band", "fitting_a", "fitting_b"):
        rmask = fixture.region_masks[reg_name]
        region_comparison[reg_name] = {
            "whole_canvas_detail": compute_region_detail_energy(whole_rgba, rmask),
            "crop_detail_detail": compute_region_detail_energy(crop_rgba, rmask),
            "whole_canvas_seam": compute_mask_boundary_seam_metrics(whole_rgba, rmask),
            "crop_detail_seam": compute_mask_boundary_seam_metrics(crop_rgba, rmask),
        }

    # Invariance checks
    crop_invariance = compute_invariance_metrics(
        whole_rgba,
        crop_rgba,
        allowed_change_mask=fixture.region_masks["small_detail_union"],
    )
    lasso_allowed = bytes(
        min(a, b) for a, b in zip(fixture.region_masks["small_detail_union"], fixture.lasso_mask)
    )
    lasso_invariance = compute_invariance_metrics(
        fixture.image,
        lasso_rgba,
        allowed_change_mask=lasso_allowed,
        region_mask_weights=fixture.lasso_mask,
    )
    stroke_stability: dict[str, dict[str, Any]] = {}
    for reg_name in ("narrow_band", "edge_band", "fitting_a", "fitting_b"):
        drift = compute_mask_pixel_drift(
            before_stroke_res.image,
            after_stroke_res.image,
            fixture.region_masks[reg_name],
        )
        reg_box = fixture.region_boxes[reg_name]
        matched_rois = [
            roi
            for roi in before_stroke_res.rois
            if roi.qualifies and _box_overlap_pixels(roi.mask_bbox, reg_box) > 0
        ]
        overlap_px = sum(
            _box_overlap_pixels(roi.crop_bbox, fixture.unrelated_stroke_box)
            for roi in matched_rois
        )
        stroke_stability[reg_name] = {
            **drift,
            "crop_bbox": list(matched_rois[0].crop_bbox) if matched_rois else None,
            "unrelated_stroke_box": list(fixture.unrelated_stroke_box),
            "crop_bbox_overlap_pixels": overlap_px,
            "crop_bbox_overlaps_unrelated_stroke": overlap_px > 0,
        }
    unrelated_regions_changed_total = sum(
        int(v["changed_pixels"]) for v in stroke_stability.values()
    )
    any_crop_bbox_overlaps_unrelated_stroke = any(
        bool(v["crop_bbox_overlaps_unrelated_stroke"]) for v in stroke_stability.values()
    )

    # Pass 5: Issue #48 adjacent wood/metal boundary comparison
    wood_metal_report: dict[str, Any] | None = None
    prompt_token_estimates: dict[str, int] = {
        "whole_canvas": estimate_clip_token_count(whole_prompt),
        "cloth_crop": estimate_clip_token_count(
            _compose_material_prompt(fixture.global_prompt, DEFAULT_CLOTH_PROMPT)
        ),
        "lace_crop": estimate_clip_token_count(
            _compose_material_prompt(fixture.global_prompt, DEFAULT_LACE_PROMPT)
        ),
        "metal_crop": estimate_clip_token_count(
            _compose_material_prompt(fixture.global_prompt, DEFAULT_METAL_PROMPT)
        ),
        "negative": estimate_clip_token_count(fixture.negative_prompt),
    }
    if config.include_wood_metal:
        wm_fix = render_adjacent_wood_metal_1024(same_color=False, size=config.size)
        # Small metal clasp ROI abutting the wood/metal seam on the metal side strictly (x >= seam_x)
        clasp_mask = bytearray(wm_fix.width * wm_fix.height)
        cx0 = wm_fix.seam_x
        cx1 = min(wm_fix.width, wm_fix.seam_x + max(12, int(round(0.08 * wm_fix.width))))
        cy0 = max(0, int(round(0.42 * wm_fix.height)))
        cy1 = min(wm_fix.height, int(round(0.58 * wm_fix.height)))
        for y in range(cy0, cy1):
            row = y * wm_fix.width
            for x in range(cx0, cx1):
                if wm_fix.mat_metal_mask[row + x] > 0:
                    clasp_mask[row + x] = 255
        clasp_mat = CropDetailMaterial(
            material_id="mat_metal_seam_clasp",
            name="Seam Metal Clasp",
            prompt=wm_fix.metal_prompt,
            mask_weights=bytes(clasp_mask),
        )
        wm_whole_prompt = _compose_material_prompt(fixture.global_prompt, wm_fix.metal_prompt)
        prompt_token_estimates["wood_metal_whole"] = estimate_clip_token_count(wm_whole_prompt)
        prompt_token_estimates["wood_metal_clasp"] = estimate_clip_token_count(
            _compose_material_prompt(fixture.global_prompt, clasp_mat.prompt)
        )
        wm_whole_stats = backend.stylize_rgb(
            wm_fix.image,
            prompt=wm_whole_prompt,
            negative_prompt=wm_fix.negative_prompt,
            seed=config.seed,
            strength=config.strength,
            steps=config.steps,
            guidance_scale=config.guidance_scale,
        )
        wm_whole_rgba = compose_output_rgba(wm_fix.image, wm_whole_stats.rgb_bytes)
        wm_crop_res = run_crop_detail_refinement(
            wm_whole_rgba,
            [clasp_mat],
            _gen_crop_stateless,
            min_area_ratio=config.min_area_ratio,
            max_area_ratio=config.max_area_ratio,
            context_pad_ratio=config.context_pad_ratio,
            min_pad_px=config.min_pad_px,
            target_crop_size=config.target_crop_size,
            max_components=config.max_components,
            feather_px=config.feather_px,
        )
        wood_bleed = compute_mask_pixel_drift(wm_whole_rgba, wm_crop_res.image, wm_fix.mat_wood_mask)
        wood_metal_report = {
            "dimensions": {"width": wm_fix.width, "height": wm_fix.height},
            "seam_x": wm_fix.seam_x,
            "clasp_rois_processed": wm_crop_res.rois_processed,
            "clasp_scale_factors": [round(s, 4) for s in wm_crop_res.scale_factors],
            "wood_side_changed_pixels": wood_bleed["changed_pixels"],
            "whole_canvas_seam": compute_seam_discontinuity_metrics(
                wm_whole_rgba,
                seam_x=wm_fix.seam_x,
                seam_y_range=wm_fix.seam_y_range,
                mat_wood_mask=wm_fix.mat_wood_mask,
                mat_metal_mask=wm_fix.mat_metal_mask,
            ),
            "crop_detail_seam": compute_seam_discontinuity_metrics(
                wm_crop_res.image,
                seam_x=wm_fix.seam_x,
                seam_y_range=wm_fix.seam_y_range,
                mat_wood_mask=wm_fix.mat_wood_mask,
                mat_metal_mask=wm_fix.mat_metal_mask,
            ),
        }

    # Save PNG outputs & contact sheet
    p_input = out_dir / "input_fixture.png"
    p_whole = out_dir / "whole_canvas.png"
    p_crop = out_dir / "crop_detail.png"
    p_lasso = out_dir / "crop_detail_lasso.png"
    p_contact = out_dir / "contact_sheet_crop_detail.png"

    write_png_file(p_input, fixture.image.width, fixture.image.height, fixture.image.pixels)
    write_png_file(p_whole, whole_rgba.width, whole_rgba.height, whole_rgba.pixels)
    write_png_file(p_crop, crop_rgba.width, crop_rgba.height, crop_rgba.pixels)
    write_png_file(p_lasso, lasso_rgba.width, lasso_rgba.height, lasso_rgba.pixels)
    write_comparison_contact_sheet(
        p_contact,
        input_img=fixture.image,
        whole_img=whole_rgba,
        crop_img=crop_rgba,
        narrow_box=fixture.region_boxes["narrow_band"],
        fitting_box=fixture.region_boxes["fitting_b"],
    )

    peak_vram_alloc = (
        max(
            [v for v in [whole_stats.peak_vram_allocated_mb, *crop_vram_alloc_list] if v is not None],
            default=None,
        )
    )
    peak_vram_res = (
        max(
            [v for v in [whole_stats.peak_vram_reserved_mb, *crop_vram_res_list] if v is not None],
            default=None,
        )
    )

    # Recommendation scaffold grounded in ROI telemetry & verification state
    recommendation = {
        "apply_area_ratio_max": config.max_area_ratio,
        "preview_mode_policy": (
            "Skip crop-upscale-detail during fast auto-preview (keep single-pass low latency) "
            "or restrict to <=1 component when explicitly requested."
        ),
        "finish_mode_policy": (
            f"Enable crop-upscale-detail for material components with area_ratio <= {config.max_area_ratio:.2f} "
            f"(up to max_components={config.max_components}, target_crop_size={config.target_crop_size}, "
            f"feather_px={config.feather_px})."
        ),
        "gpu_verification_note": (
            "Verified on real GPU."
            if backend.real_gpu_verified
            else "CPU dry-run/stub only: perceptual quality & real A100 latency/VRAM require "
            "`--backend diffusers --device cuda` on NVIDIA A100/H100."
        ),
    }

    suite_wall_ms = round((time.perf_counter() - t_suite_0) * 1000.0, 3)

    artifact_entries = {
        "input_fixture_png": {"path": str(p_input), "sha256": sha256_file(p_input)},
        "whole_canvas_png": {"path": str(p_whole), "sha256": sha256_file(p_whole)},
        "crop_detail_png": {"path": str(p_crop), "sha256": sha256_file(p_crop)},
        "crop_detail_lasso_png": {"path": str(p_lasso), "sha256": sha256_file(p_lasso)},
        "contact_sheet_png": {"path": str(p_contact), "sha256": sha256_file(p_contact)},
    }
    png_files_list = [
        {
            "name": key,
            "path": entry["path"],
            "relative_path": Path(entry["path"]).relative_to(out_dir).as_posix(),
            "sha256": entry["sha256"],
        }
        for key, entry in artifact_entries.items()
    ]

    manifest: dict[str, Any] = {
        "schema_version": "crop_detail_compare_v1",
        "issue": 76,
        "parent_issue": 72,
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "execution_mode": backend.execution_mode,
        "real_gpu_verified": backend.real_gpu_verified,
        "model_id": resolved_model_id,
        "model_revision": resolved_model_revision,
        "auxiliary_model_revisions": auxiliary_model_revisions,
        "command": command_line or " ".join(shlex.quote(a) for a in sys.argv),
        "git": _git_metadata(),
        "environment": {
            **_collect_environment_info(),
            "crop_detail_backends": crop_detail_backends(),
            "backend_load": load_info,
        },
        "config": {
            "size": config.size,
            "mode": config.mode,
            "backend": config.backend,
            "device": config.device,
            "dry_run": config.dry_run,
            "model_id": resolved_model_id,
            "model_revision": resolved_model_revision,
            "seed": config.seed,
            "strength": config.strength,
            "steps": config.steps,
            "guidance_scale": config.guidance_scale,
            "min_area_ratio": config.min_area_ratio,
            "max_area_ratio": config.max_area_ratio,
            "context_pad_ratio": config.context_pad_ratio,
            "min_pad_px": config.min_pad_px,
            "target_crop_size": config.target_crop_size,
            "max_components": config.max_components,
            "feather_px": config.feather_px,
            "include_wood_metal": config.include_wood_metal,
            "global_prompt": fixture.global_prompt,
            "negative_prompt": fixture.negative_prompt,
            "cloth_prompt": DEFAULT_CLOTH_PROMPT,
            "lace_prompt": DEFAULT_LACE_PROMPT,
            "metal_prompt": DEFAULT_METAL_PROMPT,
            "prompt_token_estimates": prompt_token_estimates,
        },
        "timings": {
            "whole_canvas_gpu_ms": whole_stats.gpu_ms,
            "whole_canvas_wall_ms": whole_stats.wall_ms,
            "whole_canvas_timing_method": whole_stats.timing_method,
            "crop_detail_total_ms": crop_result.timing_ms,
            "crop_detail_stage_ms": crop_result.telemetry.stage_timings_ms,
            "crop_detail_gen_gpu_ms_sum": round(sum(crop_gpu_ms_list), 3),
            "suite_wall_ms": suite_wall_ms,
            "peak_vram_allocated_mb": peak_vram_alloc,
            "peak_vram_reserved_mb": peak_vram_res,
        },
        "crop_detail_telemetry": crop_result.telemetry.to_dict(),
        "lasso_telemetry": lasso_result.telemetry.to_dict(),
        "region_comparison": region_comparison,
        "invariants": {
            "outside_material_changed_pixels": crop_invariance["outside_material_changed_pixels"],
            "outside_lasso_changed_pixels": lasso_invariance["outside_lasso_changed_pixels"],
            "transparent_bg_changed_pixels": (
                crop_invariance["transparent_bg_changed_pixels"]
                + lasso_invariance["transparent_bg_changed_pixels"]
            ),
            "alpha_mismatched_pixels": (
                crop_invariance["alpha_mismatched_pixels"]
                + lasso_invariance["alpha_mismatched_pixels"]
            ),
            "base_image_mutated": base_image_mutated,
            "unrelated_regions_changed_pixels": unrelated_regions_changed_total,
            "crop_bbox_overlaps_unrelated_stroke": any_crop_bbox_overlaps_unrelated_stroke,
            "all_invariants_passed": (
                crop_invariance["outside_material_changed_pixels"] == 0
                and lasso_invariance["outside_lasso_changed_pixels"] == 0
                and crop_invariance["transparent_bg_changed_pixels"] == 0
                and lasso_invariance["transparent_bg_changed_pixels"] == 0
                and crop_invariance["alpha_mismatched_pixels"] == 0
                and lasso_invariance["alpha_mismatched_pixels"] == 0
                and (not base_image_mutated)
                and unrelated_regions_changed_total == 0
                and (not any_crop_bbox_overlaps_unrelated_stroke)
            ),
        },
        "stroke_addition_stability": stroke_stability,
        "wood_metal_boundary": wood_metal_report,
        "recommendation": recommendation,
        "artifacts": {
            "output_dir": str(out_dir),
            **artifact_entries,
            "png_files": png_files_list,
        },
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        f"# Issue #76 Crop-Detail Comparison Summary (`{run_id}`)",
        "",
        f"- **Execution mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Model**: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- **Canvas**: `{config.size}x{config.size}` | **Target crop**: `{config.target_crop_size}` | **Feather**: `{config.feather_px} px`",
        f"- **Fixed parameters**: `seed={config.seed}`, `strength={config.strength}`, `steps={config.steps}`, `guidance_scale={config.guidance_scale}`",
        f"- **ROIs processed**: `{crop_result.rois_processed}` | **Scale factors**: `{[round(s, 3) for s in crop_result.scale_factors]}`",
        f"- **Skipped**: `{crop_result.skipped_reasons}`",
        "",
        "## Invariance & Stability Checks",
        "",
        "| Check | Value | Expected |",
        "| --- | ---: | ---: |",
        f"| Outside-material changed pixels | {manifest['invariants']['outside_material_changed_pixels']} | 0 |",
        f"| Outside-lasso changed pixels | {manifest['invariants']['outside_lasso_changed_pixels']} | 0 |",
        f"| Transparent background changed pixels | {manifest['invariants']['transparent_bg_changed_pixels']} | 0 |",
        f"| Straight-alpha mismatched pixels | {manifest['invariants']['alpha_mismatched_pixels']} | 0 |",
        f"| Stroke-addition unrelated drift pixels | {manifest['invariants']['unrelated_regions_changed_pixels']} | 0 |",
        f"| Unrelated stroke overlaps any ROI crop_bbox | {manifest['invariants']['crop_bbox_overlaps_unrelated_stroke']} | False |",
        f"| Base image mutated in-place | {manifest['invariants']['base_image_mutated']} | False |",
        "",
        "## Per-Region Detail & Seam Comparison",
        "",
        "| Region | Whole Grad L1 | Crop-Detail Grad L1 | Whole Seam Ratio | Crop-Detail Seam Ratio |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for reg_name, comp in region_comparison.items():
        summary_lines.append(
            f"| `{reg_name}` | {comp['whole_canvas_detail']['mean_l1_gradient']:.3f} "
            f"| {comp['crop_detail_detail']['mean_l1_gradient']:.3f} "
            f"| {comp['whole_canvas_seam']['seam_ratio']:.4f} "
            f"| {comp['crop_detail_seam']['seam_ratio']:.4f} |"
        )
    if wood_metal_report is not None:
        summary_lines.extend(
            [
                "",
                "## Issue #48 Wood/Metal Boundary Check",
                "",
                f"- Clasp ROIs processed: `{wood_metal_report['clasp_rois_processed']}` (`scale_factors={wood_metal_report['clasp_scale_factors']}`)",
                f"- Wood-side changed pixels (bleed): `{wood_metal_report['wood_side_changed_pixels']}` (expected `0`)",
                f"- Whole seam discontinuity ratio: `{wood_metal_report['whole_canvas_seam']['seam_discontinuity_ratio']}`",
                f"- Crop-detail seam discontinuity ratio: `{wood_metal_report['crop_detail_seam']['seam_discontinuity_ratio']}`",
            ]
        )
    summary_lines.extend(
        [
            "",
            "## Timings & Policy Note",
            "",
            f"- Whole-canvas wall ms: `{whole_stats.wall_ms:.3f}` | Crop-detail total ms: `{crop_result.timing_ms:.3f}`",
            f"- Peak VRAM allocated MiB: `{peak_vram_alloc}`",
            f"- {recommendation['gpu_verification_note']}",
            "",
        ]
    )
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Issue #76 benchmark: whole-canvas vs small-region crop-upscale-detail."
    )
    parser.add_argument("--dry-run", action="store_true", help="Run CPU dry-run verification (no GPU required).")
    parser.add_argument("--backend", choices=("stub", "diffusers"), default="stub", help="Inference backend.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Execution device.")
    parser.add_argument("--size", type=int, default=512, help="Square canvas size (e.g. 512 or 1024).")
    parser.add_argument("--mode", choices=("finish", "preview"), default="finish", help="Generation mode.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed.")
    parser.add_argument("--strength", type=float, default=0.60, help="Fixed img2img denoising strength.")
    parser.add_argument("--steps", type=int, default=24, help="Fixed denoising step count.")
    parser.add_argument("--guidance-scale", type=float, default=7.0, help="Fixed CFG guidance scale.")
    parser.add_argument("--min-area-ratio", type=float, default=0.0, help="Min material area ratio.")
    parser.add_argument("--max-area-ratio", type=float, default=0.20, help="Max area ratio for small-region crop.")
    parser.add_argument("--context-pad-ratio", type=float, default=0.35, help="Context padding ratio.")
    parser.add_argument("--min-pad-px", type=int, default=24, help="Minimum context padding in pixels.")
    parser.add_argument("--target-crop-size", type=int, default=512, help="Target upscaled crop size (multiple of 8).")
    parser.add_argument("--max-components", type=int, default=4, help="Maximum connected components per material.")
    parser.add_argument("--feather-px", type=int, default=3, help="Inward seam feather width in pixels.")
    parser.add_argument("--no-wood-metal", action="store_true", help="Skip Issue #48 wood/metal seam check.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="HuggingFace SDXL model ID.")
    parser.add_argument("--model-revision", default=None, help="Optional HuggingFace SDXL revision / commit SHA.")
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Torch dtype for diffusers.")
    parser.add_argument("--scheduler", choices=VALID_SCHEDULERS, default="euler", help="Scheduler for diffusers.")
    parser.add_argument("--local-files-only", action="store_true", help="Disallow network download in diffusers.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output run directory.")
    parser.add_argument("--run-id", default=None, help="Optional custom run identifier.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.size < 64 or args.size > 4096:
        print(f"ERROR: --size must be in [64, 4096], got {args.size}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    if not (0.05 <= args.strength <= 1.0):
        print(f"ERROR: --strength must be in [0.05, 1.0], got {args.strength}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR

    effective_backend = "stub" if args.dry_run else args.backend
    effective_device = "cpu" if args.dry_run else args.device

    cfg = CropDetailBenchmarkConfig(
        size=args.size,
        mode=args.mode,
        backend=effective_backend,
        device=effective_device,
        dry_run=args.dry_run,
        model_id=args.model_id,
        model_revision=args.model_revision,
        dtype=args.dtype,
        scheduler=args.scheduler,
        local_files_only=args.local_files_only,
        seed=args.seed,
        strength=args.strength,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        min_area_ratio=args.min_area_ratio,
        max_area_ratio=args.max_area_ratio,
        context_pad_ratio=args.context_pad_ratio,
        min_pad_px=args.min_pad_px,
        target_crop_size=args.target_crop_size,
        max_components=args.max_components,
        feather_px=args.feather_px,
        include_wood_metal=not args.no_wood_metal,
        output_dir=args.output_dir,
        run_id=args.run_id,
    )

    try:
        manifest = run_crop_detail_comparison(cfg)
    except EnvironmentPolicyError as exc:
        print(f"POLICY ERROR: {exc}", file=sys.stderr)
        return EXIT_ENV_POLICY_ERROR
    except ValueError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    except Exception as exc:
        print(f"RUNTIME ERROR: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    print(
        json.dumps(
            {
                "run_id": manifest["run_id"],
                "execution_mode": manifest["execution_mode"],
                "real_gpu_verified": manifest["real_gpu_verified"],
                "output_dir": manifest["artifacts"]["output_dir"],
                "rois_processed": manifest["crop_detail_telemetry"]["rois_processed"],
                "scale_factors": manifest["crop_detail_telemetry"]["scale_factors"],
                "skipped_reasons": manifest["crop_detail_telemetry"]["skipped_reasons"],
                "invariants": manifest["invariants"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
