#!/usr/bin/env python3
"""Reproducible Issue #86 coarse-layout & color-guided object synthesis comparison harness.

Evaluates all 4 Issue #86 benchmark suites across multiple seeds (default: `[42, 101, 202]`)
and both `preview` and `finish` modes:
1. **Text-only contrast** on the IDENTICAL light-blue circle at bottom-left:
   - `コルク栓のある丸いガラスの薬瓶` (round corked glass potion bottle)
   - `六角柱の水晶` (faceted hexagonal prism crystal)
2. **Reference-only contrast** on adjacent same-color (`#6ECDF5`) objects (`mat_potion` + `mat_crystal`):
   - Floral ornament reference vs vertical-stripe reference on `mat_potion` only
   - Conflicting red-bottle reference photo on light-blue `mat_potion` (base color priority)
   - Verifies **0 pixel bleed** onto the adjacent same-color crystal!
3. **Hand-drawn perturbation contrast**:
   - Move to top-right, scale up (`1.35x`), recolor pink (`#F472B6`), and jagged-contour
     perturbation invariance (high-frequency edge spikes smoothed out in coarse guide so
     brush bumps never lock onto the bottle contour).
4. **Lasso / layer & selective-regeneration isolation**:
   - Lasso mask covering only `mat_potion` -> **0 changed pixels** outside lasso.
   - Selective regeneration after confirming both objects -> `diff_dirty_object_ids` marks
     ONLY the edited object dirty and leaves the confirmed sibling with **0 changed pixels**.
   - Interior handle-hole preservation check (`取っ手付きの陶器マグカップ`).

Supports:
- `--dry-run` / `--backend stub` on CPU now (`execution_mode="dry_run"`, `real_gpu_verified=false`)
  for pipeline, invariant, metric, and artifact verification (NOT GPU image quality!).
- `--backend diffusers --device cuda` on NVIDIA A100/H100 later (enforces
  `check_allowed_gpu_name`, records `torch.cuda.Event` latency and peak VRAM).

Usage:
    # CPU dry-run verification:
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/compare_layout_synthesis.py \
        --dry-run --output-dir experiments/runs/issue86-cpu-dryrun

    # Real NVIDIA A100/H100 benchmark:
    .venv-gpu/bin/python experiments/compare_layout_synthesis.py \
        --backend diffusers --device cuda --dtype bf16 \
        --output-dir experiments/runs/issue86-a100
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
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
    VALID_DTYPES,
    check_allowed_gpu_name,
    compose_output_rgba,
    composite_rgba_over_rgb,
)
from server.inference.layout_synthesis import (
    CoarseColorGuidanceConfig,
    ConflictResolutionPolicy,
    DiffusersLayoutObjectSynthesizer,
    StubLayoutObjectSynthesizer,
    build_object_synthesis_plan,
    compose_object_synthesis_results,
    compute_object_layout_fingerprints,
    diff_dirty_object_ids,
    extract_object_layouts,
    run_layout_guided_synthesis,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import MaterialSpec, ReferenceImageSpec

LIGHT_BLUE_RGB: tuple[int, int, int] = (110, 205, 245)
LIGHT_BLUE_HEX = "#6ECDF5"
PINK_RGB: tuple[int, int, int] = (244, 114, 182)
PINK_HEX = "#F472B6"

JP_POTION_PROMPT = "コルク栓のある丸いガラスの薬瓶"
JP_CRYSTAL_PROMPT = "六角柱の水晶"
JP_MUG_PROMPT = "取っ手付きの陶器マグカップ"

DEFAULT_SEEDS: tuple[int, ...] = (42, 101, 202)
DEFAULT_MODES: tuple[str, ...] = ("preview", "finish")
DEFAULT_IP_ADAPTER_REPO = "h94/IP-Adapter"
DEFAULT_IP_ADAPTER_SUBFOLDER = "sdxl_models"
DEFAULT_IP_ADAPTER_WEIGHT_NAME = "ip-adapter_sdxl.bin"

# Minimal 5x7 uppercase bitmap font for zero-dependency contact-sheet titles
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


# ---------------------------------------------------------------------------
# Deterministic Issue #86 synthetic rough-blob & reference-image generators
# ---------------------------------------------------------------------------


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def render_rough_circle_blob(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int],
    *,
    jagged_amp: float = 0.0,
    jagged_freq: int = 11,
) -> tuple[RgbaImage, bytes]:
    """Render a rough hand-drawn circular blob (optionally perturbed with jagged brush bumps)."""
    px = bytearray(width * height * 4)
    mask = bytearray(width * height)
    r_c, g_c, b_c = rgb

    max_r = radius * (1.0 + abs(jagged_amp)) + 3.0
    y0 = max(0, int(math.floor(cy - max_r)))
    y1 = min(height, int(math.ceil(cy + max_r)) + 1)
    x0 = max(0, int(math.floor(cx - max_r)))
    x1 = min(width, int(math.ceil(cx + max_r)) + 1)

    for y in range(y0, y1):
        dy = (y + 0.5) - cy
        row = y * width
        for x in range(x0, x1):
            dx = (x + 0.5) - cx
            dist = math.hypot(dx, dy)
            eff_r = radius
            if jagged_amp > 0.0 and dist > 0.01:
                ang = math.atan2(dy, dx)
                # Zero-mean high-frequency spiky brush jitter keeping mean radius & centroid stable
                jitter = 0.65 * math.sin(jagged_freq * ang) + 0.35 * math.cos((jagged_freq + 6) * ang + 0.7)
                eff_r = radius * (1.0 + jagged_amp * jitter)
            sdf = dist - eff_r
            if sdf >= 1.0:
                continue
            a = 255 if sdf <= -0.5 else _clamp8((1.0 - sdf) / 1.5 * 255.0)
            if a <= 0:
                continue
            idx = row + x
            o4 = idx * 4
            px[o4] = r_c
            px[o4 + 1] = g_c
            px[o4 + 2] = b_c
            px[o4 + 3] = a
            mask[idx] = 255

    return RgbaImage(width=width, height=height, pixels=bytes(px)), bytes(mask)


def make_material_spec(
    material_id: str,
    name: str,
    prompt: str,
    hex_color: str,
    mask_weights: bytes,
    width: int,
    height: int,
    opacity: float = 1.0,
) -> MaterialSpec:
    return MaterialSpec(
        id=material_id,
        name=name,
        prompt=prompt,
        color=hex_color.upper(),
        palette_colors=(hex_color.upper(),),
        opacity=opacity,
        mask_image=mask_weights_to_rgba_image(width, height, mask_weights),
        mask_weights=mask_weights,
    )


def merge_rgba_layers(width: int, height: int, layers: Sequence[RgbaImage]) -> RgbaImage:
    """Merge non-overlapping RGBA layers into one canvas."""
    out = bytearray(width * height * 4)
    for layer in layers:
        src = layer.pixels
        for i in range(0, len(src), 4):
            if src[i + 3] > 0:
                out[i : i + 4] = src[i : i + 4]
    return RgbaImage(width=width, height=height, pixels=bytes(out))


def build_floral_reference_image(size: int = 64) -> ReferenceImageSpec:
    """Build deterministic floral ornament reference image (warm gold/rose petals)."""
    buf = bytearray(size * size * 4)
    half = size * 0.5
    for y in range(size):
        ny = ((y + 0.5) - half) / half
        for x in range(size):
            nx = ((x + 0.5) - half) / half
            ang = math.atan2(ny, nx)
            rad = math.hypot(nx, ny)
            petals = math.cos(5.0 * ang) * math.sin(rad * 6.5)
            o = (y * size + x) * 4
            if petals > 0.25:
                buf[o : o + 4] = bytes((245, 215, 130, 255))
            elif petals < -0.25:
                buf[o : o + 4] = bytes((85, 145, 130, 255))
            else:
                buf[o : o + 4] = bytes((225, 232, 238, 255))
    return ReferenceImageSpec(image=RgbaImage(size, size, bytes(buf)), mode="style", weight=0.70)


def build_vertical_stripes_reference_image(size: int = 64) -> ReferenceImageSpec:
    """Build deterministic crisp vertical-stripe ornament reference image."""
    buf = bytearray(size * size * 4)
    stripe_w = max(3, size // 10)
    for y in range(size):
        for x in range(size):
            on = (x // stripe_w) % 2 == 0
            o = (y * size + x) * 4
            buf[o : o + 4] = bytes((235, 240, 248, 255) if on else (52, 82, 118, 255))
    return ReferenceImageSpec(image=RgbaImage(size, size, bytes(buf)), mode="style", weight=0.70)


def build_red_conflict_reference_image(size: int = 64) -> ReferenceImageSpec:
    """Build deterministic bright-red bottle reference photo to test painted-color priority."""
    buf = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            stripe = 20 if ((x // max(3, size // 12)) % 2 == 0) else -15
            buf[o] = _clamp8(225 + stripe * 0.5)
            buf[o + 1] = _clamp8(42 + stripe)
            buf[o + 2] = _clamp8(44 + stripe)
            buf[o + 3] = 255
    return ReferenceImageSpec(image=RgbaImage(size, size, bytes(buf)), mode="style", weight=0.75)


def build_rect_region_mask(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> bytes:
    buf = bytearray(width * height)
    row_ff = b"\xff" * (x1 - x0)
    for y in range(y0, y1):
        off = y * width + x0
        buf[off : off + (x1 - x0)] = row_ff
    return bytes(buf)


# ---------------------------------------------------------------------------
# Quantitative metrics (centroid drift, dominant color delta, L1, isolation)
# ---------------------------------------------------------------------------


def measure_foreground_stats(
    image: RgbaImage,
    *,
    region_box: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Compute foreground pixel count, weighted centroid, and dominant RGB inside `region_box`."""
    w, h = image.width, image.height
    x0, y0, x1, y1 = region_box if region_box is not None else (0, 0, w, h)
    px = image.pixels
    sw = sx = sy = sr = sg = sb = cnt = 0
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            o = (row + x) * 4
            a = px[o + 3]
            if a > 0:
                cnt += 1
                sw += a
                sx += a * x
                sy += a * y
                sr += a * px[o]
                sg += a * px[o + 1]
                sb += a * px[o + 2]
    if sw <= 0:
        return {"pixel_count": 0, "centroid": [0.0, 0.0], "dominant_rgb": [0, 0, 0]}
    half = sw >> 1
    return {
        "pixel_count": cnt,
        "centroid": [round((sx / float(sw)) + 0.5, 3), round((sy / float(sw)) + 0.5, 3)],
        "dominant_rgb": [(sr + half) // sw, (sg + half) // sw, (sb + half) // sw],
    }


def _euclid_2d(a: Sequence[float], b: Sequence[float]) -> float:
    return round(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])), 3)


def _euclid_rgb(a: Sequence[int], b: Sequence[int]) -> float:
    return round(
        math.sqrt(float((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)),
        3,
    )


def compute_mean_l1_rgba(
    img_a: RgbaImage,
    img_b: RgbaImage,
    *,
    region_box: tuple[int, int, int, int] | None = None,
    mask: bytes | None = None,
) -> tuple[float, int]:
    """Compute mean RGB+A L1 difference and changed pixel count over `region_box` or `mask`."""
    w, h = img_a.width, img_a.height
    x0, y0, x1, y1 = region_box if region_box is not None else (0, 0, w, h)
    pa = img_a.pixels
    pb = img_b.pixels
    acc = 0
    changed = 0
    total = 0
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            idx = row + x
            if mask is not None and mask[idx] == 0:
                continue
            o = idx * 4
            d = (
                abs(pa[o] - pb[o])
                + abs(pa[o + 1] - pb[o + 1])
                + abs(pa[o + 2] - pb[o + 2])
                + abs(pa[o + 3] - pb[o + 3])
            )
            acc += d
            if d > 0:
                changed += 1
            total += 1
    return (round(acc / float(total), 4) if total > 0 else 0.0), changed


def compute_mean_l1_rgb_bytes(rgb_a: bytes, rgb_b: bytes) -> float:
    if len(rgb_a) != len(rgb_b) or len(rgb_a) == 0:
        return 0.0
    n_px = len(rgb_a) // 3
    total = sum(abs(a - b) for a, b in zip(rgb_a, rgb_b))
    return round(total / float(n_px), 4)


def build_protected_sibling_eval_mask(
    confirmed_image: RgbaImage,
    sibling_mask: bytes,
    sibling_generation_box: tuple[int, int, int, int],
    dirty_masks: Sequence[bytes] = (),
) -> bytes:
    """Build pixel mask covering a confirmed protected sibling and its protruding parts.

    Matches `compose_object_synthesis_results` protection semantics: includes every pixel
    in `sibling_mask` plus every confirmed foreground pixel (`alpha > 0`) inside
    `sibling_generation_box` outside `dirty_masks`. Clipping out dirty objects' rough
    masks prevents false-positive drift counts when padded `generation_box`es overlap
    at small resolutions (e.g. `--size 64`) while still detecting any mutation to the
    protected sibling's body or protruding spire.
    """
    w, h = confirmed_image.width, confirmed_image.height
    n = w * h
    if len(sibling_mask) != n:
        raise ValueError(f"sibling_mask length {len(sibling_mask)} != {n}")
    for dm in dirty_masks:
        if len(dm) != n:
            raise ValueError(f"dirty mask length {len(dm)} != {n}")

    out = bytearray(n)
    for idx, mv in enumerate(sibling_mask):
        if mv > 0:
            out[idx] = 255

    gx0, gy0, gx1, gy1 = sibling_generation_box
    gx0 = max(0, min(w, gx0))
    gy0 = max(0, min(h, gy0))
    gx1 = max(gx0, min(w, gx1))
    gy1 = max(gy0, min(h, gy1))
    px = confirmed_image.pixels
    for y in range(gy0, gy1):
        row = y * w
        for x in range(gx0, gx1):
            idx = row + x
            if out[idx] > 0 or px[idx * 4 + 3] == 0:
                continue
            if any(dm[idx] > 0 for dm in dirty_masks):
                continue
            out[idx] = 255
    return bytes(out)


def count_changed_outside_mask(orig: RgbaImage, out: RgbaImage, mask: bytes) -> int:
    po = orig.pixels
    pn = out.pixels
    changed = 0
    for idx, mv in enumerate(mask):
        if mv == 0:
            o = idx * 4
            if po[o : o + 4] != pn[o : o + 4]:
                changed += 1
    return changed


def count_invalid_transparent_pixels(img: RgbaImage) -> int:
    px = img.pixels
    invalid = 0
    for o in range(0, len(px), 4):
        if px[o + 3] == 0 and (px[o] != 0 or px[o + 1] != 0 or px[o + 2] != 0):
            invalid += 1
    return invalid


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(ordered[idx], 3)


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    mid = len(ordered) >> 1
    if len(ordered) & 1:
        return round(ordered[mid], 3)
    return round(0.5 * (ordered[mid - 1] + ordered[mid]), 3)


# ---------------------------------------------------------------------------
# Lightweight zero-dependency contact-sheet builder
# ---------------------------------------------------------------------------


def _composite_over_checker(img: RgbaImage) -> bytes:
    w, h = img.width, img.height
    src = img.pixels
    out = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            p = y * w + x
            s = p * 4
            d = p * 3
            a = src[s + 3]
            bg = 244 if ((x // 8 + y // 8) % 2 == 0) else 224
            if a == 255:
                out[d : d + 3] = src[s : s + 3]
            elif a == 0:
                out[d] = out[d + 1] = out[d + 2] = bg
            else:
                inv = 255 - a
                out[d] = (src[s] * a + bg * inv + 127) // 255
                out[d + 1] = (src[s + 1] * a + bg * inv + 127) // 255
                out[d + 2] = (src[s + 2] * a + bg * inv + 127) // 255
    return bytes(out)


def _resize_rgb_nearest(rgb: bytes, sw: int, sh: int, dw: int, dh: int) -> bytes:
    if sw == dw and sh == dh:
        return rgb
    out = bytearray(dw * dh * 3)
    for y in range(dh):
        sy = min(sh - 1, (y * sh) // dh)
        srow = sy * sw * 3
        drow = y * dw * 3
        for x in range(dw):
            sx = min(sw - 1, (x * sw) // dw)
            s = srow + sx * 3
            d = drow + x * 3
            out[d : d + 3] = rgb[s : s + 3]
    return bytes(out)


def _draw_label(buf: bytearray, bw: int, bh: int, x0: int, y0: int, text: str) -> None:
    cx = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            py = y0 + gy
            if not (0 <= py < bh):
                continue
            for gx, bit in enumerate(row_bits):
                px = cx + gx
                if bit == "1" and 0 <= px < bw:
                    o = (py * bw + px) * 3
                    buf[o], buf[o + 1], buf[o + 2] = 24, 28, 38
        cx += 6


def build_contact_sheet(panels: Sequence[tuple[str, RgbaImage]], *, tile_size: int = 160) -> RgbaImage:
    n = len(panels)
    pad = 8
    header_h = 18
    tw = pad + n * (tile_size + pad)
    th = pad + header_h + tile_size + pad
    rgb = bytearray(b"\xf8\xfa\xfc" * (tw * th))
    for i, (label, img) in enumerate(panels):
        tx = pad + i * (tile_size + pad)
        _draw_label(rgb, tw, th, tx + 2, pad + 5, label[: (tile_size // 6)])
        comp = _composite_over_checker(img)
        thumb = _resize_rgb_nearest(comp, img.width, img.height, tile_size, tile_size)
        ty = pad + header_h
        for row in range(tile_size):
            dst = ((ty + row) * tw + tx) * 3
            src = row * tile_size * 3
            rgb[dst : dst + tile_size * 3] = thumb[src : src + tile_size * 3]
    rgba = bytearray(tw * th * 4)
    rgba[0::4] = rgb[0::3]
    rgba[1::4] = rgb[1::3]
    rgba[2::4] = rgb[2::3]
    rgba[3::4] = b"\xff" * (tw * th)
    return RgbaImage(width=tw, height=th, pixels=bytes(rgba))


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


# ---------------------------------------------------------------------------
# Benchmark runner across all 4 Issue #86 suites
# ---------------------------------------------------------------------------


def resolve_layout_model_revision(
    *,
    backend: str,
    model_id: str,
    requested_revision: str | None = None,
    gpu_info: dict[str, Any] | None = None,
    synthesizer: Any = None,
    cache_dir: str | Path | None = None,
) -> str | None:
    """Resolve base SDXL commit SHA under `diffusers` CUDA runs (strictly None on CPU stub)."""
    if backend != "diffusers":
        return None
    if isinstance(gpu_info, dict):
        from_info = gpu_info.get("model_revision")
        if isinstance(from_info, str) and from_info.strip():
            return from_info.strip()
    pipe = getattr(synthesizer, "_pipe", None) if synthesizer is not None else None
    rev = resolve_hf_commit_hash(
        model_id,
        requested_revision=requested_revision,
        pipe=pipe,
        cache_dir=cache_dir,
    )
    return str(rev) if rev else None


def resolve_layout_auxiliary_revisions(
    *,
    backend: str,
    ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve auxiliary HF commit SHAs (IP-Adapter) under `diffusers` (None on CPU stub)."""
    is_diffusers = backend == "diffusers"
    ip_rev = (
        resolve_hf_commit_hash(ip_adapter_repo, cache_dir=cache_dir)
        if (is_diffusers and ip_adapter_repo)
        else None
    )
    return {
        "ip_adapter": {
            "repo_id": ip_adapter_repo,
            "subfolder": DEFAULT_IP_ADAPTER_SUBFOLDER,
            "weight_name": DEFAULT_IP_ADAPTER_WEIGHT_NAME,
            "revision": str(ip_rev) if ip_rev else None,
        }
    }


def _extract_vram(results: dict[str, Any]) -> tuple[float | None, float | None]:
    allocs = [
        float(r.metadata["peak_vram_allocated_mb"])
        for r in results.values()
        if isinstance(r.metadata.get("peak_vram_allocated_mb"), (int, float))
    ]
    resvs = [
        float(r.metadata["peak_vram_reserved_mb"])
        for r in results.values()
        if isinstance(r.metadata.get("peak_vram_reserved_mb"), (int, float))
    ]
    return (max(allocs) if allocs else None), (max(resvs) if resvs else None)


def run_layout_synthesis_comparison(
    *,
    backend: str = "stub",
    device: str = "cpu",
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    local_files_only: bool = False,
    size: int = 256,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    modes: Sequence[str] = DEFAULT_MODES,
    output_dir: str | Path | None = None,
    save_images: bool = True,
    command_line: str = "",
) -> dict[str, Any]:
    """Execute the complete Issue #86 4-suite comparison and write `manifest.json` + `summary.md`."""
    if size < 64 or size > 2048:
        raise ValueError(f"size must be in [64, 2048], got {size}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(output_dir) if output_dir else Path("experiments/runs") / f"issue86-layout-synth-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    execution_mode = "dry_run" if backend == "stub" else "gpu_diffusers"
    effective_device = "cpu" if backend == "stub" else (device or "cuda")
    gpu_info: dict[str, Any]
    synthesizer: Any
    if backend == "stub":
        synthesizer = StubLayoutObjectSynthesizer()
        gpu_info = {
            "gpu_device_name": "CPU (stub dry-run - not real GPU)",
            "gpu_policy_matched": None,
            "real_gpu_verified": False,
        }
    else:
        synth_gpu = DiffusersLayoutObjectSynthesizer(
            model_id=model_id,
            dtype=dtype,
            device=effective_device,
            local_files_only=local_files_only,
        )
        gpu_info = synth_gpu.load()
        synthesizer = synth_gpu

    # Build shared deterministic Issue #86 fixtures scaled cleanly to `size x size`
    w = h = size
    bl_cx, bl_cy = w * 0.30, h * 0.68
    tr_cx, tr_cy = w * 0.70, h * 0.34
    base_r = max(12.0, w * 0.13)

    img_bl_clean, mask_bl_clean = render_rough_circle_blob(w, h, bl_cx, bl_cy, base_r, LIGHT_BLUE_RGB)
    img_bl_jagged, mask_bl_jagged = render_rough_circle_blob(
        w, h, bl_cx, bl_cy, base_r, LIGHT_BLUE_RGB, jagged_amp=0.13, jagged_freq=11
    )
    img_tr_blue, mask_tr_blue = render_rough_circle_blob(w, h, tr_cx, tr_cy, base_r, LIGHT_BLUE_RGB)
    img_bl_large, mask_bl_large = render_rough_circle_blob(w, h, bl_cx, bl_cy, base_r * 1.35, LIGHT_BLUE_RGB)
    img_tr_pink, mask_tr_pink = render_rough_circle_blob(w, h, tr_cx, tr_cy, base_r, PINK_RGB)

    # Adjacent same-color pair: left bottle + right crystal painted exact same #6ECDF5!
    pair_left_cx, pair_right_cx, pair_cy = w * 0.30, w * 0.70, h * 0.62
    img_pair_l, mask_pair_l = render_rough_circle_blob(w, h, pair_left_cx, pair_cy, base_r, LIGHT_BLUE_RGB)
    img_pair_r, mask_pair_r = render_rough_circle_blob(w, h, pair_right_cx, pair_cy, base_r, LIGHT_BLUE_RGB)
    img_pair = merge_rgba_layers(w, h, (img_pair_l, img_pair_r))

    ref_floral = build_floral_reference_image(64)
    ref_stripes = build_vertical_stripes_reference_image(64)
    ref_red_conflict = build_red_conflict_reference_image(64)

    guidance_cfg = CoarseColorGuidanceConfig()
    conflict_pol = ConflictResolutionPolicy()

    all_wall_ms: list[float] = []
    all_gpu_ms: list[float] = []
    all_vram_alloc: list[float] = []
    all_vram_resv: list[float] = []
    mode_reports: dict[str, Any] = {}
    emitted_png_files: list[str] = []
    artifacts_by_mode: dict[str, dict[str, Any]] = {}
    artifact_sha256: dict[str, str] = {}

    def _write_png_artifact(filename: str, img: RgbaImage) -> str:
        png_bytes = img.to_png_bytes()
        (out_dir / filename).write_bytes(png_bytes)
        emitted_png_files.append(filename)
        artifact_sha256[filename] = hashlib.sha256(png_bytes).hexdigest()
        return filename

    for mode in modes:
        mode_steps = 8 if mode == "preview" else 24
        seed_reports: list[dict[str, Any]] = []
        mode_wall_ms: list[float] = []
        mode_gpu_ms: list[float] = []
        first_seed_panels: list[tuple[str, RgbaImage]] = []

        for s_idx, seed in enumerate(seeds):
            # ---------------------------------------------------------------
            # Suite 1: Text-only contrast on IDENTICAL light-blue circle
            # ---------------------------------------------------------------
            mat_bottle = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_bl_clean, w, h)
            mat_crystal = make_material_spec("mat_obj", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_bl_clean, w, h)

            t0 = time.perf_counter()
            out_bottle, plan_bottle, res_bottle = run_layout_guided_synthesis(
                img_bl_clean,
                (mat_bottle,),
                synthesizer=synthesizer,
                mode=mode,
                seed=seed,
                steps=mode_steps,
                guidance_config=guidance_cfg,
                conflict_policy=conflict_pol,
            )
            bottle_wall = round((time.perf_counter() - t0) * 1000.0, 3)

            t0 = time.perf_counter()
            out_crystal, plan_crystal, res_crystal = run_layout_guided_synthesis(
                img_bl_clean,
                (mat_crystal,),
                synthesizer=synthesizer,
                mode=mode,
                seed=seed,
                steps=mode_steps,
                guidance_config=guidance_cfg,
                conflict_policy=conflict_pol,
            )
            crystal_wall = round((time.perf_counter() - t0) * 1000.0, 3)

            # Contrast against legacy preserve-alpha stencil (clips 100% of protruding cork/neck!)
            legacy_preserve_bottle = compose_output_rgba(
                img_bl_clean, composite_rgba_over_rgb(out_bottle.image, (255, 255, 255))
            )
            _, legacy_clipped = compute_mean_l1_rgba(out_bottle.image, legacy_preserve_bottle)

            bottle_stats = measure_foreground_stats(out_bottle.image)
            crystal_stats = measure_foreground_stats(out_crystal.image)
            in_bl_centroid = plan_bottle.items[0].layout.centroid
            in_bl_rgb = plan_bottle.items[0].layout.dominant_rgb
            text_contrast_l1, text_contrast_changed = compute_mean_l1_rgba(out_bottle.image, out_crystal.image)

            # ---------------------------------------------------------------
            # Suite 2: Reference-only contrast + adjacent same-color isolation
            # ---------------------------------------------------------------
            mat_p_bottle = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_pair_l, w, h)
            mat_p_crystal = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_pair_r, w, h)

            t0 = time.perf_counter()
            out_floral, plan_floral, res_floral = run_layout_guided_synthesis(
                img_pair,
                (mat_p_bottle, mat_p_crystal),
                synthesizer=synthesizer,
                per_material_references={"mat_potion": ref_floral},
                mode=mode,
                seed=seed,
                steps=mode_steps,
                guidance_config=guidance_cfg,
                conflict_policy=conflict_pol,
            )
            floral_wall = round((time.perf_counter() - t0) * 1000.0, 3)

            t0 = time.perf_counter()
            out_stripes, plan_stripes, res_stripes = run_layout_guided_synthesis(
                img_pair,
                (mat_p_bottle, mat_p_crystal),
                synthesizer=synthesizer,
                per_material_references={"mat_potion": ref_stripes},
                mode=mode,
                seed=seed,
                steps=mode_steps,
                guidance_config=guidance_cfg,
                conflict_policy=conflict_pol,
            )
            stripes_wall = round((time.perf_counter() - t0) * 1000.0, 3)

            t0 = time.perf_counter()
            out_red_conf, plan_red_conf, res_red_conf = run_layout_guided_synthesis(
                img_bl_clean,
                (mat_bottle,),
                synthesizer=synthesizer,
                per_material_references={"mat_obj": ref_red_conflict},
                mode=mode,
                seed=seed,
                steps=mode_steps,
                guidance_config=guidance_cfg,
                conflict_policy=conflict_pol,
            )
            red_conf_wall = round((time.perf_counter() - t0) * 1000.0, 3)

            potion_box = plan_floral.items[0].layout.generation_box
            crystal_box = plan_floral.items[1].layout.generation_box
            ref_contrast_l1, ref_contrast_changed = compute_mean_l1_rgba(
                out_floral.image, out_stripes.image, region_box=potion_box
            )
            neighbor_bleed_l1, neighbor_changed = compute_mean_l1_rgba(
                out_floral.image, out_stripes.image, mask=mask_pair_r
            )
            red_conf_stats = measure_foreground_stats(out_red_conf.image)
            red_ref_rgb = plan_red_conf.items[0].reference_dominant_rgb or (225, 42, 42)
            red_conf_delta_to_paint = _euclid_rgb(red_conf_stats["dominant_rgb"], LIGHT_BLUE_RGB)
            red_conf_delta_to_red = _euclid_rgb(red_conf_stats["dominant_rgb"], red_ref_rgb)

            # ---------------------------------------------------------------
            # Suite 3: Hand-drawn perturbations (move, scale, recolor, jagged)
            # ---------------------------------------------------------------
            mat_tr = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_tr_blue, w, h)
            mat_lg = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_bl_large, w, h)
            mat_pk = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_tr_pink, w, h)
            mat_jg = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_bl_jagged, w, h)

            out_move, plan_move, res_move = run_layout_guided_synthesis(
                img_tr_blue, (mat_tr,), synthesizer=synthesizer, mode=mode, seed=seed, steps=mode_steps
            )
            out_scale, plan_scale, res_scale = run_layout_guided_synthesis(
                img_bl_large, (mat_lg,), synthesizer=synthesizer, mode=mode, seed=seed, steps=mode_steps
            )
            out_pink, plan_pink, res_pink = run_layout_guided_synthesis(
                img_tr_pink, (mat_pk,), synthesizer=synthesizer, mode=mode, seed=seed, steps=mode_steps
            )
            out_jagged, plan_jagged, res_jagged = run_layout_guided_synthesis(
                img_bl_jagged, (mat_jg,), synthesizer=synthesizer, mode=mode, seed=seed, steps=mode_steps
            )

            move_stats = measure_foreground_stats(out_move.image)
            scale_stats = measure_foreground_stats(out_scale.image)
            pink_stats = measure_foreground_stats(out_pink.image)
            jagged_stats = measure_foreground_stats(out_jagged.image)

            # Compare clean vs jagged coarse guide & output invariance on shared bbox
            raw_clean_vs_jagged_l1, _ = compute_mean_l1_rgba(
                img_bl_clean, img_bl_jagged, region_box=plan_bottle.items[0].layout.generation_box
            )
            out_clean_vs_jagged_l1, _ = compute_mean_l1_rgba(
                out_bottle.image, out_jagged.image, region_box=plan_bottle.items[0].layout.generation_box
            )
            # Extract clean & jagged coarse guides on identical generation box to compare directly
            lay_c = plan_bottle.items[0].layout
            lay_j = plan_jagged.items[0].layout
            if lay_c.generation_box == lay_j.generation_box:
                coarse_guide_l1 = compute_mean_l1_rgb_bytes(lay_c.coarse_guide_rgb, lay_j.coarse_guide_rgb)
            else:
                # Compare on intersection box
                ix0 = max(lay_c.generation_box[0], lay_j.generation_box[0])
                iy0 = max(lay_c.generation_box[1], lay_j.generation_box[1])
                ix1 = min(lay_c.generation_box[2], lay_j.generation_box[2])
                iy1 = min(lay_c.generation_box[3], lay_j.generation_box[3])
                cg_diff = 0
                cg_cnt = 0
                for gy in range(iy0, iy1):
                    for gx in range(ix0, ix1):
                        oc = ((gy - lay_c.generation_box[1]) * lay_c.generation_width + (gx - lay_c.generation_box[0])) * 3
                        oj = ((gy - lay_j.generation_box[1]) * lay_j.generation_width + (gx - lay_j.generation_box[0])) * 3
                        cg_diff += (
                            abs(lay_c.coarse_guide_rgb[oc] - lay_j.coarse_guide_rgb[oj])
                            + abs(lay_c.coarse_guide_rgb[oc + 1] - lay_j.coarse_guide_rgb[oj + 1])
                            + abs(lay_c.coarse_guide_rgb[oc + 2] - lay_j.coarse_guide_rgb[oj + 2])
                        )
                        cg_cnt += 1
                coarse_guide_l1 = round(cg_diff / float(max(1, cg_cnt)), 4)

            # ---------------------------------------------------------------
            # Suite 4: Lasso isolation, selective regen protection & mug hole
            # ---------------------------------------------------------------
            lasso_left = build_rect_region_mask(w, h, 0, 0, w // 2, h)
            out_lasso, _, res_lasso = run_layout_guided_synthesis(
                img_pair,
                (mat_p_bottle, mat_p_crystal),
                synthesizer=synthesizer,
                region_mask_weights=lasso_left,
                mode=mode,
                seed=seed,
                steps=mode_steps,
            )
            outside_lasso_changed = count_changed_outside_mask(img_pair, out_lasso.image, lasso_left)

            # Selective regeneration: confirm out_floral, then change ONLY mat_potion's reference to stripes
            fp_before = compute_object_layout_fingerprints(
                img_pair,
                (mat_p_bottle, mat_p_crystal),
                per_material_references={"mat_potion": ref_floral},
            )
            fp_after = compute_object_layout_fingerprints(
                img_pair,
                (mat_p_bottle, mat_p_crystal),
                per_material_references={"mat_potion": ref_stripes},
            )
            dirty_ids = diff_dirty_object_ids(fp_before, fp_after)
            out_selective, _, res_sel = run_layout_guided_synthesis(
                img_pair,
                (mat_p_bottle, mat_p_crystal),
                synthesizer=synthesizer,
                per_material_references={"mat_potion": ref_stripes},
                confirmed_image=out_floral.image,
                previous_fingerprints=fp_before,
                mode=mode,
                seed=seed,
                steps=mode_steps,
            )
            protected_crystal_mask = build_protected_sibling_eval_mask(
                out_floral.image,
                mask_pair_r,
                crystal_box,
                dirty_masks=(mask_pair_l,),
            )
            _, protected_sibling_changed = compute_mean_l1_rgba(
                out_floral.image,
                out_selective.image,
                region_box=crystal_box,
                mask=protected_crystal_mask,
            )

            # Interior handle-hole preservation check on ceramic mug
            mat_mug = make_material_spec("mat_mug", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_bl_clean, w, h)
            out_mug, _, res_mug = run_layout_guided_synthesis(
                img_bl_clean, (mat_mug,), synthesizer=synthesizer, mode=mode, seed=seed, steps=mode_steps
            )

            # Collect latency & VRAM telemetry
            run_walls = [bottle_wall, crystal_wall, floral_wall, stripes_wall, red_conf_wall]
            run_gpus = [
                sum(r.gpu_ms for r in rmap.values())
                for rmap in (res_bottle, res_crystal, res_floral, res_stripes, res_red_conf)
            ]
            mode_wall_ms.extend(run_walls)
            mode_gpu_ms.extend(run_gpus)
            all_wall_ms.extend(run_walls)
            all_gpu_ms.extend(run_gpus)

            seed_vram_alloc: list[float] = []
            seed_vram_resv: list[float] = []
            for rmap in (
                res_bottle,
                res_crystal,
                res_floral,
                res_stripes,
                res_red_conf,
                res_move,
                res_scale,
                res_pink,
                res_jagged,
                res_lasso,
                res_sel,
                res_mug,
            ):
                va, vr = _extract_vram(rmap)
                if va is not None:
                    seed_vram_alloc.append(va)
                    all_vram_alloc.append(va)
                if vr is not None:
                    seed_vram_resv.append(vr)
                    all_vram_resv.append(vr)

            invalid_transparent = sum(
                count_invalid_transparent_pixels(o.image)
                for o in (
                    out_bottle,
                    out_crystal,
                    out_floral,
                    out_stripes,
                    out_red_conf,
                    out_move,
                    out_scale,
                    out_pink,
                    out_jagged,
                    out_lasso,
                    out_selective,
                    out_mug,
                )
            )

            seed_rec: dict[str, Any] = {
                "seed": seed,
                "mode": mode,
                "steps": mode_steps,
                "suite_1_text_contrast": {
                    "potion_prompt": JP_POTION_PROMPT,
                    "potion_english": plan_bottle.items[0].positive_prompt,
                    "crystal_prompt": JP_CRYSTAL_PROMPT,
                    "crystal_english": plan_crystal.items[0].positive_prompt,
                    "bottle_vs_crystal_l1_rgba": text_contrast_l1,
                    "bottle_vs_crystal_changed_pixels": text_contrast_changed,
                    "bottle_protruding_pixels": out_bottle.protruding_pixel_counts.get("mat_obj", 0),
                    "crystal_protruding_pixels": out_crystal.protruding_pixel_counts.get("mat_obj", 0),
                    "legacy_preserve_clipped_pixels": legacy_clipped,
                    "bottle_centroid_drift_px": _euclid_2d(in_bl_centroid, bottle_stats["centroid"]),
                    "crystal_centroid_drift_px": _euclid_2d(in_bl_centroid, crystal_stats["centroid"]),
                    "bottle_dominant_color_delta_rgb": _euclid_rgb(in_bl_rgb, bottle_stats["dominant_rgb"]),
                    "crystal_dominant_color_delta_rgb": _euclid_rgb(in_bl_rgb, crystal_stats["dominant_rgb"]),
                    "bottle_wall_ms": bottle_wall,
                    "crystal_wall_ms": crystal_wall,
                },
                "suite_2_reference_contrast": {
                    "potion_floral_vs_stripes_l1_rgba": ref_contrast_l1,
                    "potion_floral_vs_stripes_changed_pixels": ref_contrast_changed,
                    "neighbor_crystal_bleed_l1_rgba": neighbor_bleed_l1,
                    "neighbor_crystal_changed_pixels": neighbor_changed,
                    "red_conflict_detected": plan_red_conf.items[0].has_reference_color_conflict,
                    "red_conflict_output_dominant_rgb": red_conf_stats["dominant_rgb"],
                    "red_conflict_delta_to_painted_blue": red_conf_delta_to_paint,
                    "red_conflict_delta_to_red_ref": red_conf_delta_to_red,
                    "painted_color_beats_red_ref": red_conf_delta_to_paint < red_conf_delta_to_red,
                },
                "suite_3_hand_drawn_perturbations": {
                    "move_top_right_centroid": move_stats["centroid"],
                    "move_centroid_shift_px": _euclid_2d(bottle_stats["centroid"], move_stats["centroid"]),
                    "move_centroid_drift_from_input_px": _euclid_2d(
                        plan_move.items[0].layout.centroid, move_stats["centroid"]
                    ),
                    "scale_up_output_area_ratio": round(
                        scale_stats["pixel_count"] / float(max(1, bottle_stats["pixel_count"])), 3
                    ),
                    "recolor_pink_dominant_rgb": pink_stats["dominant_rgb"],
                    "recolor_pink_delta_to_pink": _euclid_rgb(PINK_RGB, pink_stats["dominant_rgb"]),
                    "recolor_pink_shift_from_blue": _euclid_rgb(bottle_stats["dominant_rgb"], pink_stats["dominant_rgb"]),
                    "jagged_raw_sketch_l1": raw_clean_vs_jagged_l1,
                    "jagged_coarse_guide_l1": coarse_guide_l1,
                    "jagged_output_l1_clean_vs_jagged": out_clean_vs_jagged_l1,
                    "jagged_centroid_drift_px": _euclid_2d(bottle_stats["centroid"], jagged_stats["centroid"]),
                },
                "suite_4_isolation_and_holes": {
                    "outside_lasso_changed_pixels": outside_lasso_changed,
                    "selective_regen_dirty_ids": list(dirty_ids),
                    "protected_sibling_changed_pixels": protected_sibling_changed,
                    "mug_carved_interior_hole_pixels": out_mug.carved_hole_pixel_counts.get("mat_mug", 0),
                    "invalid_transparent_rgb_pixels": invalid_transparent,
                },
                "peak_vram_allocated_mb": max(seed_vram_alloc) if seed_vram_alloc else None,
                "peak_vram_reserved_mb": max(seed_vram_resv) if seed_vram_resv else None,
            }
            seed_reports.append(seed_rec)

            if save_images and s_idx == 0:
                first_seed_panels = [
                    ("IN CIRCLE", img_bl_clean),
                    ("BOTTLE", out_bottle.image),
                    ("CRYSTAL", out_crystal.image),
                    ("FLORAL+CRYS", out_floral.image),
                    ("STRIPE+CRYS", out_stripes.image),
                    ("REDREF BLUE", out_red_conf.image),
                    ("MOVE+PINK", out_pink.image),
                    ("JAGGED OUT", out_jagged.image),
                    ("MUG HOLE", out_mug.image),
                ]
                sheet = build_contact_sheet(first_seed_panels, tile_size=min(160, max(96, size // 2)))
                sheet_name = _write_png_artifact(f"contact_sheet_{mode}_seed{seed}.png", sheet)
                bottle_name = _write_png_artifact(f"out_{mode}_seed{seed}_bottle.png", out_bottle.image)
                crystal_name = _write_png_artifact(f"out_{mode}_seed{seed}_crystal.png", out_crystal.image)
                artifacts_by_mode[mode] = {
                    "seed": seed,
                    "contact_sheet_png": sheet_name,
                    "bottle_png": bottle_name,
                    "crystal_png": crystal_name,
                }
                seed_rec["artifacts"] = {
                    "contact_sheet_png": sheet_name,
                    "bottle_png": bottle_name,
                    "crystal_png": crystal_name,
                }

        mode_reports[mode] = {
            "steps": mode_steps,
            "latency_wall_ms_median": _median(mode_wall_ms),
            "latency_wall_ms_p95": _percentile(mode_wall_ms, 95.0),
            "latency_gpu_ms_median": _median(mode_gpu_ms),
            "latency_gpu_ms_p95": _percentile(mode_gpu_ms, 95.0),
            "artifacts": artifacts_by_mode.get(mode),
            "seeds": seed_reports,
        }

    # Aggregate safety invariant verification across ALL modes and seeds
    all_seed_recs = [sr for mr in mode_reports.values() for sr in mr["seeds"]]
    invariants = {
        "outside_lasso_max_changed_pixels": max(
            sr["suite_4_isolation_and_holes"]["outside_lasso_changed_pixels"] for sr in all_seed_recs
        ),
        "neighbor_crystal_max_changed_pixels": max(
            sr["suite_2_reference_contrast"]["neighbor_crystal_changed_pixels"] for sr in all_seed_recs
        ),
        "protected_sibling_max_changed_pixels": max(
            sr["suite_4_isolation_and_holes"]["protected_sibling_changed_pixels"] for sr in all_seed_recs
        ),
        "invalid_transparent_max_pixels": max(
            sr["suite_4_isolation_and_holes"]["invalid_transparent_rgb_pixels"] for sr in all_seed_recs
        ),
        "all_painted_color_beat_red_ref": all(
            sr["suite_2_reference_contrast"]["painted_color_beats_red_ref"] for sr in all_seed_recs
        ),
        "min_bottle_protruding_pixels": min(
            sr["suite_1_text_contrast"]["bottle_protruding_pixels"] for sr in all_seed_recs
        ),
        "min_mug_carved_hole_pixels": min(
            sr["suite_4_isolation_and_holes"]["mug_carved_interior_hole_pixels"] for sr in all_seed_recs
        ),
    }

    resolved_model_revision = resolve_layout_model_revision(
        backend=backend,
        model_id=model_id,
        gpu_info=gpu_info,
        synthesizer=synthesizer,
    )
    auxiliary_model_revisions = resolve_layout_auxiliary_revisions(backend=backend)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#86 (parent #72)",
        "timestamp_utc": ts,
        "command_line": command_line,
        "execution_mode": execution_mode,
        "real_gpu_verified": bool(gpu_info["real_gpu_verified"]),
        "backend": backend,
        "device": effective_device,
        "dtype": dtype,
        "model_id": model_id,
        "model_revision": resolved_model_revision,
        "auxiliary_model_revisions": auxiliary_model_revisions,
        "gpu_device_name": gpu_info["gpu_device_name"],
        "gpu_policy_matched": gpu_info.get("gpu_policy_matched"),
        "canvas_size": {"width": w, "height": h},
        "seeds": list(seeds),
        "modes": list(modes),
        "guidance_config": guidance_cfg.to_dict(),
        "conflict_policy": conflict_pol.to_dict(),
        "aggregate_latency_wall_ms": {
            "median": _median(all_wall_ms),
            "p95": _percentile(all_wall_ms, 95.0),
            "count": len(all_wall_ms),
        },
        "aggregate_latency_gpu_ms": {
            "median": _median(all_gpu_ms),
            "p95": _percentile(all_gpu_ms, 95.0),
            "count": len(all_gpu_ms),
        },
        "peak_vram_allocated_mb": max(all_vram_alloc) if all_vram_alloc else None,
        "peak_vram_reserved_mb": max(all_vram_resv) if all_vram_resv else None,
        "invariants": invariants,
        "artifacts": {
            "png_files": emitted_png_files,
            "by_mode": artifacts_by_mode,
            "sha256": artifact_sha256,
        },
        **_git_info(),
        "python_version": sys.version.split()[0],
        "results_by_mode": mode_reports,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Write concise reproducible summary.md
    lines = [
        "# Issue #86 Coarse-Layout & Color-Guided Object Synthesis Comparison",
        "",
        f"- **Execution Mode**: `{execution_mode}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{backend}` on `{gpu_info['gpu_device_name']}` (`dtype={dtype}`)",
        f"- **Model**: `{model_id}` (`revision={resolved_model_revision}`)",
        f"- **Canvas**: `{w}x{h}` | **Seeds**: `{list(seeds)}` | **Modes**: `{list(modes)}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (dirty={manifest['git_dirty']})",
        f"- **Latency (wall ms)**: median `{manifest['aggregate_latency_wall_ms']['median']}`, p95 `{manifest['aggregate_latency_wall_ms']['p95']}`",
        f"- **Peak VRAM (MB)**: allocated `{manifest['peak_vram_allocated_mb']}`, reserved `{manifest['peak_vram_reserved_mb']}`",
        f"- **Saved PNG artifacts**: `{len(emitted_png_files)}` ({', '.join(f'`{p}`' for p in emitted_png_files) if emitted_png_files else 'none'})",
        "",
    ]
    if not manifest["real_gpu_verified"]:
        lines.extend(
            [
                "> [!NOTE]",
                "> This run executed with the CPU stub (`--dry-run` / `--backend stub`).",
                "> It verifies pipeline contracts, layout smoothing, conflict priority, protruding-part & hole extraction, and strict 0-pixel isolation invariants.",
                "> Visual synthesis quality and real VRAM/latency MUST be evaluated on NVIDIA A100/H100 (`--backend diffusers --device cuda`).",
                "",
            ]
        )

    lines.extend(
        [
            "## Safety & Functional Invariants",
            "",
            "| Invariant | Measured | Target |",
            "| --- | ---: | ---: |",
            f"| Outside-lasso changed pixels | {invariants['outside_lasso_max_changed_pixels']} | 0 |",
            f"| Adjacent same-color crystal bleed pixels | {invariants['neighbor_crystal_max_changed_pixels']} | 0 |",
            f"| Protected confirmed sibling changed pixels | {invariants['protected_sibling_max_changed_pixels']} | 0 |",
            f"| Invalid transparent (`A==0`) RGB pixels | {invariants['invalid_transparent_max_pixels']} | 0 |",
            f"| Painted color overrides red ref (all runs) | {invariants['all_painted_color_beat_red_ref']} | True |",
            f"| Min bottle protruding pixels outside rough blob | {invariants['min_bottle_protruding_pixels']} | > 0 |",
            f"| Min mug carved interior handle-hole pixels | {invariants['min_mug_carved_hole_pixels']} | > 0 |",
            "",
        ]
    )

    for mode, mrep in mode_reports.items():
        lines.append(f"## Mode: `{mode}` (steps={mrep['steps']}, wall median={mrep['latency_wall_ms_median']} ms, p95={mrep['latency_wall_ms_p95']} ms)")
        lines.append("")
        lines.append(
            "| Seed | Bottle vs Crystal L1 | Protruding px | Floral vs Stripes L1 | Crystal Bleed px | Jagged Guide L1 | Centroid Drift px | Color Delta RGB | Outside Lasso px |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for sr in mrep["seeds"]:
            s1 = sr["suite_1_text_contrast"]
            s2 = sr["suite_2_reference_contrast"]
            s3 = sr["suite_3_hand_drawn_perturbations"]
            s4 = sr["suite_4_isolation_and_holes"]
            lines.append(
                f"| {sr['seed']} | {s1['bottle_vs_crystal_l1_rgba']:.2f} | {s1['bottle_protruding_pixels']} | "
                f"{s2['potion_floral_vs_stripes_l1_rgba']:.2f} | {s2['neighbor_crystal_changed_pixels']} | "
                f"{s3['jagged_coarse_guide_l1']:.2f} | {s1['bottle_centroid_drift_px']:.2f} | "
                f"{s1['bottle_dominant_color_delta_rgb']:.2f} | {s4['outside_lasso_changed_pixels']} |"
            )
        lines.append("")

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "manifest_json": str(manifest_path),
        "summary_md": str(summary_path),
        "manifest": manifest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible Issue #86 coarse-layout & color-guided object synthesis comparison."
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "diffusers"),
        default="stub",
        help="Execution backend: 'stub' (CPU dry-run) or 'diffusers' (NVIDIA A100/H100 CUDA).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run CPU stub dry-run (execution_mode='dry_run', real_gpu_verified=false).",
    )
    parser.add_argument("--device", default=None, help="Target device ('cpu' for stub, 'cuda' for diffusers).")
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Diffusers dtype (default: bf16).")
    parser.add_argument("--model-id", default=DEFAULT_SDXL_MODEL_ID, help="SDXL model ID or local path.")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF weights strictly from cache.")
    parser.add_argument("--size", type=int, default=256, help="Square canvas size in pixels (default: 256).")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="Seeds to benchmark (default: 42 101 202).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("preview", "finish"),
        default=list(DEFAULT_MODES),
        help="Modes to evaluate (default: preview finish).",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory for manifest.json, summary.md, PNGs.")
    parser.add_argument("--no-images", action="store_true", help="Skip saving PNG contact sheets/crops.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backend = "stub" if args.dry_run else args.backend
    device = "cpu" if backend == "stub" else (args.device or "cuda")
    cmd_str = shlex.join([sys.executable, __file__, *(argv if argv is not None else sys.argv[1:])])

    result = run_layout_synthesis_comparison(
        backend=backend,
        device=device,
        dtype=args.dtype,
        model_id=args.model_id,
        local_files_only=args.local_files_only,
        size=args.size,
        seeds=args.seeds,
        modes=args.modes,
        output_dir=args.output_dir,
        save_images=not args.no_images,
        command_line=cmd_str,
    )
    tag = "[DRY-RUN CPU STUB]" if backend == "stub" else "[GPU DIFFUSERS]"
    print(f"{tag} Completed Issue #86 comparison -> {result['output_dir']}")
    print(f"Manifest: {result['manifest_json']}")
    print(f"Summary:  {result['summary_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
