#!/usr/bin/env python3
"""Reproducible Issue #199 Liquify Warp -> Regenerate comparison CLI.

Verifies the Issue #199 acceptance criterion:
  "同じプロンプト・参考画像・シードで変形前後を生成し、長くした首と細くした胴が
   再生成後も見て分かる。変形前、変形直後、再生成後の3枚を並べて記録する。"

Pipeline (identical prompt, negative prompt, reference image, mode, steps,
strength, guidance_scale, and seed for Step 1 and Step 3):
  1. Step 1 (`before_warp_gen.png`):
     Generate from deterministic potion-bottle RGBA sketch + `semanticMask`
     (`1=glass bottle`, `2=cork stopper`, `3=crimson ribbon`).
  2. Step 2 (`after_warp_input.png` + `after_warp_mask_overlay.png`):
     Composite a hand-drawn ribbon stroke onto `before_warp_gen.png` (simulating
     committed AI output + hand-drawn overlay) and apply exact C1 radial
     push/pull Liquify strokes matching `web/src/canvas/liquifyBrush.js`
     (`f(r) = (1 - (r/R)^2)^2`, subdivided inverse displacement field,
     premultiplied-alpha bilinear RGBA sampling, nearest-neighbor `semanticMask`
     with `mask=0` on `alpha==0`):
       - Stroke 1: Pull bottle neck + cork upward to elongate the neck.
       - Stroke 2 & 3: Pinch left & right sides of bottle torso inward to narrow waist.
     Verifies zero averaged/corrupted material IDs (`set(ids) <= {0, 1, 2, 3}`).
  3. Step 3 (`after_warp_regen.png`):
     Regenerate from `after_warp_input.png` + warped `semanticMask` using the
     EXACT SAME prompt, negative prompt, reference image, mode, steps, strength,
     CFG, and seed as Step 1.

Supports:
  - `--dry-run` / `--backend stub` on CPU (`execution_mode="dry_run"`,
    `real_gpu_verified=false`, `model_revision=None`).
  - `--backend diffusers --device cuda` on NVIDIA A100/H100 (`execution_mode="real_gpu"`,
    `real_gpu_verified=true`, offline HF commit SHA provenance via
    `experiments.hf_revision.resolve_hf_commit_hash`, CUDA Event timing, peak VRAM).

Usage:
    # CPU dry-run verification:
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/compare_liquify_regeneration.py \\
        --dry-run --size 128 --output-dir /tmp/issue199-dryrun

    # Real NVIDIA A100/H100 GPU run:
    .venv-gpu/bin/python experiments/compare_liquify_regeneration.py \\
        --backend diffusers --device cuda --dtype bf16 \\
        --output-dir experiments/runs/issue199-a100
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

from experiments.hf_revision import is_commit_sha, resolve_hf_commit_hash
from experiments.png_utils import decode_png_bytes, write_png_file
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    EngineLoadError,
    GpuPolicyError,
    InferenceEngineConfig,
    VALID_DTYPES,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.presets import load_inference_presets
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, encode_png_rgba, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    ReferenceImageSpec,
)

VALID_MODES: tuple[str, ...] = ("preview", "finish")
DEFAULT_GLOBAL_PROMPT = (
    "hand-painted fantasy alchemy potion bottle with cork stopper and red silk ribbon, "
    "clean studio asset on transparent background"
)
DEFAULT_NEGATIVE_PROMPT = "text, watermark, blurry, lowres, messy background"

MAT_BOTTLE_ID = 1
MAT_CORK_ID = 2
MAT_RIBBON_ID = 3
VALID_MATERIAL_IDS = frozenset({0, MAT_BOTTLE_ID, MAT_CORK_ID, MAT_RIBBON_ID})

MAT_BOTTLE_COLOR = "#59B8E6"
MAT_CORK_COLOR = "#B87A4B"
MAT_RIBBON_COLOR = "#D93848"

MAT_BOTTLE_RGB = (89, 184, 230)
MAT_CORK_RGB = (184, 122, 75)
MAT_RIBBON_RGB = (217, 56, 72)

MAT_BOTTLE_PROMPT = "translucent faceted blue glass potion bottle with crisp specular highlights"
MAT_CORK_PROMPT = "textured natural cork wood stopper"
MAT_RIBBON_PROMPT = "red silk ribbon tied around bottle waist"

EXIT_OK = 0
EXIT_VALIDATION_ERROR = 2
EXIT_ENV_POLICY_ERROR = 5
EXIT_RUNTIME_ERROR = 7

_MIN_DISPLACEMENT_EPS = 1e-7
_STEP_RATIO = 0.25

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
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _clampf(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _git_info() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    sha = "0" * 40
    dirty = False
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


def _normalize_optional_mb(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    return None


class _ArtifactRecorder:
    """Tracks every PNG emitted under `out_dir` with exact relative path and SHA-256."""

    def __init__(self, out_dir: Path) -> None:
        self._out_dir = out_dir
        self._entries: list[dict[str, Any]] = []
        self._by_path: dict[str, dict[str, Any]] = {}
        self._sha256: dict[str, str] = {}

    def save_rgba(self, key: str, path: Path, img: RgbaImage) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = encode_png_rgba(img)
        path.write_bytes(raw)
        return self._record_bytes(key, path, raw, width=img.width, height=img.height)

    def save_rgb(self, key: str, path: Path, width: int, height: int, rgb: bytes) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_png_file(path, width, height, rgb, color_type=2)
        raw = path.read_bytes()
        return self._record_bytes(key, path, raw, width=width, height=height)

    def _record_bytes(
        self,
        key: str,
        path: Path,
        raw: bytes,
        *,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        rel = path.relative_to(self._out_dir).as_posix()
        digest = hashlib.sha256(raw).hexdigest()
        entry = {
            "key": key,
            "path": rel,
            "sha256": digest,
            "bytes": len(raw),
            "width": width,
            "height": height,
        }
        self._entries.append(entry)
        self._by_path[rel] = {
            "path": rel,
            "sha256": digest,
            "bytes": len(raw),
            "width": width,
            "height": height,
        }
        self._sha256[rel] = digest
        return entry

    def to_manifest_dict(self, *, contact_sheet_path: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "output_dir": str(self._out_dir),
            "png_count": len(self._entries),
            "png_files": list(self._entries),
            "by_path": dict(self._by_path),
            "sha256": dict(self._sha256),
        }
        if contact_sheet_path is not None and contact_sheet_path in self._by_path:
            out["contact_sheet"] = dict(self._by_path[contact_sheet_path])
        return out


# ---------------------------------------------------------------------------
# Exact C1 Radial Push/Pull Liquify Warp (matching web/src/canvas/liquifyBrush.js)
# ---------------------------------------------------------------------------


def compute_liquify_falloff(distance: float, radius: float) -> float:
    """C1-smooth radial push/pull falloff: f(r) = (1 - (r/R)^2)^2 for r < R, else 0."""
    if not math.isfinite(distance) or not math.isfinite(radius) or radius <= 0.0:
        return 0.0
    r = abs(distance)
    if r >= radius:
        return 0.0
    u = r / radius
    t = 1.0 - u * u
    return t * t


def apply_liquify_stroke_segment(
    rgba_buf: bytearray,
    semantic_mask: list[int] | None,
    width: int,
    height: int,
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    strength: float = 0.85,
    step_ratio: float = _STEP_RATIO,
) -> dict[str, Any]:
    """Apply a subdivided inverse-displacement Liquify segment to RGBA and semanticMask.

    Matches `applyLiquifyBrushSegment` in `web/src/canvas/liquifyBrush.js`:
      1. Subdivides drag `(x0, y0) -> (x1, y1)` into steps `<= max(1, radius * step_ratio)`.
      2. Composes each sub-step onto a continuous floating-point inverse displacement
         field `(field_off_x, field_off_y)` via bilinear interpolation of prior offsets.
      3. Samples pre-stroke RGBA (premultiplied-alpha bilinear, canonical `(0,0,0,0)` on
         `alpha==0`) and `semanticMask` (nearest-neighbor with majority-alpha diagonal AA
         fallback and `mask=0` on `alpha==0`) ONCE per materialized pixel.
    """
    total_dx = x1 - x0
    total_dy = y1 - y0
    dist = math.hypot(total_dx, total_dy)
    if dist < 1e-6 or radius <= 0.0:
        return {"changed": False, "steps": 0, "pixels_modified": 0}

    eff_strength = _clampf(strength, 0.05, 1.0)
    safe_ratio = _clampf(step_ratio, 0.05, 0.25)
    max_step = max(1.0, radius * safe_ratio)
    steps = max(1, math.ceil(dist / max_step))

    field_x0 = max(0, math.floor(min(x0, x1) - radius - 0.5))
    field_y0 = max(0, math.floor(min(y0, y1) - radius - 0.5))
    field_x1 = min(width - 1, math.ceil(max(x0, x1) + radius - 0.5))
    field_y1 = min(height - 1, math.ceil(max(y0, y1) + radius - 0.5))
    if field_x1 < field_x0 or field_y1 < field_y0:
        return {"changed": False, "steps": steps, "pixels_modified": 0}

    field_w = field_x1 - field_x0 + 1
    field_h = field_y1 - field_y0 + 1
    field_count = field_w * field_h
    field_off_x = [0.0] * field_count
    field_off_y = [0.0] * field_count

    step_dx = total_dx / steps
    step_dy = total_dy / steps
    eff_step_dx = step_dx * eff_strength
    eff_step_dy = step_dy * eff_strength

    radius_sq = radius * radius
    inv_radius_sq = 1.0 / radius_sq
    max_x = float(width - 1)
    max_y = float(height - 1)

    touched_x0 = width
    touched_y0 = height
    touched_x1 = -1
    touched_y1 = -1

    for k in range(1, steps + 1):
        cx = x0 + step_dx * k
        cy = y0 + step_dy * k
        dst_x0 = max(field_x0, math.floor(cx - radius - 0.5))
        dst_y0 = max(field_y0, math.floor(cy - radius - 0.5))
        dst_x1 = min(field_x1, math.ceil(cx + radius - 0.5))
        dst_y1 = min(field_y1, math.ceil(cy + radius - 0.5))
        if dst_x1 < dst_x0 or dst_y1 < dst_y0:
            continue

        # Snapshot previous displacement field inside source bounding box of this dab
        src_x0 = max(0, math.floor(dst_x0 - abs(eff_step_dx)))
        src_y0 = max(0, math.floor(dst_y0 - abs(eff_step_dy)))
        src_x1 = min(width - 1, math.ceil(dst_x1 + abs(eff_step_dx)))
        src_y1 = min(height - 1, math.ceil(dst_y1 + abs(eff_step_dy)))
        src_w = src_x1 - src_x0 + 1
        src_h = src_y1 - src_y0 + 1
        roi_off_x = [0.0] * (src_w * src_h)
        roi_off_y = [0.0] * (src_w * src_h)
        for row in range(src_h):
            gy = src_y0 + row
            if gy < field_y0 or gy > field_y1:
                continue
            f_row = (gy - field_y0) * field_w
            dst_row = row * src_w
            for col in range(src_w):
                gx = src_x0 + col
                if field_x0 <= gx <= field_x1:
                    f_idx = f_row + (gx - field_x0)
                    roi_off_x[dst_row + col] = field_off_x[f_idx]
                    roi_off_y[dst_row + col] = field_off_y[f_idx]

        dab_touched = False
        for y in range(dst_y0, dst_y1 + 1):
            ry = y + 0.5 - cy
            ry_sq = ry * ry
            if ry_sq >= radius_sq:
                continue
            f_row_off = (y - field_y0) * field_w - field_x0
            for x in range(dst_x0, dst_x1 + 1):
                rx = x + 0.5 - cx
                r_sq = rx * rx + ry_sq
                if r_sq >= radius_sq:
                    continue
                t = 1.0 - r_sq * inv_radius_sq
                falloff = t * t
                disp_x = eff_step_dx * falloff
                disp_y = eff_step_dy * falloff
                if abs(disp_x) < _MIN_DISPLACEMENT_EPS and abs(disp_y) < _MIN_DISPLACEMENT_EPS:
                    continue

                prev_x = _clampf(x - disp_x, 0.0, max_x)
                prev_y = _clampf(y - disp_y, 0.0, max_y)

                lfx = _clampf(prev_x - src_x0, 0.0, float(src_w - 1))
                lfy = _clampf(prev_y - src_y0, 0.0, float(src_h - 1))
                ix0 = math.floor(lfx)
                iy0 = math.floor(lfy)
                tx = lfx - ix0
                ty = lfy - iy0
                ix1 = min(src_w - 1, ix0 + 1)
                iy1 = min(src_h - 1, iy0 + 1)

                r0 = iy0 * src_w
                r1 = iy1 * src_w
                i00 = r0 + ix0
                i10 = r0 + ix1
                i01 = r1 + ix0
                i11 = r1 + ix1

                w00 = (1.0 - tx) * (1.0 - ty)
                w10 = tx * (1.0 - ty)
                w01 = (1.0 - tx) * ty
                w11 = tx * ty

                new_src_x = prev_x + (
                    w00 * roi_off_x[i00] + w10 * roi_off_x[i10] + w01 * roi_off_x[i01] + w11 * roi_off_x[i11]
                )
                new_src_y = prev_y + (
                    w00 * roi_off_y[i00] + w10 * roi_off_y[i10] + w01 * roi_off_y[i01] + w11 * roi_off_y[i11]
                )
                f_idx = f_row_off + x
                field_off_x[f_idx] = _clampf(new_src_x, 0.0, max_x) - x
                field_off_y[f_idx] = _clampf(new_src_y, 0.0, max_y) - y
                dab_touched = True

        if dab_touched:
            touched_x0 = min(touched_x0, dst_x0)
            touched_y0 = min(touched_y0, dst_y0)
            touched_x1 = max(touched_x1, dst_x1)
            touched_y1 = max(touched_y1, dst_y1)

    if touched_x1 < touched_x0 or touched_y1 < touched_y0:
        return {"changed": False, "steps": steps, "pixels_modified": 0}

    # Snapshot pre-stroke source buffers once before materializing
    src_rgba = bytes(rgba_buf)
    src_mask = list(semantic_mask) if semantic_mask is not None else None
    pixels_modified = 0

    for y in range(touched_y0, touched_y1 + 1):
        full_row = y * width
        f_row = (y - field_y0) * field_w - field_x0
        for x in range(touched_x0, touched_x1 + 1):
            f_idx = f_row + x
            ox = field_off_x[f_idx]
            oy = field_off_y[f_idx]
            if ox == 0.0 and oy == 0.0:
                continue

            fx = _clampf(x + ox, 0.0, max_x)
            fy = _clampf(y + oy, 0.0, max_y)
            ix0 = math.floor(fx)
            iy0 = math.floor(fy)
            tx = fx - ix0
            ty = fy - iy0
            ix1 = min(width - 1, ix0 + 1)
            iy1 = min(height - 1, iy0 + 1)

            w00 = (1.0 - tx) * (1.0 - ty)
            w10 = tx * (1.0 - ty)
            w01 = (1.0 - tx) * ty
            w11 = tx * ty

            idx00 = iy0 * width + ix0
            idx10 = iy0 * width + ix1
            idx01 = iy1 * width + ix0
            idx11 = iy1 * width + ix1

            p00 = idx00 * 4
            p10 = idx10 * 4
            p01 = idx01 * 4
            p11 = idx11 * 4

            a00 = src_rgba[p00 + 3]
            a10 = src_rgba[p10 + 3]
            a01 = src_rgba[p01 + 3]
            a11 = src_rgba[p11 + 3]

            sum_a = w00 * a00 + w10 * a10 + w01 * a01 + w11 * a11
            out_a = int(round(sum_a))
            if out_a <= 0:
                out_r = out_g = out_b = out_a = 0
                final_mask = 0
            else:
                out_a = min(255, out_a)
                wa00 = w00 * a00
                wa10 = w10 * a10
                wa01 = w01 * a01
                wa11 = w11 * a11
                inv_sum_a = 1.0 / sum_a
                out_r = _clamp8((wa00 * src_rgba[p00] + wa10 * src_rgba[p10] + wa01 * src_rgba[p01] + wa11 * src_rgba[p11]) * inv_sum_a)
                out_g = _clamp8((wa00 * src_rgba[p00 + 1] + wa10 * src_rgba[p10 + 1] + wa01 * src_rgba[p01 + 1] + wa11 * src_rgba[p11 + 1]) * inv_sum_a)
                out_b = _clamp8((wa00 * src_rgba[p00 + 2] + wa10 * src_rgba[p10 + 2] + wa01 * src_rgba[p01 + 2] + wa11 * src_rgba[p11 + 2]) * inv_sum_a)

                if src_mask is None:
                    final_mask = 0
                else:
                    nx = ix1 if tx >= 0.5 else ix0
                    ny = iy1 if ty >= 0.5 else iy0
                    n_idx = ny * width + nx
                    direct = src_mask[n_idx]
                    if direct > 0:
                        final_mask = direct
                    elif out_a >= 128 and src_rgba[n_idx * 4 + 3] < 128:
                        best_mat = 0
                        best_score = 0.0
                        for m_idx, wa in ((idx00, wa00), (idx10, wa10), (idx01, wa01), (idx11, wa11)):
                            mv = src_mask[m_idx]
                            if mv > 0 and wa > best_score:
                                best_score = wa
                                best_mat = mv
                        final_mask = best_mat
                    else:
                        final_mask = 0

            dst_idx = full_row + x
            dp = dst_idx * 4
            rgba_changed = (
                rgba_buf[dp] != out_r
                or rgba_buf[dp + 1] != out_g
                or rgba_buf[dp + 2] != out_b
                or rgba_buf[dp + 3] != out_a
            )
            mask_changed = semantic_mask is not None and semantic_mask[dst_idx] != final_mask
            if rgba_changed or mask_changed:
                rgba_buf[dp] = out_r
                rgba_buf[dp + 1] = out_g
                rgba_buf[dp + 2] = out_b
                rgba_buf[dp + 3] = out_a
                if semantic_mask is not None:
                    semantic_mask[dst_idx] = final_mask
                pixels_modified += 1

    return {"changed": pixels_modified > 0, "steps": steps, "pixels_modified": pixels_modified}


def build_liquify_strokes(size: int) -> list[dict[str, float | str]]:
    """Return the 3 deterministic Issue #199 strokes: 1 neck elongation + 2 waist pinches."""
    s = float(size)
    return [
        {
            "name": "neck_cork_elongation_up",
            "x0": 0.50 * s,
            "y0": 0.34 * s,
            "x1": 0.50 * s,
            "y1": 0.16 * s,
            "radius": max(4.0, 0.15 * s),
            "strength": 0.85,
        },
        {
            "name": "waist_pinch_left_inward",
            "x0": 0.26 * s,
            "y0": 0.635 * s,
            "x1": 0.38 * s,
            "y1": 0.635 * s,
            "radius": max(4.0, 0.14 * s),
            "strength": 0.85,
        },
        {
            "name": "waist_pinch_right_inward",
            "x0": 0.74 * s,
            "y0": 0.635 * s,
            "x1": 0.62 * s,
            "y1": 0.635 * s,
            "radius": max(4.0, 0.14 * s),
            "strength": 0.85,
        },
    ]


# ---------------------------------------------------------------------------
# Deterministic Potion-Bottle + Style-Reference Fixtures
# ---------------------------------------------------------------------------


def _bottle_half_width(ny: float) -> float:
    """Normalized half-width of the glass potion bottle at normalized y in [0.29, 0.86]."""
    if ny < 0.29 or ny > 0.86:
        return 0.0
    if ny < 0.32:
        # Neck lip flare
        return 0.068 - 0.010 * ((ny - 0.29) / 0.03)
    if ny < 0.44:
        # Bottle neck
        return 0.058
    if ny < 0.63:
        # Rounded shoulder widening to torso
        t = (ny - 0.44) / 0.19
        ease = 0.5 - 0.5 * math.cos(math.pi * t)
        return 0.058 + (0.22 - 0.058) * ease
    # Rounded torso tapering to base
    t = (ny - 0.63) / 0.23
    return max(0.0, 0.22 * math.sqrt(max(0.0, 1.0 - 0.68 * t * t)))


def _cork_half_width(ny: float) -> float:
    """Normalized half-width of the cork stopper at normalized y in [0.22, 0.30]."""
    if ny < 0.22 or ny > 0.30:
        return 0.0
    t = (ny - 0.22) / 0.08
    return 0.055 - 0.008 * t


def build_potion_bottle_fixture(
    size: int = 512,
) -> tuple[RgbaImage, list[int], list[MaterialSpec]]:
    """Build deterministic potion-bottle RGBA sketch + exact integer semanticMask."""
    rgba = bytearray(size * size * 4)
    semantic_mask = [0] * (size * size)
    inv_s = 1.0 / float(size)

    for y in range(size):
        ny = (y + 0.5) * inv_s
        bottle_hw = _bottle_half_width(ny)
        cork_hw = _cork_half_width(ny)
        in_ribbon_band = 0.61 <= ny <= 0.66
        for x in range(size):
            nx = (x + 0.5) * inv_s
            dx = abs(nx - 0.50)
            idx = y * size + x
            p = idx * 4

            # Bow knot accent at center of waist ribbon
            in_bow = ((nx - 0.50) / 0.045) ** 2 + ((ny - 0.635) / 0.032) ** 2 <= 1.0

            if cork_hw > 0.0 and dx <= cork_hw:
                grain = int(12.0 * math.sin(nx * 55.0 + ny * 18.0))
                rgba[p] = _clamp8(MAT_CORK_RGB[0] + grain)
                rgba[p + 1] = _clamp8(MAT_CORK_RGB[1] + grain * 0.7)
                rgba[p + 2] = _clamp8(MAT_CORK_RGB[2] + grain * 0.5)
                rgba[p + 3] = 255
                semantic_mask[idx] = MAT_CORK_ID
            elif bottle_hw > 0.0 and dx <= bottle_hw:
                if (in_ribbon_band and dx <= bottle_hw) or in_bow:
                    fold = int(16.0 * math.cos((nx - 0.50) * 40.0))
                    rgba[p] = _clamp8(MAT_RIBBON_RGB[0] + fold)
                    rgba[p + 1] = _clamp8(MAT_RIBBON_RGB[1] + fold * 0.3)
                    rgba[p + 2] = _clamp8(MAT_RIBBON_RGB[2] + fold * 0.3)
                    rgba[p + 3] = 255
                    semantic_mask[idx] = MAT_RIBBON_ID
                else:
                    # Translucent cyan-blue glass with left specular highlight
                    spec = max(0.0, 1.0 - abs((nx - 0.43) / 0.035)) if ny >= 0.45 else 0.0
                    edge = dx / max(1e-6, bottle_hw)
                    shade = int(-28.0 * (edge * edge) + 55.0 * spec)
                    rgba[p] = _clamp8(MAT_BOTTLE_RGB[0] + shade)
                    rgba[p + 1] = _clamp8(MAT_BOTTLE_RGB[1] + shade * 0.9)
                    rgba[p + 2] = _clamp8(MAT_BOTTLE_RGB[2] + shade * 0.6)
                    rgba[p + 3] = 235 if spec < 0.3 else 250
                    semantic_mask[idx] = MAT_BOTTLE_ID

    img = RgbaImage(width=size, height=size, pixels=bytes(rgba))
    mats = build_material_specs_from_semantic_mask(semantic_mask, size, size)
    return img, semantic_mask, mats


def overlay_hand_drawn_ribbon(
    rgba_img: RgbaImage,
    semantic_mask: list[int],
) -> tuple[RgbaImage, list[int]]:
    """Composite a fresh hand-drawn crimson ribbon stroke onto `rgba_img` and update `semanticMask`.

    Simulates the user drawing a new ribbon accent over the committed AI result
    before applying the Liquify brush so committed AI pixels + hand-drawn stroke +
    `semanticMask` all deform together in one pass.
    """
    w, h = rgba_img.width, rgba_img.height
    buf = bytearray(rgba_img.pixels)
    out_mask = list(semantic_mask)
    inv_w = 1.0 / float(w)
    inv_h = 1.0 / float(h)

    for y in range(h):
        ny = (y + 0.5) * inv_h
        if ny < 0.605 or ny > 0.665:
            continue
        for x in range(w):
            idx = y * w + x
            p = idx * 4
            if buf[p + 3] == 0:
                continue
            nx = (x + 0.5) * inv_w
            in_band = 0.618 <= ny <= 0.652
            in_knot = ((nx - 0.50) / 0.038) ** 2 + ((ny - 0.635) / 0.026) ** 2 <= 1.0
            if in_band or in_knot:
                sheen = int(14.0 * math.sin(nx * 45.0))
                buf[p] = _clamp8(MAT_RIBBON_RGB[0] + sheen)
                buf[p + 1] = _clamp8(MAT_RIBBON_RGB[1] + sheen * 0.25)
                buf[p + 2] = _clamp8(MAT_RIBBON_RGB[2] + sheen * 0.25)
                buf[p + 3] = 255
                out_mask[idx] = MAT_RIBBON_ID

    return RgbaImage(width=w, height=h, pixels=bytes(buf)), out_mask


def build_material_specs_from_semantic_mask(
    semantic_mask: Sequence[int],
    width: int,
    height: int,
) -> list[MaterialSpec]:
    """Build MaterialSpec tuples directly from exact integer `semanticMask` IDs."""
    specs_meta = (
        (MAT_BOTTLE_ID, "mat_glass_bottle", "glass_potion_bottle", MAT_BOTTLE_PROMPT, MAT_BOTTLE_COLOR, 0.85),
        (MAT_CORK_ID, "mat_cork", "cork_stopper", MAT_CORK_PROMPT, MAT_CORK_COLOR, 1.0),
        (MAT_RIBBON_ID, "mat_ribbon", "crimson_silk_ribbon", MAT_RIBBON_PROMPT, MAT_RIBBON_COLOR, 1.0),
    )
    out: list[MaterialSpec] = []
    for mat_num, mat_id, name, prompt, color, opacity in specs_meta:
        weights = bytes(255 if m == mat_num else 0 for m in semantic_mask)
        if any(weights):
            out.append(
                MaterialSpec(
                    id=mat_id,
                    name=name,
                    prompt=prompt,
                    color=color,
                    palette_colors=(color,),
                    opacity=opacity,
                    mask_image=mask_weights_to_rgba_image(width, height, weights),
                    mask_weights=weights,
                )
            )
    return out


def build_painterly_style_reference(size: int = 256) -> RgbaImage:
    """Deterministic painterly alchemy style reference fixture."""
    buf = bytearray(size * size * 4)
    inv_s = 1.0 / float(size)
    for y in range(size):
        ny = (y + 0.5) * inv_s
        for x in range(size):
            nx = (x + 0.5) * inv_s
            p = (y * size + x) * 4
            stroke = math.sin(nx * 24.0 + math.cos(ny * 18.0)) * 22.0
            buf[p] = _clamp8(48.0 + 150.0 * (1.0 - ny) + stroke)
            buf[p + 1] = _clamp8(95.0 + 90.0 * nx + stroke * 0.6)
            buf[p + 2] = _clamp8(145.0 + 70.0 * math.sin(nx * 6.0) + stroke * 0.4)
            buf[p + 3] = 255
    return RgbaImage(width=size, height=size, pixels=bytes(buf))


def render_semantic_mask_overlay(
    semantic_mask: Sequence[int],
    width: int,
    height: int,
) -> RgbaImage:
    """Render exact integer `semanticMask` IDs as a color-coded RGBA overlay."""
    palette = {
        MAT_BOTTLE_ID: MAT_BOTTLE_RGB,
        MAT_CORK_ID: MAT_CORK_RGB,
        MAT_RIBBON_ID: MAT_RIBBON_RGB,
    }
    buf = bytearray(width * height * 4)
    for idx, mid in enumerate(semantic_mask):
        rgb = palette.get(mid)
        if rgb is not None:
            p = idx * 4
            buf[p] = rgb[0]
            buf[p + 1] = rgb[1]
            buf[p + 2] = rgb[2]
            buf[p + 3] = 255
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


# ---------------------------------------------------------------------------
# Quantitative Geometry & Integrity Metrics
# ---------------------------------------------------------------------------


def measure_rgba_geometry(img: RgbaImage, *, alpha_threshold: int = 128) -> dict[str, int | None]:
    """Measure opaque silhouette top-Y, bottom-Y, total height, and waist row width."""
    w, h = img.width, img.height
    px = img.pixels
    top_y: int | None = None
    bot_y: int | None = None
    waist_y = int(round(0.635 * h))
    waist_min_x: int | None = None
    waist_max_x: int | None = None

    for y in range(h):
        row_has_opaque = False
        row_off = y * w * 4
        for x in range(w):
            if px[row_off + x * 4 + 3] >= alpha_threshold:
                row_has_opaque = True
                if y == waist_y:
                    if waist_min_x is None or x < waist_min_x:
                        waist_min_x = x
                    if waist_max_x is None or x > waist_max_x:
                        waist_max_x = x
        if row_has_opaque:
            if top_y is None:
                top_y = y
            bot_y = y

    height_px = (bot_y - top_y + 1) if (top_y is not None and bot_y is not None) else 0
    waist_w = (waist_max_x - waist_min_x + 1) if (waist_min_x is not None and waist_max_x is not None) else 0
    return {
        "neck_top_y": top_y,
        "bottom_y": bot_y,
        "bottle_height_px": height_px,
        "waist_y": waist_y,
        "waist_width_px": waist_w,
    }


def measure_mask_geometry(
    semantic_mask: Sequence[int],
    width: int,
    height: int,
) -> dict[str, int | None]:
    """Measure `semanticMask` top-Y, bottom-Y, total height, and waist row width."""
    top_y: int | None = None
    bot_y: int | None = None
    waist_y = int(round(0.635 * height))
    waist_min_x: int | None = None
    waist_max_x: int | None = None

    for y in range(height):
        row_has_mat = False
        row_off = y * width
        for x in range(width):
            if semantic_mask[row_off + x] > 0:
                row_has_mat = True
                if y == waist_y:
                    if waist_min_x is None or x < waist_min_x:
                        waist_min_x = x
                    if waist_max_x is None or x > waist_max_x:
                        waist_max_x = x
        if row_has_mat:
            if top_y is None:
                top_y = y
            bot_y = y

    height_px = (bot_y - top_y + 1) if (top_y is not None and bot_y is not None) else 0
    waist_w = (waist_max_x - waist_min_x + 1) if (waist_min_x is not None and waist_max_x is not None) else 0
    return {
        "neck_top_y": top_y,
        "bottom_y": bot_y,
        "bottle_height_px": height_px,
        "waist_y": waist_y,
        "waist_width_px": waist_w,
    }


def _count_non_canonical_transparent(img: RgbaImage) -> int:
    px = img.pixels
    bad = 0
    for i in range(0, len(px), 4):
        if px[i + 3] == 0 and (px[i] != 0 or px[i + 1] != 0 or px[i + 2] != 0):
            bad += 1
    return bad


# ---------------------------------------------------------------------------
# Checkerboard Contact Sheet Builder (Zero Third-Party Dependencies)
# ---------------------------------------------------------------------------


def _composite_rgba_over_checkerboard(img: RgbaImage, cell_px: int = 12) -> bytes:
    w, h = img.width, img.height
    px = img.pixels
    out = bytearray(w * h * 3)
    for y in range(h):
        cy = (y // cell_px) & 1
        for x in range(w):
            cx = (x // cell_px) & 1
            bg = 236 if (cx ^ cy) == 0 else 206
            sp = (y * w + x) * 4
            dp = (y * w + x) * 3
            a = px[sp + 3]
            if a == 0:
                out[dp] = bg
                out[dp + 1] = bg
                out[dp + 2] = bg
            elif a == 255:
                out[dp] = px[sp]
                out[dp + 1] = px[sp + 1]
                out[dp + 2] = px[sp + 2]
            else:
                sa = a / 255.0
                inv = 1.0 - sa
                out[dp] = _clamp8(px[sp] * sa + bg * inv)
                out[dp + 1] = _clamp8(px[sp + 1] * sa + bg * inv)
                out[dp + 2] = _clamp8(px[sp + 2] * sa + bg * inv)
    return bytes(out)


def _resize_rgb_nearest(rgb: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    out = bytearray(dst_w * dst_h * 3)
    for dy in range(dst_h):
        sy = min(src_h - 1, (dy * src_h) // dst_h)
        for dx in range(dst_w):
            sx = min(src_w - 1, (dx * src_w) // dst_w)
            sp = (sy * src_w + sx) * 3
            dp = (dy * dst_w + dx) * 3
            out[dp : dp + 3] = rgb[sp : sp + 3]
    return bytes(out)


def _draw_bitmap_text(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    text: str,
    color: tuple[int, int, int],
    *,
    scale: int = 2,
) -> None:
    cursor_x = x0
    r, g, b = color
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, bits in enumerate(glyph):
            for col_idx, bit in enumerate(bits):
                if bit != "1":
                    continue
                for sy in range(scale):
                    py = y0 + row_idx * scale + sy
                    if py < 0 or py >= height:
                        continue
                    for sx in range(scale):
                        px = cursor_x + col_idx * scale + sx
                        if 0 <= px < width:
                            off = (py * width + px) * 3
                            buf[off] = r
                            buf[off + 1] = g
                            buf[off + 2] = b
        cursor_x += 6 * scale


def build_contact_sheet_rgb(
    rows: list[list[tuple[str, RgbaImage]]],
    *,
    tile_size: int = 256,
    header_h: int = 28,
    gap: int = 10,
) -> tuple[bytes, int, int]:
    """Assemble a labeled RGB contact sheet with checkerboard transparency backing."""
    num_rows = len(rows)
    max_cols = max((len(r) for r in rows), default=1)
    sheet_w = max_cols * tile_size + (max_cols + 1) * gap
    row_h = tile_size + header_h
    sheet_h = num_rows * row_h + (num_rows + 1) * gap
    buf = bytearray(sheet_w * sheet_h * 3)
    buf[:] = bytes((28, 31, 38)) * (sheet_w * sheet_h)

    for r_idx, row in enumerate(rows):
        ty = gap + r_idx * (row_h + gap)
        for c_idx, (title, rgba_img) in enumerate(row):
            tx = gap + c_idx * (tile_size + gap)
            hdr_col = bytes((46, 54, 68)) * tile_size
            for y in range(ty, ty + header_h):
                rs = (y * sheet_w + tx) * 3
                buf[rs : rs + tile_size * 3] = hdr_col
            scale = 2 if len(title) * 12 + 12 <= tile_size else 1
            _draw_bitmap_text(
                buf, sheet_w, sheet_h, tx + 8, ty + (7 if scale == 2 else 10), title, (240, 244, 248), scale=scale
            )

            checker_rgb = _composite_rgba_over_checkerboard(rgba_img)
            thumb = _resize_rgb_nearest(checker_rgb, rgba_img.width, rgba_img.height, tile_size, tile_size)
            img_y = ty + header_h
            stride = tile_size * 3
            for y in range(tile_size):
                ds = ((img_y + y) * sheet_w + tx) * 3
                ss = y * stride
                buf[ds : ds + stride] = thumb[ss : ss + stride]

    return bytes(buf), sheet_w, sheet_h


# ---------------------------------------------------------------------------
# Provenance & Experiment Runner
# ---------------------------------------------------------------------------


def resolve_model_provenance(
    *,
    backend: str,
    model_id: str,
    requested_revision: str | None = None,
    meta: Any = None,
    engine: Any = None,
    lcm_lora_repo: str | None = None,
    taesdxl_repo: str | None = None,
    ip_adapter_repo: str | None = None,
    ip_adapter_subfolder: str | None = None,
    ip_adapter_weight: str | None = None,
    ip_adapter_loaded: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Resolve offline HF commit SHAs under `diffusers`; strictly `None` on CPU stub / dry-run."""
    if backend != "diffusers":
        return None, {
            "lcm_lora_sdxl": {"repo_id": lcm_lora_repo, "revision": None, "loaded": False},
            "taesdxl": {"repo_id": taesdxl_repo, "revision": None, "loaded": False},
            "ip_adapter": {
                "repo_id": ip_adapter_repo,
                "subfolder": ip_adapter_subfolder,
                "weight_name": ip_adapter_weight,
                "revision": None,
                "loaded": False,
            },
        }

    pipe = getattr(engine, "_pipe", None) if engine is not None else None
    meta_rev = getattr(meta, "model_revision", None) if meta is not None else None
    if isinstance(meta_rev, str) and is_commit_sha(meta_rev):
        resolved_model_rev: str | None = meta_rev.strip()
    else:
        resolved = resolve_hf_commit_hash(
            model_id,
            requested_revision=requested_revision,
            pipe=pipe,
            cache_dir=cache_dir,
        )
        resolved_model_rev = str(resolved) if resolved else (meta_rev.strip() if isinstance(meta_rev, str) and meta_rev.strip() else None)

    lcm_loaded = bool(getattr(engine, "_lcm_loaded", False)) if engine is not None else False
    tiny_vae_loaded = bool(getattr(engine, "_tiny_vae", None) is not None) if engine is not None else False
    lcm_rev = resolve_hf_commit_hash(lcm_lora_repo, cache_dir=cache_dir) if (lcm_loaded and lcm_lora_repo) else None
    taesdxl_rev = resolve_hf_commit_hash(taesdxl_repo, cache_dir=cache_dir) if (tiny_vae_loaded and taesdxl_repo) else None
    ip_rev = resolve_hf_commit_hash(ip_adapter_repo, cache_dir=cache_dir) if (ip_adapter_loaded and ip_adapter_repo) else None

    return resolved_model_rev, {
        "lcm_lora_sdxl": {"repo_id": lcm_lora_repo, "revision": str(lcm_rev) if lcm_rev else None, "loaded": bool(lcm_loaded and lcm_lora_repo)},
        "taesdxl": {"repo_id": taesdxl_repo, "revision": str(taesdxl_rev) if taesdxl_rev else None, "loaded": bool(tiny_vae_loaded and taesdxl_repo)},
        "ip_adapter": {
            "repo_id": ip_adapter_repo,
            "subfolder": ip_adapter_subfolder,
            "weight_name": ip_adapter_weight,
            "revision": str(ip_rev) if ip_rev else None,
            "loaded": bool(ip_adapter_loaded and ip_adapter_repo),
        },
    }


def run_liquify_regeneration_experiment(
    *,
    backend: str = "stub",
    device: str | None = None,
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    model_revision: str | None = None,
    local_files_only: bool = False,
    size: int = 512,
    seed: int = 42,
    mode: str = "finish",
    steps: int | None = None,
    strength: float = 0.65,
    guidance_scale: float | None = None,
    with_reference: bool = True,
    reference_image_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    command_line: str = "",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Issue #199 before-warp / after-warp / after-regenerate comparison experiment."""
    if backend not in ("stub", "diffusers"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'stub' or 'diffusers'.")
    if dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {VALID_DTYPES}.")
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}.")
    if size < 48 or size > 4096 or (size % 8 != 0):
        raise ValueError(f"size must be a multiple of 8 in [48, 4096], got {size}.")
    if not math.isfinite(strength) or strength <= 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in (0.0, 1.0], got {strength!r}.")

    eff_steps = steps if steps is not None else (6 if mode == "preview" else 25)
    eff_cfg = guidance_scale if guidance_scale is not None else (1.5 if mode == "preview" else 7.5)
    if eff_steps < 1:
        raise ValueError("steps must be >= 1.")

    effective_device = "cpu" if backend == "stub" else (device or "cuda")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(output_dir) if output_dir else Path("experiments/runs") / f"issue199-liquify-regen-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = _ArtifactRecorder(out_dir)

    presets = load_inference_presets()
    config = InferenceEngineConfig(
        backend=backend,
        model_id=model_id,
        model_revision=model_revision if backend == "diffusers" else None,
        dtype=dtype,
        device=effective_device,
        local_files_only=local_files_only,
        silhouette_mode="preserve",
        interior_alpha_mode="preserve",
        crop_detail_mode="off",
        use_preview_tiny_vae=True,
        use_prompt_cache=True,
        regional_strategy="latent_multidiffusion",
    )
    engine: Any = StubInferenceEngine(config) if backend == "stub" else DiffusersInferenceEngine(config)
    meta = engine.load()
    cancel_ev = threading.Event()

    # Build initial bottle fixture + optional identical style reference
    init_rgba, init_mask, init_mats = build_potion_bottle_fixture(size=size)
    init_mask_overlay = render_semantic_mask_overlay(init_mask, size, size)
    recorder.save_rgba("initial_sketch", out_dir / "initial_sketch.png", init_rgba)
    before_mask_art = recorder.save_rgba("before_mask_overlay", out_dir / "before_mask_overlay.png", init_mask_overlay)

    ref_spec: ReferenceImageSpec | None = None
    ref_img: RgbaImage | None = None
    if with_reference:
        if reference_image_path is not None:
            ref_img = decode_png_bytes(Path(reference_image_path).read_bytes())
        else:
            ref_img = build_painterly_style_reference(size=min(256, size))
        ref_spec = ReferenceImageSpec(image=ref_img, mode="style", weight=0.40)
        recorder.save_rgba("reference_style", out_dir / "reference_style.png", ref_img)

    shared_settings = GenerationSettings(
        steps=eff_steps,
        strength=strength,
        guidance_scale=eff_cfg,
        seed=seed,
        interior_alpha_mode="preserve",
        crop_detail_mode="off",
    )

    # Step 1: Generate before Liquify warp
    req_before = GenerateRequest(
        request_id="i199-step1-before-warp",
        layer_id="layer_potion",
        edit_revision=1,
        mode=mode,
        image=init_rgba,
        global_prompt=DEFAULT_GLOBAL_PROMPT,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        materials=tuple(init_mats),
        region_mask_image=None,
        region_mask_weights=None,
        reference_image=ref_spec,
        settings=shared_settings,
    )
    t0 = time.perf_counter()
    res_before = engine.generate(req_before, cancel_event=cancel_ev)
    wall_ms_before = round((time.perf_counter() - t0) * 1000.0, 2)
    before_gen_img: RgbaImage = res_before.image
    before_art = recorder.save_rgba("before_warp_gen", out_dir / "before_warp_gen.png", before_gen_img)

    # Step 2: Composite hand-drawn ribbon overlay onto committed AI result, then apply Liquify strokes
    unified_rgba, unified_mask = overlay_hand_drawn_ribbon(before_gen_img, init_mask)
    warp_rgba_buf = bytearray(unified_rgba.pixels)
    warped_mask = list(unified_mask)
    strokes = build_liquify_strokes(size)
    stroke_logs: list[dict[str, Any]] = []
    for st in strokes:
        s_res = apply_liquify_stroke_segment(
            warp_rgba_buf,
            warped_mask,
            size,
            size,
            x0=float(st["x0"]),
            y0=float(st["y0"]),
            x1=float(st["x1"]),
            y1=float(st["y1"]),
            radius=float(st["radius"]),
            strength=float(st["strength"]),
        )
        stroke_logs.append({"name": st["name"], **st, **s_res})

    after_warp_input_img = RgbaImage(width=size, height=size, pixels=bytes(warp_rgba_buf))
    after_warp_mask_overlay = render_semantic_mask_overlay(warped_mask, size, size)
    after_input_art = recorder.save_rgba("after_warp_input", out_dir / "after_warp_input.png", after_warp_input_img)
    after_mask_art = recorder.save_rgba(
        "after_warp_mask_overlay", out_dir / "after_warp_mask_overlay.png", after_warp_mask_overlay
    )

    warped_mats = build_material_specs_from_semantic_mask(warped_mask, size, size)

    # Step 3: Regenerate from warped RGBA + warped semanticMask with IDENTICAL prompt, reference, and seed
    req_regen = GenerateRequest(
        request_id="i199-step3-after-warp-regen",
        layer_id="layer_potion",
        edit_revision=2,
        mode=mode,
        image=after_warp_input_img,
        global_prompt=DEFAULT_GLOBAL_PROMPT,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        materials=tuple(warped_mats),
        region_mask_image=None,
        region_mask_weights=None,
        reference_image=ref_spec,
        settings=shared_settings,
    )
    t1 = time.perf_counter()
    res_regen = engine.generate(req_regen, cancel_event=cancel_ev)
    wall_ms_regen = round((time.perf_counter() - t1) * 1000.0, 2)
    after_regen_img: RgbaImage = res_regen.image
    after_regen_art = recorder.save_rgba("after_warp_regen", out_dir / "after_warp_regen.png", after_regen_img)

    # Quantitative geometry & integrity metrics
    geom_before = measure_rgba_geometry(before_gen_img)
    geom_after_input = measure_rgba_geometry(after_warp_input_img)
    geom_after_regen = measure_rgba_geometry(after_regen_img)
    geom_before_mask = measure_mask_geometry(init_mask, size, size)
    geom_warped_mask = measure_mask_geometry(warped_mask, size, size)

    neck_elongation_input_px = (
        int(geom_before["neck_top_y"]) - int(geom_after_input["neck_top_y"])
        if (geom_before["neck_top_y"] is not None and geom_after_input["neck_top_y"] is not None)
        else 0
    )
    neck_elongation_regen_px = (
        int(geom_before["neck_top_y"]) - int(geom_after_regen["neck_top_y"])
        if (geom_before["neck_top_y"] is not None and geom_after_regen["neck_top_y"] is not None)
        else 0
    )
    waist_narrowing_input_px = int(geom_before["waist_width_px"] or 0) - int(geom_after_input["waist_width_px"] or 0)
    waist_narrowing_regen_px = int(geom_before["waist_width_px"] or 0) - int(geom_after_regen["waist_width_px"] or 0)

    mask_neck_elongation_px = (
        int(geom_before_mask["neck_top_y"]) - int(geom_warped_mask["neck_top_y"])
        if (geom_before_mask["neck_top_y"] is not None and geom_warped_mask["neck_top_y"] is not None)
        else 0
    )
    mask_waist_narrowing_px = int(geom_before_mask["waist_width_px"] or 0) - int(geom_warped_mask["waist_width_px"] or 0)

    warped_mask_ids = sorted(set(warped_mask))
    semantic_mask_valid_ids_only = set(warped_mask_ids) <= VALID_MATERIAL_IDS
    warped_alpha_zero_mask_nonzero = sum(
        1
        for i in range(size * size)
        if after_warp_input_img.pixels[i * 4 + 3] == 0 and warped_mask[i] != 0
    )
    non_canonical_transparent_total = (
        _count_non_canonical_transparent(before_gen_img)
        + _count_non_canonical_transparent(after_warp_input_img)
        + _count_non_canonical_transparent(after_regen_img)
    )

    # 3-panel side-by-side contact sheet (Row 1) + mask overlays & reference (Row 2)
    row1 = [
        ("1. BEFORE WARP GEN", before_gen_img),
        ("2. AFTER WARP (INPUT)", after_warp_input_img),
        ("3. AFTER WARP REGEN", after_regen_img),
    ]
    row2 = [
        ("BEFORE MASK OVERLAY", init_mask_overlay),
        ("WARPED MASK OVERLAY", after_warp_mask_overlay),
        ("STYLE REFERENCE" if ref_img is not None else "INITIAL SKETCH", ref_img if ref_img is not None else init_rgba),
    ]
    tile_size = min(256, max(64, size))
    sheet_rgb, sheet_w, sheet_h = build_contact_sheet_rgb([row1, row2], tile_size=tile_size)
    sheet_art = recorder.save_rgb(
        "contact_sheet",
        out_dir / "contact_sheet_liquify_regen.png",
        sheet_w,
        sheet_h,
        sheet_rgb,
    )

    resolved_model_rev, aux_revs = resolve_model_provenance(
        backend=backend,
        model_id=meta.model_id,
        requested_revision=model_revision,
        meta=meta,
        engine=engine,
        lcm_lora_repo=presets.preview.lcm_lora_repo if presets.preview.lcm_lora_enabled else None,
        taesdxl_repo=config.preview_tiny_vae_repo if config.use_preview_tiny_vae else None,
        ip_adapter_repo=presets.reference_style.ip_adapter_repo,
        ip_adapter_subfolder=presets.reference_style.ip_adapter_subfolder,
        ip_adapter_weight=presets.reference_style.ip_adapter_weight,
        ip_adapter_loaded=bool(with_reference and backend == "diffusers"),
        cache_dir=cache_dir,
    )

    vram_samples = [
        v
        for v in (
            _normalize_optional_mb(res_before.peak_vram_allocated_mb) if backend == "diffusers" else None,
            _normalize_optional_mb(res_regen.peak_vram_allocated_mb) if backend == "diffusers" else None,
        )
        if v is not None
    ]

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#199",
        "timestamp_utc": ts,
        "command_line": command_line or shlex.join([sys.executable, __file__, *sys.argv[1:]]),
        "execution_mode": "dry_run" if backend == "stub" else "real_gpu",
        "real_gpu_verified": bool(meta.real_gpu_verified) if backend == "diffusers" else False,
        "backend": backend,
        "device": effective_device,
        "dtype": dtype,
        "model_id": meta.model_id,
        "model_revision": resolved_model_rev,
        "auxiliary_model_revisions": aux_revs,
        "gpu_device_name": meta.gpu_device_name,
        "gpu_policy_matched": meta.gpu_policy_matched if backend == "diffusers" else None,
        "load_wall_ms": round(float(meta.load_wall_ms), 2),
        "peak_vram_allocated_mb": max(vram_samples) if vram_samples else None,
        "canvas_size": {"width": size, "height": size},
        "generation_params": {
            "global_prompt": DEFAULT_GLOBAL_PROMPT,
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "mode": mode,
            "steps": eff_steps,
            "strength": strength,
            "guidance_scale": eff_cfg,
            "seed": seed,
            "with_reference": with_reference,
            "identical_params_before_and_after": True,
        },
        "strokes": stroke_logs,
        "geometry": {
            "before_warp_gen": geom_before,
            "after_warp_input": geom_after_input,
            "after_warp_regen": geom_after_regen,
            "before_mask": geom_before_mask,
            "warped_mask": geom_warped_mask,
        },
        "metrics": {
            "neck_elongation_input_px": neck_elongation_input_px,
            "neck_elongation_regen_px": neck_elongation_regen_px,
            "waist_narrowing_input_px": waist_narrowing_input_px,
            "waist_narrowing_regen_px": waist_narrowing_regen_px,
            "mask_neck_elongation_px": mask_neck_elongation_px,
            "mask_waist_narrowing_px": mask_waist_narrowing_px,
            "semantic_mask_valid_ids_only": semantic_mask_valid_ids_only,
            "warped_mask_unique_ids": warped_mask_ids,
            "warped_alpha_zero_mask_nonzero": warped_alpha_zero_mask_nonzero,
            "non_canonical_transparent_pixels": non_canonical_transparent_total,
            "before_gpu_ms": round(float(res_before.gpu_ms), 2),
            "before_wall_ms": wall_ms_before,
            "regen_gpu_ms": round(float(res_regen.gpu_ms), 2),
            "regen_wall_ms": wall_ms_regen,
        },
        "panels": {
            "before_warp_gen": before_art["path"],
            "after_warp_input": after_input_art["path"],
            "after_warp_regen": after_regen_art["path"],
            "before_mask_overlay": before_mask_art["path"],
            "after_warp_mask_overlay": after_mask_art["path"],
        },
        "contact_sheet": sheet_art["path"],
        "artifacts": recorder.to_manifest_dict(contact_sheet_path=sheet_art["path"]),
        **_git_info(),
        "python_version": sys.version.split()[0],
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        "# Issue #199 Liquify Warp & Regeneration Comparison Summary",
        "",
        f"- **Execution Mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{backend}` on `{manifest['gpu_device_name']}` (`device={effective_device}`, `dtype={dtype}`)",
        f"- **Model**: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- **Shared Generation Params**: `mode={mode}`, `steps={eff_steps}`, `strength={strength}`, `guidance_scale={eff_cfg}`, `seed={seed}`, `with_reference={with_reference}`, `size={size}x{size}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (`dirty={manifest['git_dirty']}`)",
        "",
        "## Geometry & Integrity Metrics",
        "",
        "| Stage | `neck_top_y` | `bottle_height_px` | `waist_width_px` |",
        "| --- | ---: | ---: | ---: |",
        f"| `before_warp_gen` | {geom_before['neck_top_y']} | {geom_before['bottle_height_px']} | {geom_before['waist_width_px']} |",
        f"| `after_warp_input` | {geom_after_input['neck_top_y']} | {geom_after_input['bottle_height_px']} | {geom_after_input['waist_width_px']} |",
        f"| `after_warp_regen` | {geom_after_regen['neck_top_y']} | {geom_after_regen['bottle_height_px']} | {geom_after_regen['waist_width_px']} |",
        f"| `before_mask` | {geom_before_mask['neck_top_y']} | {geom_before_mask['bottle_height_px']} | {geom_before_mask['waist_width_px']} |",
        f"| `warped_mask` | {geom_warped_mask['neck_top_y']} | {geom_warped_mask['bottle_height_px']} | {geom_warped_mask['waist_width_px']} |",
        "",
        f"- **`neck_elongation_input_px`**: `{neck_elongation_input_px}` | **`neck_elongation_regen_px`**: `{neck_elongation_regen_px}`",
        f"- **`waist_narrowing_input_px`**: `{waist_narrowing_input_px}` | **`waist_narrowing_regen_px`**: `{waist_narrowing_regen_px}`",
        f"- **`semantic_mask_valid_ids_only`**: `{semantic_mask_valid_ids_only}` (`ids={warped_mask_ids}`)",
        f"- **Contact Sheet**: `{sheet_art['path']}`",
    ]
    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "manifest_json": str(manifest_path),
        "summary_md": str(summary_path),
        "manifest": manifest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Issue #199 reproducible Liquify warp before/after/regeneration comparison CLI."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency CPU stub verification (forces --backend stub --device cpu).",
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "diffusers"),
        default="stub",
        help="Inference backend: 'stub' (CPU dry-run) or 'diffusers' (A100/H100 CUDA).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Target device ('cpu' for stub, 'cuda' for diffusers).",
    )
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Torch dtype (default: bf16).")
    parser.add_argument("--model-id", default=DEFAULT_SDXL_MODEL_ID, help="SDXL model ID or local path.")
    parser.add_argument("--model-revision", default=None, help="Optional HF model revision/commit SHA.")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF weights strictly from cache.")
    parser.add_argument("--size", type=int, default=512, help="Square canvas size in px (multiple of 8, default: 512).")
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed for both before & after warp (default: 42).")
    parser.add_argument("--mode", choices=VALID_MODES, default="finish", help="Generation mode (default: finish).")
    parser.add_argument("--steps", type=int, default=None, help="Denoising steps (defaults: 6 preview / 25 finish).")
    parser.add_argument("--strength", type=float, default=0.65, help="Denoising strength (default: 0.65).")
    parser.add_argument("--guidance-scale", type=float, default=None, help="CFG guidance scale (defaults: 1.5 preview / 7.5 finish).")
    parser.add_argument("--no-reference", action="store_true", help="Disable painterly style reference image.")
    parser.add_argument("--reference-image", type=Path, default=None, help="Optional custom style reference PNG path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for PNGs, manifest.json, and summary.md.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backend = "stub" if args.dry_run else args.backend
    device = "cpu" if backend == "stub" else (args.device or "cuda")
    cmd_str = shlex.join([sys.executable, __file__, *(argv if argv is not None else sys.argv[1:])])

    try:
        result = run_liquify_regeneration_experiment(
            backend=backend,
            device=device,
            dtype=args.dtype,
            model_id=args.model_id,
            model_revision=args.model_revision,
            local_files_only=args.local_files_only,
            size=args.size,
            seed=args.seed,
            mode=args.mode,
            steps=args.steps,
            strength=args.strength,
            guidance_scale=args.guidance_scale,
            with_reference=not args.no_reference,
            reference_image_path=args.reference_image,
            output_dir=args.output_dir,
            command_line=cmd_str,
        )
    except ValueError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    except (GpuPolicyError, EngineLoadError) as exc:
        print(f"ENVIRONMENT/GPU POLICY ERROR: {exc}", file=sys.stderr)
        return EXIT_ENV_POLICY_ERROR
    except Exception as exc:
        print(f"RUNTIME ERROR: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    m = result["manifest"]
    print(
        json.dumps(
            {
                "issue": m["issue"],
                "execution_mode": m["execution_mode"],
                "real_gpu_verified": m["real_gpu_verified"],
                "output_dir": result["output_dir"],
                "png_count": m["artifacts"]["png_count"],
                "metrics": m["metrics"],
            },
            ensure_ascii=False,
        )
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
