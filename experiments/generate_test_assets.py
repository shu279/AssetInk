#!/usr/bin/env python3
"""Generate license-free synthetic baseline sketch assets for AssetInk MVP.

Produces a clean, deterministic RGBA PNG sketch of the MVP motif from Issue #1:
a carved wooden handle with an ornate metal collar, curved guard ornament, and
metal pommel drawn on a transparent canvas with anti-aliased edges.

Pure Python 3.12 standard library only (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.png_utils import sha256_file, write_png_file

DEFAULT_OUTPUT = Path("experiments/assets/baseline_sketch_wooden_handle_metal_ornament.png")
DEFAULT_REFERENCE_OUTPUT = Path("experiments/assets/reference_style_paper_cutout_teacup.png")
DEFAULT_STROKE_HISTORY_SPEC = Path("experiments/assets/stroke_history_wood_metal.json")
DEFAULT_SIZE = 1024

DEFAULT_PROMPT = (
    "stylized game asset illustration of a carved dark wooden handle with an ornate "
    "brushed steel and gold metal guard ornament, crisp painterly anime shading, "
    "clean silhouette, studio lighting, isolated object"
)
DEFAULT_STYLE_PROMPT = (
    "stylized game asset illustration of a carved dark wooden handle with an ornate "
    "brushed steel and gold metal guard ornament, paper cutout craft style, rough textured "
    "handmade cotton paper and woven linen fabric layers, soft layered drop shadows, "
    "warm ochre terracotta and indigo matte palette, clean silhouette, isolated object"
)
DEFAULT_NEGATIVE_PROMPT = (
    "text, watermark, signature, photographic, blurry, lowres, deformed, cropped, busy background"
)
DEFAULT_REFERENCE_CONTENT_PROMPT = "a ceramic teacup on a saucer with rising steam clouds and a botanical leaf"
DEFAULT_STRENGTHS = [0.35, 0.55, 0.75]
DEFAULT_SEED = 42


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


def render_baseline_sketch(size: int = DEFAULT_SIZE) -> bytes:
    """Render deterministic RGBA pixels of a wooden handle + metal ornament sketch."""
    frames = render_stroke_history_frames(size=size, max_frame=6)
    return frames[-1]["pixels"]  # type: ignore[return-value]


def render_stroke_history_frames(
    size: int = DEFAULT_SIZE,
    *,
    max_frame: int = 7,
) -> list[dict[str, object]]:
    """Render deterministic progressive RGBA frames of the wood+metal stroke history.

    Frames 1..6 build up the exact baseline wooden-handle + metal-ornament sketch
    (so Frame 6 is byte-identical to `render_baseline_sketch(size)`).
    Frame 6 adds small fine engraved filigree lines (~0.2% pixels) and Frame 7 adds
    a tiny specular accent stroke (~0.1% pixels) specifically to test whether
    StreamDiffusion's similarity filter skips small incremental edits (Issue #8).
    """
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


def generate_baseline_asset(
    output_path: Path = DEFAULT_OUTPUT,
    *,
    size: int = DEFAULT_SIZE,
    metadata_path: Path | None = None,
) -> dict[str, object]:
    """Generate the baseline RGBA PNG sketch and accompanying metadata JSON."""
    pixels = render_baseline_sketch(size=size)
    write_png_file(output_path, size, size, pixels, color_type=6, compression_level=6)

    alpha_values = pixels[3::4]
    transparent_pixels = sum(1 for a in alpha_values if a == 0)
    semi_transparent_pixels = sum(1 for a in alpha_values if 0 < a < 255)
    opaque_pixels = sum(1 for a in alpha_values if a == 255)

    meta_path = metadata_path or output_path.with_suffix(".json")
    metadata: dict[str, object] = {
        "asset_id": "assetink-baseline-wooden-handle-metal-ornament",
        "license": "CC0-1.0 (programmatically generated synthetic sketch; no external copyrighted material)",
        "generator": "experiments/generate_test_assets.py",
        "output_png": str(output_path),
        "width": size,
        "height": size,
        "color_type": "RGBA",
        "bit_depth": 8,
        "alpha_mode": "straight",
        "sha256": sha256_file(output_path),
        "pixel_stats": {
            "total": size * size,
            "transparent": transparent_pixels,
            "semi_transparent": semi_transparent_pixels,
            "opaque": opaque_pixels,
        },
        "motif": "wooden handle (#8B5A2B) with ornate brushed metal guard & pommel ornament (#B0B8C1 / gold)",
        "recommended_baseline_params": {
            "prompt": DEFAULT_PROMPT,
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "strengths": DEFAULT_STRENGTHS,
            "seed": DEFAULT_SEED,
            "num_inference_steps": 30,
            "guidance_scale": 7.5,
            "scheduler": "euler",
            "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        },
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def _fill_ellipse(
    canvas: _Canvas,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int],
    opacity: float = 1.0,
    feather: float = 1.8,
) -> None:
    r, g, b = color
    pad_x = rx + feather + 1.0
    pad_y = ry + feather + 1.0
    min_x = max(0, int(math.floor(cx - pad_x)))
    max_x = min(canvas.width - 1, int(math.ceil(cx + pad_x)))
    min_y = max(0, int(math.floor(cy - pad_y)))
    max_y = min(canvas.height - 1, int(math.ceil(cy + pad_y)))
    scale = min(rx, ry)
    for y in range(min_y, max_y + 1):
        dy = (y + 0.5 - cy) / ry
        dy2 = dy * dy
        for x in range(min_x, max_x + 1):
            dx = (x + 0.5 - cx) / rx
            d = math.sqrt(dx * dx + dy2)
            sdf = (d - 1.0) * scale
            if sdf >= feather:
                continue
            cov = 1.0 if sdf <= -feather else (feather - sdf) / (2.0 * feather)
            canvas.blend_pixel(x, y, r, g, b, cov * opacity)


def _fill_half_ellipse_bottom(
    canvas: _Canvas,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int],
    opacity: float = 1.0,
    feather: float = 1.8,
) -> None:
    """Fill the lower half of an ellipse (bowl silhouette for teacup)."""
    r, g, b = color
    min_x = max(0, int(math.floor(cx - rx - feather - 1.0)))
    max_x = min(canvas.width - 1, int(math.ceil(cx + rx + feather + 1.0)))
    min_y = max(0, int(math.floor(cy - feather - 1.0)))
    max_y = min(canvas.height - 1, int(math.ceil(cy + ry + feather + 1.0)))
    scale = min(rx, ry)
    for y in range(min_y, max_y + 1):
        py = y + 0.5
        top_sdf = cy - py
        dy = (py - cy) / ry
        dy2 = dy * dy
        for x in range(min_x, max_x + 1):
            dx = (x + 0.5 - cx) / rx
            ell_sdf = (math.sqrt(dx * dx + dy2) - 1.0) * scale
            sdf = max(ell_sdf, top_sdf)
            if sdf >= feather:
                continue
            cov = 1.0 if sdf <= -feather else (feather - sdf) / (2.0 * feather)
            canvas.blend_pixel(x, y, r, g, b, cov * opacity)


def _apply_paper_fabric_texture(buf: bytearray, size: int) -> None:
    """Overlay deterministic rough paper fiber + woven linen cross-hatch texture in-place."""
    # Precompute small tileable 64x64 woven paper grain deltas (fast O(N) pass)
    tile = 64
    grain = [0] * (tile * tile)
    for ty in range(tile):
        warp = 4 if (ty % 4 == 0) else (-2 if (ty % 4 == 2) else 0)
        for tx in range(tile):
            weft = 4 if (tx % 4 == 0) else (-2 if (tx % 4 == 2) else 0)
            # Deterministic hash noise for organic handmade paper pulp speckle
            h = ((tx * 374761393 + ty * 668265263) ^ (tx * ty * 1274126177)) & 0xFFFFFFFF
            h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
            speck = ((h >> 24) & 0x1F) - 15  # -15..+16
            grain[ty * tile + tx] = int((warp + weft) * 0.8 + speck * 0.55)

    for y in range(size):
        row_off = (y & 63) * tile
        row_base = y * size * 4
        for x in range(size):
            delta = grain[row_off + (x & 63)]
            idx = row_base + x * 4
            r = buf[idx] + delta
            g = buf[idx + 1] + delta
            b = buf[idx + 2] + delta - 1
            buf[idx] = 0 if r < 0 else (255 if r > 255 else r)
            buf[idx + 1] = 0 if g < 0 else (255 if g > 255 else g)
            buf[idx + 2] = 0 if b < 0 else (255 if b > 255 else b)


def render_reference_style_image(size: int = DEFAULT_SIZE) -> bytes:
    """Render deterministic paper-cutout / rough-fabric style reference image (unrelated teacup motif).

    Intentionally uses an unmistakable unrelated subject (teacup + saucer + steam + leaf)
    so Issue #7 can objectively evaluate both paper/fabric texture transfer AND subject
    leakage into the wooden-handle / metal-ornament baseline sketch.
    """
    if size < 64 or size > 4096:
        raise ValueError(f"Reference image size must be between 64 and 4096, got {size}.")

    canvas = _Canvas.create(size)
    s = float(size)
    f = max(1.2, s / 512.0)

    # Warm handmade cotton paper backdrop (opaque)
    bg_cream = bytes([242, 233, 214, 255])
    canvas.buf[:] = bg_cream * (size * size)

    # Paper-cutout palette (warm ochre, terracotta, indigo, sage, deep shadow)
    shadow_col = (58, 46, 42)
    ochre_layer = (224, 186, 118)
    terracotta = (196, 94, 68)
    terracotta_light = (222, 128, 96)
    indigo_deep = (42, 66, 108)
    indigo_mid = (72, 104, 148)
    sage_leaf = (92, 138, 102)
    cream_highlight = (248, 242, 228)

    # 1. Layered paper-cutout background hills / geometric paper sheets with soft drop shadows
    sh_dx, sh_dy = 0.014 * s, 0.018 * s
    _fill_ellipse(canvas, 0.25 * s + sh_dx, 0.92 * s + sh_dy, 0.52 * s, 0.34 * s, shadow_col, 0.22, f * 6.0)
    _fill_ellipse(canvas, 0.25 * s, 0.92 * s, 0.52 * s, 0.34 * s, ochre_layer, 1.0, f * 1.4)

    _fill_ellipse(canvas, 0.80 * s + sh_dx, 0.88 * s + sh_dy, 0.44 * s, 0.30 * s, shadow_col, 0.22, f * 6.0)
    _fill_ellipse(canvas, 0.80 * s, 0.88 * s, 0.44 * s, 0.30 * s, indigo_mid, 1.0, f * 1.4)

    # Decorative cutout sun/moon paper disc in upper-left
    _fill_ellipse(canvas, 0.20 * s + sh_dx * 0.7, 0.20 * s + sh_dy * 0.7, 0.11 * s, 0.11 * s, shadow_col, 0.20, f * 5.0)
    _fill_ellipse(canvas, 0.20 * s, 0.20 * s, 0.11 * s, 0.11 * s, terracotta_light, 1.0, f * 1.3)

    # 2. Botanical paper-cutout leaf resting beside saucer (unrelated organic shape)
    leaf_c = (0.76 * s, 0.65 * s)
    canvas.fill_diamond(
        leaf_c[0] + sh_dx, leaf_c[1] + sh_dy, 0.13 * s, 0.055 * s, -0.55, shadow_col, 0.26, f * 5.0
    )
    canvas.fill_diamond(
        leaf_c[0], leaf_c[1], 0.13 * s, 0.055 * s, -0.55, sage_leaf, 1.0, f * 1.3
    )
    canvas.fill_capsule(
        0.67 * s, 0.71 * s, 0.84 * s, 0.59 * s, 0.0045 * s, cream_highlight, 0.78, f
    )

    # 3. Layered paper-cutout saucer
    _fill_ellipse(canvas, 0.48 * s + sh_dx, 0.72 * s + sh_dy, 0.28 * s, 0.068 * s, shadow_col, 0.30, f * 5.5)
    _fill_ellipse(canvas, 0.48 * s, 0.72 * s, 0.28 * s, 0.068 * s, indigo_deep, 1.0, f * 1.3)
    _fill_ellipse(canvas, 0.48 * s, 0.71 * s, 0.21 * s, 0.042 * s, cream_highlight, 0.85, f * 1.3)

    # 4. Teacup handle loop (distinctive ring on right side)
    canvas.fill_ring(
        0.685 * s + sh_dx, 0.545 * s + sh_dy, 0.088 * s, 0.048 * s, shadow_col, 0.26, f * 5.0
    )
    canvas.fill_ring(0.685 * s, 0.545 * s, 0.088 * s, 0.048 * s, terracotta, 1.0, f * 1.3)

    # 5. Teacup bowl body (terracotta paper cutout + cream paper stripe band)
    _fill_half_ellipse_bottom(
        canvas, 0.48 * s + sh_dx, 0.45 * s + sh_dy, 0.22 * s, 0.27 * s, shadow_col, 0.30, f * 5.5
    )
    _fill_half_ellipse_bottom(canvas, 0.48 * s, 0.45 * s, 0.22 * s, 0.27 * s, terracotta, 1.0, f * 1.4)
    # Decorative cream cutout dots / stitched fabric band across cup belly
    for dot_x in (0.36, 0.42, 0.48, 0.54, 0.60):
        _fill_ellipse(canvas, dot_x * s, 0.555 * s, 0.017 * s, 0.017 * s, cream_highlight, 0.92, f)
    # Rim ellipse with dark tea inside
    _fill_ellipse(canvas, 0.48 * s, 0.45 * s, 0.22 * s, 0.048 * s, cream_highlight, 1.0, f * 1.3)
    _fill_ellipse(canvas, 0.48 * s, 0.455 * s, 0.19 * s, 0.034 * s, indigo_deep, 0.92, f * 1.2)

    # 6. Layered cutout steam puffs rising above teacup
    steam_puffs = [
        (0.43, 0.32, 0.045, 0.036),
        (0.51, 0.27, 0.055, 0.042),
        (0.46, 0.19, 0.062, 0.044),
        (0.56, 0.16, 0.042, 0.032),
    ]
    for sx, sy, rx, ry in steam_puffs:
        _fill_ellipse(canvas, sx * s + sh_dx * 0.6, sy * s + sh_dy * 0.6, rx * s, ry * s, shadow_col, 0.18, f * 4.5)
        _fill_ellipse(canvas, sx * s, sy * s, rx * s, ry * s, cream_highlight, 0.95, f * 1.3)

    # 7. Apply deterministic rough handmade paper + woven fabric texture across entire image
    _apply_paper_fabric_texture(canvas.buf, size)

    # Ensure opaque alpha (255) for reference style image
    buf = canvas.buf
    for idx in range(3, len(buf), 4):
        buf[idx] = 255
    return bytes(buf)


def generate_reference_style_asset(
    output_path: Path = DEFAULT_REFERENCE_OUTPUT,
    *,
    size: int = DEFAULT_SIZE,
    metadata_path: Path | None = None,
) -> dict[str, object]:
    """Generate the synthetic paper-cutout teacup reference style PNG and metadata JSON."""
    pixels = render_reference_style_image(size=size)
    write_png_file(output_path, size, size, pixels, color_type=6, compression_level=6)

    meta_path = metadata_path or output_path.with_suffix(".json")
    metadata: dict[str, object] = {
        "asset_id": "assetink-ref-paper-cutout-teacup",
        "license": "CC0-1.0 (programmatically generated synthetic reference image; no external copyrighted material)",
        "generator": "experiments/generate_test_assets.py",
        "output_png": str(output_path),
        "width": size,
        "height": size,
        "color_type": "RGBA",
        "bit_depth": 8,
        "alpha_mode": "straight",
        "sha256": sha256_file(output_path),
        "style_description": (
            "layered paper cutout craft illustration with rough handmade cotton paper fibers, "
            "woven linen cross-hatch grain, soft paper drop shadows, and warm ochre/terracotta/indigo matte palette"
        ),
        "intentional_unrelated_subject": DEFAULT_REFERENCE_CONTENT_PROMPT,
        "subject_leakage_cues": [
            "teacup bowl or curved cup handle loop",
            "horizontal saucer ellipse",
            "rising rounded steam clouds",
            "green botanical leaf or orange sun disc",
        ],
        "recommended_style_comparison_params": {
            "prompt": DEFAULT_STYLE_PROMPT,
            "negative_prompt": DEFAULT_NEGATIVE_PROMPT,
            "content_prompt_for_instantstyle_subtraction": DEFAULT_REFERENCE_CONTENT_PROMPT,
            "strength": 0.55,
            "seed": DEFAULT_SEED,
            "num_inference_steps": 30,
            "guidance_scale": 7.5,
            "scheduler": "euler",
            "ip_adapter_scale": 0.6,
            "instantstyle_scale": 0.8,
            "controlnet_scale": 0.5,
        },
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return metadata


def _cosine_similarity_rgba_on_white(a: bytes, b: bytes) -> tuple[float, float]:
    """Return `(cosine_similarity, changed_pixel_ratio)` for two RGBA buffers composited on white."""
    # Sample uniformly on large images? No — compute exact stats quickly on all pixels via stride=1
    # for <=256 or exact integer accumulation! Even at 512x512 (262k px) or 1024x1024, let's compute
    # on a 256x256 or exact full-res pass cleanly.
    total_px = len(a) // 4
    changed = 0
    dot = 0
    norm_a = 0
    norm_b = 0
    for i in range(0, len(a), 4):
        aa = a[i + 3]
        ab = b[i + 3]
        ra = (a[i] * aa + 255 * (255 - aa)) // 255
        ga = (a[i + 1] * aa + 255 * (255 - aa)) // 255
        ba = (a[i + 2] * aa + 255 * (255 - aa)) // 255
        rb = (b[i] * ab + 255 * (255 - ab)) // 255
        gb = (b[i + 1] * ab + 255 * (255 - ab)) // 255
        bb = (b[i + 2] * ab + 255 * (255 - ab)) // 255
        if ra != rb or ga != gb or ba != bb or aa != ab:
            changed += 1
        dot += ra * rb + ga * gb + ba * bb
        norm_a += ra * ra + ga * ga + ba * ba
        norm_b += rb * rb + gb * gb + bb * bb
    denom = math.sqrt(float(norm_a)) * math.sqrt(float(norm_b))
    cos_sim = (dot / denom) if denom > 0 else 1.0
    return round(cos_sim, 6), round(changed / max(1, total_px), 6)


def generate_stroke_history_assets(
    *,
    spec_path: Path = DEFAULT_STROKE_HISTORY_SPEC,
    frames_dir: Path | None = None,
    size: int = DEFAULT_SIZE,
) -> dict[str, object]:
    """Generate the Issue #8 deterministic 7-frame stroke-history spec JSON (and optional PNG frames)."""
    import hashlib

    frames = render_stroke_history_frames(size=size, max_frame=7)
    frame_entries: list[dict[str, object]] = []
    prev_pixels: bytes | None = None

    for item in frames:
        pixels: bytes = item["pixels"]  # type: ignore[assignment]
        frame_sha = hashlib.sha256(pixels).hexdigest()
        png_path_str: str | None = None
        if frames_dir is not None:
            frames_dir.mkdir(parents=True, exist_ok=True)
            out_png = frames_dir / f"frame_{int(item['frame_index']):02d}_{item['step_id']}.png"
            write_png_file(out_png, size, size, pixels, color_type=6, compression_level=6)
            png_path_str = str(out_png)

        if prev_pixels is None:
            cos_sim, changed_ratio = None, None
        else:
            cos_sim, changed_ratio = _cosine_similarity_rgba_on_white(prev_pixels, pixels)
        prev_pixels = pixels

        frame_entries.append(
            {
                "frame_index": item["frame_index"],
                "step_id": item["step_id"],
                "edit_revision": item["edit_revision"],
                "delta_category": item["delta_category"],
                "description": item["description"],
                "is_small_incremental_edit": item["is_small_incremental_edit"],
                "raw_rgba_sha256": frame_sha,
                "cosine_similarity_vs_prev": cos_sim,
                "changed_pixel_ratio_vs_prev": changed_ratio,
                "png_path": png_path_str,
            }
        )

    spec: dict[str, object] = {
        "dataset_id": "assetink-stroke-history-wood-metal-7frames",
        "license": "CC0-1.0 (programmatically generated synthetic stroke history; no external copyrighted material)",
        "generator": "experiments/generate_test_assets.py",
        "render_command": (
            "python3 experiments/generate_test_assets.py --asset stroke-history "
            "--frames-dir experiments/runs/stroke_history_frames --size 1024"
        ),
        "default_size": size,
        "layer_id": "layer_01",
        "frame_count": len(frame_entries),
        "small_incremental_frame_indices": [
            e["frame_index"] for e in frame_entries if e["is_small_incremental_edit"]
        ],
        "baseline_equivalent_frame_index": 6,
        "frames": frame_entries,
    }
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return spec


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--asset",
        choices=("baseline", "reference", "stroke-history", "all"),
        default="baseline",
        help="Which synthetic asset to generate (default: baseline)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (PNG for baseline/reference, JSON spec for stroke-history)",
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=None,
        help="Optional metadata JSON path (defaults to <output>.json)",
    )
    parser.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="Optional directory to write rendered stroke-history PNG frames (not committed to Git)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help=f"Square canvas resolution in pixels (default: {DEFAULT_SIZE})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.asset == "all":
        if args.output is not None or args.metadata_output is not None:
            raise SystemExit("--output/--metadata-output cannot be used with --asset all.")
        results = [
            generate_baseline_asset(output_path=DEFAULT_OUTPUT, size=args.size),
            generate_reference_style_asset(output_path=DEFAULT_REFERENCE_OUTPUT, size=args.size),
        ]
        for metadata in results:
            print(
                f"Generated {metadata['output_png']} ({metadata['width']}x{metadata['height']} RGBA, "
                f"sha256={metadata['sha256']})"
            )
        sh_spec = generate_stroke_history_assets(
            spec_path=DEFAULT_STROKE_HISTORY_SPEC, frames_dir=args.frames_dir, size=args.size
        )
        print(
            f"Generated {DEFAULT_STROKE_HISTORY_SPEC} ({sh_spec['frame_count']} frames @ {args.size}x{args.size})"
        )
        return 0
    elif args.asset == "stroke-history":
        spec_out = args.output or DEFAULT_STROKE_HISTORY_SPEC
        sh_spec = generate_stroke_history_assets(
            spec_path=spec_out, frames_dir=args.frames_dir, size=args.size
        )
        print(f"Generated {spec_out} ({sh_spec['frame_count']} frames @ {args.size}x{args.size})")
        return 0
    elif args.asset == "reference":
        metadata = generate_reference_style_asset(
            output_path=args.output or DEFAULT_REFERENCE_OUTPUT,
            size=args.size,
            metadata_path=args.metadata_output,
        )
        print(
            f"Generated {metadata['output_png']} ({metadata['width']}x{metadata['height']} RGBA, "
            f"sha256={metadata['sha256']})"
        )
        return 0
    else:
        metadata = generate_baseline_asset(
            output_path=args.output or DEFAULT_OUTPUT,
            size=args.size,
            metadata_path=args.metadata_output,
        )
        print(
            f"Generated {metadata['output_png']} ({metadata['width']}x{metadata['height']} RGBA, "
            f"sha256={metadata['sha256']})"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
