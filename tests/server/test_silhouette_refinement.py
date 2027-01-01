"""Comprehensive unit, geometry, E2E, and latency tests for Issue #70 silhouette refinement.

Verifies:
- Automatic studio backdrop selection (default white vs dark slate for white/cream sketches)
- Soft shape-guide preprocessing with outward foreground color bleed (zero dark halo)
- Non-redundant isolation prompt cues (whole-canvas only; untouched on lasso / full-bleed)
- Rough blocky silhouette -> smooth expanded & contracted silhouette alpha extraction
- Bright white object (cloud) + interior pure-white highlights -> zero Swiss-cheese holes
- Anti-aliased colored & white edges -> zero white/dark fringe halo over #FFFFFF, #111827, #22C55E
- Stray corner artifacts & disconnected specks -> strictly removed; multi-shape user sketches kept
- Full-bleed sky/background (>85% painted) -> stays opaque; empty layer -> canonical (0,0,0,0)
- Lasso/Rect region_mask -> 0 pixels modified outside mask; interior-only keeps opacity;
  edge-straddling refines strictly inside mask without seam erosion
- Intentional translucent user strokes/materials -> opacity respected cleanly
- Multi-material Voronoi halo expansion -> adjacent wood+metal expand into halo with 0 interior bleed
- Mocked-CUDA DiffusersInferenceEngine end-to-end in `refine` & `preserve` modes + `/capabilities`
- 512x512 latency benchmark (< 100 ms in pure Python / NumPy)
"""

from __future__ import annotations

import json
import math
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime, build_arg_parser
from server.inference import silhouette as sil_mod
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.presets import load_inference_presets
from server.inference.regional import build_regional_conditioning_plan
from server.inference.silhouette import (
    DEFAULT_DARK_BACKDROP_RGB,
    DEFAULT_LIGHT_BACKDROP_RGB,
    build_silhouette_refinement_prompts,
    compute_refinement_margin_px,
    expand_material_masks_for_refinement,
    extract_refined_foreground_alpha,
    prepare_shape_guide_rgb,
    select_studio_backdrop_rgb,
)
from server.png_codec import RgbaImage
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    parse_generate_response,
)


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
) -> tuple[int, Any]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as err:
        raw = err.read()
        return err.code, json.loads(raw.decode("utf-8")) if raw else None


def _composite_rgba_pixel_over(
    rgba: tuple[int, int, int, int],
    bg: tuple[int, int, int],
) -> tuple[int, int, int]:
    r, g, b, a = rgba
    inv = 255 - a
    return (
        (r * a + bg[0] * inv + 127) // 255,
        (g * a + bg[1] * inv + 127) // 255,
        (b * a + bg[2] * inv + 127) // 255,
    )


def _make_rect_rgba(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int, int],
) -> RgbaImage:
    buf = bytearray(width * height * 4)
    px_bytes = bytes(color)
    row_fill = px_bytes * (x1 - x0)
    for y in range(y0, y1):
        off = (y * width + x0) * 4
        buf[off : off + len(row_fill)] = row_fill
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _render_smooth_circle_rgba(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    fg_rgb: tuple[int, int, int],
    *,
    aa_width: float = 2.0,
) -> RgbaImage:
    """Render a smooth anti-aliased straight-alpha circle."""
    buf = bytearray(width * height * 4)
    fr, fg, fb = fg_rgb
    half = aa_width * 0.5
    r_inner = radius - half
    r_outer = radius + half
    for y in range(height):
        dy = (y + 0.5) - cy
        row_off = y * width * 4
        for x in range(width):
            dx = (x + 0.5) - cx
            dist = math.hypot(dx, dy)
            if dist <= r_inner:
                a = 255
            elif dist >= r_outer:
                a = 0
            else:
                t = (r_outer - dist) / aa_width
                a = max(1, min(254, int(round(t * 255.0))))
            if a > 0:
                idx = row_off + x * 4
                buf[idx] = fr
                buf[idx + 1] = fg
                buf[idx + 2] = fb
                buf[idx + 3] = a
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _composite_rgba_over_rgb_with_noise(
    rgba: RgbaImage,
    bg: tuple[int, int, int],
    *,
    noise_amp: int = 0,
) -> bytes:
    """Composite straight-alpha RGBA onto flat RGB with optional deterministic VAE-like noise."""
    n = rgba.width * rgba.height
    src = rgba.pixels
    out = bytearray(n * 3)
    br, bg_c, bb = bg
    for i in range(n):
        off4 = i * 4
        off3 = i * 3
        a = src[off4 + 3]
        if noise_amp > 0:
            # Deterministic lightweight hash noise in [-noise_amp, +noise_amp]
            h = ((i * 2654435761) >> 16) & 0xFF
            delta = (h % (2 * noise_amp + 1)) - noise_amp
            nb_r = max(0, min(255, br + delta))
            nb_g = max(0, min(255, bg_c + delta))
            nb_b = max(0, min(255, bb + delta))
        else:
            nb_r, nb_g, nb_b = br, bg_c, bb
        if a == 0:
            out[off3] = nb_r
            out[off3 + 1] = nb_g
            out[off3 + 2] = nb_b
        elif a == 255:
            out[off3] = src[off4]
            out[off3 + 1] = src[off4 + 1]
            out[off3 + 2] = src[off4 + 2]
        else:
            inv = 255 - a
            out[off3] = (src[off4] * a + nb_r * inv + 127) // 255
            out[off3 + 1] = (src[off4 + 1] * a + nb_g * inv + 127) // 255
            out[off3 + 2] = (src[off4 + 2] * a + nb_b * inv + 127) // 255
    return bytes(out)


class TestBackdropShapeGuideAndPrompts(unittest.TestCase):
    def test_select_studio_backdrop_white_default_and_dark_slate_auto_switch(self) -> None:
        # Empty layer -> pure white
        empty = RgbaImage.blank(64, 64, (0, 0, 0, 0))
        self.assertEqual(select_studio_backdrop_rgb(empty), DEFAULT_LIGHT_BACKDROP_RGB)

        # Colored object (brown wood + saturated yellow) -> pure white
        wood = _make_rect_rgba(64, 64, 16, 16, 48, 48, (139, 90, 43, 255))
        self.assertEqual(select_studio_backdrop_rgb(wood), DEFAULT_LIGHT_BACKDROP_RGB)
        yellow = _make_rect_rgba(64, 64, 16, 16, 48, 48, (255, 240, 50, 255))
        self.assertEqual(select_studio_backdrop_rgb(yellow), DEFAULT_LIGHT_BACKDROP_RGB)

        # Predominantly white/cream cloud -> dark slate (38, 44, 56)
        cloud = _make_rect_rgba(64, 64, 16, 16, 48, 48, (252, 248, 240, 255))
        self.assertEqual(select_studio_backdrop_rgb(cloud), DEFAULT_DARK_BACKDROP_RGB)

        # Threshold check: 35% bright white -> light backdrop; 45% bright white -> dark slate
        buf35 = bytearray(64 * 64 * 4)
        buf45 = bytearray(64 * 64 * 4)
        for idx_p in range(100):
            x = 10 + (idx_p % 20)
            y = 10 + (idx_p // 20)
            off = (y * 64 + x) * 4
            buf35[off : off + 4] = bytes((250, 250, 250, 255) if idx_p < 35 else (60, 80, 140, 255))
            buf45[off : off + 4] = bytes((250, 250, 250, 255) if idx_p < 45 else (60, 80, 140, 255))
        self.assertEqual(
            select_studio_backdrop_rgb(RgbaImage(64, 64, bytes(buf35))),
            DEFAULT_LIGHT_BACKDROP_RGB,
        )
        self.assertEqual(
            select_studio_backdrop_rgb(RgbaImage(64, 64, bytes(buf45))),
            DEFAULT_DARK_BACKDROP_RGB,
        )

    def test_prepare_shape_guide_softens_contour_with_color_bleed_and_no_dark_ring(self) -> None:
        # Bright red square on transparent (0,0,0,0) canvas over pure white backdrop
        img = _make_rect_rgba(128, 128, 40, 40, 88, 88, (220, 40, 40, 255))
        rgb = prepare_shape_guide_rgb(img, DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual(len(rgb), 128 * 128 * 3)

        def _px(x: int, y: int) -> tuple[int, int, int]:
            o = (y * 128 + x) * 3
            return (rgb[o], rgb[o + 1], rgb[o + 2])

        # Far corner stays pure white backdrop
        self.assertEqual(_px(0, 0), (255, 255, 255))
        # Solid deep interior stays exact red (220, 40, 40)
        self.assertEqual(_px(64, 64), (220, 40, 40))
        # Just outside the hard left edge (x=39, y=64): soft blend between red & white,
        # NEVER darkened toward black (0,0,0)!
        edge_out = _px(39, 64)
        self.assertLess(edge_out[1], 255)  # softened contour reaches x=39
        self.assertGreater(edge_out[0], 220)  # strictly between red (220) and white (255), zero black ring!
        self.assertGreater(edge_out[0], edge_out[1])  # stays warm red tint, not gray/black

    def test_build_silhouette_refinement_prompts_non_redundant_and_scoped(self) -> None:
        # Light backdrop whole-canvas
        pos, neg = build_silhouette_refinement_prompts(
            "stylized wooden shield", "blurry", DEFAULT_LIGHT_BACKDROP_RGB, has_region_mask=False
        )
        self.assertIn("clean refined silhouette", pos)
        self.assertIn("solid plain white background", pos)
        self.assertIn("drop shadow", neg)
        self.assertIn("messy background", neg)

        # Dark backdrop whole-canvas
        pos_d, _ = build_silhouette_refinement_prompts(
            "fluffy white cloud", "", DEFAULT_DARK_BACKDROP_RGB, has_region_mask=False
        )
        self.assertIn("dark slate background", pos_d)

        # Non-redundant: already has silhouette, white background, drop shadow, border
        pos_nr, neg_nr = build_silhouette_refinement_prompts(
            "crisp silhouette, isolated prop on white background",
            "blurry, drop shadow, border",
            DEFAULT_LIGHT_BACKDROP_RGB,
            has_region_mask=False,
        )
        self.assertEqual(pos_nr.lower().count("silhouette"), 1)
        self.assertEqual(pos_nr.lower().count("white background"), 1)
        self.assertEqual(neg_nr.lower().count("drop shadow"), 1)
        self.assertEqual(neg_nr.lower().count("border"), 1)
        self.assertIn("cast shadow", neg_nr)

        # Lasso / region_mask or full-bleed leaves prompts untouched
        pos_r, neg_r = build_silhouette_refinement_prompts(
            "stylized metal", "blurry", DEFAULT_LIGHT_BACKDROP_RGB, has_region_mask=True
        )
        self.assertEqual((pos_r, neg_r), ("stylized metal", "blurry"))
        pos_fb, neg_fb = build_silhouette_refinement_prompts(
            "blue sky with clouds", "blurry", DEFAULT_LIGHT_BACKDROP_RGB, has_region_mask=False, is_full_bleed=True
        )
        self.assertEqual((pos_fb, neg_fb), ("blue sky with clouds", "blurry"))


class TestSilhouetteExtractionCoreScenarios(unittest.TestCase):
    def test_rough_blocky_silhouette_expands_and_contracts_cleanly(self) -> None:
        w, h = 192, 192
        # Rough blocky square [48..144) x [48..144) (width=96 -> margin=21)
        original = _make_rect_rgba(w, h, 48, 48, 144, 144, (130, 82, 42, 255))
        # Refined smooth circle centered at (96, 96) with radius 58:
        # - Expands outward by 10 px at cardinal points (e.g. (38..47, 96), (144..153, 96)) where orig_alpha == 0!
        # - Contracts inward at all 4 square corners (e.g. (50, 50), (140, 140)) where orig_alpha == 255!
        refined_rgba = _render_smooth_circle_rgba(w, h, 96.0, 96.0, 58.0, (145, 92, 46), aa_width=2.0)
        # Render over slightly warm off-white SDXL studio backdrop with subtle +/-2 grain
        generated_rgb = _composite_rgba_over_rgb_with_noise(refined_rgba, (249, 247, 244), noise_amp=2)

        out = extract_refined_foreground_alpha(original, generated_rgb, DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual((out.width, out.height), (w, h))

        # 1) Expanded region outside original square MUST be opaque (NOT chopped to old stencil!)
        self.assertEqual(original.get_pixel(42, 96)[3], 0)
        self.assertEqual(out.get_pixel(42, 96)[3], 255)
        self.assertEqual(original.get_pixel(150, 96)[3], 0)
        self.assertEqual(out.get_pixel(150, 96)[3], 255)
        self.assertEqual(out.get_pixel(96, 42)[3], 255)
        self.assertEqual(out.get_pixel(96, 150)[3], 255)

        # 2) Contracted old square corners MUST become canonical transparent (0, 0, 0, 0)!
        self.assertEqual(original.get_pixel(50, 50)[3], 255)
        self.assertEqual(out.get_pixel(50, 50), (0, 0, 0, 0))
        self.assertEqual(out.get_pixel(141, 50), (0, 0, 0, 0))
        self.assertEqual(out.get_pixel(50, 141), (0, 0, 0, 0))
        self.assertEqual(out.get_pixel(141, 141), (0, 0, 0, 0))

        # 3) Smooth anti-aliased boundary exists along the circle rim
        semi_count = sum(1 for a in out.pixels[3::4] if 0 < a < 255)
        self.assertGreater(semi_count, 50)

    def test_bright_white_object_and_interior_white_highlights_zero_swiss_cheese(self) -> None:
        w, h = 160, 160

        # Part A: Predominantly white cloud -> dark slate backdrop auto-switch
        white_sketch = _make_rect_rgba(w, h, 40, 50, 120, 110, (252, 250, 246, 255))
        backdrop = select_studio_backdrop_rgb(white_sketch)
        self.assertEqual(backdrop, DEFAULT_DARK_BACKDROP_RGB)
        cloud_rgba = _render_smooth_circle_rgba(w, h, 80.0, 80.0, 42.0, (250, 251, 253), aa_width=2.0)
        cloud_gen_rgb = _composite_rgba_over_rgb_with_noise(cloud_rgba, (40, 46, 58), noise_amp=1)
        out_cloud = extract_refined_foreground_alpha(white_sketch, cloud_gen_rgb, backdrop)
        # Entire cloud interior is solid opaque white; corners stay (0,0,0,0)
        self.assertEqual(out_cloud.get_pixel(80, 80)[3], 255)
        self.assertGreater(out_cloud.get_pixel(80, 80)[0], 240)
        self.assertEqual(out_cloud.get_pixel(0, 0), (0, 0, 0, 0))
        # Expanded top/bottom of cloud outside original [50..110) is opaque
        self.assertEqual(out_cloud.get_pixel(80, 43)[3], 255)

        # Part B: Dark blue creature with pure white (255,255,255) interior eyes on white backdrop
        blue_sketch = _make_rect_rgba(w, h, 35, 35, 125, 125, (30, 65, 150, 255))
        self.assertEqual(select_studio_backdrop_rgb(blue_sketch), DEFAULT_LIGHT_BACKDROP_RGB)
        orb_rgba = _render_smooth_circle_rgba(w, h, 80.0, 80.0, 48.0, (32, 70, 158), aa_width=2.0)
        gen_buf = bytearray(_composite_rgba_over_rgb_with_noise(orb_rgba, (255, 255, 255), noise_amp=0))
        # Paint two pure white (255, 255, 255) eyes strictly inside the orb!
        for cy_eye, cx_eye in ((70, 65), (70, 95)):
            for y in range(cy_eye - 6, cy_eye + 7):
                for x in range(cx_eye - 6, cx_eye + 7):
                    if (x - cx_eye) ** 2 + (y - cy_eye) ** 2 <= 36:
                        off = (y * w + x) * 3
                        gen_buf[off : off + 3] = b"\xff\xff\xff"

        out_orb = extract_refined_foreground_alpha(blue_sketch, bytes(gen_buf), DEFAULT_LIGHT_BACKDROP_RGB)
        # ZERO Swiss-cheese holes: pure white interior eyes MUST remain alpha=255 and pure white!
        self.assertEqual(out_orb.get_pixel(65, 70), (255, 255, 255, 255))
        self.assertEqual(out_orb.get_pixel(95, 70), (255, 255, 255, 255))
        self.assertEqual(out_orb.get_pixel(0, 0), (0, 0, 0, 0))

    def test_antialiased_edge_zero_fringe_halo_over_white_black_green(self) -> None:
        w, h = 160, 160
        test_backgrounds = (
            ("white", (255, 255, 255)),
            ("black", (17, 24, 39)),   # #111827
            ("green", (34, 197, 94)),  # #22C55E
        )

        cases = [
            ("colored_on_white", (210, 48, 58), DEFAULT_LIGHT_BACKDROP_RGB),
            ("white_on_dark_slate", (250, 250, 250), DEFAULT_DARK_BACKDROP_RGB),
        ]
        for case_name, fg_rgb, backdrop in cases:
            sketch = _make_rect_rgba(w, h, 40, 40, 120, 120, (*fg_rgb, 255))
            gt_rgba = _render_smooth_circle_rgba(w, h, 80.0, 80.0, 44.0, fg_rgb, aa_width=3.0)
            gen_rgb = _composite_rgba_over_rgb_with_noise(gt_rgba, backdrop, noise_amp=0)

            out = extract_refined_foreground_alpha(sketch, gen_rgb, backdrop)

            # Inspect ALL anti-aliased boundary pixels where ground-truth 20 <= alpha <= 235
            aa_positions = [
                (x, y)
                for y in range(h)
                for x in range(w)
                if 20 <= gt_rgba.get_pixel(x, y)[3] <= 235
            ]
            self.assertGreater(len(aa_positions), 100)

            for bg_name, comp_bg in test_backgrounds:
                errs: list[int] = []
                for x, y in aa_positions:
                    gt_c = _composite_rgba_pixel_over(gt_rgba.get_pixel(x, y), comp_bg)
                    out_c = _composite_rgba_pixel_over(out.get_pixel(x, y), comp_bg)
                    errs.extend((abs(gt_c[0] - out_c[0]), abs(gt_c[1] - out_c[1]), abs(gt_c[2] - out_c[2])))
                mean_err = sum(errs) / len(errs)
                max_err = max(errs)
                self.assertLess(
                    mean_err,
                    3.5,
                    f"{case_name} over {bg_name}: mean fringe error {mean_err:.2f} too high (halo detected)",
                )
                self.assertLess(
                    max_err,
                    16,
                    f"{case_name} over {bg_name}: max fringe error {max_err} too high (halo detected)",
                )

    def test_stray_corner_artifact_and_disconnected_speck_removed(self) -> None:
        w, h = 200, 200
        # Centered sketch [65..135) -> width=70 -> margin = clamp(round(70*0.22), 16, 128) = 16
        sketch = _make_rect_rgba(w, h, 65, 65, 135, 135, (60, 140, 90, 255))
        refined = _render_smooth_circle_rgba(w, h, 100.0, 100.0, 38.0, (55, 150, 85), aa_width=2.0)
        gen = bytearray(_composite_rgba_over_rgb_with_noise(refined, (255, 255, 255)))

        # 1) Stray corner watermark/blotch strictly outside envelope at [6..22, 6..22]
        for y in range(6, 22):
            for x in range(6, 22):
                off = (y * w + x) * 3
                gen[off : off + 3] = b"\x18\x18\x18"

        # 2) Disconnected floating speck INSIDE envelope at [52..56, 52..56] (not touching sketch_core)
        for y in range(52, 56):
            for x in range(52, 56):
                off = (y * w + x) * 3
                gen[off : off + 3] = b"\x20\x20\x20"

        out = extract_refined_foreground_alpha(sketch, bytes(gen), DEFAULT_LIGHT_BACKDROP_RGB)
        # Main shape preserved
        self.assertEqual(out.get_pixel(100, 100)[3], 255)
        # Corner artifact strictly eliminated
        for y in range(6, 22):
            for x in range(6, 22):
                self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))
        # Disconnected floating speck strictly eliminated
        for y in range(52, 56):
            for x in range(52, 56):
                self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))

    def test_full_bleed_sky_and_empty_layer_protection(self) -> None:
        w, h = 128, 128

        # Part A: Full-bleed sky (>85% painted opaque) -> stays opaque even with white clouds touching borders
        sky_orig = RgbaImage.blank(w, h, (110, 185, 240, 255))
        # Generated sky has bright pure white clouds across top & borders
        sky_gen = bytearray(bytes((115, 190, 242)) * (w * h))
        for y in range(0, 48):
            for x in range(0, w):
                off = (y * w + x) * 3
                sky_gen[off : off + 3] = b"\xff\xff\xff"
        out_sky = extract_refined_foreground_alpha(sky_orig, bytes(sky_gen), DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertTrue(all(a == 255 for a in out_sky.pixels[3::4]))
        self.assertEqual(out_sky.get_pixel(10, 10), (255, 255, 255, 255))

        # Part B: Empty transparent layer -> canonical (0,0,0,0) even if generated_rgb is solid dark color
        empty_orig = RgbaImage.blank(w, h, (0, 0, 0, 0))
        hallucinated = bytes((40, 80, 120)) * (w * h)
        out_empty = extract_refined_foreground_alpha(empty_orig, hallucinated, DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual(out_empty.pixels, b"\x00" * (w * h * 4))

    def test_region_mask_outside_invariance_interior_and_edge_straddling(self) -> None:
        w, h = 160, 160
        # Painted object occupies [30..100) x [40..120)
        original = _make_rect_rgba(w, h, 30, 40, 100, 120, (140, 90, 45, 255))

        # Sub-test 1: Interior-only rect [45..85) x [55..105) -> keeps full opacity even if gen paints pure white!
        interior_mask = bytearray(w * h)
        for y in range(55, 105):
            interior_mask[y * w + 45 : y * w + 85] = b"\xff" * 40
        gen_white_interior = bytes((255, 255, 255)) * (w * h)
        out_int = extract_refined_foreground_alpha(
            original,
            gen_white_interior,
            DEFAULT_LIGHT_BACKDROP_RGB,
            region_mask_weights=bytes(interior_mask),
        )
        # 0 pixels modified outside mask; interior stays opaque (255,255,255,255)
        for p in range(w * h):
            off = p * 4
            if interior_mask[p] == 0:
                self.assertEqual(out_int.pixels[off : off + 4], original.pixels[off : off + 4])
            else:
                self.assertEqual(out_int.pixels[off + 3], 255)

        # Sub-test 2: Edge-straddling rect [80..130) x [30..130) covering right edge [80..100) + bg [100..130)
        straddle_mask = bytearray(w * h)
        for y in range(30, 130):
            straddle_mask[y * w + 80 : y * w + 130] = b"\xff" * 50

        # Generated image has a rounded right edge extending to x=116 at y=80 (expanded!)
        # and contracted inward to x=90 near y=42 & y=118! Also paint crazy color outside mask!
        gen_buf = bytearray(bytes((255, 255, 255)) * (w * h))
        for y in range(40, 120):
            dy = (y - 80.0) / 40.0
            right_x = int(round(88 + 28 * math.sqrt(max(0.0, 1.0 - dy * dy))))
            for x in range(30, right_x):
                off = (y * w + x) * 3
                gen_buf[off : off + 3] = bytes((180, 100, 50))
        # Deliberately put dark artifacts OUTSIDE region_mask to prove outside is strictly untouched
        for y in range(0, 20):
            for x in range(0, 20):
                off = (y * w + x) * 3
                gen_buf[off : off + 3] = b"\x05\x05\x05"

        out_straddle = extract_refined_foreground_alpha(
            original,
            bytes(gen_buf),
            DEFAULT_LIGHT_BACKDROP_RGB,
            region_mask_weights=bytes(straddle_mask),
        )
        # EVERY pixel where rw == 0 MUST be byte-for-byte identical to original!
        outside_changed = 0
        for p in range(w * h):
            if straddle_mask[p] == 0:
                off = p * 4
                if out_straddle.pixels[off : off + 4] != original.pixels[off : off + 4]:
                    outside_changed += 1
        self.assertEqual(outside_changed, 0)

        # Inside straddle mask: expanded pixel (110, 80) is now opaque!
        self.assertEqual(original.get_pixel(110, 80)[3], 0)
        self.assertEqual(out_straddle.get_pixel(110, 80)[3], 255)
        # Inside straddle mask: contracted corner (98, 42) is now transparent! (right_x at y=42 is 97)
        self.assertEqual(original.get_pixel(98, 42)[3], 255)
        self.assertEqual(out_straddle.get_pixel(98, 42), (0, 0, 0, 0))
        # At the left interior cut boundary of the mask (x=80, y=80): stays solid opaque (NO seam erosion!)
        self.assertEqual(out_straddle.get_pixel(80, 80)[3], 255)

    def test_intentional_translucent_strokes_respected(self) -> None:
        w, h = 128, 128
        # User deliberately drew a 50%-opacity translucent blue ghost (alpha=128 everywhere in [32..96))
        ghost_sketch = _make_rect_rgba(w, h, 32, 32, 96, 96, (90, 150, 230, 128))
        refined_ghost = _render_smooth_circle_rgba(w, h, 64.0, 64.0, 36.0, (95, 160, 240), aa_width=2.0)
        gen_rgb = _composite_rgba_over_rgb_with_noise(refined_ghost, DEFAULT_LIGHT_BACKDROP_RGB)

        out = extract_refined_foreground_alpha(ghost_sketch, gen_rgb, DEFAULT_LIGHT_BACKDROP_RGB)
        # Interior AND expanded translucent edge keep ~128 opacity (not forced to 255!)
        self.assertEqual(out.get_pixel(64, 64)[3], 128)
        self.assertEqual(out.get_pixel(30, 64)[3], 128)  # expanded 2 px outside original [32..96)
        self.assertEqual(out.get_pixel(0, 0), (0, 0, 0, 0))

    def test_html5_antialiased_opaque_circle_and_square_expanded_2px_no_ghost_holes(self) -> None:
        w, h = 128, 128
        fg_rgb = (180, 95, 55)

        # 1) Opaque circle with 1.5px HTML5-Canvas AA rim expanded by +2px (r=30 -> r=32)
        aa_circle = _render_smooth_circle_rgba(w, h, 64.0, 64.0, 30.0, fg_rgb, aa_width=1.5)
        fg_dummy = b"\xff" * (w * h)
        # Must NOT false-positive as an intentionally translucent stroke!
        self.assertIsNone(
            sil_mod._detect_translucent_target_opacity(aa_circle.pixels[3::4], w, h, fg_dummy)
        )
        expanded_circle = _render_smooth_circle_rgba(w, h, 64.0, 64.0, 32.0, fg_rgb, aa_width=1.5)
        gen_circle_rgb = _composite_rgba_over_rgb_with_noise(expanded_circle, DEFAULT_LIGHT_BACKDROP_RGB)
        out_circle = extract_refined_foreground_alpha(aa_circle, gen_circle_rgb, DEFAULT_LIGHT_BACKDROP_RGB)

        # ZERO pixels with alpha < 255 strictly inside the expanded solid interior (d <= 30.5, covering old AA rim!)
        interior_holes = 0
        for y in range(h):
            for x in range(w):
                if math.hypot(x + 0.5 - 64.0, y + 0.5 - 64.0) <= 30.5:
                    if out_circle.get_pixel(x, y)[3] < 255:
                        interior_holes += 1
        self.assertEqual(interior_holes, 0, f"Found {interior_holes} ghost-ring holes inside +2px expanded circle")

        # 2) Opaque square with 1.5px AA rim (including diagonal AA corners) expanded by +2px
        sq_buf = bytearray(w * h * 4)
        for y in range(34, 94):
            for x in range(34, 94):
                dx = min(x - 34, 93 - x)
                dy = min(y - 34, 93 - y)
                d_edge = min(dx, dy)
                if d_edge == 0:
                    a = 40 if (dx == 0 and dy == 0) else 80  # diagonal corner=40, outer edge=80
                elif d_edge == 1:
                    a = 190
                else:
                    a = 255
                off = (y * w + x) * 4
                sq_buf[off : off + 4] = bytes((*fg_rgb, a))
        aa_square = RgbaImage(w, h, bytes(sq_buf))
        self.assertIsNone(
            sil_mod._detect_translucent_target_opacity(aa_square.pixels[3::4], w, h, fg_dummy)
        )
        # Generated solid square expanded by +2px on every side ([32..96) x [32..96))
        exp_sq_rgba = _make_rect_rgba(w, h, 32, 32, 96, 96, (*fg_rgb, 255))
        gen_sq_rgb = _composite_rgba_over_rgb_with_noise(exp_sq_rgba, DEFAULT_LIGHT_BACKDROP_RGB)
        out_sq = extract_refined_foreground_alpha(aa_square, gen_sq_rgb, DEFAULT_LIGHT_BACKDROP_RGB)

        sq_holes = 0
        for y in range(33, 95):
            for x in range(33, 95):
                if out_sq.get_pixel(x, y)[3] < 255:
                    sq_holes += 1
        self.assertEqual(sq_holes, 0, f"Found {sq_holes} ghost-ring holes inside +2px expanded square")

    def test_dark_ink_outline_and_multiple_user_shapes_preserved(self) -> None:
        w, h = 160, 160
        # 1) Dark ink outline around bright yellow fill stays crisp opaque (not thinned by AA)
        sketch = _make_rect_rgba(w, h, 35, 35, 125, 125, (240, 210, 40, 255))
        gen = bytearray(bytes((255, 255, 255)) * (w * h))
        for y in range(h):
            for x in range(w):
                d = math.hypot(x + 0.5 - 80.0, y + 0.5 - 80.0)
                off = (y * w + x) * 3
                if d <= 38.0:
                    gen[off : off + 3] = bytes((248, 220, 45))  # bright yellow fill
                elif d <= 40.5:
                    gen[off : off + 3] = bytes((20, 20, 20))    # 2.5px dark ink outline
                elif d < 42.5:
                    t = (42.5 - d) / 2.0
                    v = int(round(20 * t + 255 * (1.0 - t)))
                    gen[off : off + 3] = bytes((v, v, v))
        out_ink = extract_refined_foreground_alpha(sketch, bytes(gen), DEFAULT_LIGHT_BACKDROP_RGB)
        # Yellow interior and dark ink outline pixel (x=119, y=80 -> d=39.5) both stay opaque 255!
        self.assertEqual(out_ink.get_pixel(80, 80)[3], 255)
        self.assertEqual(out_ink.get_pixel(119, 80), (20, 20, 20, 255))
        self.assertEqual(out_ink.get_pixel(0, 0), (0, 0, 0, 0))

        # 2) Two separate user shapes on one layer are BOTH preserved while a 3rd stray corner artifact is dropped
        buf2 = bytearray(w * h * 4)
        for y in range(30, 62):
            for x in range(30, 62):
                buf2[(y * w + x) * 4 : (y * w + x) * 4 + 4] = bytes((190, 60, 60, 255))
        for y in range(98, 130):
            for x in range(98, 130):
                buf2[(y * w + x) * 4 : (y * w + x) * 4 + 4] = bytes((60, 90, 190, 255))
        multi_sketch = RgbaImage(w, h, bytes(buf2))
        gen2 = bytearray(bytes((255, 255, 255)) * (w * h))
        for y in range(h):
            for x in range(w):
                off = (y * w + x) * 3
                if math.hypot(x + 0.5 - 46.0, y + 0.5 - 46.0) <= 18.0:
                    gen2[off : off + 3] = bytes((200, 65, 65))
                elif math.hypot(x + 0.5 - 114.0, y + 0.5 - 114.0) <= 18.0:
                    gen2[off : off + 3] = bytes((65, 95, 200))
                elif 140 <= x < 154 and 4 <= y < 18:
                    gen2[off : off + 3] = bytes((30, 30, 30))  # stray corner artifact
        out_multi = extract_refined_foreground_alpha(multi_sketch, bytes(gen2), DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual(out_multi.get_pixel(46, 46)[3], 255)
        self.assertEqual(out_multi.get_pixel(114, 114)[3], 255)
        self.assertEqual(out_multi.get_pixel(146, 10), (0, 0, 0, 0))


class TestMultiMaterialVoronoiExpansion(unittest.TestCase):
    def _make_wood_metal_req(
        self,
        width: int = 128,
        height: int = 128,
        *,
        with_region_mask: bool = False,
        include_unassigned_strip: bool = False,
    ) -> GenerateRequest:
        px = bytearray(width * height * 4)
        wood_m = bytearray(width * height)
        metal_m = bytearray(width * height)
        # Wood on left [32..64), Metal on right [64..96), rows [36..92)
        for y in range(36, 92):
            for x in range(32, 64):
                off = (y * width + x) * 4
                px[off : off + 4] = bytes((139, 90, 43, 255))
                wood_m[y * width + x] = 255
            for x in range(64, 96):
                off = (y * width + x) * 4
                px[off : off + 4] = bytes((176, 184, 193, 255))
                metal_m[y * width + x] = 255
            if include_unassigned_strip:
                for x in range(96, 108):
                    off = (y * width + x) * 4
                    px[off : off + 4] = bytes((80, 120, 80, 255))

        img = RgbaImage(width=width, height=height, pixels=bytes(px))
        wood_img = RgbaImage.blank(width, height, (0, 0, 0, 0))
        metal_img = RgbaImage.blank(width, height, (0, 0, 0, 0))
        mats = (
            MaterialSpec(
                id="mat_wood",
                name="Wood",
                prompt="carved cedar wood",
                color="#8B5A2B",
                palette_colors=("#8B5A2B",),
                opacity=1.0,
                mask_image=wood_img,
                mask_weights=bytes(wood_m),
            ),
            MaterialSpec(
                id="mat_metal",
                name="Metal",
                prompt="brushed silver steel",
                color="#B0B8C1",
                palette_colors=("#B0B8C1",),
                opacity=1.0,
                mask_image=metal_img,
                mask_weights=bytes(metal_m),
            ),
        )
        rm_weights: bytes | None = None
        if with_region_mask:
            rm = bytearray(width * height)
            # Straddles right edge of metal [70..115) x [30..98)
            for y in range(30, 98):
                rm[y * width + 70 : y * width + 115] = b"\xff" * 45
            rm_weights = bytes(rm)

        return GenerateRequest(
            request_id="req-voronoi-test",
            layer_id="layer_01",
            edit_revision=1,
            mode="finish",
            image=img,
            global_prompt="stylized game prop",
            negative_prompt="blurry",
            materials=mats,
            region_mask_image=None,
            region_mask_weights=rm_weights,
            reference_image=None,
            settings=GenerationSettings(steps=28, strength=0.74, guidance_scale=7.5, seed=42),
        )

    def test_voronoi_halo_expansion_preserves_interiors_and_splits_halo_cleanly(self) -> None:
        req = self._make_wood_metal_req(128, 128)
        margin = compute_refinement_margin_px(req.image)
        self.assertGreaterEqual(margin, 16)
        expanded = expand_material_masks_for_refinement(req, 128, 128, margin)
        w_exp = expanded["mat_wood"]
        m_exp = expanded["mat_metal"]
        orig_w = req.materials[0].mask_weights
        orig_m = req.materials[1].mask_weights
        orig_a = req.image.pixels[3::4]

        # 1) ZERO cross-interior bleed: original foreground pixels keep exact original weights
        for p in range(128 * 128):
            if orig_a[p] > 0:
                self.assertEqual(w_exp[p], orig_w[p])
                self.assertEqual(m_exp[p], orig_m[p])
            else:
                # 2) Disjoint Voronoi halo: no pixel gets both wood and metal
                self.assertFalse(w_exp[p] > 0 and m_exp[p] > 0)

        # 3) Halo to the left of wood (x=22, y=64) -> wood only; right of metal (x=106, y=64) -> metal only
        self.assertEqual(w_exp[64 * 128 + 22], 255)
        self.assertEqual(m_exp[64 * 128 + 22], 0)
        self.assertEqual(w_exp[64 * 128 + 106], 0)
        self.assertEqual(m_exp[64 * 128 + 106], 255)

        # 4) Above wood (x=48, y=26) -> wood; above metal (x=80, y=26) -> metal
        self.assertEqual(w_exp[26 * 128 + 48], 255)
        self.assertEqual(m_exp[26 * 128 + 48], 0)
        self.assertEqual(w_exp[26 * 128 + 80], 0)
        self.assertEqual(m_exp[26 * 128 + 80], 255)

        # 5) Regional conditioning plan in refine mode expands masks and introduces 0 unassigned pixels
        plan = build_regional_conditioning_plan(req, silhouette_mode="refine", refinement_margin_px=margin)
        self.assertEqual(plan.strategy, "regional_multidiffusion")
        self.assertEqual(plan.unassigned_pixel_count, 0)
        self.assertEqual(plan.active_material_ids, ("mat_wood", "mat_metal"))
        self.assertGreater(plan.regions[0].pixel_count, sum(1 for v in orig_w if v > 0))
        self.assertGreater(plan.regions[1].pixel_count, sum(1 for v in orig_m if v > 0))

    def test_voronoi_expansion_clips_strictly_to_region_mask(self) -> None:
        req = self._make_wood_metal_req(128, 128, with_region_mask=True)
        assert req.region_mask_weights is not None
        expanded = expand_material_masks_for_refinement(req, 128, 128, 20)
        rm = req.region_mask_weights
        for mid, mask in expanded.items():
            for p, rw in enumerate(rm):
                if rw == 0:
                    self.assertEqual(mask[p], 0, f"Material {mid} leaked outside region_mask at pixel {p}")
        # Metal expands rightward inside region_mask [96..115)
        self.assertEqual(expanded["mat_metal"][64 * 128 + 105], 255)
        # Wood is completely outside region_mask -> stays all 0
        self.assertEqual(expanded["mat_wood"].count(0), 128 * 128)


class TestDiffusersEngineEndToEndAndBenchmark(unittest.TestCase):
    def _build_shape_refining_fake_cuda(
        self,
        *,
        refined_circle_radius: float = 42.0,
        refined_rgb: tuple[int, int, int] = (165, 95, 50),
        backdrop_override: tuple[int, int, int] | None = None,
    ) -> tuple[Any, Any, Any, dict[str, Any]]:
        """Mocked CUDA stack whose pipeline renders a genuinely reshaped smooth circle over studio bg."""
        trace: dict[str, Any] = {"calls": []}

        class FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                pass

            def record(self) -> None:
                pass

            def elapsed_time(self, other: "FakeEvent") -> float:
                return 21.5

        class FakeGenerator:
            def __init__(self, device: str = "cuda") -> None:
                self.seed = 0

            def manual_seed(self, seed: int) -> "FakeGenerator":
                self.seed = seed
                return self

        class FakeInf:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: Any) -> bool:
                return False

        fake_cuda = types.SimpleNamespace(
            OutOfMemoryError=RuntimeError,
            is_available=lambda: True,
            get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
            get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
            synchronize=lambda idx=0: None,
            reset_peak_memory_stats=lambda idx=0: None,
            memory_allocated=lambda idx=0: 8 * 1024**3,
            memory_reserved=lambda idx=0: 10 * 1024**3,
            max_memory_allocated=lambda idx=0: 12 * 1024**3,
            max_memory_reserved=lambda idx=0: 14 * 1024**3,
            empty_cache=lambda: None,
            Event=FakeEvent,
        )
        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=fake_cuda,
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
            ),
            Generator=FakeGenerator,
            inference_mode=FakeInf,
        )

        class FakePil:
            def __init__(self, size: tuple[int, int], data: bytes) -> None:
                self.size = size
                self._data = data

            def convert(self, mode: str) -> "FakePil":
                return self

            def tobytes(self) -> bytes:
                return self._data

        fake_pil = types.SimpleNamespace(frombytes=lambda mode, size, data: FakePil(size, data))

        class FakeSched:
            def __init__(self, name: str = "dpmpp") -> None:
                self.config = {"name": name}

            @classmethod
            def from_config(cls, cfg: Any, **kwargs: Any) -> "FakeSched":
                return cls()

        class FakePipe:
            _commit_hash = "rev-sil-70"

            def __init__(self) -> None:
                self.scheduler = FakeSched()
                self._interrupt = False

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakePipe":
                return cls()

            def to(self, device: str | None = None, dtype: Any = None) -> "FakePipe":
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                pass

            def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
                pass

            def enable_lora(self) -> None:
                pass

            def disable_lora(self) -> None:
                pass

            def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
                pass

            def __call__(
                self,
                *,
                prompt: str,
                negative_prompt: str | None = None,
                image: FakePil,
                strength: float = 0.72,
                num_inference_steps: int = 8,
                guidance_scale: float = 1.5,
                generator: FakeGenerator | None = None,
                callback_on_step_end: Any = None,
            ) -> Any:
                w, h = image.size
                in_bytes = image.tobytes()
                # Detect studio backdrop from input top-left corner (0,0)
                bg = backdrop_override if backdrop_override is not None else (in_bytes[0], in_bytes[1], in_bytes[2])
                trace["calls"].append(
                    {
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "input_corner_rgb": (in_bytes[0], in_bytes[1], in_bytes[2]),
                        "strength": strength,
                        "steps": num_inference_steps,
                    }
                )
                # Render refined smooth circle centered in (w, h) over detected backdrop
                circ = _render_smooth_circle_rgba(
                    w, h, w / 2.0, h / 2.0, refined_circle_radius, refined_rgb, aa_width=2.0
                )
                out_rgb = _composite_rgba_over_rgb_with_noise(circ, bg, noise_amp=1)
                return types.SimpleNamespace(images=[FakePil((w, h), out_rgb)])

        fake_diffusers = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=FakePipe,
            EulerDiscreteScheduler=FakeSched,
            EulerAncestralDiscreteScheduler=FakeSched,
            DPMSolverMultistepScheduler=FakeSched,
            DDIMScheduler=FakeSched,
            LCMScheduler=FakeSched,
            AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
        )
        return fake_torch, fake_diffusers, fake_pil, trace

    def test_presets_and_cli_default_to_refine_with_updated_strengths(self) -> None:
        presets = load_inference_presets()
        self.assertEqual(presets.preview.default_steps, 8)
        self.assertAlmostEqual(presets.preview.default_strength, 0.72)
        self.assertEqual(presets.finish.default_steps, 28)
        self.assertAlmostEqual(presets.finish.default_strength, 0.74)

        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.silhouette_mode, "refine")
        preserve_args = parser.parse_args(["--silhouette-mode", "preserve"])
        self.assertEqual(preserve_args.silhouette_mode, "preserve")

    def test_diffusers_engine_e2e_refine_and_preserve_modes(self) -> None:
        w, h = 128, 128
        # Rough square [32..96) x [32..96) (half-width=32); refined circle has radius 42 -> expands to [22..106) and contracts corners!
        sketch = _make_rect_rgba(w, h, 32, 32, 96, 96, (150, 90, 45, 255))

        # 1) Default silhouette_mode="refine"
        t_ref, d_ref, p_ref, trace_ref = self._build_shape_refining_fake_cuda(
            refined_circle_radius=42.0, refined_rgb=(170, 98, 48)
        )
        eng_ref = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda"),
            torch_module=t_ref,
            diffusers_module=d_ref,
            pil_image_module=p_ref,
        )
        rt_ref = GpuServerRuntime(eng_ref, quiet=True)
        rt_ref.start(load_sync=True)
        srv_ref = AssetInkGpuServer(("127.0.0.1", 0), rt_ref)
        host, port = srv_ref.server_address[:2]
        url_ref = f"http://{host}:{port}"
        threading.Thread(target=srv_ref.serve_forever, daemon=True).start()
        try:
            st_c, caps = _http_request(url_ref, "GET", "/capabilities")
            self.assertEqual(st_c, 200)
            self.assertEqual(caps["silhouette_mode"], "refine")
            self.assertTrue(caps["features"]["silhouette_refinement"])
            self.assertAlmostEqual(caps["modes"]["preview"]["defaults"]["strength"], 0.72)
            self.assertAlmostEqual(caps["modes"]["finish"]["defaults"]["strength"], 0.74)

            payload = {
                "request_id": "sil-e2e-refine",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": sketch.to_base64(),
                "global_prompt": "polished wooden shield",
                "negative_prompt": "blurry",
            }
            st, body = _http_request(url_ref, "POST", "/generate", body=payload)
            self.assertEqual(st, 200, f"Unexpected error: {body}")
            resp = parse_generate_response(body)
            self.assertEqual(resp.applied_settings["silhouette_mode"], "refine")
            self.assertFalse(resp.applied_settings["alpha_preserved"])
            self.assertEqual(resp.applied_settings["studio_backdrop_rgb"], [255, 255, 255])
            self.assertGreaterEqual(resp.applied_settings["silhouette_margin_px"], 16)
            # Prompt received non-redundant isolation cues
            self.assertIn("clean refined silhouette", trace_ref["calls"][0]["prompt"])
            self.assertIn("drop shadow", trace_ref["calls"][0]["negative_prompt"])
            # Output has expanded smooth circle silhouette (NOT chopped to [32..96) square!)
            self.assertEqual(resp.image.get_pixel(26, 64)[3], 255)
            self.assertEqual(resp.image.get_pixel(102, 64)[3], 255)
            # Corner (33, 33) is inside original [32..96) square but strictly outside r=42 circle (dist=43.13)
            self.assertEqual(resp.image.get_pixel(33, 33), (0, 0, 0, 0))

            # White cloud request automatically switches backdrop to dark slate (38, 44, 56)!
            white_cloud = _make_rect_rgba(w, h, 36, 36, 92, 92, (252, 250, 248, 255))
            payload_w = {
                "request_id": "sil-e2e-white-cloud",
                "layer_id": "layer_02",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": white_cloud.to_base64(),
                "global_prompt": "fluffy white cloud",
            }
            st_w, body_w = _http_request(url_ref, "POST", "/generate", body=payload_w)
            self.assertEqual(st_w, 200)
            resp_w = parse_generate_response(body_w)
            self.assertEqual(resp_w.applied_settings["studio_backdrop_rgb"], [38, 44, 56])
            self.assertEqual(trace_ref["calls"][1]["input_corner_rgb"], (38, 44, 56))
            self.assertIn("dark slate background", trace_ref["calls"][1]["prompt"])
            self.assertEqual(resp_w.image.get_pixel(64, 64)[3], 255)
            self.assertEqual(resp_w.image.get_pixel(0, 0), (0, 0, 0, 0))
        finally:
            srv_ref.shutdown()
            srv_ref.server_close()
            rt_ref.shutdown()

        # 2) Backward-compatible silhouette_mode="preserve"
        t_pre, d_pre, p_pre, trace_pre = self._build_shape_refining_fake_cuda(
            refined_circle_radius=42.0, refined_rgb=(170, 98, 48)
        )
        eng_pre = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda", silhouette_mode="preserve"),
            torch_module=t_pre,
            diffusers_module=d_pre,
            pil_image_module=p_pre,
        )
        rt_pre = GpuServerRuntime(eng_pre, quiet=True)
        rt_pre.start(load_sync=True)
        srv_pre = AssetInkGpuServer(("127.0.0.1", 0), rt_pre)
        host_p, port_p = srv_pre.server_address[:2]
        url_pre = f"http://{host_p}:{port_p}"
        threading.Thread(target=srv_pre.serve_forever, daemon=True).start()
        try:
            st_cp, caps_p = _http_request(url_pre, "GET", "/capabilities")
            self.assertEqual(st_cp, 200)
            self.assertEqual(caps_p["silhouette_mode"], "preserve")
            self.assertFalse(caps_p["features"]["silhouette_refinement"])

            payload_p = {
                "request_id": "sil-e2e-preserve",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": sketch.to_base64(),
                "global_prompt": "polished wooden shield",
            }
            st_p, body_p = _http_request(url_pre, "POST", "/generate", body=payload_p)
            self.assertEqual(st_p, 200)
            resp_p = parse_generate_response(body_p)
            self.assertEqual(resp_p.applied_settings["silhouette_mode"], "preserve")
            self.assertTrue(resp_p.applied_settings["alpha_preserved"])
            self.assertNotIn("clean refined silhouette", trace_pre["calls"][0]["prompt"])
            # Exact pixel-for-pixel alpha match with original sketch
            self.assertEqual(resp_p.image.pixels[3::4], sketch.pixels[3::4])
        finally:
            srv_pre.shutdown()
            srv_pre.server_close()
            rt_pre.shutdown()

    def test_512x512_silhouette_pipeline_latency_under_100ms(self) -> None:
        w, h = 512, 512
        # Realistic 512x512 sketch (~240x240 object centered)
        sketch = _make_rect_rgba(w, h, 136, 136, 376, 376, (145, 92, 50, 255))
        refined = _render_smooth_circle_rgba(w, h, 256.0, 256.0, 145.0, (160, 95, 52), aa_width=2.5)
        gen_rgb = _composite_rgba_over_rgb_with_noise(refined, (250, 248, 246), noise_amp=1)

        # Run 3 timed passes and take best-of-3 to filter transient OS scheduling jitter on shared hosts
        best_pre = 1e9
        best_ext = 1e9
        best_total = 1e9
        guide_rgb = b""
        out = sketch
        for _ in range(3):
            t0 = time.perf_counter()
            backdrop = select_studio_backdrop_rgb(sketch)
            guide_rgb = prepare_shape_guide_rgb(sketch, backdrop)
            t_pre = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            out = extract_refined_foreground_alpha(sketch, gen_rgb, backdrop)
            t_ext = (time.perf_counter() - t1) * 1000.0

            total_ms = t_pre + t_ext
            if total_ms < best_total:
                best_pre, best_ext, best_total = t_pre, t_ext, total_ms

        self.assertEqual(len(guide_rgb), w * h * 3)
        self.assertEqual(out.get_pixel(256, 256)[3], 255)
        self.assertEqual(out.get_pixel(120, 256)[3], 255)  # expanded outside [136..376)
        self.assertEqual(out.get_pixel(140, 140), (0, 0, 0, 0))  # contracted corner
        self.assertLess(
            best_ext,
            100.0,
            f"extract_refined_foreground_alpha 512x512 best-of-3 took {best_ext:.1f} ms (limit < 100 ms)",
        )
        self.assertLess(
            best_total,
            100.0,
            f"Full 512x512 silhouette pre+post pipeline best-of-3 took {best_total:.1f} ms "
            f"(pre={best_pre:.1f} ms, extract={best_ext:.1f} ms; limit < 100 ms)",
        )

    def test_numpy_and_stdlib_parity_when_numpy_installed(self) -> None:
        if sil_mod._NP is None:
            # Verify stdlib path executes cleanly end-to-end
            sketch = _make_rect_rgba(96, 96, 24, 24, 72, 72, (120, 80, 180, 255))
            circ = _render_smooth_circle_rgba(96, 96, 48.0, 48.0, 28.0, (130, 85, 190), aa_width=2.0)
            gen = _composite_rgba_over_rgb_with_noise(circ, DEFAULT_LIGHT_BACKDROP_RGB)
            out = extract_refined_foreground_alpha(sketch, gen, DEFAULT_LIGHT_BACKDROP_RGB)
            self.assertEqual(out.get_pixel(48, 48)[3], 255)
            self.assertEqual(out.get_pixel(0, 0), (0, 0, 0, 0))
            return

        sketch = _make_rect_rgba(96, 96, 24, 24, 72, 72, (120, 80, 180, 255))
        circ = _render_smooth_circle_rgba(96, 96, 48.0, 48.0, 28.0, (130, 85, 190), aa_width=2.0)
        gen = _composite_rgba_over_rgb_with_noise(circ, DEFAULT_LIGHT_BACKDROP_RGB)

        np_backdrop = select_studio_backdrop_rgb(sketch)
        np_guide = prepare_shape_guide_rgb(sketch, np_backdrop)
        np_out = extract_refined_foreground_alpha(sketch, gen, np_backdrop)

        saved_np = sil_mod._NP
        try:
            sil_mod._NP = None
            std_backdrop = select_studio_backdrop_rgb(sketch)
            std_guide = prepare_shape_guide_rgb(sketch, std_backdrop)
            std_out = extract_refined_foreground_alpha(sketch, gen, std_backdrop)
        finally:
            sil_mod._NP = saved_np

        self.assertEqual(np_backdrop, std_backdrop)
        self.assertEqual(np_guide, std_guide)
        self.assertEqual(np_out.pixels, std_out.pixels)

    def test_512x512_region_mask_invariance_and_fastpath_parity(self) -> None:
        w, h = 512, 512
        sketch = _make_rect_rgba(w, h, 136, 136, 376, 376, (145, 92, 50, 255))
        refined = _render_smooth_circle_rgba(w, h, 256.0, 256.0, 145.0, (160, 95, 52), aa_width=2.5)
        gen_rgb = _composite_rgba_over_rgb_with_noise(refined, (250, 248, 246), noise_amp=1)

        # Edge-straddling region mask on the right half of the object [256..420) x [110..402)
        rm = bytearray(w * h)
        row_255 = b"\xff" * (420 - 256)
        for y in range(110, 402):
            off = y * w + 256
            rm[off : off + len(row_255)] = row_255
        rm_bytes = bytes(rm)

        out = extract_refined_foreground_alpha(
            sketch, gen_rgb, DEFAULT_LIGHT_BACKDROP_RGB, region_mask_weights=rm_bytes
        )
        # 0-px leak outside region mask: every pixel with rm == 0 must be byte-for-byte identical
        orig_px = sketch.pixels
        out_px = out.pixels
        for y in range(h):
            row_off = y * w
            if 110 <= y < 402:
                self.assertEqual(out_px[row_off * 4 : (row_off + 256) * 4], orig_px[row_off * 4 : (row_off + 256) * 4])
                self.assertEqual(out_px[(row_off + 420) * 4 : (row_off + w) * 4], orig_px[(row_off + 420) * 4 : (row_off + w) * 4])
            else:
                self.assertEqual(out_px[row_off * 4 : (row_off + w) * 4], orig_px[row_off * 4 : (row_off + w) * 4])

        # Inside region mask: expanded circle pixel is opaque; contracted corner is canonical (0,0,0,0)
        self.assertEqual(out.get_pixel(390, 256)[3], 255)
        self.assertEqual(out.get_pixel(370, 140), (0, 0, 0, 0))

        # NumPy vs stdlib 0-LSB parity when NumPy is installed
        if sil_mod._NP is not None:
            saved_np = sil_mod._NP
            try:
                sil_mod._NP = None
                std_out = extract_refined_foreground_alpha(
                    sketch, gen_rgb, DEFAULT_LIGHT_BACKDROP_RGB, region_mask_weights=rm_bytes
                )
            finally:
                sil_mod._NP = saved_np
            self.assertEqual(out.pixels, std_out.pixels)


if __name__ == "__main__":
    unittest.main()
