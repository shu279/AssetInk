"""Regression tests for Issue #77 pastel floral lace openwork transparency.

Calibrated against real Wave 4.5 A100 SDXL floral lace outputs (where raised
pastel threads are bright low-chroma pink/ivory and interstitial openwork
openings render as darker same-hue tinted ambient-occlusion cavities), using
purely deterministic synthetic fixtures so tests never depend on gitignored
experiment outputs.

Verifies:
- Realistic openwork hole extraction (~8%-28% transparent/semi-transparent
  interior mesh pixels) on synthetic A100-matched finish & preview floral lace,
  while raised floral threads stay opaque (`alpha >= 220`) and zero dark/white
  halo fringe appears on white, black, dark slate, green, or checkerboard.
- Deep dark cavity centers open cleanly without "donut-hole" opaque specks.
- Color-agnostic pastel openwork support (pale blue, pale mint, pale lavender).
- Strict protection of vivid/cross-hue embroidered floral motifs (deep rose,
  sage-green leaf, sky-blue petal), pure-white specular highlights, flat v3
  pink cloth, bright pastel multiplicative cloth folds, and 1px noise.
- Strict 4-material safety invariants: wood & metal 0 false holes, `tinted_glass`
  100% clean translucency, `preserve` 0-pixel diff, outside-mask / outside-lasso
  0 changed pixels, `exterior_refined=True` safety, and 0-LSB NumPy/stdlib parity.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from server.inference import interior_alpha as ia
from server.inference.interior_alpha import (
    apply_interior_material_translucency,
    check_multi_background_fringe,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import MaterialSpec

MULTI_BACKGROUNDS: tuple[tuple[int, int, int], ...] = (
    (255, 255, 255),
    (0, 0, 0),
    (17, 24, 39),
    (34, 197, 94),
)


def _make_rect_mask(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    weight: int = 255,
) -> bytes:
    buf = bytearray(width * height)
    row = bytes((weight,)) * (x1 - x0)
    for y in range(y0, y1):
        off = y * width + x0
        buf[off : off + len(row)] = row
    return bytes(buf)


def _make_material(
    mat_id: str,
    name: str,
    prompt: str,
    mask_weights: bytes,
    width: int,
    height: int,
    *,
    color: str = "#FFD4D4",
    opacity: float = 1.0,
) -> MaterialSpec:
    return MaterialSpec(
        id=mat_id,
        name=name,
        prompt=prompt,
        color=color,
        palette_colors=(color,),
        opacity=opacity,
        mask_image=mask_weights_to_rgba_image(width, height, mask_weights),
        mask_weights=mask_weights,
    )


def _composite_over_checkerboard(img: RgbaImage, *, cell: int = 4) -> tuple[bytes, bytes]:
    w, h = img.width, img.height
    lower = bytearray(w * h * 3)
    comp = bytearray(w * h * 3)
    px = img.pixels
    for y in range(h):
        for x in range(w):
            bg = (225, 65, 125) if (((x // cell) + (y // cell)) % 2 == 0) else (34, 197, 94)
            i = y * w + x
            o3 = i * 3
            o4 = i * 4
            lower[o3], lower[o3 + 1], lower[o3 + 2] = bg
            a = px[o4 + 3]
            inv = 255 - a
            comp[o3] = (px[o4] * a + bg[0] * inv + 127) // 255
            comp[o3 + 1] = (px[o4 + 1] * a + bg[1] * inv + 127) // 255
            comp[o3 + 2] = (px[o4 + 2] * a + bg[2] * inv + 127) // 255
    return bytes(lower), bytes(comp)


def _build_a100_finish_pastel_floral_lace(
    width: int = 128,
    height: int = 128,
    *,
    thread_rgb: tuple[int, int, int] = (250, 228, 231),
    cavity_rgb: tuple[int, int, int] = (225, 179, 189),
    deep_center_rgb: tuple[int, int, int] | None = None,
) -> tuple[
    RgbaImage,
    RgbaImage,
    bytes,
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Build deterministic synthetic lace matching real Wave 4.5 A100 luma/chroma stats.

    Raised pastel threads: Y ~ 234, Chroma ~ 22, Sat ~ 0.088.
    Interstitial oval cavities: Y ~ 194, Chroma ~ 46, Sat ~ 0.204 (same-hue AO).
    """
    orig_buf = bytearray(width * height * 4)
    gen_buf = bytearray(width * height * 4)
    mask = bytearray(width * height)

    hole_cores: list[tuple[int, int]] = []
    rim_coords: list[tuple[int, int]] = []
    thread_coords: list[tuple[int, int]] = []

    tr, tg, tb = thread_rgb
    cr, cg, cb = cavity_rgb
    pad = 8
    period_x, period_y = 14, 14

    for y in range(pad, height - pad):
        for x in range(pad, width - pad):
            idx = y * width + x
            o4 = idx * 4
            mask[idx] = 255
            orig_buf[o4 : o4 + 4] = bytes((tr, tg, tb, 255))

            lx = (x - pad) % period_x
            ly = (y - pad) % period_y
            # Elliptical eyelet cavity (radius ~2.8x2.4 inside 14x14 cell -> ~12% core area)
            dx = (lx - 6.5) / 2.8
            dy = (ly - 6.5) / 2.4
            dist = math.hypot(dx, dy)

            if deep_center_rgb is not None and dist <= 0.45:
                gen_buf[o4 : o4 + 4] = bytes((*deep_center_rgb, 255))
                hole_cores.append((x, y))
            elif dist <= 0.92:
                gen_buf[o4 : o4 + 4] = bytes((cr, cg, cb, 255))
                hole_cores.append((x, y))
            elif dist <= 1.28:
                t = (dist - 0.92) / 0.36
                rr = int(round(cr * (1.0 - t) + tr * t))
                rg = int(round(cg * (1.0 - t) + tg * t))
                rb = int(round(cb * (1.0 - t) + tb * t))
                gen_buf[o4 : o4 + 4] = bytes((rr, rg, rb, 255))
                rim_coords.append((x, y))
            else:
                # Gentle thread embossing (+/- 2 luma ripple)
                v = int(round(2.0 * math.sin(x * 0.25) * math.cos(y * 0.25)))
                rr = max(0, min(255, tr + v))
                rg = max(0, min(255, tg + v))
                rb = max(0, min(255, tb + v))
                gen_buf[o4 : o4 + 4] = bytes((rr, rg, rb, 255))
                thread_coords.append((x, y))

    return (
        RgbaImage(width=width, height=height, pixels=bytes(orig_buf)),
        RgbaImage(width=width, height=height, pixels=bytes(gen_buf)),
        bytes(mask),
        hole_cores,
        rim_coords,
        thread_coords,
    )


class TestIssue77LaceOpenworkTransparency(unittest.TestCase):
    def test_a100_finish_pastel_pink_floral_lace_openwork_and_zero_fringe(self) -> None:
        orig, gen, mask, hole_cores, _, thread_coords = _build_a100_finish_pastel_floral_lace()
        lace_mat = _make_material(
            "mat_lace",
            "Floral Lace",
            "delicate pale pink openwork floral lace mesh with fine embroidered holes and airy threads",
            mask,
            orig.width,
            orig.height,
            color="#FFD4D4",
            opacity=0.85,
        )

        out = apply_interior_material_translucency(
            orig,
            gen,
            [lace_mat],
            backdrop_rgb=(255, 255, 255),
            mode_overrides="auto",
        )

        fringe = check_multi_background_fringe(
            out, mask, MULTI_BACKGROUNDS, backdrop_rgb=(255, 255, 255)
        )
        tot = fringe["total_pixels"]
        trans_ratio = fringe["transparent_pixels"] / tot
        open_ratio = (fringe["transparent_pixels"] + fringe["semi_transparent_pixels"]) / tot

        # Openwork ratio lands cleanly in realistic 8%-28% target window
        self.assertGreaterEqual(trans_ratio, 0.08)
        self.assertLessEqual(trans_ratio, 0.25)
        self.assertGreaterEqual(open_ratio, 0.10)
        self.assertLessEqual(open_ratio, 0.28)

        # All interstitial cavity cores open cleanly to canonical (0, 0, 0, 0)
        self.assertGreater(len(hole_cores), 800)
        opened_cores = sum(1 for x, y in hole_cores if out.get_pixel(x, y) == (0, 0, 0, 0))
        self.assertGreaterEqual(opened_cores / len(hole_cores), 0.95)

        # Bright embroidered floral threads stay opaque (alpha >= 220)
        self.assertGreater(len(thread_coords), 5000)
        for x, y in thread_coords:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)

        # Zero dark/white rim halo across white, black, dark slate, and green
        self.assertTrue(fringe["passed"], msg=str(fringe))
        self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
        self.assertEqual(fringe["max_transparent_bleed"], 0.0)
        self.assertEqual(fringe["fringe_pixel_count"], 0)

        # Semi-transparent rim pixels retain bright pastel-pink thread RGB (no dark AO rim halo)
        semi_px = [
            out.get_pixel(x, y)
            for y in range(8, orig.height - 8)
            for x in range(8, orig.width - 8)
            if 0 < out.get_pixel(x, y)[3] < 255
        ]
        self.assertGreater(len(semi_px), 100)
        for r, g, b, _ in semi_px:
            lum = 0.299 * r + 0.587 * g + 0.114 * b
            self.assertGreater(lum, 215.0)
            self.assertGreater(r, g + 10)

        # Checkerboard lower layer shows 100% cleanly through opened holes
        lower, comp = _composite_over_checkerboard(out)
        for x, y in hole_cores:
            if out.get_pixel(x, y)[3] == 0:
                o3 = (y * orig.width + x) * 3
                self.assertEqual(comp[o3 : o3 + 3], lower[o3 : o3 + 3])

        # Lossless 8-bit straight-alpha PNG round-trip
        self.assertEqual(RgbaImage.from_png_bytes(out.to_png_bytes()).pixels, out.pixels)

    def test_a100_preview_deep_ao_cavities_no_donut_specks(self) -> None:
        # Matches real A100 preview_auto_crop_force: bright pink threads + deep dark crimson-brown
        # cavities with ultra-dark center pixels that previously left opaque "donut-hole" specks.
        orig, gen, mask, hole_cores, _, thread_coords = _build_a100_finish_pastel_floral_lace(
            width=100,
            height=100,
            thread_rgb=(249, 224, 228),
            cavity_rgb=(188, 123, 126),
            deep_center_rgb=(96, 36, 44),
        )
        lace_mat = _make_material("mat_lace", "Floral Lace", "openwork pink lace", mask, orig.width, orig.height)
        out = apply_interior_material_translucency(orig, gen, [lace_mat], backdrop_rgb=(255, 255, 255))

        # Every deep cavity pixel (including ultra-dark center specks!) opens cleanly to alpha == 0
        self.assertGreater(len(hole_cores), 400)
        opaque_centers = [pt for pt in hole_cores if out.get_pixel(*pt)[3] != 0]
        self.assertEqual(opaque_centers, [])

        # Threads remain opaque
        for x, y in thread_coords:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)

        fringe = check_multi_background_fringe(out, mask, MULTI_BACKGROUNDS)
        self.assertTrue(fringe["passed"], msg=str(fringe))
        self.assertEqual(fringe["fringe_pixel_count"], 0)
        self.assertEqual(fringe["max_transparent_bleed"], 0.0)

    def test_color_agnostic_pastel_lace_blue_mint_lavender_openwork(self) -> None:
        # Ensures pastel tinted-AO openwork extraction works for ANY hue, not just pink.
        palettes = [
            ("pale_sky_blue", (224, 240, 250), (174, 205, 228)),
            ("pale_mint", (226, 248, 232), (178, 220, 190)),
            ("pale_lavender", (236, 228, 250), (196, 180, 226)),
        ]
        for label, thread_rgb, cavity_rgb in palettes:
            with self.subTest(palette=label):
                orig, gen, mask, hole_cores, _, thread_coords = _build_a100_finish_pastel_floral_lace(
                    width=72,
                    height=72,
                    thread_rgb=thread_rgb,
                    cavity_rgb=cavity_rgb,
                )
                lace_mat = _make_material("mat_lace", f"{label} lace", f"{label} openwork lace", mask, orig.width, orig.height)
                out = apply_interior_material_translucency(orig, gen, [lace_mat], backdrop_rgb=(255, 255, 255))

                opened = sum(1 for x, y in hole_cores if out.get_pixel(x, y) == (0, 0, 0, 0))
                self.assertGreaterEqual(opened / len(hole_cores), 0.95)
                for x, y in thread_coords:
                    self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)
                fringe = check_multi_background_fringe(out, mask, MULTI_BACKGROUNDS)
                self.assertTrue(fringe["passed"], msg=str(fringe))
                self.assertEqual(fringe["max_transparent_bleed"], 0.0)

    def test_embroidered_motifs_and_white_highlights_protected_on_pastel_lace(self) -> None:
        # Bright pastel pink lace with simultaneous:
        # 1. Vivid deep-rose embroidered floral center (205, 118, 140)
        # 2. Soft sage-green embroidered leaf (150, 185, 158) - cross-hue guard!
        # 3. Soft sky-blue embroidered petal (165, 180, 215) - cross-hue guard!
        # 4. 1px pure-white specular highlight spine (255, 255, 255)
        # 5. Real pastel-pink tinted AO lace holes (224, 178, 188)
        w, h = 96, 96
        mask = _make_rect_mask(w, h, 6, 6, w - 6, h - 6)
        orig = RgbaImage.blank(w, h, (0, 0, 0, 0))
        buf = bytearray(w * h * 4)

        rose_pts: list[tuple[int, int]] = []
        leaf_pts: list[tuple[int, int]] = []
        petal_pts: list[tuple[int, int]] = []
        spec_pts: list[tuple[int, int]] = []
        hole_pts: list[tuple[int, int]] = []

        for y in range(6, h - 6):
            for x in range(6, w - 6):
                o4 = (y * w + x) * 4
                if (x - 26) ** 2 + (y - 30) ** 2 <= 36:
                    buf[o4 : o4 + 4] = bytes((205, 118, 140, 255))
                    rose_pts.append((x, y))
                elif (x - 68) ** 2 + (y - 30) ** 2 <= 36:
                    buf[o4 : o4 + 4] = bytes((150, 185, 158, 255))
                    leaf_pts.append((x, y))
                elif (x - 48) ** 2 + (y - 68) ** 2 <= 36:
                    buf[o4 : o4 + 4] = bytes((165, 180, 215, 255))
                    petal_pts.append((x, y))
                elif y == 48 and 14 <= x <= 82:
                    # 1px pure-white highlight thread spine
                    buf[o4 : o4 + 4] = b"\xff\xff\xff\xff"
                    spec_pts.append((x, y))
                else:
                    lx, ly = (x - 6) % 14, (y - 6) % 14
                    if math.hypot(lx - 6.5, ly - 6.5) <= 2.3:
                        buf[o4 : o4 + 4] = bytes((224, 178, 188, 255))
                        hole_pts.append((x, y))
                    else:
                        buf[o4 : o4 + 4] = bytes((250, 228, 231, 255))

        gen = RgbaImage(w, h, bytes(buf))
        lace_mat = _make_material("mat_lace", "Floral Lace", "pale pink floral lace mesh", mask, w, h)
        out = apply_interior_material_translucency(orig, gen, [lace_mat], backdrop_rgb=(255, 255, 255))

        # All embroidered motifs stay 100% opaque (alpha == 255) & untouched
        for label, pts in (("rose", rose_pts), ("sage_leaf", leaf_pts), ("blue_petal", petal_pts)):
            self.assertGreater(len(pts), 80, msg=label)
            for x, y in pts:
                self.assertEqual(out.get_pixel(x, y)[3], 255, msg=f"{label} at {(x, y)}")

        # 1px pure-white specular thread highlight stays opaque (alpha >= 220)
        for x, y in spec_pts:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 220, msg=f"spec at {(x, y)}")

        # Genuine tinted-AO holes open cleanly
        self.assertGreater(len(hole_pts), 200)
        opened = sum(1 for x, y in hole_pts if out.get_pixel(x, y) == (0, 0, 0, 0))
        self.assertGreaterEqual(opened / len(hole_pts), 0.90)

    def test_negative_controls_v3_flat_pink_pastel_folds_and_noise_zero_holes(self) -> None:
        w, h = 64, 64
        mask = _make_rect_mask(w, h, 6, 6, 58, 58)
        orig = RgbaImage.blank(w, h, (0, 0, 0, 0))
        lace_mat = _make_material("mat_lace", "Floral Lace", "pink floral lace mesh", mask, w, h)

        # 1. Wave 4 v3-like flat smooth pink cloth (Luma Std ~ 2.0-4.3, RGB ~ (252, 218, 216)) -> 0 px carved
        buf_v3 = bytearray(w * h * 4)
        for y in range(6, 58):
            for x in range(6, 58):
                o4 = (y * w + x) * 4
                ripple = int(round(3.0 * math.sin(x * 0.14) * math.cos(y * 0.12)))
                buf_v3[o4 : o4 + 4] = bytes(
                    (min(255, 252 + ripple // 2), 218 + ripple, 216 + ripple, 255)
                )
        img_v3 = RgbaImage(w, h, bytes(buf_v3))
        out_v3 = apply_interior_material_translucency(orig, img_v3, [lace_mat])
        self.assertEqual(out_v3.pixels, img_v3.pixels)

        # 2. Bright pastel multiplicative cloth folds (Y_ref > 220, constant saturation!) -> 0 px carved
        buf_fold = bytearray(w * h * 4)
        for y in range(6, 58):
            for x in range(6, 58):
                o4 = (y * w + x) * 4
                sc = 0.84 + 0.06 * ((x - 6) / 52.0) + 0.09 * math.sin(x * 0.45) * math.cos(y * 0.15)
                buf_fold[o4 : o4 + 4] = bytes((int(254 * sc), int(226 * sc), int(230 * sc), 255))
        img_fold = RgbaImage(w, h, bytes(buf_fold))
        out_fold = apply_interior_material_translucency(orig, img_fold, [lace_mat])
        self.assertEqual(out_fold.pixels, img_fold.pixels)

        # 3. Isolated 1px dark rosy specks -> 0 px carved
        buf_speck = bytearray(w * h * 4)
        for y in range(6, 58):
            for x in range(6, 58):
                o4 = (y * w + x) * 4
                if (x - 6) % 10 == 5 and (y - 6) % 10 == 5:
                    buf_speck[o4 : o4 + 4] = bytes((185, 125, 132, 255))
                else:
                    buf_speck[o4 : o4 + 4] = bytes((250, 228, 231, 255))
        img_speck = RgbaImage(w, h, bytes(buf_speck))
        out_speck = apply_interior_material_translucency(orig, img_speck, [lace_mat])
        self.assertEqual(out_speck.pixels, img_speck.pixels)

    def test_four_material_strict_invariants_wood_metal_glass_preserve_lasso_and_exterior_refined(self) -> None:
        # 128x128 4-quadrant scene matching Issue #77 benchmark layout:
        # Top-left: oak wood w/ white highlight; Top-right: brushed metal w/ specular highlight;
        # Bottom-left: pastel pink floral lace w/ tinted AO holes; Bottom-right: sky-blue tinted glass.
        w = h = 128
        wood_m = _make_rect_mask(w, h, 8, 8, 60, 60)
        metal_m = _make_rect_mask(w, h, 68, 8, 120, 60)
        lace_m = _make_rect_mask(w, h, 8, 68, 60, 120)
        glass_m = _make_rect_mask(w, h, 68, 68, 120, 120)

        orig_buf = bytearray(w * h * 4)
        gen_buf = bytearray(w * h * 4)
        lace_holes: list[tuple[int, int]] = []

        for y in range(h):
            for x in range(w):
                idx = y * w + x
                o4 = idx * 4
                if wood_m[idx]:
                    orig_buf[o4 : o4 + 4] = bytes((139, 90, 43, 255))
                    # Include bright white rivet specular & dark wood pores inside wood!
                    if 14 <= x <= 20 and 14 <= y <= 20:
                        gen_buf[o4 : o4 + 4] = b"\xff\xff\xff\xff"
                    elif ((x - 8) % 12 in (4, 5, 6)) and ((y - 8) % 12 in (4, 5, 6)):
                        gen_buf[o4 : o4 + 4] = bytes((95, 58, 28, 255))
                    else:
                        gen_buf[o4 : o4 + 4] = bytes((142, 92, 46, 255))
                elif metal_m[idx]:
                    orig_buf[o4 : o4 + 4] = bytes((176, 184, 193, 255))
                    if 82 <= x <= 94 and 20 <= y <= 32:
                        gen_buf[o4 : o4 + 4] = b"\xff\xff\xff\xff"
                    else:
                        gen_buf[o4 : o4 + 4] = bytes((180, 186, 194, 255))
                elif lace_m[idx]:
                    orig_buf[o4 : o4 + 4] = bytes((255, 212, 212, 255))
                    lx, ly = (x - 8) % 13, (y - 68) % 13
                    if math.hypot(lx - 6.0, ly - 6.0) <= 2.3:
                        gen_buf[o4 : o4 + 4] = bytes((224, 178, 188, 255))
                        lace_holes.append((x, y))
                    else:
                        gen_buf[o4 : o4 + 4] = bytes((250, 228, 231, 255))
                elif glass_m[idx]:
                    orig_buf[o4 : o4 + 4] = bytes((125, 211, 252, 255))
                    gen_buf[o4 : o4 + 4] = bytes((125, 211, 252, 255))

        orig = RgbaImage(w, h, bytes(orig_buf))
        gen = RgbaImage(w, h, bytes(gen_buf))
        mats = [
            _make_material("mat_wood", "Carved Wood", "opaque carved dark oak wood", wood_m, w, h, color="#8B5A2B"),
            _make_material("mat_metal", "Brushed Metal", "opaque brushed silver metal", metal_m, w, h, color="#B0B8C1"),
            _make_material("mat_lace", "Floral Lace", "pale pink openwork floral lace mesh", lace_m, w, h, color="#FFD4D4", opacity=0.85),
            _make_material("mat_glass", "Tinted Glass", "translucent sky-blue tinted glass", glass_m, w, h, color="#7DD3FC", opacity=0.65),
        ]

        # 1. Auto mode strict invariants
        out_auto = apply_interior_material_translucency(orig, gen, mats, backdrop_rgb=(255, 255, 255), mode_overrides="auto")
        for idx in range(w * h):
            o4 = idx * 4
            if wood_m[idx] or metal_m[idx]:
                # Strictly 0 false holes on wood, metal, and their pure-white highlights!
                self.assertEqual(out_auto.pixels[o4 : o4 + 4], gen.pixels[o4 : o4 + 4])
                self.assertEqual(out_auto.pixels[o4 + 3], 255)
            elif glass_m[idx]:
                # 100% clean semi-translucency on tinted glass
                a = out_auto.pixels[o4 + 3]
                self.assertGreaterEqual(a, 40)
                self.assertLessEqual(a, 220)
            elif not lace_m[idx]:
                # Outside all material masks: 0 changed pixels, canonical (0, 0, 0, 0)
                self.assertEqual(out_auto.pixels[o4 : o4 + 4], b"\x00\x00\x00\x00")

        # Lace holes opened cleanly with 0 fringe
        opened = sum(1 for x, y in lace_holes if out_auto.get_pixel(x, y) == (0, 0, 0, 0))
        self.assertGreaterEqual(opened / len(lace_holes), 0.90)
        self.assertTrue(check_multi_background_fringe(out_auto, lace_m, MULTI_BACKGROUNDS)["passed"])
        self.assertTrue(check_multi_background_fringe(out_auto, glass_m, MULTI_BACKGROUNDS)["passed"])

        # 2. Preserve mode produces exact 0-pixel diff
        out_pres = apply_interior_material_translucency(orig, gen, mats, backdrop_rgb=(255, 255, 255), mode_overrides="preserve")
        self.assertEqual(out_pres.pixels, gen.pixels)

        # 3. Lasso invariance + exterior_refined=True safety
        lasso = _make_rect_mask(w, h, 8, 68, 36, 120)  # cuts through the middle of mat_lace
        gen_ext_buf = bytearray(gen.pixels)
        for x in range(8, 60):
            gen_ext_buf[(68 * w + x) * 4 + 3] = 112  # Issue #70 exterior feathered top edge
        gen_ext = RgbaImage(w, h, bytes(gen_ext_buf))

        out_lasso = apply_interior_material_translucency(
            orig,
            gen_ext,
            mats,
            backdrop_rgb=(255, 255, 255),
            region_mask_weights=lasso,
            exterior_refined=True,
        )
        # Strictly 0 changed pixels outside lasso
        for idx, rw in enumerate(lasso):
            if rw == 0:
                o4 = idx * 4
                self.assertEqual(out_lasso.pixels[o4 : o4 + 4], orig.pixels[o4 : o4 + 4])
        # Issue #70 feathered top edge inside lasso keeps exact alpha == 112
        for x in range(8, 36):
            self.assertEqual(out_lasso.get_pixel(x, 68)[3], 112)

    def test_numpy_and_stdlib_exact_0lsb_parity_pastel_ao_branches(self) -> None:
        orig, gen, mask, _, _, _ = _build_a100_finish_pastel_floral_lace(
            width=72,
            height=72,
            thread_rgb=(250, 228, 231),
            cavity_rgb=(224, 178, 188),
            deep_center_rgb=(110, 44, 50),
        )
        # Feather mask left edge to also test soft mw < 255 blending parity
        soft_mask = bytearray(mask)
        for y in range(8, 64):
            soft_mask[y * orig.width + 8] = 128
            soft_mask[y * orig.width + 9] = 200
        lace_mat = _make_material("mat_lace", "Floral Lace", "pale pink floral lace", bytes(soft_mask), orig.width, orig.height)

        for ext_ref in (False, True):
            with mock.patch.object(ia, "_NP", None):
                out_stdlib = apply_interior_material_translucency(
                    orig, gen, [lace_mat], backdrop_rgb=(255, 255, 255), exterior_refined=ext_ref
                )
            out_default = apply_interior_material_translucency(
                orig, gen, [lace_mat], backdrop_rgb=(255, 255, 255), exterior_refined=ext_ref
            )
            self.assertEqual(out_default.pixels, out_stdlib.pixels)


if __name__ == "__main__":
    unittest.main()
