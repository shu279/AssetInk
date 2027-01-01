"""Comprehensive unit tests for Issue #77 interior material translucency.

Verifies:
- `VALID_INTERIOR_ALPHA_MODES` & `infer_material_translucency_mode` (EN + JP lace,
  glass/crystal/water/ice, negation & substring-collision guards, opaque wood/metal/
  stone/cloth protection).
- `"lace_mesh"` interior openwork holes: lower layer pattern shines through cleanly
  while pink (`#FFD4D4`), warm-white, shaded-white, and dark-backdrop white threads
  plus 1px bright highlights stay opaque (`alpha >= 220`), with anti-aliased rim
  straight-alpha decontamination.
- `"tinted_glass"` interior semi-translucency: smooth interior (`40 <= alpha <= 200`)
  guided by `material.opacity`, crisp high-alpha specular highlights and dark rims,
  and clip-free background color decontamination over light & dark backdrops.
- Opaque materials (wood, metal, pure-white highlights): 0 unintended holes (`alpha == 255`).
- `"preserve"` mode (global & per-material): bit-for-bit identical alpha to input.
- Strict 0-pixel outside-`region_mask_weights` (lasso) invariance, feathered lasso
  blending, 0 unintended changes outside translucent materials, and canonical
  `(0, 0, 0, 0)` transparent background normalization.
- Safe composition with Issue #70 exterior silhouette refinement (`exterior_refined=True`):
  zero double-attenuation and zero double-decontamination of feathered exterior edges.
- Multi-background fringe cleanliness across white `(255,255,255)`, dark `(17,24,39)`,
  green `(34,197,94)`, and checkerboard lower-layer patterns, plus lossless PNG round-trip
  and NumPy/stdlib parity.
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
    DEFAULT_FRINGE_BACKGROUNDS,
    LACE_MESH_OPENWORK_PROMPT_CUE,
    VALID_INTERIOR_ALPHA_MODES,
    apply_interior_material_translucency,
    augment_lace_mesh_prompt,
    check_multi_background_fringe,
    infer_material_translucency_mode,
)
from server.inference.prompt_i18n import (
    translate_material_prompt,
    translate_prompt_to_english,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import MaterialSpec


def _composite_pixel_over(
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


def _composite_image_over_lower_layer(
    top: RgbaImage,
    lower_rgb: bytes,
) -> bytes:
    """Composite straight-alpha `top` over an opaque RGB `lower_rgb` pattern."""
    n = top.width * top.height
    out = bytearray(n * 3)
    tp = top.pixels
    for i in range(n):
        off4 = i * 4
        off3 = i * 3
        a = tp[off4 + 3]
        inv = 255 - a
        out[off3] = (tp[off4] * a + lower_rgb[off3] * inv + 127) // 255
        out[off3 + 1] = (tp[off4 + 1] * a + lower_rgb[off3 + 1] * inv + 127) // 255
        out[off3 + 2] = (tp[off4 + 2] * a + lower_rgb[off3 + 2] * inv + 127) // 255
    return bytes(out)


def _make_checkerboard_rgb(
    width: int,
    height: int,
    *,
    cell: int = 4,
    color_a: tuple[int, int, int] = (230, 60, 120),
    color_b: tuple[int, int, int] = (40, 180, 90),
) -> bytes:
    out = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            c = color_a if (((x // cell) + (y // cell)) % 2 == 0) else color_b
            off = (y * width + x) * 3
            out[off] = c[0]
            out[off + 1] = c[1]
            out[off + 2] = c[2]
    return bytes(out)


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
    mask_img = mask_weights_to_rgba_image(width, height, mask_weights)
    return MaterialSpec(
        id=mat_id,
        name=name,
        prompt=prompt,
        color=color,
        palette_colors=(color,),
        opacity=opacity,
        mask_image=mask_img,
        mask_weights=mask_weights,
    )


def _build_lace_canvas(
    width: int = 64,
    height: int = 64,
    *,
    thread_rgb: tuple[int, int, int] = (255, 212, 212),
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
    aa_rim: bool = True,
    add_highlight_spine: bool = False,
) -> tuple[RgbaImage, RgbaImage, bytes, list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Build synthetic lace patch inside [8..56)x[8..56) with 4x4 holes on a grid.

    Returns:
      (original, generated_rgba, lace_mask, hole_coords, thread_coords, aa_coords, highlight_coords)
    """
    orig_buf = bytearray(width * height * 4)
    gen_buf = bytearray(width * height * 4)
    mask = bytearray(width * height)

    hole_coords: list[tuple[int, int]] = []
    thread_coords: list[tuple[int, int]] = []
    aa_coords: list[tuple[int, int]] = []
    highlight_coords: list[tuple[int, int]] = []

    aa_rgb = (
        (thread_rgb[0] + backdrop_rgb[0]) // 2,
        (thread_rgb[1] + backdrop_rgb[1]) // 2,
        (thread_rgb[2] + backdrop_rgb[2]) // 2,
    )

    for y in range(8, 56):
        for x in range(8, 56):
            idx = y * width + x
            off = idx * 4
            mask[idx] = 255
            # Original sketch is flat-filled opaque lace color
            orig_buf[off : off + 4] = bytes((thread_rgb[0], thread_rgb[1], thread_rgb[2], 255))

            lx = (x - 8) % 12
            ly = (y - 8) % 12
            # 4x4 mesh hole at lx in [4..7], ly in [4..7]
            if 4 <= lx <= 7 and 4 <= ly <= 7:
                gen_buf[off : off + 4] = bytes((backdrop_rgb[0], backdrop_rgb[1], backdrop_rgb[2], 255))
                hole_coords.append((x, y))
            elif aa_rim and (3 <= lx <= 8 and 3 <= ly <= 8) and not (
                (lx in (3, 8)) and (ly in (3, 8))
            ):
                # 1px anti-aliased transition ring around each hole
                gen_buf[off : off + 4] = bytes((aa_rgb[0], aa_rgb[1], aa_rgb[2], 255))
                aa_coords.append((x, y))
            elif add_highlight_spine and lx == 1 and (ly in (0, 1, 2, 10, 11)):
                # 1px-wide bright pure-white specular highlight along a thread spine
                gen_buf[off : off + 4] = b"\xff\xff\xff\xff"
                highlight_coords.append((x, y))
            else:
                gen_buf[off : off + 4] = bytes((thread_rgb[0], thread_rgb[1], thread_rgb[2], 255))
                thread_coords.append((x, y))

    return (
        RgbaImage(width=width, height=height, pixels=bytes(orig_buf)),
        RgbaImage(width=width, height=height, pixels=bytes(gen_buf)),
        bytes(mask),
        hole_coords,
        thread_coords,
        aa_coords,
        highlight_coords,
    )


def _build_sdxl_shaded_pink_lace_canvas(
    width: int = 80,
    height: int = 80,
    *,
    add_rose_embroidery: bool = True,
) -> tuple[
    RgbaImage,
    RgbaImage,
    bytes,
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Build realistic SDXL-like shaded-pink floral lace with ZERO pure-white pixels.

    Simulates the real A100 Issue #77 failure mode where SDXL renders solid pink
    floral lace with darker/neutral shaded inter-thread pores instead of bright
    white (>= 235) gaps, plus optional dark-pink embroidered floral rose motifs.
    """
    orig_buf = bytearray(width * height * 4)
    gen_buf = bytearray(width * height * 4)
    mask = bytearray(width * height)

    pore_core_coords: list[tuple[int, int]] = []
    pore_rim_coords: list[tuple[int, int]] = []
    thread_coords: list[tuple[int, int]] = []
    rose_coords: list[tuple[int, int]] = []

    cx, cy = width // 2, height // 2

    for y in range(6, height - 6):
        for x in range(6, width - 6):
            idx = y * width + x
            off = idx * 4
            mask[idx] = 255
            orig_buf[off : off + 4] = bytes((255, 212, 212, 255))

            if add_rose_embroidery and (x - cx) ** 2 + (y - cy) ** 2 <= 36:
                # Deep rose embroidered flower motif (darker than threads, HIGHER saturation)
                gen_buf[off : off + 4] = bytes((205, 118, 140, 255))
                rose_coords.append((x, y))
                continue

            lx = (x - 6) % 14
            ly = (y - 6) % 14
            d = math.hypot(lx - 6.5, ly - 6.5)
            if d <= 2.3:
                # Darker neutral shaded inter-thread pore (0 pure-white pixels)
                gen_buf[off : off + 4] = bytes((166, 159, 162, 255))
                pore_core_coords.append((x, y))
            elif d <= 3.5:
                # Anti-aliased transition rim between shaded pore and pink thread
                t = (d - 2.3) / 1.2
                r = int(round(166.0 * (1.0 - t) + 230.0 * t))
                g = int(round(159.0 * (1.0 - t) + 190.0 * t))
                b = int(round(162.0 * (1.0 - t) + 196.0 * t))
                gen_buf[off : off + 4] = bytes((r, g, b, 255))
                pore_rim_coords.append((x, y))
            else:
                # Gently shaded pink lace thread (all channels strictly < 235)
                v = int(round(4.0 * math.sin(x * 0.22) * math.cos(y * 0.19)))
                gen_buf[off : off + 4] = bytes(
                    (min(234, 230 + v), min(210, 190 + v), min(214, 196 + v), 255)
                )
                thread_coords.append((x, y))

    return (
        RgbaImage(width=width, height=height, pixels=bytes(orig_buf)),
        RgbaImage(width=width, height=height, pixels=bytes(gen_buf)),
        bytes(mask),
        pore_core_coords,
        pore_rim_coords,
        thread_coords,
        rose_coords,
    )


def _build_tinted_glass_canvas(
    width: int = 64,
    height: int = 64,
    *,
    true_tint_rgb: tuple[int, int, int] = (40, 140, 235),
    rendered_alpha: float = 0.52,
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
) -> tuple[RgbaImage, RgbaImage, bytes, list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Build synthetic tinted glass square [10..54)x[10..54) with specular glint and dark rim.

    Returns:
      (original, generated_rgba, glass_mask, interior_coords, specular_coords, rim_coords)
    """
    orig_buf = bytearray(width * height * 4)
    gen_buf = bytearray(width * height * 4)
    mask = bytearray(width * height)

    interior_coords: list[tuple[int, int]] = []
    specular_coords: list[tuple[int, int]] = []
    rim_coords: list[tuple[int, int]] = []

    comp_r = int(round(rendered_alpha * true_tint_rgb[0] + (1.0 - rendered_alpha) * backdrop_rgb[0]))
    comp_g = int(round(rendered_alpha * true_tint_rgb[1] + (1.0 - rendered_alpha) * backdrop_rgb[1]))
    comp_b = int(round(rendered_alpha * true_tint_rgb[2] + (1.0 - rendered_alpha) * backdrop_rgb[2]))

    for y in range(10, 54):
        for x in range(10, 54):
            idx = y * width + x
            off = idx * 4
            mask[idx] = 255
            orig_buf[off : off + 4] = bytes((true_tint_rgb[0], true_tint_rgb[1], true_tint_rgb[2], 255))

            is_rim = x in (10, 11, 52, 53) or y in (10, 11, 52, 53)
            is_spec = 16 <= x <= 23 and 16 <= y <= 20
            if is_rim:
                gen_buf[off : off + 4] = b"\x18\x28\x46\xff"
                rim_coords.append((x, y))
            elif is_spec:
                gen_buf[off : off + 4] = b"\xfd\xfe\xff\xff"
                specular_coords.append((x, y))
            else:
                gen_buf[off : off + 4] = bytes((comp_r, comp_g, comp_b, 255))
                interior_coords.append((x, y))

    return (
        RgbaImage(width=width, height=height, pixels=bytes(orig_buf)),
        RgbaImage(width=width, height=height, pixels=bytes(gen_buf)),
        bytes(mask),
        interior_coords,
        specular_coords,
        rim_coords,
    )


class TestInferMaterialTranslucencyMode(unittest.TestCase):
    def test_valid_modes_constant(self) -> None:
        self.assertEqual(
            VALID_INTERIOR_ALPHA_MODES,
            ("preserve", "lace_mesh", "tinted_glass", "auto"),
        )

    def test_detects_lace_mesh_en_and_jp(self) -> None:
        lace_cases = [
            ("pink floral lace with delicate openwork", "lace", 1.0),
            ("fine white mesh fabric", "mesh", 1.0),
            ("black fishnet stockings", "net", 1.0),
            ("delicate white embroidery", "trim", 1.0),
            ("美しいふんわりしたレース。装飾感のある花柄がある。", "レース", 1.0),
            ("細かな網目のあるチュール", "網目", 1.0),
            ("花柄の刺繍", "刺繍", 1.0),
            ("透けるレースの袖", "半透明レース", 0.7),  # lace takes priority over generic glass/translucent
            ("透かしレースの帯", "レース", 1.0),
            ("アイレットレース", "アイレット", 1.0),
            ("delicate chantilly lace trim", "trim", 1.0),
            ("perforated lace veil", "veil", 1.0),
        ]
        for prompt, name, opacity in lace_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(infer_material_translucency_mode(prompt, name, opacity), "lace_mesh")

    def test_detects_tinted_glass_en_and_jp(self) -> None:
        glass_cases = [
            ("tinted blue glass bottle", "glass", 1.0),
            ("faceted crystal gem", "crystal", 1.0),
            ("clear water droplet", "water", 1.0),
            ("frozen ice shard", "ice", 1.0),
            ("semi-transparent amber jewel", "jewel", 1.0),
            ("青い色ガラス、光沢あり", "ガラス", 1.0),
            ("輝く水晶玉", "水晶", 1.0),
            ("透明な氷の結晶", "氷", 1.0),
            ("半透明のゼリー", "半透明", 1.0),
            ("tinted panel", "panel", 0.5),  # explicit low opacity on neutral material
        ]
        for prompt, name, opacity in glass_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(infer_material_translucency_mode(prompt, name, opacity), "tinted_glass")

    def test_never_misclassifies_opaque_materials_or_substrings(self) -> None:
        opaque_cases = [
            ("carved oak wood grain", "wood", 1.0),
            ("polished brushed silver metal", "metal", 1.0),
            ("rough granite stone block", "stone", 1.0),
            ("plain pink cotton cloth", "cloth", 1.0),
            ("無地のピンクの布", "布", 1.0),
            ("木製の柄、はっきりした木目", "木材", 1.0),
            ("磨かれた銀の金属装飾", "金属", 1.0),
            ("石造りの台座", "石", 1.0),
            ("水色のコットン布", "水色の布", 1.0),  # 水色 != water!
            ("防水加工された木材", "防水木材", 1.0),  # 防水 != water!
            ("antique wooden cabinet", "cabinet", 1.0),  # cabinet != net!
            ("iron magnet bar", "magnet", 1.0),  # magnet != net!
            ("gold necklace", "necklace", 1.0),  # necklace != lace!
            ("marble palace pillar", "palace", 1.0),  # palace != lace!
            ("silver chalice", "chalice", 1.0),  # chalice != ice!
            ("white specular highlight", "highlight", 1.0),
            ("白いハイライト", "ハイライト", 1.0),
            ("opaque frosted glass", "glass", 1.0),  # explicit negation -> preserve
            ("不透明な色ガラス", "ガラス", 1.0),  # explicit negation -> preserve
            ("透けないレース模様の布", "レース風", 1.0),  # explicit negation -> preserve
            ("carved wood handle", "wood", 0.75),  # opaque material stays preserve even if opacity < 0.85
            ("supple brown leather strap", "leather", 0.70),
            ("warm human skin tone", "skin", 0.75),
            ("柔らかな肌色", "肌", 0.75),
            ("本革のベルト", "革", 0.70),
            ("brushed steel metal plate", "metal", 0.80),
            ("", "", 1.0),
        ]
        for prompt, name, opacity in opaque_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(infer_material_translucency_mode(prompt, name, opacity), "preserve")


class TestLaceMeshInteriorTranslucency(unittest.TestCase):
    def test_pink_lace_holes_reveal_lower_layer_and_keep_threads_opaque(self) -> None:
        orig, gen, lace_mask, hole_coords, thread_coords, aa_coords, _ = _build_lace_canvas(
            thread_rgb=(255, 212, 212),
            backdrop_rgb=(255, 255, 255),
            aa_rim=True,
        )
        lace_mat = _make_material(
            "mat_lace",
            "レース",
            "美しいふんわりしたレース。装飾感のある花柄がある。",
            lace_mask,
            orig.width,
            orig.height,
            color="#FFD4D4",
        )
        out = apply_interior_material_translucency(
            orig,
            gen,
            [lace_mat],
            backdrop_rgb=(255, 255, 255),
        )

        # 1. Mesh holes become cleanly transparent canonical (0, 0, 0, 0)
        for x, y in hole_coords:
            self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))

        # 2. Pink lace threads stay opaque (alpha >= 220, in fact 255)
        for x, y in thread_coords:
            r, g, b, a = out.get_pixel(x, y)
            self.assertGreaterEqual(a, 220)
            self.assertEqual((r, g, b, a), (255, 212, 212, 255))

        # 3. Anti-aliased rims become semi-transparent with decontaminated pink RGB (no white halo)
        self.assertGreater(len(aa_coords), 0)
        for x, y in aa_coords:
            r, g, b, a = out.get_pixel(x, y)
            self.assertGreater(a, 60)
            self.assertLess(a, 200)
            # Decontaminated RGB should recover close to #FFD4D4 (255, 212, 212), not washed-out white
            self.assertLessEqual(abs(r - 255), 4)
            self.assertLessEqual(abs(g - 212), 6)
            self.assertLessEqual(abs(b - 212), 6)

        # 4. Compositing over a lower-layer checkerboard reveals the lower pattern 100% through holes
        lower = _make_checkerboard_rgb(orig.width, orig.height)
        comp = _composite_image_over_lower_layer(out, lower)
        for x, y in hole_coords:
            off = (y * orig.width + x) * 3
            self.assertEqual(comp[off : off + 3], lower[off : off + 3])

        # 5. Multi-background fringe cleanliness across white, dark, and green
        fringe = check_multi_background_fringe(out, lace_mask, DEFAULT_FRINGE_BACKGROUNDS)
        self.assertTrue(fringe["passed"], msg=str(fringe))
        self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
        self.assertEqual(fringe["max_transparent_bleed"], 0.0)
        self.assertGreater(fringe["transparent_pixels"], 0)
        self.assertGreater(fringe["opaque_pixels"], 0)

    def test_white_lace_threads_and_1px_highlights_stay_opaque(self) -> None:
        # Case A: Warm-white / shaded-white lace threads + 1px pure-white highlight spine on white backdrop
        orig_w, gen_w, mask_w, holes_w, threads_w, _, highlights_w = _build_lace_canvas(
            thread_rgb=(242, 240, 236),
            backdrop_rgb=(255, 255, 255),
            aa_rim=False,
            add_highlight_spine=True,
        )
        lace_w = _make_material("mat_wlace", "white lace", "white openwork lace", mask_w, orig_w.width, orig_w.height, color="#F2F0EC")
        out_w = apply_interior_material_translucency(
            orig_w,
            gen_w,
            [lace_w],
            backdrop_rgb=(255, 255, 255),
        )
        for x, y in holes_w:
            self.assertEqual(out_w.get_pixel(x, y), (0, 0, 0, 0))
        for x, y in threads_w:
            self.assertGreaterEqual(out_w.get_pixel(x, y)[3], 220)
        self.assertGreater(len(highlights_w), 0)
        for x, y in highlights_w:
            # 1px pure-white highlight spine must NEVER be punched as a hole!
            self.assertGreaterEqual(out_w.get_pixel(x, y)[3], 220)

        # Case B: Pure-white (255, 255, 255) lace threads over dark studio backdrop (38, 44, 56)
        dark_bg = (38, 44, 56)
        orig_d, gen_d, mask_d, holes_d, threads_d, aa_d, _ = _build_lace_canvas(
            thread_rgb=(255, 255, 255),
            backdrop_rgb=dark_bg,
            aa_rim=True,
        )
        lace_d = _make_material("mat_dlace", "white lace", "pure white lace mesh", mask_d, orig_d.width, orig_d.height, color="#FFFFFF")
        out_d = apply_interior_material_translucency(
            orig_d,
            gen_d,
            [lace_d],
            backdrop_rgb=dark_bg,
        )
        for x, y in holes_d:
            self.assertEqual(out_d.get_pixel(x, y), (0, 0, 0, 0))
        for x, y in threads_d:
            self.assertEqual(out_d.get_pixel(x, y), (255, 255, 255, 255))
        for x, y in aa_d:
            r, g, b, a = out_d.get_pixel(x, y)
            self.assertGreater(a, 60)
            self.assertLess(a, 200)
            # Decontaminated white thread rim should be bright white, not dark slate halo
            self.assertGreaterEqual(min(r, g, b), 240)

        fringe_d = check_multi_background_fringe(
            out_d, mask_d, DEFAULT_FRINGE_BACKGROUNDS, backdrop_rgb=dark_bg
        )
        self.assertTrue(fringe_d["passed"], msg=str(fringe_d))
        self.assertEqual(fringe_d["max_transparent_bleed"], 0.0)

    def test_noisy_diffusion_backdrop_holes_punch_cleanly(self) -> None:
        orig, gen, mask, holes, threads, _, _ = _build_lace_canvas(
            thread_rgb=(255, 205, 215),
            backdrop_rgb=(255, 255, 255),
            aa_rim=False,
        )
        # Perturb mesh holes slightly (simulating SDXL off-white backdrop noise: 249..254)
        noisy = bytearray(gen.pixels)
        for i, (x, y) in enumerate(holes):
            off = (y * orig.width + x) * 4
            noisy[off] = 249 + (i % 5)
            noisy[off + 1] = 250 + (i % 4)
            noisy[off + 2] = 251 + (i % 4)
        gen_noisy = RgbaImage(width=orig.width, height=orig.height, pixels=bytes(noisy))
        lace_mat = _make_material("mat_lace", "lace", "floral lace", mask, orig.width, orig.height)

        out = apply_interior_material_translucency(orig, gen_noisy, [lace_mat], backdrop_rgb=(255, 255, 255))
        # Interior pixels of 4x4 holes must be transparent (alpha == 0)
        interior_holes = [(x, y) for (x, y) in holes if 5 <= ((x - 8) % 12) <= 6 and 5 <= ((y - 8) % 12) <= 6]
        self.assertGreater(len(interior_holes), 0)
        for x, y in interior_holes:
            self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))
        for x, y in threads:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)

    def test_sdxl_shaded_pink_lace_zero_white_pixels_carves_pores_without_dark_halo(self) -> None:
        orig, gen, mask, pore_cores, pore_rims, thread_coords, rose_coords = (
            _build_sdxl_shaded_pink_lace_canvas(add_rose_embroidery=True)
        )
        # Confirm ZERO pure-white (>= 235) pixels exist anywhere in generated image
        bright_white_count = sum(
            1
            for off in range(0, len(gen.pixels), 4)
            if gen.pixels[off + 3] > 0
            and min(gen.pixels[off], gen.pixels[off + 1], gen.pixels[off + 2]) >= 235
        )
        self.assertEqual(bright_white_count, 0)

        lace_mat = _make_material(
            "mat_lace",
            "Floral Lace",
            "delicate pale pink openwork floral lace mesh with fine embroidered holes",
            mask,
            orig.width,
            orig.height,
            color="#FFD4D4",
            opacity=0.85,
        )

        for mode_override in (None, "auto", "lace_mesh"):
            with self.subTest(mode_override=mode_override):
                out = apply_interior_material_translucency(
                    orig,
                    gen,
                    [lace_mat],
                    backdrop_rgb=(255, 255, 255),
                    mode_overrides=mode_override,
                )

                # 1. Shaded inter-thread pore cores become cleanly transparent
                self.assertGreater(len(pore_cores), 100)
                carved_cores = sum(1 for x, y in pore_cores if out.get_pixel(x, y) == (0, 0, 0, 0))
                self.assertEqual(carved_cores, len(pore_cores))

                # 2. Surrounding pink threads stay high alpha (>= 220)
                for x, y in thread_coords:
                    self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)

                # 3. Saturated dark-pink embroidered rose motif stays 100% opaque & untouched!
                self.assertGreater(len(rose_coords), 50)
                for x, y in rose_coords:
                    self.assertEqual(out.get_pixel(x, y), gen.get_pixel(x, y))
                    self.assertEqual(out.get_pixel(x, y)[3], 255)

                # 4. Smooth anti-aliased rims have ZERO dark rim halo (straight RGB matches pink threads,
                #    NOT dark gray pore shadow!)
                semi_pixels = [
                    out.get_pixel(x, y)
                    for y in range(6, orig.height - 6)
                    for x in range(6, orig.width - 6)
                    if 0 < out.get_pixel(x, y)[3] < 255
                ]
                self.assertGreater(len(semi_pixels), 50)
                thread_lums = [
                    0.299 * out.get_pixel(x, y)[0]
                    + 0.587 * out.get_pixel(x, y)[1]
                    + 0.114 * out.get_pixel(x, y)[2]
                    for x, y in thread_coords
                ]
                mean_thread_lum = sum(thread_lums) / len(thread_lums)
                for r, g, b, a in semi_pixels:
                    lum = 0.299 * r + 0.587 * g + 0.114 * b
                    self.assertGreater(lum, mean_thread_lum - 14.0)
                    # Retains clean pink thread hue (no neutral dark gray rim halo)
                    self.assertGreater(r, g + 15)
                    self.assertGreater(r, b + 10)

                # 5. Lower-layer checkerboard shows 100% through carved pores
                lower = _make_checkerboard_rgb(orig.width, orig.height)
                comp = _composite_image_over_lower_layer(out, lower)
                for x, y in pore_cores:
                    off3 = (y * orig.width + x) * 3
                    self.assertEqual(comp[off3 : off3 + 3], lower[off3 : off3 + 3])

                # 6. Multi-background fringe check passes across white, black, dark slate, and green
                fringe = check_multi_background_fringe(
                    out,
                    mask,
                    ((255, 255, 255), (0, 0, 0), (17, 24, 39), (34, 197, 94)),
                    backdrop_rgb=(255, 255, 255),
                )
                self.assertTrue(fringe["passed"], msg=str(fringe))
                self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
                self.assertEqual(fringe["max_transparent_bleed"], 0.0)
                self.assertEqual(fringe["fringe_pixel_count"], 0)

                # 7. Lossless 8-bit straight-alpha PNG round-trip
                decoded = RgbaImage.from_png_bytes(out.to_png_bytes())
                self.assertEqual(decoded.pixels, out.pixels)

    def test_sdxl_subtle_pastel_offwhite_and_ivory_shaded_pores(self) -> None:
        # 68x68 canvas with [6..62) lace patch (56 = 4*14) so every mesh pore is cleanly enclosed
        w, h = 68, 68
        mask = _make_rect_mask(w, h, 6, 6, 62, 62)
        orig = RgbaImage.blank(w, h, (0, 0, 0, 0))
        lace_mat = _make_material("mat_lace", "レース", "花柄のレース", mask, w, h)

        # Case A: Subtle pastel-pink SDXL pores (204, 190, 193) with soft AA rim inside (252, 212, 216)
        buf_sub = bytearray(w * h * 4)
        sub_cores: list[tuple[int, int]] = []
        sub_threads: list[tuple[int, int]] = []
        for y in range(6, 62):
            for x in range(6, 62):
                off = (y * w + x) * 4
                lx, ly = (x - 6) % 14, (y - 6) % 14
                d = math.hypot(lx - 6.5, ly - 6.5)
                if d <= 2.2:
                    buf_sub[off : off + 4] = bytes((204, 190, 193, 255))
                    sub_cores.append((x, y))
                elif d <= 3.1:
                    buf_sub[off : off + 4] = bytes((228, 201, 205, 255))
                else:
                    buf_sub[off : off + 4] = bytes((252, 212, 216, 255))
                    sub_threads.append((x, y))
        out_sub = apply_interior_material_translucency(
            orig, RgbaImage(w, h, bytes(buf_sub)), [lace_mat], backdrop_rgb=(255, 255, 255)
        )
        self.assertGreater(len(sub_cores), 100)
        for x, y in sub_cores:
            self.assertLess(out_sub.get_pixel(x, y)[3], 128)
        for x, y in sub_threads:
            self.assertGreaterEqual(out_sub.get_pixel(x, y)[3], 220)
        fringe_sub = check_multi_background_fringe(out_sub, mask, DEFAULT_FRINGE_BACKGROUNDS)
        self.assertTrue(fringe_sub["passed"], msg=str(fringe_sub))
        self.assertEqual(fringe_sub["fringe_pixel_count"], 0)

        # Case B: Chromatic-enclosed off-white openings (234, 232, 233) inside pink lace (248, 195, 205)
        buf_ow = bytearray(w * h * 4)
        ow_cores: list[tuple[int, int]] = []
        ow_threads: list[tuple[int, int]] = []
        for y in range(6, 62):
            for x in range(6, 62):
                off = (y * w + x) * 4
                lx, ly = (x - 6) % 14, (y - 6) % 14
                if 5 <= lx <= 8 and 5 <= ly <= 8:
                    buf_ow[off : off + 4] = bytes((234, 232, 233, 255))
                    ow_cores.append((x, y))
                else:
                    buf_ow[off : off + 4] = bytes((248, 195, 205, 255))
                    ow_threads.append((x, y))
        out_ow = apply_interior_material_translucency(
            orig, RgbaImage(w, h, bytes(buf_ow)), [lace_mat], backdrop_rgb=(255, 255, 255)
        )
        for x, y in ow_cores:
            self.assertEqual(out_ow.get_pixel(x, y), (0, 0, 0, 0))
        for x, y in ow_threads:
            self.assertEqual(out_ow.get_pixel(x, y)[3], 255)

        # Case C: Ivory lace threads (240, 232, 222) with darker neutral pores (166, 164, 164)
        buf_iv = bytearray(w * h * 4)
        iv_cores: list[tuple[int, int]] = []
        iv_threads: list[tuple[int, int]] = []
        for y in range(6, 62):
            for x in range(6, 62):
                off = (y * w + x) * 4
                lx, ly = (x - 6) % 14, (y - 6) % 14
                if 5 <= lx <= 8 and 5 <= ly <= 8:
                    buf_iv[off : off + 4] = bytes((166, 164, 164, 255))
                    iv_cores.append((x, y))
                else:
                    buf_iv[off : off + 4] = bytes((240, 232, 222, 255))
                    iv_threads.append((x, y))
        out_iv = apply_interior_material_translucency(
            orig, RgbaImage(w, h, bytes(buf_iv)), [lace_mat], backdrop_rgb=(255, 255, 255)
        )
        for x, y in iv_cores:
            self.assertEqual(out_iv.get_pixel(x, y), (0, 0, 0, 0))
        for x, y in iv_threads:
            self.assertGreaterEqual(out_iv.get_pixel(x, y)[3], 220)

    def test_shaded_lace_negative_controls_flat_folds_gradient_and_1px_noise_stay_opaque(self) -> None:
        w, h = 64, 64
        mask = _make_rect_mask(w, h, 6, 6, 58, 58)
        orig = RgbaImage.blank(w, h, (0, 0, 0, 0))
        lace_mat = _make_material("mat_lace", "Floral Lace", "pink floral lace", mask, w, h)

        # 1. Flat solid pink fill with tiny +/-2 diffusion grain -> 0 px carved
        buf_flat = bytearray(w * h * 4)
        for y in range(6, 58):
            for x in range(6, 58):
                off = (y * w + x) * 4
                d = ((x * 7 + y * 13) % 5) - 2
                buf_flat[off : off + 4] = bytes((251 + d, 217 + d, 216 + d, 255))
        img_flat = RgbaImage(w, h, bytes(buf_flat))
        out_flat = apply_interior_material_translucency(orig, img_flat, [lace_mat])
        self.assertEqual(out_flat.pixels, img_flat.pixels)

        # 2. Smooth macro lighting gradient + multiplicative cloth folds -> 0 px carved
        buf_fold = bytearray(w * h * 4)
        for y in range(6, 58):
            for x in range(6, 58):
                off = (y * w + x) * 4
                scale = 0.78 + 0.12 * ((x - 6) / 52.0) + 0.10 * math.sin(x * 0.45) * math.cos(y * 0.15)
                buf_fold[off : off + 4] = bytes(
                    (int(250 * scale), int(205 * scale), int(210 * scale), 255)
                )
        img_fold = RgbaImage(w, h, bytes(buf_fold))
        out_fold = apply_interior_material_translucency(orig, img_fold, [lace_mat])
        self.assertEqual(out_fold.pixels, img_fold.pixels)

        # 3. Isolated 1px dark neutral specks inside pink lace -> 0 px carved
        buf_noise = bytearray(w * h * 4)
        for y in range(6, 58):
            for x in range(6, 58):
                off = (y * w + x) * 4
                if (x - 6) % 10 == 5 and (y - 6) % 10 == 5:
                    buf_noise[off : off + 4] = bytes((150, 148, 150, 255))
                else:
                    buf_noise[off : off + 4] = bytes((248, 206, 210, 255))
        img_noise = RgbaImage(w, h, bytes(buf_noise))
        out_noise = apply_interior_material_translucency(orig, img_noise, [lace_mat])
        self.assertEqual(out_noise.pixels, img_noise.pixels)

    def test_lace_mesh_prompt_cues_and_clip_77_token_budget(self) -> None:
        # 1. Japanese lace prompts translate with clear openwork mesh perforation cues well under 77 tokens
        jp_cases = [
            "美しいふんわりしたレース。装飾感のある花柄がある。",
            "花柄のレース",
            "透かしレース",
            "刺繍レース",
            "細かな網目のあるレース",
        ]
        for jp in jp_cases:
            with self.subTest(jp=jp):
                tr = translate_prompt_to_english(jp)
                self.assertTrue(tr.translated)
                low = tr.english.lower()
                self.assertIn("openwork", low)
                self.assertIn("mesh", low)
                self.assertIn("perforations", low)
                self.assertLessEqual(ia._estimate_clip_token_count(tr.english), 75)

                comb = translate_material_prompt(jp, name="レース", global_prompt="")
                self.assertIn("openwork", comb.english.lower())
                self.assertIn("perforations", comb.english.lower())
                self.assertLessEqual(ia._estimate_clip_token_count(comb.english), 75)

        # 2. augment_lace_mesh_prompt reinforces English lace prompts idempotently within CLIP 77 tokens
        en_lace = "delicate pale pink floral lace trim"
        aug = augment_lace_mesh_prompt(en_lace, mode="auto")
        self.assertIn(LACE_MESH_OPENWORK_PROMPT_CUE, aug)
        self.assertLessEqual(ia._estimate_clip_token_count(aug), 75)
        # Idempotent when openwork + perforation cues already present
        self.assertEqual(augment_lace_mesh_prompt(aug, mode="auto"), aug)

        # 3. Never overflows CLIP 77-token budget even on long prompts
        long_lace = "delicate floral lace trim, " + ", ".join(f"ornate motif{i}" for i in range(30))
        aug_long = augment_lace_mesh_prompt(long_lace, mode="lace_mesh", max_clip_tokens=77)
        if aug_long != long_lace:
            self.assertLessEqual(ia._estimate_clip_token_count(aug_long), 75)

        # 4. Opaque materials, tinted_glass, and preserve mode remain strictly verbatim
        for prompt, name, mode in (
            ("carved oak wood grain", "wood", "auto"),
            ("brushed silver metal", "metal", "auto"),
            ("supple brown leather", "leather", "auto"),
            ("warm human skin", "skin", "auto"),
            ("blue tinted glass", "glass", "auto"),
            ("delicate pale pink floral lace", "lace", "preserve"),
        ):
            with self.subTest(prompt=prompt, mode=mode):
                self.assertEqual(augment_lace_mesh_prompt(prompt, mode=mode, name=name), prompt)


class TestTintedGlassInteriorTranslucency(unittest.TestCase):
    def test_tinted_glass_semi_transparent_interior_with_crisp_specular_and_rim(self) -> None:
        true_tint = (40, 140, 235)
        orig, gen, glass_mask, interior_coords, specular_coords, rim_coords = _build_tinted_glass_canvas(
            true_tint_rgb=true_tint,
            rendered_alpha=0.52,
            backdrop_rgb=(255, 255, 255),
        )
        glass_mat = _make_material(
            "mat_glass",
            "色ガラス",
            "青い色ガラス、透明感のある光沢",
            glass_mask,
            orig.width,
            orig.height,
            color="#288CEB",
            opacity=1.0,
        )

        out = apply_interior_material_translucency(
            orig,
            gen,
            [glass_mat],
            backdrop_rgb=(255, 255, 255),
        )

        # 1. Interior is smoothly semi-transparent (40 <= alpha <= 200) and cleanly decontaminated
        interior_alphas = []
        for x, y in interior_coords:
            # Skip 1px pixels directly touching specular/rim where edge gradient slightly boosts alpha
            if (x <= 12 or x >= 51 or y <= 12 or y >= 51) or (15 <= x <= 24 and 15 <= y <= 21):
                continue
            r, g, b, a = out.get_pixel(x, y)
            interior_alphas.append(a)
            self.assertGreaterEqual(a, 40)
            self.assertLessEqual(a, 200)
            # Decontaminated RGB recovers rich blue tint close to true_tint (40, 140, 235)
            self.assertLessEqual(abs(r - true_tint[0]), 20)
            self.assertLessEqual(abs(g - true_tint[1]), 20)
            self.assertLessEqual(abs(b - true_tint[2]), 15)
        self.assertGreater(len(interior_alphas), 500)

        # 2. Specular highlight stays crisp and high-alpha / opaque
        for x, y in specular_coords:
            r, g, b, a = out.get_pixel(x, y)
            self.assertGreaterEqual(a, 220)
            self.assertGreaterEqual(min(r, g, b), 245)

        # 3. Dark glass rim stays crisp and high-alpha
        for x, y in rim_coords:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 210)

        # 4. Compositing over white, black, green, and checkerboard tints lower layer cleanly
        fringe = check_multi_background_fringe(out, glass_mask, DEFAULT_FRINGE_BACKGROUNDS)
        self.assertTrue(fringe["passed"], msg=str(fringe))
        self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
        for bg_entry in fringe["per_background"]:
            self.assertGreater(bg_entry["semi_mean_delta_from_bg"], 10.0)

        # 5. Material opacity guides interior translucency smoothly
        low_op_mat = _make_material("mat_glass_lo", "glass", "blue glass", glass_mask, orig.width, orig.height, opacity=0.32)
        hi_op_mat = _make_material("mat_glass_hi", "glass", "blue glass", glass_mask, orig.width, orig.height, opacity=0.72)
        out_lo = apply_interior_material_translucency(orig, gen, [low_op_mat], backdrop_rgb=(255, 255, 255))
        out_hi = apply_interior_material_translucency(orig, gen, [hi_op_mat], backdrop_rgb=(255, 255, 255))
        sample_px = (36, 36)
        a_lo = out_lo.get_pixel(*sample_px)[3]
        a_mid = out.get_pixel(*sample_px)[3]
        a_hi = out_hi.get_pixel(*sample_px)[3]
        self.assertGreaterEqual(a_lo, 40)
        self.assertLessEqual(a_hi, 200)
        self.assertLess(a_lo, a_mid)
        self.assertLess(a_mid, a_hi)

    def test_tinted_glass_over_dark_backdrop_recovers_color(self) -> None:
        dark_bg = (38, 44, 56)
        true_tint = (120, 210, 245)
        orig, gen, glass_mask, interior_coords, specular_coords, _ = _build_tinted_glass_canvas(
            true_tint_rgb=true_tint,
            rendered_alpha=0.52,
            backdrop_rgb=dark_bg,
        )
        glass_mat = _make_material("mat_ice", "ice", "translucent cyan crystal", glass_mask, orig.width, orig.height)
        out = apply_interior_material_translucency(orig, gen, [glass_mat], backdrop_rgb=dark_bg)

        r, g, b, a = out.get_pixel(36, 36)
        self.assertGreaterEqual(a, 40)
        self.assertLessEqual(a, 200)
        # Must recover bright cyan tint without dark-slate residue
        self.assertGreater(b, 200)
        self.assertGreater(g, 175)
        for x, y in specular_coords:
            self.assertGreaterEqual(out.get_pixel(x, y)[3], 220)


class TestOpaqueProtectionPreserveAndInvariants(unittest.TestCase):
    def test_wood_metal_and_white_highlights_have_zero_unintended_holes(self) -> None:
        w, h = 64, 48
        orig_buf = bytearray(w * h * 4)
        gen_buf = bytearray(w * h * 4)

        # Left third [4..22): wood (#8B5A2B) with pure-white specular highlight patch
        # Middle third [22..40): metal (#B0B8C1) with large pure-white (255,255,255) reflection
        # Right third [40..60): pink lace with 4x4 white holes
        wood_mask = _make_rect_mask(w, h, 4, 8, 22, 40)
        metal_mask = _make_rect_mask(w, h, 22, 8, 40, 40)
        lace_mask = _make_rect_mask(w, h, 40, 8, 60, 40)

        for y in range(8, 40):
            for x in range(4, 60):
                off = (y * w + x) * 4
                if x < 22:
                    orig_buf[off : off + 4] = b"\x8b\x5a\x2b\xff"
                    # Put a 5x5 pure-white highlight inside wood
                    if 10 <= x <= 14 and 18 <= y <= 22:
                        gen_buf[off : off + 4] = b"\xff\xff\xff\xff"
                    else:
                        gen_buf[off : off + 4] = b"\x8b\x5a\x2b\xff"
                elif x < 40:
                    orig_buf[off : off + 4] = b"\xb0\xb8\xc1\xff"
                    # Put a 6x6 pure-white metallic specular highlight
                    if 28 <= x <= 33 and 16 <= y <= 21:
                        gen_buf[off : off + 4] = b"\xff\xff\xff\xff"
                    else:
                        gen_buf[off : off + 4] = b"\xb0\xb8\xc1\xff"
                else:
                    orig_buf[off : off + 4] = b"\xff\xd4\xd4\xff"
                    if 46 <= x <= 51 and 18 <= y <= 23:
                        gen_buf[off : off + 4] = b"\xff\xff\xff\xff"
                    else:
                        gen_buf[off : off + 4] = b"\xff\xd4\xd4\xff"

        orig = RgbaImage(width=w, height=h, pixels=bytes(orig_buf))
        gen = RgbaImage(width=w, height=h, pixels=bytes(gen_buf))
        mats = [
            _make_material("mat_wood", "木材", "carved oak wood", wood_mask, w, h, color="#8B5A2B"),
            _make_material("mat_metal", "金属", "polished silver metal", metal_mask, w, h, color="#B0B8C1"),
            _make_material("mat_lace", "レース", "pink floral lace", lace_mask, w, h, color="#FFD4D4"),
        ]

        out = apply_interior_material_translucency(orig, gen, mats, backdrop_rgb=(255, 255, 255))

        # Wood, metal, and all pure-white highlights inside them: 0 holes (alpha == 255) & exact RGB!
        for y in range(8, 40):
            for x in range(4, 40):
                self.assertEqual(out.get_pixel(x, y), gen.get_pixel(x, y))
                self.assertEqual(out.get_pixel(x, y)[3], 255)

        # Lace hole actually punched
        for y in range(18, 24):
            for x in range(46, 52):
                self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))

        # Transparent canvas background outside all materials remains canonical (0, 0, 0, 0)
        for y in range(h):
            for x in range(w):
                if not (8 <= y < 40 and 4 <= x < 60):
                    self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))

    def test_opaque_wood_metal_leather_skin_zero_holes_even_with_shaded_pores_and_lasso(self) -> None:
        """Adversarial negative control: wood, metal, leather, skin painted with shaded pores stay 100% solid."""
        w, h = 128, 64
        orig_buf = bytearray(w * h * 4)
        gen_buf = bytearray(w * h * 4)

        # 5 panels inside y in [6..58):
        # [4..28): wood, [28..52): metal, [52..76): leather, [76..100): skin, [100..124): shaded pink lace
        panels = [
            ("mat_wood", "Carved Wood", "carved oak wood panel", (145, 96, 52), 4, 28, 1.0),
            ("mat_metal", "Brushed Metal", "polished silver metal plate", (185, 190, 196), 28, 52, 1.0),
            ("mat_leather", "Brown Leather", "supple grained brown leather", (132, 82, 54), 52, 76, 0.8),
            ("mat_skin", "Human Skin", "warm stylized human skin", (236, 194, 174), 76, 100, 0.8),
            ("mat_lace", "Floral Lace", "pale pink floral lace mesh", (230, 190, 196), 100, 124, 0.85),
        ]
        masks: dict[str, bytes] = {}
        lace_pores: list[tuple[int, int]] = []

        for mid, _, _, base_rgb, x0, x1, _ in panels:
            masks[mid] = _make_rect_mask(w, h, x0, 6, x1, 58)
            for y in range(6, 58):
                for x in range(x0, x1):
                    off = (y * w + x) * 4
                    orig_buf[off : off + 4] = bytes((*base_rgb, 255))
                    lx, ly = (x - x0) % 12, (y - 6) % 12
                    # Deliberately paint shaded neutral pores into ALL 5 panels!
                    if 4 <= lx <= 7 and 4 <= ly <= 7:
                        gen_buf[off : off + 4] = bytes((120, 118, 120, 255))
                        if mid == "mat_lace":
                            lace_pores.append((x, y))
                    else:
                        gen_buf[off : off + 4] = bytes((*base_rgb, 255))

        orig = RgbaImage(w, h, bytes(orig_buf))
        gen = RgbaImage(w, h, bytes(gen_buf))
        mats = [
            _make_material(mid, name, prompt, masks[mid], w, h, opacity=op)
            for mid, name, prompt, _, _, _, op in panels
        ]

        # 1. Auto mode: wood, metal, leather, skin have STRICTLY 0 holes carved; lace pores ARE carved!
        out_auto = apply_interior_material_translucency(orig, gen, mats, backdrop_rgb=(255, 255, 255))
        for y in range(6, 58):
            for x in range(4, 100):
                self.assertEqual(out_auto.get_pixel(x, y), gen.get_pixel(x, y))
                self.assertEqual(out_auto.get_pixel(x, y)[3], 255)
        self.assertGreater(len(lace_pores), 40)
        for x, y in lace_pores:
            self.assertEqual(out_auto.get_pixel(x, y), (0, 0, 0, 0))

        # 2. Preserve mode: 0 alpha modification everywhere (including lace)
        out_pres = apply_interior_material_translucency(
            orig, gen, mats, backdrop_rgb=(255, 255, 255), mode_overrides="preserve"
        )
        self.assertEqual(out_pres.pixels[3::4], gen.pixels[3::4])

        # 3. Lasso invariance + exterior_refined=True on shaded-pink lace
        lasso = _make_rect_mask(w, h, 4, 6, 114, 58)  # cuts through lace [100..124) at x=114!
        gen_ext_buf = bytearray(gen.pixels)
        for x in range(100, 124):
            off = (6 * w + x) * 4
            gen_ext_buf[off + 3] = 115  # #70 exterior feathered top border
        gen_ext = RgbaImage(w, h, bytes(gen_ext_buf))

        out_lasso = apply_interior_material_translucency(
            orig,
            gen_ext,
            mats,
            backdrop_rgb=(255, 255, 255),
            region_mask_weights=lasso,
            exterior_refined=True,
        )
        # Strictly 0 changed pixels outside lasso (including x in [114..124) lace & transparent border)
        for idx, rw_v in enumerate(lasso):
            if rw_v == 0:
                o4 = idx * 4
                self.assertEqual(out_lasso.pixels[o4 : o4 + 4], orig.pixels[o4 : o4 + 4])
        # Feathered #70 top border inside lasso retains exact alpha == 115
        for x in range(100, 114):
            self.assertEqual(out_lasso.get_pixel(x, 6)[3], 115)
        # Shaded lace pores strictly inside lasso are carved cleanly
        inside_pores = [(x, y) for (x, y) in lace_pores if x < 112 and y > 8]
        self.assertGreater(len(inside_pores), 10)
        for x, y in inside_pores:
            self.assertEqual(out_lasso.get_pixel(x, y), (0, 0, 0, 0))

    def test_preserve_mode_returns_bit_for_bit_identical_alpha(self) -> None:
        orig, gen, lace_mask, _, _, _, _ = _build_lace_canvas()
        # Add some semi-transparent pixels in gen to verify exact alpha preservation
        mut = bytearray(gen.pixels)
        for x in range(10, 20):
            off = (10 * orig.width + x) * 4
            mut[off + 3] = 100 + (x - 10) * 10
        gen_semi = RgbaImage(width=orig.width, height=orig.height, pixels=bytes(mut))

        lace_mat = _make_material("mat_lace", "レース", "floral lace", lace_mask, orig.width, orig.height)

        # Global preserve override
        out_global = apply_interior_material_translucency(
            orig, gen_semi, [lace_mat], mode_overrides="preserve"
        )
        self.assertEqual(out_global.pixels[3::4], gen_semi.pixels[3::4])
        self.assertEqual(out_global.pixels, gen_semi.normalize_transparent().pixels)

        # Per-material preserve override
        out_per_mat = apply_interior_material_translucency(
            orig, gen_semi, [lace_mat], mode_overrides={"mat_lace": "preserve"}
        )
        self.assertEqual(out_per_mat.pixels[3::4], gen_semi.pixels[3::4])
        self.assertEqual(out_per_mat.pixels, gen_semi.normalize_transparent().pixels)

        # Invalid mode override raises ValueError
        with self.assertRaises(ValueError):
            apply_interior_material_translucency(orig, gen_semi, [lace_mat], mode_overrides="bogus_mode")

    def test_outside_region_mask_and_outside_material_strict_invariance(self) -> None:
        orig, gen, lace_mask, hole_coords, _, _, _ = _build_lace_canvas()
        # Also make generated differ from original outside lasso to prove strict original restoration!
        gen_mut = bytearray(gen.pixels)
        for y in range(8, 56):
            for x in range(8, 28):
                off = (y * orig.width + x) * 4
                gen_mut[off] = 123
                gen_mut[off + 1] = 45
                gen_mut[off + 2] = 67
        gen_diff = RgbaImage(width=orig.width, height=orig.height, pixels=bytes(gen_mut))

        # Lasso covers only the right half x in [32..56), with a 1px feathered seam at x == 31
        rm = bytearray(orig.width * orig.height)
        for y in range(8, 56):
            rm[y * orig.width + 31] = 128
            for x in range(32, 56):
                rm[y * orig.width + x] = 255
        region_mask = bytes(rm)

        lace_mat = _make_material("mat_lace", "lace", "pink lace", lace_mask, orig.width, orig.height)
        out = apply_interior_material_translucency(
            orig,
            gen_diff,
            [lace_mat],
            backdrop_rgb=(255, 255, 255),
            region_mask_weights=region_mask,
        )

        # 0 changed pixels where region_mask == 0 (byte-for-byte identical to original!)
        outside_changed = 0
        for idx in range(orig.width * orig.height):
            if region_mask[idx] == 0:
                off = idx * 4
                if out.pixels[off : off + 4] != orig.pixels[off : off + 4]:
                    outside_changed += 1
        self.assertEqual(outside_changed, 0)

        # Inside lasso (rw == 255), mesh holes ARE punched cleanly
        holes_inside = [(x, y) for (x, y) in hole_coords if x >= 32]
        self.assertGreater(len(holes_inside), 0)
        for x, y in holes_inside:
            self.assertEqual(out.get_pixel(x, y), (0, 0, 0, 0))

    def test_exterior_refined_true_never_double_attenuates_feathered_boundary(self) -> None:
        # Simulate Issue #70 exterior-refined tinted glass with smooth anti-aliased edge ramp
        w, h = 48, 48
        orig = RgbaImage.blank(w, h, (0, 0, 0, 0))
        gen_buf = bytearray(w * h * 4)
        mask = bytearray(w * h)

        # Glass interior at [12..36), exterior #70 AA feather rings at distance 1..3 outside
        aa_ring_alphas = {1: 200, 2: 110, 3: 45}
        true_tint = (60, 150, 235)

        feathered_low_coords: list[tuple[int, int, int]] = []
        feathered_hi_coords: list[tuple[int, int, int]] = []

        for y in range(9, 39):
            for x in range(9, 39):
                idx = y * w + x
                off = idx * 4
                mask[idx] = 255
                dx = max(0, 12 - x, x - 35)
                dy = max(0, 12 - y, y - 35)
                dist = max(dx, dy)
                if dist == 0:
                    # Solid interior (rendered over white at alpha=0.52)
                    gen_buf[off : off + 4] = bytes((154, 200, 245, 255))
                else:
                    a_ext = aa_ring_alphas[dist]
                    # Already decontaminated RGB from Issue #70!
                    gen_buf[off : off + 4] = bytes((true_tint[0], true_tint[1], true_tint[2], a_ext))
                    if a_ext < 130:
                        feathered_low_coords.append((x, y, a_ext))
                    else:
                        feathered_hi_coords.append((x, y, a_ext))

        gen = RgbaImage(width=w, height=h, pixels=bytes(gen_buf))
        glass_mat = _make_material("mat_glass", "glass", "tinted blue glass", bytes(mask), w, h)

        out = apply_interior_material_translucency(
            orig,
            gen,
            [glass_mat],
            backdrop_rgb=(255, 255, 255),
            exterior_refined=True,
        )

        # 1. Exterior AA pixels with a_in <= a_target keep EXACT #70 alpha and RGB (0 double attenuation!)
        self.assertGreater(len(feathered_low_coords), 0)
        for x, y, a_ext in feathered_low_coords:
            self.assertEqual(out.get_pixel(x, y), (true_tint[0], true_tint[1], true_tint[2], a_ext))

        # 2. Exterior AA pixels with a_in > a_target are min-capped (NOT multiplicatively crushed)
        #    and keep already-decontaminated #70 RGB (0 double decontamination!)
        interior_alpha = out.get_pixel(24, 24)[3]
        self.assertGreaterEqual(interior_alpha, 40)
        self.assertLessEqual(interior_alpha, 200)
        for x, y, a_ext in feathered_hi_coords:
            r, g, b, a = out.get_pixel(x, y)
            self.assertEqual((r, g, b), true_tint)
            # Must stay <= a_ext and strictly above naive multiplicative double-attenuation
            naive_mul = (a_ext * interior_alpha + 127) // 255
            self.assertLessEqual(a, a_ext)
            self.assertGreaterEqual(a, interior_alpha)
            self.assertGreater(a, naive_mul)

        # 3. Output alpha never exceeds generated alpha anywhere
        for i in range(w * h):
            self.assertLessEqual(out.pixels[i * 4 + 3], gen.pixels[i * 4 + 3])

        # 4. Also verify exterior_refined=True on lace_mesh preserves feathered exterior thread alpha
        orig_l, gen_l, lace_mask, hole_coords, _, _, _ = _build_lace_canvas()
        mut_l = bytearray(gen_l.pixels)
        ext_thread_coords: list[tuple[int, int, int]] = []
        for x in range(8, 56):
            off = (8 * orig_l.width + x) * 4
            mut_l[off + 3] = 115  # #70 exterior feathered top border of lace
            ext_thread_coords.append((x, 8, 115))
        gen_l_ext = RgbaImage(width=orig_l.width, height=orig_l.height, pixels=bytes(mut_l))
        lace_mat = _make_material("mat_lace", "lace", "pink floral lace", lace_mask, orig_l.width, orig_l.height)
        out_l = apply_interior_material_translucency(
            orig_l,
            gen_l_ext,
            [lace_mat],
            backdrop_rgb=(255, 255, 255),
            exterior_refined=True,
        )
        for x, y, a_ext in ext_thread_coords:
            self.assertEqual(out_l.get_pixel(x, y)[3], a_ext)
        for x, y in hole_coords:
            self.assertEqual(out_l.get_pixel(x, y), (0, 0, 0, 0))


class TestMultiBackgroundFringePngAndParity(unittest.TestCase):
    def test_fringe_helper_detects_dirty_fringe_and_non_canonical_transparent(self) -> None:
        w, h = 16, 16
        buf = bytearray(w * h * 4)
        mask = _make_rect_mask(w, h, 0, 0, w, h)
        for y in range(h):
            for x in range(w):
                off = (y * w + x) * 4
                if x < 6:
                    # Opaque red foreground
                    buf[off : off + 4] = b"\xd0\x20\x20\xff"
                elif x < 10:
                    # Bad white-contaminated semi-transparent halo!
                    buf[off : off + 4] = b"\xfc\xfc\xfc\x80"
                else:
                    # Non-canonical transparent pixel with leftover white RGB
                    buf[off : off + 4] = b"\xff\xff\xff\x00"
        dirty = RgbaImage(width=w, height=h, pixels=bytes(buf))
        rep = check_multi_background_fringe(dirty, mask, DEFAULT_FRINGE_BACKGROUNDS)
        self.assertFalse(rep["passed"])
        self.assertGreater(rep["non_canonical_transparent_pixels"], 0)
        self.assertGreater(rep["fringe_pixel_count"], 0)
        self.assertEqual(rep["fringe_ratio"], 1.0)

    def test_png_roundtrip_preserves_interior_translucency_exact(self) -> None:
        orig, gen, glass_mask, _, _, _ = _build_tinted_glass_canvas()
        glass_mat = _make_material("mat_glass", "glass", "blue tinted glass", glass_mask, orig.width, orig.height)
        out = apply_interior_material_translucency(orig, gen, [glass_mat])

        png_bytes = out.to_png_bytes()
        decoded = RgbaImage.from_png_bytes(png_bytes)
        self.assertEqual(decoded.width, out.width)
        self.assertEqual(decoded.height, out.height)
        self.assertEqual(decoded.pixels, out.pixels)

    def test_numpy_and_stdlib_exact_parity(self) -> None:
        # Build combined multi-material scene: bright-hole lace + shaded-pink lace + tinted glass + opaque metal + feathered lasso
        orig_l, gen_l, lace_mask, _, _, _, _ = _build_lace_canvas()
        orig_s, gen_s, shaded_mask, _, _, _, _ = _build_sdxl_shaded_pink_lace_canvas(
            width=orig_l.width, height=orig_l.height, add_rose_embroidery=True
        )
        _, gen_g, glass_mask, _, _, _ = _build_tinted_glass_canvas()
        w, h = orig_l.width, orig_l.height

        # Split canvas: top metal, middle-left bright-hole lace, bottom-left shaded-pink + pastel AO lace, right tinted glass
        comb_orig = bytearray(w * h * 4)
        comb_gen = bytearray(w * h * 4)
        m_lace = bytearray(w * h)
        m_shaded = bytearray(w * h)
        m_glass = bytearray(w * h)
        m_metal = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                off = idx * 4
                if y < 12 and 8 <= x < 56:
                    m_metal[idx] = 255
                    comb_orig[off : off + 4] = b"\xb0\xb8\xc1\xff"
                    comb_gen[off : off + 4] = b"\xb0\xb8\xc1\xff"
                elif x < 32 and y < 28:
                    m_lace[idx] = lace_mask[idx]
                    comb_orig[off : off + 4] = orig_l.pixels[off : off + 4]
                    comb_gen[off : off + 4] = gen_l.pixels[off : off + 4]
                elif x < 32 and y < 46:
                    m_shaded[idx] = shaded_mask[idx]
                    comb_orig[off : off + 4] = orig_s.pixels[off : off + 4]
                    comb_gen[off : off + 4] = gen_s.pixels[off : off + 4]
                elif x < 32:
                    # Pastel pink lace with tinted AO cavities + deep cavity center speck
                    m_shaded[idx] = shaded_mask[idx]
                    comb_orig[off : off + 4] = b"\xff\xd4\xd4\xff"
                    if shaded_mask[idx] > 0:
                        lx = (x - 6) % 12
                        ly = (y - 46) % 12
                        d = math.hypot(lx - 5.5, ly - 5.5)
                        if d <= 0.8:
                            comb_gen[off : off + 4] = bytes((118, 48, 52, 255))
                        elif d <= 2.2:
                            comb_gen[off : off + 4] = bytes((224, 178, 188, 255))
                        elif d <= 3.1:
                            comb_gen[off : off + 4] = bytes((238, 204, 210, 255))
                        else:
                            comb_gen[off : off + 4] = bytes((250, 229, 232, 255))
                else:
                    m_glass[idx] = glass_mask[idx]
                    comb_orig[off : off + 4] = gen_g.pixels[off : off + 4]
                    comb_gen[off : off + 4] = gen_g.pixels[off : off + 4]

        orig = RgbaImage(width=w, height=h, pixels=bytes(comb_orig))
        gen = RgbaImage(width=w, height=h, pixels=bytes(comb_gen))
        mats = [
            _make_material("mat_metal", "metal", "silver metal", bytes(m_metal), w, h),
            _make_material("mat_lace", "lace", "pink floral lace", bytes(m_lace), w, h),
            _make_material("mat_shaded_lace", "shaded lace", "delicate pink floral lace mesh", bytes(m_shaded), w, h),
            _make_material("mat_glass", "glass", "tinted blue glass", bytes(m_glass), w, h, opacity=0.55),
        ]
        rm = bytearray(w * h)
        for y in range(6, h - 6):
            rm[y * w + 6] = 128
            for x in range(7, w - 6):
                rm[y * w + x] = 255
        region_mask = bytes(rm)

        for ext_ref in (False, True):
            with mock.patch.object(ia, "_NP", None):
                out_stdlib = apply_interior_material_translucency(
                    orig,
                    gen,
                    mats,
                    backdrop_rgb=(255, 255, 255),
                    region_mask_weights=region_mask,
                    exterior_refined=ext_ref,
                )
                fringe_stdlib = check_multi_background_fringe(
                    out_stdlib, bytes(m_lace), DEFAULT_FRINGE_BACKGROUNDS
                )

            out_default = apply_interior_material_translucency(
                orig,
                gen,
                mats,
                backdrop_rgb=(255, 255, 255),
                region_mask_weights=region_mask,
                exterior_refined=ext_ref,
            )
            fringe_default = check_multi_background_fringe(
                out_default, bytes(m_lace), DEFAULT_FRINGE_BACKGROUNDS
            )

            self.assertEqual(out_default.pixels, out_stdlib.pixels)
            self.assertEqual(fringe_default, fringe_stdlib)

            if ia._NP is not None:
                # Direct NumPy path verification when NumPy is installed
                out_np = apply_interior_material_translucency(
                    orig,
                    gen,
                    mats,
                    backdrop_rgb=(255, 255, 255),
                    region_mask_weights=region_mask,
                    exterior_refined=ext_ref,
                )
                self.assertEqual(out_np.pixels, out_stdlib.pixels)

    def test_edge_cases_validation_and_soft_material_precedence(self) -> None:
        # 1. Empty materials & 1x1 tiny image
        px1 = RgbaImage(width=1, height=1, pixels=b"\xff\xd4\xd4\xff")
        self.assertEqual(apply_interior_material_translucency(px1, px1, []).pixels, px1.pixels)
        lace1 = {"id": "m1", "name": "lace", "prompt": "lace", "opacity": 1.0, "mask_weights": b"\xff"}
        glass1 = {"id": "m2", "name": "glass", "prompt": "blue glass", "opacity": 0.5, "mask_weights": b"\xff"}
        self.assertEqual(apply_interior_material_translucency(px1, px1, [lace1]).pixels, px1.pixels)
        out_g1 = apply_interior_material_translucency(px1, px1, [glass1])
        self.assertGreaterEqual(out_g1.get_pixel(0, 0)[3], 40)
        self.assertLessEqual(out_g1.get_pixel(0, 0)[3], 200)

        # 2. Empty (all-zero) mask weights leave image untouched
        w, h = 16, 16
        img = RgbaImage.blank(w, h, (255, 255, 255, 255))
        zero_mat = _make_material("m_zero", "lace", "lace", bytes(w * h), w, h)
        self.assertEqual(apply_interior_material_translucency(img, img, [zero_mat]).pixels, img.pixels)

        # 3. Soft boundary overlap: opaque wood (w=200) blocks lace (w=120) from punching holes
        wood_soft = bytes((200,)) * (w * h)
        lace_soft = bytes((120,)) * (w * h)
        mats_overlap = [
            _make_material("m_wood", "wood", "oak wood", wood_soft, w, h),
            _make_material("m_lace", "lace", "white lace", lace_soft, w, h),
        ]
        out_ov = apply_interior_material_translucency(img, img, mats_overlap, backdrop_rgb=(255, 255, 255))
        # Opaque wood dominates everywhere -> 0 holes punched!
        self.assertEqual(out_ov.pixels, img.pixels)

        # 4. Validation errors on mismatched image / mask / region_mask sizes
        wrong_img = RgbaImage.blank(8, 8, (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            apply_interior_material_translucency(img, wrong_img, [])
        with self.assertRaises(ValueError):
            apply_interior_material_translucency(img, img, [], region_mask_weights=b"\xff" * 10)
        with self.assertRaises(ValueError):
            apply_interior_material_translucency(
                img,
                img,
                [{"id": "bad", "name": "lace", "prompt": "lace", "mask_weights": b"\xff" * 10}],
            )
        with self.assertRaises(ValueError):
            check_multi_background_fringe(img, b"\xff" * 10)


if __name__ == "__main__":
    unittest.main()
