"""Cross-backend parity tests: pure stdlib vs NumPy vs Pillow + NumPy.

Verifies that every AssetInk inference module and PNG codec produces bit-exact
(or <= 1 LSB where independent Pillow filter kernels apply) outputs across:
- Pure Python 3.12 stdlib (CPU dev-VM baseline)
- NumPy acceleration without Pillow
- Pillow 11.3.0+ + NumPy acceleration (Mac / A100 GPU VM runtime)

All tests run cleanly with zero skips in BOTH pure-stdlib and NumPy/Pillow
environments: boundary/invariant assertions always execute under pure stdlib,
and direct cross-backend parity comparisons execute automatically whenever
NumPy and/or Pillow are installed.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/server/test_pillow_numpy_parity.py -v
"""

from __future__ import annotations

from contextlib import contextmanager
import io
import math
from pathlib import Path
import random
import sys
from typing import Any, Iterator
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from server import png_codec as pc
from server.inference import base as base_mod
from server.inference import crop_detail as cd
from server.inference import detail_metrics as dm
from server.inference import interior_alpha as ia
from server.inference import layout_synthesis as ls
from server.inference import material_reference as mr
from server.inference import preview_accel as pa
from server.inference import regional as reg
from server.inference import silhouette as sil
from server.png_codec import (
    RgbaImage,
    decode_png_rgba,
    encode_png_rgba,
    extract_mask_weights,
    mask_weights_to_rgba_image,
)
from server.protocol import MaterialSpec, ReferenceImageSpec

HAS_NUMPY = sil._NP is not None
HAS_PILLOW = cd._PIL_IMAGE is not None


@contextmanager
def _override_backends(
    modules: tuple[Any, ...],
    *,
    disable_numpy: bool = False,
    disable_pillow: bool = False,
) -> Iterator[None]:
    """Temporarily disable `_NP` and/or `_PIL_IMAGE` on target modules and always restore."""
    saved: list[tuple[Any, Any, bool, Any, bool]] = []
    for mod in modules:
        has_np = hasattr(mod, "_NP")
        has_pil = hasattr(mod, "_PIL_IMAGE")
        saved.append(
            (
                mod,
                getattr(mod, "_NP", None),
                has_np,
                getattr(mod, "_PIL_IMAGE", None),
                has_pil,
            )
        )
        if disable_numpy and has_np:
            setattr(mod, "_NP", None)
        if disable_pillow and has_pil:
            setattr(mod, "_PIL_IMAGE", None)
    try:
        yield
    finally:
        for mod, orig_np, has_np, orig_pil, has_pil in saved:
            if has_np:
                setattr(mod, "_NP", orig_np)
            if has_pil:
                setattr(mod, "_PIL_IMAGE", orig_pil)


def _max_byte_diff(a: bytes, b: bytes) -> int:
    if len(a) != len(b):
        raise AssertionError(f"Buffer length mismatch: {len(a)} vs {len(b)}")
    if a == b:
        return 0
    return max(abs(x - y) for x, y in zip(a, b))


def _clamp_u8(val: float) -> int:
    iv = int(round(val))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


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


def _make_jagged_blob_and_refined(
    width: int,
    height: int,
    *,
    fg_rgb: tuple[int, int, int] = (205, 115, 78),
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
    translucent_left_alpha: int | None = None,
    seed: int = 101,
) -> tuple[RgbaImage, bytes, bytes]:
    """Create a jagged rough sketch with low-alpha borders, smooth refined RGB, and soft lasso."""
    rng = random.Random(seed)
    cx, cy = width * 0.5, height * 0.5
    base_r = min(width, height) * 0.26
    sk_buf = bytearray(width * height * 4)
    gen_buf = bytearray(width * height * 3)
    rm_buf = bytearray(width * height)

    br, bg, bb = backdrop_rgb
    # Slightly off-ideal rendered backdrop + subtle diffusion noise
    er = max(0, min(255, br - 4 if br > 200 else br + 3))
    eg = max(0, min(255, bg - 5 if bg > 200 else bg + 2))
    eb = max(0, min(255, bb - 6 if bb > 200 else bb + 3))

    for y in range(height):
        for x in range(width):
            idx = y * width + x
            dx = x - cx
            dy = y - cy
            dist = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
            r_jagged = base_r + 4.5 * math.sin(ang * 7.0) + 2.0 * math.cos(ang * 11.0)
            if dist < r_jagged:
                alpha = (
                    translucent_left_alpha
                    if (translucent_left_alpha is not None and x < int(cx))
                    else 255
                )
                sk_buf[idx * 4 : idx * 4 + 4] = bytes((fg_rgb[0], fg_rgb[1], fg_rgb[2], alpha))
            elif dist < r_jagged + 2.5:
                # Low-alpha 1..32 and mid-alpha fringe on jagged sketch border
                frac = (r_jagged + 2.5 - dist) / 2.5
                alpha = max(1, min(254, int(round(frac * 32.0))))
                sk_buf[idx * 4 : idx * 4 + 4] = bytes((fg_rgb[0], fg_rgb[1], fg_rgb[2], alpha))

            # Smooth refined silhouette circle (expands in troughs, contracts on spikes)
            r_smooth = base_r + 2.5
            if dist < r_smooth - 2.0:
                gen_buf[idx * 3 : idx * 3 + 3] = bytes(fg_rgb)
            elif dist < r_smooth + 1.0:
                t = (r_smooth + 1.0 - dist) / 3.0
                gen_buf[idx * 3] = _clamp_u8(fg_rgb[0] * t + er * (1.0 - t))
                gen_buf[idx * 3 + 1] = _clamp_u8(fg_rgb[1] * t + eg * (1.0 - t))
                gen_buf[idx * 3 + 2] = _clamp_u8(fg_rgb[2] * t + eb * (1.0 - t))
            else:
                gen_buf[idx * 3] = _clamp_u8(er + rng.randint(-2, 2))
                gen_buf[idx * 3 + 1] = _clamp_u8(eg + rng.randint(-2, 2))
                gen_buf[idx * 3 + 2] = _clamp_u8(eb + rng.randint(-2, 2))

            # Edge-straddling lasso with feathered border (0, 1..254, 255)
            lx0, ly0 = int(width * 0.22), int(height * 0.16)
            lx1, ly1 = int(width * 0.84), int(height * 0.80)
            if lx0 <= x < lx1 and ly0 <= y < ly1:
                if lx0 + 3 <= x < lx1 - 3 and ly0 + 3 <= y < ly1 - 3:
                    rm_buf[idx] = 255
                else:
                    rm_buf[idx] = 128

    return RgbaImage(width=width, height=height, pixels=bytes(sk_buf)), bytes(gen_buf), bytes(rm_buf)


# ---------------------------------------------------------------------------
# 1. server/inference/silhouette.py
# ---------------------------------------------------------------------------


class TestSilhouetteBackendParity(unittest.TestCase):
    def test_analyze_context_backdrop_and_shape_guide_parity(self) -> None:
        # Exercise normal, bright-white (dark slate backdrop), empty, full-bleed, and odd dims
        jagged_light, _, lasso = _make_jagged_blob_and_refined(
            77, 65, fg_rgb=(180, 90, 60), backdrop_rgb=sil.DEFAULT_LIGHT_BACKDROP_RGB
        )
        jagged_white, _, _ = _make_jagged_blob_and_refined(
            77, 65, fg_rgb=(246, 244, 240), backdrop_rgb=sil.DEFAULT_DARK_BACKDROP_RGB
        )
        empty = RgbaImage.blank(31, 29, (0, 0, 0, 0))
        full_bleed = RgbaImage.blank(31, 29, (120, 140, 160, 255))
        interior_lasso = bytes(
            255 if (32 <= x < 44 and 26 <= y < 38) else 0
            for y in range(65)
            for x in range(77)
        )
        bg_only_lasso = bytes(
            255 if (x < 6 and y < 6) else 0
            for y in range(65)
            for x in range(77)
        )

        cases = [
            (jagged_light, None, sil.DEFAULT_LIGHT_BACKDROP_RGB),
            (jagged_light, lasso, sil.DEFAULT_LIGHT_BACKDROP_RGB),
            (jagged_light, interior_lasso, sil.DEFAULT_LIGHT_BACKDROP_RGB),
            (jagged_light, bg_only_lasso, sil.DEFAULT_LIGHT_BACKDROP_RGB),
            (jagged_white, None, sil.DEFAULT_DARK_BACKDROP_RGB),
            (empty, None, sil.DEFAULT_LIGHT_BACKDROP_RGB),
            (full_bleed, None, sil.DEFAULT_LIGHT_BACKDROP_RGB),
        ]

        for img, rm, expected_bd in cases:
            ctx_act = sil.analyze_silhouette_context(img, rm)
            bd_act = sil.select_studio_backdrop_rgb(img)
            guide_act = sil.prepare_shape_guide_rgb(img, bd_act, region_mask_weights=rm)

            if img is jagged_light or img is jagged_white:
                self.assertEqual(bd_act, expected_bd)
            self.assertEqual(len(guide_act), img.width * img.height * 3)

            if HAS_NUMPY:
                with _override_backends((sil, reg, base_mod), disable_numpy=True):
                    ctx_std = sil.analyze_silhouette_context(img, rm)
                    bd_std = sil.select_studio_backdrop_rgb(img)
                    guide_std = sil.prepare_shape_guide_rgb(img, bd_std, region_mask_weights=rm)
                self.assertEqual(ctx_act, ctx_std)
                self.assertEqual(bd_act, bd_std)
                self.assertEqual(guide_act, guide_std)

    def test_extract_refined_foreground_alpha_light_dark_translucent_and_lasso_parity(self) -> None:
        scenarios = [
            ("light_opaque", (205, 115, 78), sil.DEFAULT_LIGHT_BACKDROP_RGB, None),
            ("dark_white_subject", (245, 243, 238), sil.DEFAULT_DARK_BACKDROP_RGB, None),
            ("light_mixed_translucent", (190, 95, 130), sil.DEFAULT_LIGHT_BACKDROP_RGB, 140),
            ("dark_mixed_translucent", (238, 235, 228), sil.DEFAULT_DARK_BACKDROP_RGB, 110),
        ]
        for label, fg_rgb, backdrop, trans_alpha in scenarios:
            sketch, gen_rgb, lasso = _make_jagged_blob_and_refined(
                83,
                75,
                fg_rgb=fg_rgb,
                backdrop_rgb=backdrop,
                translucent_left_alpha=trans_alpha,
                seed=303,
            )
            for rm in (None, lasso):
                out_act = sil.extract_refined_foreground_alpha(
                    sketch, gen_rgb, backdrop, region_mask_weights=rm
                )
                # Core invariants always checked (stdlib and NumPy alike)
                self.assertEqual((out_act.width, out_act.height), (83, 75))
                self.assertGreater(out_act.get_pixel(41, 37)[3], 0, label)
                self.assertEqual(out_act.get_pixel(0, 0), (0, 0, 0, 0), label)
                # Canonical (0,0,0,0) on every transparent pixel
                px = out_act.pixels
                for i in range(0, len(px), 4):
                    if px[i + 3] == 0:
                        self.assertEqual(px[i : i + 3], b"\x00\x00\x00", label)
                # Strict byte-for-byte invariance outside region_mask (rw == 0)
                if rm is not None:
                    orig_px = sketch.pixels
                    for idx, rv in enumerate(rm):
                        if rv == 0:
                            o4 = idx * 4
                            self.assertEqual(px[o4 : o4 + 4], orig_px[o4 : o4 + 4], label)

                if HAS_NUMPY:
                    with _override_backends((sil, reg, base_mod), disable_numpy=True):
                        out_std = sil.extract_refined_foreground_alpha(
                            sketch, gen_rgb, backdrop, region_mask_weights=rm
                        )
                    self.assertEqual(
                        out_act.pixels,
                        out_std.pixels,
                        f"NumPy vs stdlib mismatch in silhouette scenario={label}, lasso={rm is not None}",
                    )

    def test_bg_candidate_exact_float64_boundary_and_translucent_halo_tiebreak(self) -> None:
        # Regression 1: exact float64 boundary in _compute_bg_candidate_01 (no float32 drift)
        bg = (250, 248, 246)
        c_bg = max(bg) - min(bg)
        probe_pixels = [(238, 240, 241), (240, 235, 240), (235, 242, 233), (243, 234, 249)]
        exact_thresholds = [sil._perceptual_distance(r, g, b, *bg, c_bg) for r, g, b in probe_pixels]
        cube = bytearray()
        for r in range(230, 256):
            for g in range(230, 256):
                for b in range(230, 256):
                    cube.extend((r, g, b))
        cube_b = bytes(cube)
        for bg_low in exact_thresholds + [10.0, 18.5]:
            act = sil._compute_bg_candidate_01(cube_b, 26 * 26, 26, bg, bg_low)
            self.assertEqual(len(act), 26 * 26 * 26)
            if HAS_NUMPY:
                with _override_backends((sil,), disable_numpy=True):
                    std = sil._compute_bg_candidate_01(cube_b, 26 * 26, 26, bg, bg_low)
                self.assertEqual(act, std, f"_compute_bg_candidate_01 mismatch at bg_low={bg_low!r}")

        # Regression 2: _detect_translucent_target_opacity neighbor tie-break across 2 translucent regions
        w, h = 32, 32
        orig_a = bytearray(w * h)
        fg_ff = bytearray(w * h)
        for y in range(6, 26):
            for x in range(6, 26):
                fg_ff[y * w + x] = 255
        for y in range(10, 20):
            for x in range(8, 14):
                orig_a[y * w + x] = 90
        for y in range(8, 12):
            for x in range(14, 22):
                orig_a[y * w + x] = 180
        to_act = sil._detect_translucent_target_opacity(bytes(orig_a), w, h, bytes(fg_ff))
        self.assertIsNotNone(to_act)
        if HAS_NUMPY:
            with _override_backends((sil,), disable_numpy=True):
                to_std = sil._detect_translucent_target_opacity(bytes(orig_a), w, h, bytes(fg_ff))
            self.assertEqual(to_act, to_std)

    def test_expand_material_masks_voronoi_parity(self) -> None:
        w, h = 45, 39
        px = bytearray(w * h * 4)
        m1 = bytearray(w * h)
        m2 = bytearray(w * h)
        rm = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if 10 <= x < 32 and 9 <= y < 29:
                    px[idx * 4 : idx * 4 + 4] = bytes((120, 85, 65, 255))
                    if x < 20:
                        m1[idx] = 255 if x < 18 else 160
                    if 17 <= x < 26:
                        m2[idx] = 255 if x > 19 else 140
                if 5 <= x < 38 and 5 <= y < 34:
                    rm[idx] = 255
        im = RgbaImage(w, h, bytes(px))
        mat1 = _make_material("m1", "wood", "wood", bytes(m1), w, h)
        mat2 = _make_material("m2", "metal", "metal", bytes(m2), w, h)

        class _ReqStub:
            image = im
            region_mask_weights = bytes(rm)
            materials = (mat1, mat2)

        exp_act = sil.expand_material_masks_for_refinement(_ReqStub(), w, h, 8)
        for mid, buf in exp_act.items():
            for idx, rv in enumerate(rm):
                if rv == 0:
                    self.assertEqual(buf[idx], 0, f"Halo leaked outside lasso for {mid}")
        if HAS_NUMPY:
            with _override_backends((sil,), disable_numpy=True):
                exp_std = sil.expand_material_masks_for_refinement(_ReqStub(), w, h, 8)
            self.assertEqual(exp_act, exp_std)


# ---------------------------------------------------------------------------
# 2. server/inference/interior_alpha.py
# ---------------------------------------------------------------------------


class TestInteriorAlphaBackendParity(unittest.TestCase):
    def _build_mixed_scene(
        self,
        backdrop: tuple[int, int, int],
        *,
        seed: int = 77,
    ) -> tuple[RgbaImage, RgbaImage, list[MaterialSpec], bytes, bytes]:
        rng = random.Random(seed)
        w, h = 53, 47
        orig = bytearray(w * h * 4)
        gen = bytearray(w * h * 4)
        m_lace = bytearray(w * h)
        m_glass = bytearray(w * h)
        m_wood = bytearray(w * h)
        rm = bytearray(w * h)

        br, bg, bb = backdrop
        thread_rgb = (240, 140, 165)
        aa_rgb = ((thread_rgb[0] + br) // 2, (thread_rgb[1] + bg) // 2, (thread_rgb[2] + bb) // 2)

        for y in range(h):
            for x in range(w):
                idx = y * w + x
                o = idx * 4
                # Left region: floral lace with 4x4 openings + 1px AA rims + soft border
                if 3 <= x < 25 and 4 <= y < 42:
                    m_lace[idx] = 255 if (5 <= x < 23 and 6 <= y < 40) else 150
                    orig[o : o + 4] = bytes((*thread_rgb, 255))
                    lx, ly = (x - 3) % 10, (y - 4) % 10
                    if 3 <= lx <= 6 and 3 <= ly <= 6:
                        gen[o : o + 4] = bytes(
                            (
                                _clamp_u8(br + rng.randint(-2, 2)),
                                _clamp_u8(bg + rng.randint(-2, 2)),
                                _clamp_u8(bb + rng.randint(-2, 2)),
                                255 if x > 4 else 180,
                            )
                        )
                    elif 2 <= lx <= 7 and 2 <= ly <= 7:
                        gen[o : o + 4] = bytes((*aa_rgb, 255 if y > 5 else 190))
                    else:
                        gen[o : o + 4] = bytes((*thread_rgb, 255 if y < 40 else 130))
                # Upper-right region: tinted crystal glass with specular highlight + dark rim
                elif 24 <= x < 48 and 4 <= y < 24:
                    m_glass[idx] = 255 if (26 <= x < 46 and 6 <= y < 22) else 140
                    orig[o : o + 4] = bytes((80, 150, 225, 255))
                    if 33 <= x <= 35 and 11 <= y <= 13:
                        gen[o : o + 4] = bytes((252, 252, 253, 255))  # bright specular highlight
                    elif x == 24 or y == 4:
                        gen[o : o + 4] = bytes((18, 28, 48, 210))  # dark glass rim
                    else:
                        gen[o : o + 4] = bytes(
                            (
                                95 + (x % 7) * 5,
                                165 + (y % 5) * 4,
                                230,
                                255 if y < 22 else 115,
                            )
                        )
                # Lower-right region: opaque wood overlapping slightly at x==24
                if 24 <= x < 48 and 24 <= y < 42:
                    m_wood[idx] = 255
                    orig[o : o + 4] = bytes((140, 92, 54, 255))
                    gen[o : o + 4] = bytes((150, 98, 58, 255))

                if 5 <= x < 49 and 5 <= y < 43:
                    rm[idx] = 255 if (7 <= x < 47 and 7 <= y < 41) else 128

        mats = [
            _make_material("lace", "lace", "floral lace openwork", bytes(m_lace), w, h, opacity=1.0),
            _make_material("glass", "glass", "tinted crystal glass", bytes(m_glass), w, h, opacity=0.48),
            _make_material("wood", "wood", "oak wood grain", bytes(m_wood), w, h, opacity=1.0),
        ]
        return (
            RgbaImage(w, h, bytes(orig)),
            RgbaImage(w, h, bytes(gen)),
            mats,
            bytes(m_lace),
            bytes(rm),
        )

    def test_lace_glass_opaque_exterior_refined_and_fringe_parity(self) -> None:
        for backdrop in ((255, 255, 255), (38, 44, 56)):
            orig, gen, mats, lace_mask, lasso = self._build_mixed_scene(backdrop)
            for exterior_refined in (False, True):
                for rm in (None, lasso):
                    out_act = ia.apply_interior_material_translucency(
                        orig,
                        gen,
                        mats,
                        backdrop_rgb=backdrop,
                        region_mask_weights=rm,
                        exterior_refined=exterior_refined,
                    )
                    fringe_act = ia.check_multi_background_fringe(
                        out_act, lace_mask, backdrop_rgb=backdrop
                    )
                    fringe_full_act = ia.check_multi_background_fringe(
                        out_act, None, backdrop_rgb=backdrop
                    )

                    # Core invariants always checked (including pure stdlib)
                    self.assertGreater(fringe_act["transparent_pixels"], 0)
                    self.assertEqual(fringe_act["non_canonical_transparent_pixels"], 0)
                    self.assertEqual(fringe_act["max_transparent_bleed"], 0.0)
                    if rm is not None:
                        px = out_act.pixels
                        opx = orig.pixels
                        for idx, rv in enumerate(rm):
                            if rv == 0:
                                o4 = idx * 4
                                self.assertEqual(px[o4 : o4 + 4], opx[o4 : o4 + 4])

                    if HAS_NUMPY:
                        with _override_backends((ia,), disable_numpy=True):
                            out_std = ia.apply_interior_material_translucency(
                                orig,
                                gen,
                                mats,
                                backdrop_rgb=backdrop,
                                region_mask_weights=rm,
                                exterior_refined=exterior_refined,
                            )
                            fringe_std = ia.check_multi_background_fringe(
                                out_std, lace_mask, backdrop_rgb=backdrop
                            )
                            fringe_full_std = ia.check_multi_background_fringe(
                                out_std, None, backdrop_rgb=backdrop
                            )
                        self.assertEqual(
                            out_act.pixels,
                            out_std.pixels,
                            f"interior_alpha mismatch bg={backdrop} ext={exterior_refined} lasso={rm is not None}",
                        )
                        self.assertEqual(fringe_act, fringe_std)
                        self.assertEqual(fringe_full_act, fringe_full_std)

    def test_check_multi_background_fringe_non_canonical_edge_case_parity(self) -> None:
        # Deliberately include non-canonical (200, 100, 50, 0) + semi-transparent + opaque
        w, h = 12, 10
        buf = bytearray(w * h * 4)
        for i in range(w * h):
            o = i * 4
            if i % 4 == 0:
                buf[o : o + 4] = bytes((200, 100, 50, 0))
            elif i % 4 == 1:
                buf[o : o + 4] = bytes((250, 248, 249, 110))
            else:
                buf[o : o + 4] = bytes((80, 40, 160, 255))
        im = RgbaImage(w, h, bytes(buf))
        r_act = ia.check_multi_background_fringe(im)
        self.assertFalse(r_act["passed"])
        self.assertGreater(r_act["non_canonical_transparent_pixels"], 0)
        if HAS_NUMPY:
            with _override_backends((ia,), disable_numpy=True):
                r_std = ia.check_multi_background_fringe(im)
            self.assertEqual(r_act, r_std)


# ---------------------------------------------------------------------------
# 3. server/inference/layout_synthesis.py
# ---------------------------------------------------------------------------


class TestLayoutSynthesisBackendParity(unittest.TestCase):
    def _build_two_object_scene(self) -> tuple[RgbaImage, list[MaterialSpec], bytes, ReferenceImageSpec]:
        w, h = 97, 81  # odd dimensions
        px = bytearray(w * h * 4)
        m_bottle = bytearray(w * h)
        m_mug = bytearray(w * h)
        rm = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                o = idx * 4
                if (x - 28) ** 2 + (y - 42) ** 2 < 14 ** 2:
                    m_bottle[idx] = 255
                    # Non-uniform spatial colors inside object to exercise GxG color grid
                    px[o : o + 4] = bytes((210 + (x % 9) * 3, 60 + (y % 7) * 5, 85, 255))
                if (x - 66) ** 2 + (y - 42) ** 2 < 12 ** 2:
                    m_mug[idx] = 255
                    px[o : o + 4] = bytes((65, 145 + (x % 5) * 4, 215, 255))
                if 8 <= x < 89 and 6 <= y < 75:
                    rm[idx] = 255 if (12 <= x < 85 and 10 <= y < 71) else 128
        img = RgbaImage(w, h, bytes(px))
        mats = [
            _make_material(
                "bottle", "potion bottle", "magic red glass potion bottle", bytes(m_bottle), w, h, color="#D23C55"
            ),
            _make_material(
                "mug", "ceramic mug", "blue ceramic mug with handle", bytes(m_mug), w, h, color="#4191D7"
            ),
        ]
        # Conflicting green reference image to trigger color-conflict guidance
        ref_spec = ReferenceImageSpec(
            image=RgbaImage.blank(16, 16, (40, 220, 60, 255)),
            mode="texture",
            weight=0.75,
        )
        return img, mats, bytes(rm), ref_spec

    def test_extract_object_layouts_parity(self) -> None:
        img, mats, lasso, _ = self._build_two_object_scene()
        for rm in (None, lasso):
            layouts_act = ls.extract_object_layouts(img, mats, region_mask_weights=rm)
            self.assertEqual(len(layouts_act), 2)
            self.assertEqual([lt.material_id for lt in layouts_act], ["bottle", "mug"])
            if HAS_NUMPY:
                with _override_backends((ls, sil, reg), disable_numpy=True):
                    layouts_std = ls.extract_object_layouts(img, mats, region_mask_weights=rm)
                self.assertEqual(len(layouts_act), len(layouts_std))
                for l1, l2 in zip(layouts_act, layouts_std):
                    self.assertEqual(l1.bbox, l2.bbox)
                    self.assertEqual(l1.generation_box, l2.generation_box)
                    self.assertEqual(l1.centroid, l2.centroid)
                    self.assertEqual(l1.spread, l2.spread)
                    self.assertEqual(l1.dominant_rgb, l2.dominant_rgb)
                    self.assertEqual(l1.coarse_color_grid, l2.coarse_color_grid)
                    self.assertEqual(l1.coarse_guide_rgb, l2.coarse_guide_rgb)
                    self.assertEqual(l1.coarse_alpha_mask, l2.coarse_alpha_mask)
                    self.assertEqual(l1.crop_seed_rgba.pixels, l2.crop_seed_rgba.pixels)

    def test_blend_coarse_color_guidance_parity(self) -> None:
        rng = random.Random(86)
        w, h = 31, 25
        cur = bytes(rng.randint(0, 255) for _ in range(w * h * 3))
        gde = bytes(rng.randint(0, 255) for _ in range(w * h * 3))
        env = bytes(rng.choice([0, 31, 128, 255]) for _ in range(w * h))

        # Late step_ratio must return unchanged bytes
        late = ls.blend_coarse_color_guidance(cur, gde, w, h, step_ratio=0.95)
        self.assertEqual(late, cur)

        for allow_light in (True, False):
            for painted in (None, (235, 45, 55), (30, 195, 210)):
                for ref_dom in (None, (40, 220, 60)):
                    for use_env in (None, env):
                        pol = ls.ConflictResolutionPolicy(allow_lighting_color_variation=allow_light)
                        out_act = ls.blend_coarse_color_guidance(
                            cur,
                            gde,
                            w,
                            h,
                            step_ratio=0.12,
                            layout_envelope_mask=use_env,
                            painted_base_rgb=painted,
                            reference_dominant_rgb=ref_dom,
                            policy=pol,
                        )
                        if use_env is not None:
                            for idx, ev in enumerate(use_env):
                                if ev == 0:
                                    self.assertEqual(out_act[idx * 3 : idx * 3 + 3], cur[idx * 3 : idx * 3 + 3])
                        if HAS_NUMPY:
                            with _override_backends((ls,), disable_numpy=True):
                                out_std = ls.blend_coarse_color_guidance(
                                    cur,
                                    gde,
                                    w,
                                    h,
                                    step_ratio=0.12,
                                    layout_envelope_mask=use_env,
                                    painted_base_rgb=painted,
                                    reference_dominant_rgb=ref_dom,
                                    policy=pol,
                                )
                            self.assertEqual(out_act, out_std)

    def test_compose_object_synthesis_results_and_selective_regen_parity(self) -> None:
        img, mats, lasso, ref_spec = self._build_two_object_scene()
        comp1_act, plan1_act, _ = ls.run_layout_guided_synthesis(
            img,
            mats,
            region_mask_weights=lasso,
            per_material_references={"bottle": ref_spec},
            seed=11,
            steps=8,
        )
        # Selective regeneration touching only mug while protecting bottle
        comp2_act, _, _ = ls.run_layout_guided_synthesis(
            img,
            mats,
            region_mask_weights=lasso,
            per_material_references={"bottle": ref_spec},
            confirmed_image=comp1_act.image,
            dirty_material_ids=["mug"],
            seed=19,
            steps=8,
        )
        # Invariants: mug handle hole carved, outside lasso byte-identical
        self.assertGreater(comp1_act.carved_hole_pixel_counts["mug"], 0)
        for idx, rv in enumerate(lasso):
            if rv == 0:
                o4 = idx * 4
                self.assertEqual(comp1_act.image.pixels[o4 : o4 + 4], img.pixels[o4 : o4 + 4])
                self.assertEqual(comp2_act.image.pixels[o4 : o4 + 4], comp1_act.image.pixels[o4 : o4 + 4])

        if HAS_NUMPY:
            with _override_backends((ls, sil, reg, base_mod), disable_numpy=True):
                comp1_std, plan1_std, _ = ls.run_layout_guided_synthesis(
                    img,
                    mats,
                    region_mask_weights=lasso,
                    per_material_references={"bottle": ref_spec},
                    seed=11,
                    steps=8,
                )
                comp2_std, _, _ = ls.run_layout_guided_synthesis(
                    img,
                    mats,
                    region_mask_weights=lasso,
                    per_material_references={"bottle": ref_spec},
                    confirmed_image=comp1_std.image,
                    dirty_material_ids=["mug"],
                    seed=19,
                    steps=8,
                )
            self.assertEqual(plan1_act.fingerprints, plan1_std.fingerprints)
            self.assertEqual(comp1_act.protruding_pixel_counts, comp1_std.protruding_pixel_counts)
            self.assertEqual(comp1_act.carved_hole_pixel_counts, comp1_std.carved_hole_pixel_counts)
            self.assertEqual(comp1_act.image.pixels, comp1_std.image.pixels)
            self.assertEqual(comp2_act.image.pixels, comp2_std.image.pixels)


# ---------------------------------------------------------------------------
# 4. server/inference/regional.py
# ---------------------------------------------------------------------------


class TestRegionalBackendParity(unittest.TestCase):
    def test_feather_mask_weights_parity_all_shapes_and_radii(self) -> None:
        rng = random.Random(46)
        for w, h in ((1, 1), (1, 9), (9, 1), (5, 7), (23, 19), (64, 48)):
            weights = bytes(rng.choice([0, 0, 64, 180, 255]) for _ in range(w * h))
            for radius in (0, 1, 2, 4, 12):
                out_act = reg.feather_mask_weights(weights, w, h, radius)
                self.assertEqual(len(out_act), w * h)
                if radius == 0:
                    self.assertEqual(out_act, weights)
                if HAS_NUMPY:
                    with _override_backends((reg,), disable_numpy=True):
                        out_std = reg.feather_mask_weights(weights, w, h, radius)
                    self.assertEqual(out_act, out_std, f"feather mismatch {w}x{h} r={radius}")

    def test_composite_regional_rgb_parity(self) -> None:
        rng = random.Random(47)
        for w, h in ((7, 5), (29, 23), (48, 36)):
            fb = bytes(rng.randint(0, 255) for _ in range(w * h * 3))
            # Include sparse, overlapping, and zero-weight pixels
            passes = [
                (
                    bytes(rng.choice([0, 0, 96, 255]) for _ in range(w * h)),
                    bytes(rng.randint(0, 255) for _ in range(w * h * 3)),
                )
                for _ in range(3)
            ]
            # Also test 0-pass and 1-pass edge cases
            self.assertEqual(reg.composite_regional_rgb(w, h, [], fallback_rgb=fb), fb)
            self.assertEqual(
                reg.composite_regional_rgb(w, h, [passes[0]], fallback_rgb=fb),
                passes[0][1],
            )
            for radius in (0, 1, 3):
                out_act = reg.composite_regional_rgb(w, h, passes, fallback_rgb=fb, feather_radius=radius)
                self.assertEqual(len(out_act), w * h * 3)
                if HAS_NUMPY:
                    with _override_backends((reg,), disable_numpy=True):
                        out_std = reg.composite_regional_rgb(
                            w, h, passes, fallback_rgb=fb, feather_radius=radius
                        )
                    self.assertEqual(out_act, out_std, f"composite_regional_rgb mismatch {w}x{h} r={radius}")


# ---------------------------------------------------------------------------
# 5. server/inference/detail_metrics.py
# ---------------------------------------------------------------------------


class TestDetailMetricsBackendParity(unittest.TestCase):
    def _make_material_textures(self, size: int = 64) -> dict[str, tuple[RgbaImage, bytes]]:
        def _build(fn: Any, x0: int = 6, y0: int = 6, x1: int = size - 6, y1: int = size - 6) -> tuple[RgbaImage, bytes]:
            px = bytearray(size * size * 4)
            msk = bytearray(size * size)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    idx = y * size + x
                    msk[idx] = 255
                    r, g, b, a = fn(x, y)
                    px[idx * 4 : idx * 4 + 4] = bytes((r, g, b, a))
            return RgbaImage(size, size, bytes(px)), bytes(msk)

        floral_lace = _build(
            lambda x, y: (
                _clamp_u8(242 + 13 * math.sin(x * 1.5) * math.cos(y * 1.5)),
                _clamp_u8(202 + 34 * math.cos(x * 1.3 + y * 1.2)),
                _clamp_u8(206 + 30 * math.sin((x - y) * 1.4)),
                255,
            )
        )
        wood_grain = _build(
            lambda x, y: (
                _clamp_u8(146 + 42 * math.sin(y * 0.95)),
                _clamp_u8(98 + 28 * math.sin(y * 0.95)),
                _clamp_u8(56 + 16 * math.sin(y * 0.95)),
                255,
            )
        )
        metallic_specular = _build(
            lambda x, y: (
                (250, 252, 255, 255)
                if (x in (6, 7, 8, size - 9, size - 8, size - 7) or y in (6, 7, 8, size - 9, size - 8, size - 7))
                else (96 + (x % 4) * 3, 102 + (y % 4) * 2, 112, 255)
            )
        )
        flat_tint = _build(lambda x, y: (255, 212, 212, 255))
        thin_band = _build(
            lambda x, y: (_clamp_u8(130 + ((x * 19) % 90)), 110, 165, 255),
            x0=8,
            y0=20,
            x1=size - 8,
            y1=22,
        )
        semi_translucent = _build(
            lambda x, y: (_clamp_u8(190 + 35 * math.sin(x * 1.1)), 150, 170, 140),
            x0=10,
            y0=10,
            x1=36,
            y1=36,
        )
        return {
            "floral_lace": floral_lace,
            "wood_grain": wood_grain,
            "metallic_specular": metallic_specular,
            "flat_tint": flat_tint,
            "thin_band": thin_band,
            "semi_translucent": semi_translucent,
        }

    def test_detail_metrics_floral_wood_metal_flat_and_thin_parity(self) -> None:
        textures = self._make_material_textures(64)

        # Quantitative sanity bounds (always run, including pure stdlib)
        lace_hf = dm.compute_high_freq_texture_energy(*textures["floral_lace"])
        flat_hf = dm.compute_high_freq_texture_energy(*textures["flat_tint"])
        wood_aniso = dm.compute_directional_anisotropy(*textures["wood_grain"])
        flat_aniso = dm.compute_directional_anisotropy(*textures["flat_tint"])
        metal_hl = dm.compute_highlight_contrast(*textures["metallic_specular"])
        flat_hl = dm.compute_highlight_contrast(*textures["flat_tint"])

        self.assertGreater(lace_hf["high_freq_energy"], flat_hf["high_freq_energy"] + 0.02)
        self.assertEqual(flat_hf["high_freq_energy"], 0.0)
        self.assertGreater(wood_aniso["directional_grain_score"], 0.5)
        self.assertEqual(wood_aniso["dominant_grain_orientation"], "horizontal")
        self.assertEqual(flat_aniso["dominant_grain_orientation"], "flat")
        self.assertGreater(metal_hl["highlight_contrast_score"], flat_hl["highlight_contrast_score"] + 0.25)

        if HAS_NUMPY:
            for name, (img, msk) in textures.items():
                for fn in (
                    dm.compute_high_freq_texture_energy,
                    dm.compute_directional_anisotropy,
                    dm.compute_highlight_contrast,
                ):
                    r_np = fn(img, msk, use_numpy=True)
                    r_py = fn(img, msk, use_numpy=False)
                    self.assertEqual(r_np, r_py, f"detail_metrics mismatch in {fn.__name__} on {name}")

            sep_np = dm.compute_contrast_pair_separability(
                textures["floral_lace"][0], textures["flat_tint"][0], textures["floral_lace"][1], use_numpy=True
            )
            sep_py = dm.compute_contrast_pair_separability(
                textures["floral_lace"][0], textures["flat_tint"][0], textures["floral_lace"][1], use_numpy=False
            )
            self.assertEqual(sep_np, sep_py)

            stab_np = dm.compute_untouched_region_stability(
                textures["wood_grain"][0], textures["metallic_specular"][0], textures["wood_grain"][1], use_numpy=True
            )
            stab_py = dm.compute_untouched_region_stability(
                textures["wood_grain"][0], textures["metallic_specular"][0], textures["wood_grain"][1], use_numpy=False
            )
            self.assertEqual(stab_np, stab_py)

            rep_np = dm.evaluate_material_detail_report(
                textures["floral_lace"][0],
                {
                    "lace": textures["floral_lace"][1],
                    "wood": textures["wood_grain"][1],
                    "metal": textures["metallic_specular"][1],
                },
                contrast_control_image=textures["flat_tint"][0],
                previous_stroke_image=textures["flat_tint"][0],
                untouched_mask_weights=textures["flat_tint"][1],
                use_numpy=True,
            )
            rep_py = dm.evaluate_material_detail_report(
                textures["floral_lace"][0],
                {
                    "lace": textures["floral_lace"][1],
                    "wood": textures["wood_grain"][1],
                    "metal": textures["metallic_specular"][1],
                },
                contrast_control_image=textures["flat_tint"][0],
                previous_stroke_image=textures["flat_tint"][0],
                untouched_mask_weights=textures["flat_tint"][1],
                use_numpy=False,
            )
            self.assertEqual(rep_np["backend"], "numpy")
            self.assertEqual(rep_py["backend"], "stdlib")
            rep_np_cmp = {k: v for k, v in rep_np.items() if k != "backend"}
            rep_py_cmp = {k: v for k, v in rep_py.items() if k != "backend"}
            self.assertEqual(rep_np_cmp, rep_py_cmp)


# ---------------------------------------------------------------------------
# 6. server/inference/crop_detail.py
# ---------------------------------------------------------------------------


class TestCropDetailBackendParity(unittest.TestCase):
    def _make_low_alpha_edge_canvas(
        self,
        width: int,
        height: int,
        *,
        fg_rgb: tuple[int, int, int] = (248, 240, 232),
        garbage_transparent_rgb: bool = False,
    ) -> tuple[RgbaImage, bytes, bytes]:
        """Canvas with transparent border, low-alpha 1..32 ramp, and an odd-sized region."""
        px = bytearray(width * height * 4)
        mask = bytearray(width * height)
        lasso = bytearray(width * height)
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                o = idx * 4
                in_obj = 5 <= x < width - 5 and 4 <= y < height - 4
                if not in_obj:
                    if garbage_transparent_rgb:
                        px[o : o + 4] = bytes((255, 0, 255, 0))
                    continue
                mask[idx] = 255
                on_outer = (
                    x == 5 or x == width - 6 or y == 4 or y == height - 5
                )
                on_mid = (
                    x == 6 or x == width - 7 or y == 5 or y == height - 6
                )
                if on_outer:
                    alpha = 1 + ((x * 7 + y * 13) % 32)  # strictly 1..32
                elif on_mid:
                    alpha = 64 + ((x * 5 + y * 11) % 128)
                else:
                    alpha = 255
                px[o : o + 4] = bytes((*fg_rgb, alpha))
                if x < width - 7:
                    lasso[idx] = 255
        return RgbaImage(width=width, height=height, pixels=bytes(px)), bytes(mask), bytes(lasso)

    def test_extract_and_composite_low_alpha_1_to_32_and_odd_dims_parity(self) -> None:
        fg_rgb = (248, 240, 232)
        for cw, ch in ((17, 13), (37, 41), (51, 33)):
            canvas, mask, lasso = self._make_low_alpha_edge_canvas(
                cw, ch, fg_rgb=fg_rgb, garbage_transparent_rgb=True
            )
            roi = cd.CropRoiPlan(
                material_id="lace_edge",
                component_index=0,
                canvas_width=cw,
                canvas_height=ch,
                mask_bbox=(5, 4, cw - 5, ch - 4),
                mask_pixel_count=sum(1 for v in mask if v > 0),
                area_ratio=0.15,
                crop_x0=2,
                crop_y0=1,
                crop_x1=cw - 1,
                crop_y1=ch - 2,
                upscaled_w=64,
                upscaled_h=64,
                upscale_factor=2.0,
            )

            # 1. Pure stdlib baseline (always runs)
            up_std, m_std = cd.extract_upscaled_crop(
                canvas, mask, roi, region_mask_weights=lasso, resample="stdlib", use_numpy=False
            )
            back_std = cd.composite_crop_back(
                canvas,
                up_std,
                roi,
                feather_px=3,
                region_mask_weights=lasso,
                mask_weights=mask,
                resample="stdlib",
                use_numpy=False,
            )

            def _assert_no_dark_halo_or_garbage(im: RgbaImage, label: str) -> None:
                px = im.pixels
                for i in range(0, len(px), 4):
                    r, g, b, a = px[i], px[i + 1], px[i + 2], px[i + 3]
                    if a == 0:
                        self.assertEqual((r, g, b), (0, 0, 0), f"Non-canonical A==0 in {label}")
                    else:
                        self.assertLessEqual(abs(r - fg_rgb[0]), 1, f"R halo in {label}: {(r,g,b,a)}")
                        self.assertLessEqual(abs(g - fg_rgb[1]), 1, f"G halo in {label}: {(r,g,b,a)}")
                        self.assertLessEqual(abs(b - fg_rgb[2]), 1, f"B halo in {label}: {(r,g,b,a)}")

            _assert_no_dark_halo_or_garbage(up_std, f"stdlib {cw}x{ch}")
            # Outside lasso/mask invariance on composite_crop_back
            for idx in range(cw * ch):
                if mask[idx] == 0 or lasso[idx] == 0:
                    o4 = idx * 4
                    self.assertEqual(back_std.pixels[o4 : o4 + 4], canvas.pixels[o4 : o4 + 4])

            # 2. NumPy-only vs pure stdlib parity (when NumPy installed)
            if HAS_NUMPY:
                with _override_backends((cd,), disable_pillow=True):
                    up_np, m_np = cd.extract_upscaled_crop(
                        canvas, mask, roi, region_mask_weights=lasso, resample="auto", use_numpy=True
                    )
                    back_np = cd.composite_crop_back(
                        canvas,
                        up_np,
                        roi,
                        feather_px=3,
                        region_mask_weights=lasso,
                        mask_weights=mask,
                        resample="auto",
                        use_numpy=True,
                    )
                _assert_no_dark_halo_or_garbage(up_np, f"numpy {cw}x{ch}")
                self.assertLessEqual(_max_byte_diff(up_np.pixels, up_std.pixels), 1)
                self.assertLessEqual(_max_byte_diff(m_np, m_std), 1)
                self.assertLessEqual(_max_byte_diff(back_np.pixels, back_std.pixels), 1)

            # 3. Pillow+NumPy & Pillow+stdlib vs stdlib (when Pillow installed)
            if HAS_PILLOW:
                up_pil_std, m_pil_std = cd.extract_upscaled_crop(
                    canvas, mask, roi, region_mask_weights=lasso, resample="auto", use_numpy=False
                )
                back_pil_std = cd.composite_crop_back(
                    canvas,
                    up_pil_std,
                    roi,
                    feather_px=3,
                    region_mask_weights=lasso,
                    mask_weights=mask,
                    resample="auto",
                    use_numpy=False,
                )
                _assert_no_dark_halo_or_garbage(up_pil_std, f"pillow+stdlib {cw}x{ch}")
                self.assertLessEqual(_max_byte_diff(back_pil_std.pixels, back_std.pixels), 1)

                if HAS_NUMPY:
                    up_pil_np, m_pil_np = cd.extract_upscaled_crop(
                        canvas, mask, roi, region_mask_weights=lasso, resample="auto", use_numpy=True
                    )
                    back_pil_np = cd.composite_crop_back(
                        canvas,
                        up_pil_np,
                        roi,
                        feather_px=3,
                        region_mask_weights=lasso,
                        mask_weights=mask,
                        resample="auto",
                        use_numpy=True,
                    )
                    _assert_no_dark_halo_or_garbage(up_pil_np, f"pillow+numpy {cw}x{ch}")
                    self.assertLessEqual(_max_byte_diff(up_pil_np.pixels, up_pil_std.pixels), 1)
                    self.assertEqual(m_pil_np, m_pil_std)
                    self.assertLessEqual(_max_byte_diff(back_pil_np.pixels, back_pil_std.pixels), 1)
                    self.assertLessEqual(_max_byte_diff(back_pil_np.pixels, back_std.pixels), 1)

    def test_crop_detail_1d_mixed_scale_and_inward_feather_parity(self) -> None:
        # Degenerate 1x5, 5x1, and mixed upscale/downscale (25x19 -> 17x33)
        fg = (242, 236, 224)
        for sw, sh, dw, dh in ((1, 5, 3, 9), (5, 1, 9, 3), (25, 19, 17, 33)):
            px = bytearray(sw * sh * 4)
            for i in range(sw * sh):
                if i % 3 == 0:
                    px[i * 4 : i * 4 + 4] = bytes((255, 0, 255, 0))
                else:
                    px[i * 4 : i * 4 + 4] = bytes((*fg, 1 + (i % 32)))
            im = RgbaImage(sw, sh, bytes(px))
            res_std = cd._resample_rgba_image(im, dw, dh, resample="stdlib", use_numpy=False)
            for i in range(0, len(res_std.pixels), 4):
                if res_std.pixels[i + 3] == 0:
                    self.assertEqual(res_std.pixels[i : i + 3], b"\x00\x00\x00")
                else:
                    self.assertLessEqual(abs(res_std.pixels[i] - fg[0]), 1)
            if HAS_NUMPY:
                with _override_backends((cd,), disable_pillow=True):
                    res_np = cd._resample_rgba_image(im, dw, dh, resample="auto", use_numpy=True)
                self.assertLessEqual(_max_byte_diff(res_np.pixels, res_std.pixels), 1)
            if HAS_PILLOW:
                res_pil = cd._resample_rgba_image(im, dw, dh, resample="auto", use_numpy=HAS_NUMPY)
                for i in range(0, len(res_pil.pixels), 4):
                    if res_pil.pixels[i + 3] == 0:
                        self.assertEqual(res_pil.pixels[i : i + 3], b"\x00\x00\x00")
                    else:
                        self.assertLessEqual(abs(res_pil.pixels[i] - fg[0]), 1)

        # ROI planning & inward feathering bit-exact NumPy vs stdlib parity
        w, h = 65, 53
        mask = bytearray(w * h)
        rm = bytearray(w * h)
        px = bytearray(w * h * 4)
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if 10 <= x < 24 and 10 <= y < 22:
                    mask[idx] = 255 if 12 <= x < 22 else 128
                if 38 <= x < 54 and 28 <= y < 42:
                    mask[idx] = 255
                if 4 <= x < 60 and 4 <= y < 48:
                    px[idx * 4 : idx * 4 + 4] = bytes((175, 135, 115, 255 if x > 10 else 128))
                    rm[idx] = 255 if x < 50 else 0
        im_c = RgbaImage(w, h, bytes(px))
        rois_std = cd.plan_material_crop_rois(
            w, h, bytes(mask), region_mask_weights=bytes(rm), alpha_pixels=im_c.pixels, min_pad_px=0, target_crop_size=128, use_numpy=False
        )
        self.assertGreaterEqual(len(rois_std), 1)
        if HAS_NUMPY:
            rois_np = cd.plan_material_crop_rois(
                w, h, bytes(mask), region_mask_weights=bytes(rm), alpha_pixels=im_c.pixels, min_pad_px=0, target_crop_size=128, use_numpy=True
            )
            self.assertEqual(rois_np, rois_std)
            rng = random.Random(76)
            for roi in rois_std:
                gen_rgb = bytes(rng.randint(0, 255) for _ in range(roi.upscaled_w * roi.upscaled_h * 3))
                with _override_backends((cd,), disable_pillow=True):
                    b_np = cd.composite_crop_back(
                        im_c, gen_rgb, roi, feather_px=3, region_mask_weights=bytes(rm), mask_weights=bytes(mask), resample="auto", use_numpy=True
                    )
                b_std = cd.composite_crop_back(
                    im_c, gen_rgb, roi, feather_px=3, region_mask_weights=bytes(rm), mask_weights=bytes(mask), resample="stdlib", use_numpy=False
                )
                self.assertLessEqual(_max_byte_diff(b_np.pixels, b_std.pixels), 1)


# ---------------------------------------------------------------------------
# 7. Supporting codec & helper parity (png_codec, material_reference, preview_accel)
# ---------------------------------------------------------------------------


class TestSupportingCodecAndHelperParity(unittest.TestCase):
    def test_png_codec_roundtrip_and_masks_parity(self) -> None:
        rng = random.Random(999)
        w, h = 23, 19
        raw = bytes(
            (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), rng.choice([0, 1, 17, 128, 254, 255]))[c]
            for _ in range(w * h)
            for c in range(4)
        )
        im = RgbaImage(w, h, raw)
        png_act = encode_png_rgba(im)
        dec_act = decode_png_rgba(png_act)
        self.assertEqual(dec_act.pixels, raw)

        norm_act = im.normalize_transparent()
        mw_act = extract_mask_weights(im)
        mrgba_act = mask_weights_to_rgba_image(w, h, mw_act)

        if HAS_NUMPY or HAS_PILLOW:
            with _override_backends((pc,), disable_numpy=True, disable_pillow=True):
                png_std = encode_png_rgba(im)
                dec_std_from_act = decode_png_rgba(png_act)
                dec_std_from_std = decode_png_rgba(png_std)
                norm_std = im.normalize_transparent()
                mw_std = extract_mask_weights(im)
                mrgba_std = mask_weights_to_rgba_image(w, h, mw_std)
            self.assertEqual(dec_std_from_act.pixels, raw)
            self.assertEqual(dec_std_from_std.pixels, raw)
            self.assertEqual(decode_png_rgba(png_std).pixels, raw)
            self.assertEqual(norm_act.pixels, norm_std.pixels)
            self.assertEqual(mw_act, mw_std)
            self.assertEqual(mrgba_act.pixels, mrgba_std.pixels)

        # Cross-check all Pillow-generated PNG color types (RGBA, RGB, LA, L, P)
        if HAS_PILLOW:
            pil_mod = pc._PIL_IMAGE
            assert pil_mod is not None
            base_pil = pil_mod.frombytes("RGBA", (w, h), raw)
            for pil_mode in ("RGBA", "RGB", "LA", "L", "P"):
                conv = base_pil if pil_mode == "RGBA" else base_pil.convert(pil_mode)
                buf = io.BytesIO()
                conv.save(buf, format="PNG")
                png_b = buf.getvalue()
                d_pil = decode_png_rgba(png_b)
                with _override_backends((pc,), disable_numpy=True, disable_pillow=True):
                    d_std = decode_png_rgba(png_b)
                self.assertEqual(d_pil.pixels, d_std.pixels, f"PNG decode mismatch on mode={pil_mode}")

    def test_material_reference_and_preview_accel_parity(self) -> None:
        rng = random.Random(79)
        w, h = 31, 29
        im = RgbaImage(w, h, bytes(rng.randint(0, 255) for _ in range(w * h * 4)))
        avg_act = mr.compute_average_opaque_rgb(im)
        if HAS_NUMPY:
            with _override_backends((mr,), disable_numpy=True):
                avg_std = mr.compute_average_opaque_rgb(im)
            self.assertEqual(avg_act, avg_std)

        # PreviewResolutionAdapter: solid-color invariance and exact dimension parity
        solid_rgb = bytes((123, 45, 201)) * (97 * 73)
        ad_default = pa.PreviewResolutionAdapter(max_side=64)
        ad_stdlib = pa.PreviewResolutionAdapter(max_side=64, force_stdlib_fallback=True)
        d_def = ad_default.downscale_for_preview(solid_rgb, 97, 73)
        d_std = ad_stdlib.downscale_for_preview(solid_rgb, 97, 73)
        self.assertEqual((d_def.width, d_def.height), (d_std.width, d_std.height))
        self.assertEqual(d_def.rgb_bytes, d_std.rgb_bytes)
        u_def = ad_default.upscale_to_original(d_def.rgb_bytes, d_def.width, d_def.height, 97, 73)
        u_std = ad_stdlib.upscale_to_original(d_std.rgb_bytes, d_std.width, d_std.height, 97, 73)
        self.assertEqual(u_def.rgb_bytes, solid_rgb)
        self.assertEqual(u_std.rgb_bytes, solid_rgb)


if __name__ == "__main__":
    unittest.main()
