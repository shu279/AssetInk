"""Unit tests for Issue #76 small-region crop-upscale-detail engine & comparison CLI.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/server/test_crop_detail.py -v
"""

from __future__ import annotations

import array
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from experiments.compare_crop_detail import (
    apply_unrelated_stroke,
    compute_invariance_metrics,
    compute_mask_pixel_drift,
    main as compare_cli_main,
    render_crop_detail_fixture,
)
from experiments.sdxl_baseline import EXIT_OK, EXIT_VALIDATION_ERROR
from server.inference import crop_detail as cd
from server.inference.base import JobCancelledError
from server.inference.crop_detail import (
    CropDetailMaterial,
    CropRoiPlan,
    _compute_inward_feather_weights,
    composite_crop_back,
    crop_detail_backends,
    extract_upscaled_crop,
    plan_material_crop_rois,
    run_crop_detail_refinement,
)
from server.png_codec import RgbaImage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rect_mask(width: int, height: int, rects: list[tuple[int, int, int, int]], value: int = 255) -> bytes:
    buf = bytearray(width * height)
    for x0, y0, x1, y1 in rects:
        cx0 = max(0, x0)
        cy0 = max(0, y0)
        cx1 = min(width, x1)
        cy1 = min(height, y1)
        span = cx1 - cx0
        if span <= 0:
            continue
        fill = bytes([value]) * span
        for y in range(cy0, cy1):
            off = y * width + cx0
            buf[off : off + span] = fill
    return bytes(buf)


def _make_solid_rgba(
    width: int,
    height: int,
    rgba: tuple[int, int, int, int] = (90, 100, 115, 255),
) -> RgbaImage:
    return RgbaImage(width=width, height=height, pixels=bytes(rgba) * (width * height))


def _make_canvas_with_transparent_border(
    width: int,
    height: int,
    *,
    border: int = 12,
    fill_rgb: tuple[int, int, int] = (80, 95, 110),
) -> RgbaImage:
    """Create canvas with transparent border (A==0), semi-transparent 1px rim (A==128), opaque interior."""
    buf = bytearray(width * height * 4)
    for y in range(height):
        for x in range(width):
            if x < border or x >= width - border or y < border or y >= height - border:
                continue  # canonical (0, 0, 0, 0)
            on_rim = (
                x == border
                or x == width - border - 1
                or y == border
                or y == height - border - 1
            )
            a = 128 if on_rim else 255
            o = (y * width + x) * 4
            buf[o] = fill_rgb[0]
            buf[o + 1] = fill_rgb[1]
            buf[o + 2] = fill_rgb[2]
            buf[o + 3] = a
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _luma_centroid_in_box(img: RgbaImage, box: tuple[int, int, int, int]) -> tuple[float, float]:
    x0, y0, x1, y1 = box
    w = img.width
    px = img.pixels
    w_sum = 0.0
    x_sum = 0.0
    y_sum = 0.0
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            o = (row + x) * 4
            val = float(px[o] + px[o + 1] + px[o + 2])
            if val > 0.0:
                w_sum += val
                x_sum += (x + 0.5) * val
                y_sum += (y + 0.5) * val
    assert w_sum > 0.0
    return (x_sum / w_sum, y_sum / w_sum)


class _FakePilImageInstance:
    """Minimal pixel-center-aligned PIL.Image stand-in for testing PIL dispatch parity."""

    def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
        self.mode = mode
        self.size = size
        self._data = data
        self.last_resample: str | None = None

    def resize(self, new_size: tuple[int, int], resample: object = None) -> "_FakePilImageInstance":
        dst_w, dst_h = new_size
        src_w, src_h = self.size
        if self.mode == "L":
            out = cd._resample_plane_stdlib(self._data, src_w, src_h, dst_w, dst_h)
        elif self.mode == "F":
            buf = array.array("f")
            buf.frombytes(self._data)
            res = cd._resample_float_plane_stdlib(list(buf), src_w, src_h, dst_w, dst_h)
            out = array.array("f", res).tobytes()
        elif self.mode == "RGB":
            out = cd._resample_rgb_bytes(
                self._data, src_w, src_h, dst_w, dst_h, resample="stdlib", use_numpy=False
            )
        elif self.mode == "RGBA":
            out = cd._resample_rgba_image(
                RgbaImage(width=src_w, height=src_h, pixels=self._data),
                dst_w,
                dst_h,
                resample="stdlib",
                use_numpy=False,
            ).pixels
        else:
            raise ValueError(f"Unsupported fake PIL mode: {self.mode}")
        inst = _FakePilImageInstance(self.mode, new_size, out)
        inst.last_resample = str(resample)
        return inst

    def tobytes(self) -> bytes:
        return self._data


class _FakePilModule:
    """Tracks PIL calls & dispatches through exact pixel-center resampling."""

    class Resampling:
        LANCZOS = "LANCZOS"
        BICUBIC = "BICUBIC"
        BILINEAR = "BILINEAR"
        HAMMING = "HAMMING"

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[int, int]]] = []

    def frombytes(self, mode: str, size: tuple[int, int], data: bytes) -> _FakePilImageInstance:
        self.calls.append((mode, size))
        return _FakePilImageInstance(mode, size, data)


# ---------------------------------------------------------------------------
# Tests: ROI Planning
# ---------------------------------------------------------------------------


class TestPlanMaterialCropRois(unittest.TestCase):
    def test_narrow_band_qualifies_and_upscales(self) -> None:
        w, h = 512, 512
        mask = _make_rect_mask(w, h, [(128, 240, 384, 266)])  # 256x26 -> 2.54% area
        rois = plan_material_crop_rois(
            w,
            h,
            mask,
            max_area_ratio=0.20,
            context_pad_ratio=0.35,
            min_pad_px=24,
            target_crop_size=512,
            material_id="lace_narrow",
        )
        self.assertEqual(len(rois), 1)
        roi = rois[0]
        self.assertTrue(roi.qualifies)
        self.assertIsNone(roi.skip_reason)
        self.assertEqual(roi.material_id, "lace_narrow")
        self.assertEqual(roi.mask_bbox, (128, 240, 384, 266))
        self.assertGreater(roi.upscale_factor, 1.0)
        self.assertEqual(roi.upscaled_w % 8, 0)
        self.assertEqual(roi.upscaled_h % 8, 0)
        self.assertGreaterEqual(roi.crop_x0, 0)
        self.assertGreaterEqual(roi.crop_y0, 0)
        self.assertLessEqual(roi.crop_x1, w)
        self.assertLessEqual(roi.crop_y1, h)
        self.assertLessEqual(roi.crop_x0, roi.mask_bbox[0])
        self.assertLessEqual(roi.crop_y0, roi.mask_bbox[1])
        self.assertGreaterEqual(roi.crop_x1, roi.mask_bbox[2])
        self.assertGreaterEqual(roi.crop_y1, roi.mask_bbox[3])
        self.assertIsNotNone(roi.crop_mask_weights)
        self.assertEqual(len(roi.crop_mask_weights or b""), roi.crop_w * roi.crop_h)

    def test_wide_band_skipped_above_max_area_ratio(self) -> None:
        w, h = 512, 512
        # 360x180 = 64,800 px -> 24.7% > 20%
        mask = _make_rect_mask(w, h, [(76, 60, 436, 240)])
        rois = plan_material_crop_rois(w, h, mask, max_area_ratio=0.20, material_id="lace_wide")
        self.assertEqual(rois, [])

        all_rois = plan_material_crop_rois(
            w, h, mask, max_area_ratio=0.20, material_id="lace_wide", include_skipped=True
        )
        self.assertEqual(len(all_rois), 1)
        self.assertFalse(all_rois[0].qualifies)
        self.assertEqual(all_rois[0].skip_reason, "area_above_max")

    def test_min_area_ratio_filters_specks(self) -> None:
        w, h = 256, 256
        mask = _make_rect_mask(w, h, [(40, 40, 42, 42)])  # 4 px -> 0.006%
        rois = plan_material_crop_rois(w, h, mask, min_area_ratio=0.001, include_skipped=True)
        self.assertEqual(len(rois), 1)
        self.assertFalse(rois[0].qualifies)
        self.assertEqual(rois[0].skip_reason, "area_below_min")

    def test_canvas_edge_touching_regions_all_edges_and_corners(self) -> None:
        w, h = 512, 512
        cases = [
            ("left_edge", (0, 180, 28, 320)),
            ("right_edge", (484, 180, 512, 320)),
            ("top_edge", (200, 0, 320, 26)),
            ("bottom_edge", (200, 486, 320, 512)),
            ("top_left_corner", (0, 0, 32, 32)),
            ("bottom_right_corner", (480, 480, 512, 512)),
        ]
        for name, rect in cases:
            with self.subTest(edge=name):
                mask = _make_rect_mask(w, h, [rect])
                rois = plan_material_crop_rois(w, h, mask, target_crop_size=512, min_pad_px=24)
                self.assertEqual(len(rois), 1)
                roi = rois[0]
                self.assertEqual(roi.mask_bbox, rect)
                self.assertGreaterEqual(roi.crop_x0, 0)
                self.assertGreaterEqual(roi.crop_y0, 0)
                self.assertLessEqual(roi.crop_x1, w)
                self.assertLessEqual(roi.crop_y1, h)
                self.assertLessEqual(roi.crop_x0, rect[0])
                self.assertLessEqual(roi.crop_y0, rect[1])
                self.assertGreaterEqual(roi.crop_x1, rect[2])
                self.assertGreaterEqual(roi.crop_y1, rect[3])
                self.assertGreater(roi.upscale_factor, 1.5)
                self.assertEqual(roi.upscaled_w % 8, 0)
                self.assertEqual(roi.upscaled_h % 8, 0)

    def test_two_distant_separated_components_prevent_giant_bbox(self) -> None:
        w, h = 512, 512
        fit_tl = (18, 20, 52, 54)      # 34x34 = 1156 px
        fit_br = (450, 448, 490, 488)  # 40x40 = 1600 px
        mask = _make_rect_mask(w, h, [fit_tl, fit_br])
        rois = plan_material_crop_rois(
            w, h, mask, target_crop_size=512, min_pad_px=24, max_components=4
        )
        self.assertEqual(len(rois), 2)
        # Sorted largest first -> fit_br then fit_tl
        self.assertEqual(rois[0].mask_bbox, fit_br)
        self.assertEqual(rois[1].mask_bbox, fit_tl)
        for roi in rois:
            # Neither box may collapse into a giant canvas-wide crop
            self.assertLess(roi.crop_w, w // 3)
            self.assertLess(roi.crop_h, h // 3)
            self.assertGreater(roi.upscale_factor, 4.0)
            self.assertEqual(roi.upscaled_w, 512)
            self.assertEqual(roi.upscaled_h, 512)
            # Each ROI's local crop mask contains ONLY its own component pixels
            self.assertEqual(
                (roi.crop_mask_weights or b"").count(255),
                roi.mask_pixel_count,
            )

    def test_max_components_caps_active_rois(self) -> None:
        w, h = 512, 512
        rects = [
            (10 + i * 75, 20, 30 + i * 75 + (i % 3) * 4, 42)
            for i in range(6)
        ]
        mask = _make_rect_mask(w, h, rects)
        active = plan_material_crop_rois(w, h, mask, max_components=4)
        self.assertEqual(len(active), 4)

        all_rois = plan_material_crop_rois(w, h, mask, max_components=4, include_skipped=True)
        self.assertEqual(len(all_rois), 6)
        skipped = [r for r in all_rois if not r.qualifies]
        self.assertEqual(len(skipped), 2)
        self.assertTrue(all(r.skip_reason == "max_components_exceeded" for r in skipped))

    def test_region_mask_intersection_strictly_clips_plan(self) -> None:
        w, h = 512, 512
        mask = _make_rect_mask(w, h, [(20, 20, 56, 56), (430, 430, 470, 470)])
        lasso = _make_rect_mask(w, h, [(445, 420, 480, 480)])  # intersects right half of bottom-right fitting only
        rois = plan_material_crop_rois(w, h, mask, region_mask_weights=lasso)
        self.assertEqual(len(rois), 1)
        self.assertEqual(rois[0].mask_bbox, (445, 430, 470, 470))

    def test_non_multiple_of_8_canvas_and_empty_mask(self) -> None:
        w, h = 130, 114
        empty = bytes(w * h)
        self.assertEqual(plan_material_crop_rois(w, h, empty), [])

        mask = _make_rect_mask(w, h, [(10, 10, 34, 34)])
        rois = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=12)
        self.assertEqual(len(rois), 1)
        self.assertLessEqual(rois[0].crop_x1, w)
        self.assertLessEqual(rois[0].crop_y1, h)
        self.assertEqual(rois[0].upscaled_w % 8, 0)
        self.assertEqual(rois[0].upscaled_h % 8, 0)


# ---------------------------------------------------------------------------
# Tests: Coordinate Round-Trip Alignment (Zero 1px Shift)
# ---------------------------------------------------------------------------


class TestCoordinateAlignmentRoundTrip(unittest.TestCase):
    def test_zero_shift_fiducial_crosshair_and_impulses(self) -> None:
        w, h = 256, 256
        # Dark background with a crisp bright crosshair centered at (128.5, 134.5)
        buf = bytearray(w * h * 4)
        for i in range(w * h):
            buf[i * 4 + 3] = 255
        cx, cy = 128, 134
        for dx in range(-12, 13):
            o = (cy * w + (cx + dx)) * 4
            buf[o : o + 3] = bytes((255, 255, 255))
        for dy in range(-12, 13):
            o = ((cy + dy) * w + cx) * 4
            buf[o : o + 3] = bytes((255, 255, 255))

        img = RgbaImage(width=w, height=h, pixels=bytes(buf))
        mask = _make_rect_mask(w, h, [(cx - 18, cy - 18, cx + 19, cy + 19)])
        rois = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=16)
        self.assertEqual(len(rois), 1)
        roi = rois[0]
        self.assertGreater(roi.upscale_factor, 2.0)

        crop_img, crop_mask = extract_upscaled_crop(img, mask, roi)
        self.assertEqual((crop_img.width, crop_img.height), (roi.upscaled_w, roi.upscaled_h))
        self.assertEqual(len(crop_mask), roi.upscaled_w * roi.upscaled_h)

        # Round-trip identity RGB back to canvas without feathering
        out = composite_crop_back(img, crop_img, roi, feather_px=0)
        self.assertEqual((out.width, out.height), (w, h))

        in_cx, in_cy = _luma_centroid_in_box(img, (cx - 15, cy - 15, cx + 16, cy + 16))
        out_cx, out_cy = _luma_centroid_in_box(out, (cx - 15, cy - 15, cx + 16, cy + 16))
        self.assertLess(abs(out_cx - in_cx), 0.05)
        self.assertLess(abs(out_cy - in_cy), 0.05)

        # Exact peak pixel must stay at (cx, cy), not shifted by 1px!
        peak_val = out.pixels[(cy * w + cx) * 4]
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            self.assertGreaterEqual(peak_val, out.pixels[(ny * w + nx) * 4])

    def test_zero_shift_on_canvas_edge_and_odd_crop_dimensions(self) -> None:
        w, h = 117, 103
        buf = bytearray(w * h * 4)
        for i in range(w * h):
            buf[i * 4 + 3] = 255
        # Bright vertical stripe at exact x = 5..7 touching y = 0..24
        for y in range(2, 22):
            for x in range(5, 8):
                o = (y * w + x) * 4
                buf[o : o + 3] = bytes((240, 200, 160))
        img = RgbaImage(width=w, height=h, pixels=bytes(buf))
        mask = _make_rect_mask(w, h, [(0, 0, 16, 28)])
        rois = plan_material_crop_rois(w, h, mask, target_crop_size=192, min_pad_px=12)
        self.assertEqual(len(rois), 1)
        roi = rois[0]
        self.assertEqual(roi.crop_x0, 0)
        self.assertEqual(roi.crop_y0, 0)

        crop_img, _ = extract_upscaled_crop(img, mask, roi)
        out = composite_crop_back(img, crop_img, roi, feather_px=0)

        in_cx, in_cy = _luma_centroid_in_box(img, (0, 0, 16, 28))
        out_cx, out_cy = _luma_centroid_in_box(out, (0, 0, 16, 28))
        self.assertLess(abs(out_cx - in_cx), 0.05)
        self.assertLess(abs(out_cy - in_cy), 0.05)

    def test_upscaled_crop_mask_and_image_alignment_and_no_dark_halo(self) -> None:
        w, h = 128, 128
        # Bright ivory square floating on canonical transparent (0, 0, 0, 0) background
        buf = bytearray(w * h * 4)
        for y in range(44, 76):
            for x in range(44, 76):
                o = (y * w + x) * 4
                buf[o : o + 4] = bytes((240, 232, 210, 255))
        img = RgbaImage(width=w, height=h, pixels=bytes(buf))
        mask = _make_rect_mask(w, h, [(44, 44, 76, 76)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=16)[0]

        up_img, up_mask = extract_upscaled_crop(img, mask, roi)
        # Check zero dark halo: every pixel with alpha > 0 in the upscaled crop must stay bright!
        for i in range(up_img.width * up_img.height):
            o = i * 4
            a = up_img.pixels[o + 3]
            if a == 0:
                self.assertEqual(up_img.pixels[o : o + 4], b"\x00\x00\x00\x00")
            else:
                self.assertGreaterEqual(up_img.pixels[o], 230)
                self.assertGreaterEqual(up_img.pixels[o + 1], 220)
                self.assertGreaterEqual(up_img.pixels[o + 2], 200)

        # Upscaled mask centroid must align with upscaled opaque image centroid
        cx_img, cy_img = _luma_centroid_in_box(up_img, (0, 0, up_img.width, up_img.height))
        mw_sum = 0.0
        mx_sum = 0.0
        my_sum = 0.0
        for y in range(up_img.height):
            row = y * up_img.width
            for x in range(up_img.width):
                mv = float(up_mask[row + x])
                if mv > 0.0:
                    mw_sum += mv
                    mx_sum += (x + 0.5) * mv
                    my_sum += (y + 0.5) * mv
        self.assertLess(abs(mx_sum / mw_sum - cx_img), 0.1)
        self.assertLess(abs(my_sum / mw_sum - cy_img), 0.1)

    def test_low_alpha_transparent_border_upscale_and_downscale_no_quantization_darkening(self) -> None:
        """Regression test (Issue #76): Pillow 8-bit premul quantization must never darken low-alpha borders."""
        w, h = 128, 128
        # Bright ivory square with EVERY low alpha value 1..32 on canonical transparent (0, 0, 0, 0)
        ivory = (240, 232, 210)
        buf = bytearray(w * h * 4)
        for y in range(44, 76):
            for x in range(44, 76):
                o = (y * w + x) * 4
                alpha = 1 + ((x - 44) % 32)
                buf[o : o + 4] = bytes((ivory[0], ivory[1], ivory[2], alpha))
        img = RgbaImage(width=w, height=h, pixels=bytes(buf))
        mask = _make_rect_mask(w, h, [(44, 44, 76, 76)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=16)[0]

        for mode in ("auto", "bicubic", "lanczos", "bilinear", "stdlib"):
            with self.subTest(stage="upscale_low_alpha", resample=mode):
                up_img, up_mask = extract_upscaled_crop(img, mask, roi, resample=mode)
                low_alpha_seen = 0
                for i in range(up_img.width * up_img.height):
                    o = i * 4
                    a = up_img.pixels[o + 3]
                    if a == 0:
                        self.assertEqual(up_img.pixels[o : o + 4], b"\x00\x00\x00\x00")
                    else:
                        if a <= 32:
                            low_alpha_seen += 1
                        self.assertEqual(
                            (up_img.pixels[o], up_img.pixels[o + 1], up_img.pixels[o + 2]),
                            ivory,
                            f"Low-alpha quantization darkening/drift at alpha={a} ({mode})",
                        )
                self.assertGreater(low_alpha_seen, 0)
                self.assertEqual(len(up_mask), roi.upscaled_w * roi.upscaled_h)

            with self.subTest(stage="downscale_low_alpha", resample=mode):
                # Non-integer downscale of low-alpha ivory patch on transparent background
                dn_img = cd._resample_rgba_image(up_img, 63, 63, resample=mode)
                dn_low_alpha_seen = 0
                for i in range(63 * 63):
                    o = i * 4
                    a = dn_img.pixels[o + 3]
                    if a == 0:
                        self.assertEqual(dn_img.pixels[o : o + 4], b"\x00\x00\x00\x00")
                    else:
                        if a <= 32:
                            dn_low_alpha_seen += 1
                        self.assertEqual(
                            (dn_img.pixels[o], dn_img.pixels[o + 1], dn_img.pixels[o + 2]),
                            ivory,
                            f"Downscale low-alpha darkening/drift at alpha={a} ({mode})",
                        )
                self.assertGreater(dn_low_alpha_seen, 0)

            with self.subTest(stage="roundtrip_composite_transparent_rgba", resample=mode):
                # Round-trip compositing an RgbaImage with transparent border must also avoid dark halos
                out = composite_crop_back(img, up_img, roi, feather_px=0, resample=mode)
                for y in range(44, 76):
                    for x in range(44, 76):
                        o = (y * w + x) * 4
                        self.assertEqual(
                            (out.pixels[o], out.pixels[o + 1], out.pixels[o + 2]),
                            ivory,
                            f"Composite round-trip halo at ({x}, {y}) ({mode})",
                        )
                        self.assertEqual(out.pixels[o + 3], img.pixels[o + 3])

        # Multi-tone transparent silhouette: semi-transparent bright rim (alpha=14) around dark interior
        # Verifies strictly non-negative filtering prevents black (0, 0, 0) negative-lobe ringing halos.
        rim_buf = bytearray(64 * 64 * 4)
        for y in range(16, 48):
            for x in range(16, 48):
                o = (y * 64 + x) * 4
                on_rim = x in (16, 47) or y in (16, 47)
                if on_rim:
                    rim_buf[o : o + 4] = bytes((240, 232, 210, 14))
                else:
                    rim_buf[o : o + 4] = bytes((30, 35, 40, 255))
        rim_img = RgbaImage(width=64, height=64, pixels=bytes(rim_buf))
        for mode in ("auto", "bicubic", "lanczos", "bilinear", "stdlib"):
            with self.subTest(stage="multitone_rim_no_ringing_halo", resample=mode):
                up_rim = cd._resample_rgba_image(rim_img, 256, 256, resample=mode)
                dn_rim = cd._resample_rgba_image(up_rim, 63, 63, resample=mode)
                for res_img in (up_rim, dn_rim):
                    for i in range(res_img.width * res_img.height):
                        o = i * 4
                        a = res_img.pixels[o + 3]
                        if a == 0:
                            self.assertEqual(res_img.pixels[o : o + 4], b"\x00\x00\x00\x00")
                        else:
                            # Convex hull of {(240,232,210), (30,35,40)} => R in [30, 240], G in [35, 232], B in [40, 210]
                            self.assertGreaterEqual(res_img.pixels[o], 30)
                            self.assertLessEqual(res_img.pixels[o], 240)
                            self.assertGreaterEqual(res_img.pixels[o + 1], 35)
                            self.assertLessEqual(res_img.pixels[o + 1], 232)
                            self.assertGreaterEqual(res_img.pixels[o + 2], 40)
                            self.assertLessEqual(res_img.pixels[o + 2], 210)


# ---------------------------------------------------------------------------
# Tests: Composite Invariants & Feathering
# ---------------------------------------------------------------------------


class TestCompositeCropBackInvariants(unittest.TestCase):
    def test_zero_changed_pixels_outside_material_mask_across_feathers(self) -> None:
        w, h = 192, 192
        base = _make_canvas_with_transparent_border(w, h, border=16, fill_rgb=(70, 80, 95))
        mask = _make_rect_mask(w, h, [(60, 72, 128, 100)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=16)[0]
        gen_rgb = bytes((230, 175, 85)) * (roi.upscaled_w * roi.upscaled_h)

        for feather in (0, 1, 3, 5):
            with self.subTest(feather_px=feather):
                out = composite_crop_back(base, gen_rgb, roi, feather_px=feather)
                inv = compute_invariance_metrics(base, out, allowed_change_mask=mask)
                self.assertEqual(inv["outside_material_changed_pixels"], 0)
                self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
                self.assertEqual(inv["alpha_mismatched_pixels"], 0)
                self.assertGreater(inv["inside_allowed_changed_pixels"], 0)

    def test_zero_changed_pixels_outside_lasso_cutting_through_material(self) -> None:
        w, h = 192, 192
        base = _make_canvas_with_transparent_border(w, h, border=12, fill_rgb=(60, 70, 85))
        mask = _make_rect_mask(w, h, [(40, 80, 152, 108)])
        # Lasso covers ONLY the right half (x >= 96)
        lasso = _make_rect_mask(w, h, [(96, 60, 170, 130)])
        # Even if ROI was planned without lasso, composite_crop_back must strictly enforce lasso!
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=16)[0]
        gen_rgb = bytes((245, 200, 95)) * (roi.upscaled_w * roi.upscaled_h)

        out = composite_crop_back(base, gen_rgb, roi, feather_px=3, region_mask_weights=lasso)
        allowed = bytes(min(a, b) for a, b in zip(mask, lasso))
        inv = compute_invariance_metrics(
            base, out, allowed_change_mask=allowed, region_mask_weights=lasso
        )
        self.assertEqual(inv["outside_material_changed_pixels"], 0)
        self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
        self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv["alpha_mismatched_pixels"], 0)
        self.assertGreater(inv["inside_allowed_changed_pixels"], 0)

    def test_exact_straight_alpha_preservation_on_semitransparent_silhouette(self) -> None:
        w, h = 128, 128
        # Build gradient alpha 0..255 across the material mask
        buf = bytearray(w * h * 4)
        for y in range(h):
            for x in range(w):
                a = 0 if x < 24 else min(255, (x - 24) * 5)
                o = (y * w + x) * 4
                if a > 0:
                    buf[o : o + 4] = bytes((90, 95, 100, a))
        base = RgbaImage(width=w, height=h, pixels=bytes(buf))
        # Mask spans across transparent (x<24), semi-transparent (24..74), and opaque (75..88)
        mask = _make_rect_mask(w, h, [(16, 40, 88, 72)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=192, min_pad_px=12)[0]
        gen_rgb = bytes((220, 140, 60)) * (roi.upscaled_w * roi.upscaled_h)

        out = composite_crop_back(base, gen_rgb, roi, feather_px=3)
        for i in range(w * h):
            o = i * 4
            orig_a = base.pixels[o + 3]
            self.assertEqual(out.pixels[o + 3], orig_a)
            if orig_a == 0:
                self.assertEqual(out.pixels[o : o + 4], b"\x00\x00\x00\x00")

    def test_smooth_inward_feather_monotonic_and_preserves_canvas_edge(self) -> None:
        w, h = 128, 128
        base = _make_solid_rgba(w, h, (0, 0, 0, 255))
        # Region touching x == 0 on left, and touching opaque black on right (x == 32)
        mask = _make_rect_mask(w, h, [(0, 44, 32, 84)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=192, min_pad_px=16)[0]
        gen_rgb = bytes((200, 200, 200)) * (roi.upscaled_w * roi.upscaled_h)

        out_hard = composite_crop_back(base, gen_rgb, roi, feather_px=0)
        out_soft = composite_crop_back(base, gen_rgb, roi, feather_px=3)

        y_mid = 64
        # Outside right edge (x == 32): strictly 0 (unchanged black)
        self.assertEqual(out_soft.pixels[(y_mid * w + 32) * 4], 0)
        # Inward feather ramp from right edge (x = 31, 30, 29, 28 -> d = 1, 2, 3, 4)
        v_d1 = out_soft.pixels[(y_mid * w + 31) * 4]
        v_d2 = out_soft.pixels[(y_mid * w + 30) * 4]
        v_d3 = out_soft.pixels[(y_mid * w + 29) * 4]
        v_d4 = out_soft.pixels[(y_mid * w + 28) * 4]
        self.assertGreater(v_d1, 0)
        self.assertLess(v_d1, v_d2)
        self.assertLess(v_d2, v_d3)
        self.assertLess(v_d3, v_d4)
        self.assertEqual(v_d4, 200)

        # Cross-boundary jump at x=31 <-> x=32 must be strictly lower with feather_px=3 vs 0
        jump_hard = abs(out_hard.pixels[(y_mid * w + 31) * 4] - out_hard.pixels[(y_mid * w + 32) * 4])
        jump_soft = abs(out_soft.pixels[(y_mid * w + 31) * 4] - out_soft.pixels[(y_mid * w + 32) * 4])
        self.assertLess(jump_soft, jump_hard)

        # Canvas edge at x == 0 must retain 100% crisp generated value (200), no dark fade!
        self.assertEqual(out_soft.pixels[(y_mid * w + 0) * 4], 200)

    def test_zero_pad_border_seed_feathers_when_min_pad_zero(self) -> None:
        w, h = 128, 128
        base = _make_solid_rgba(w, h, (0, 0, 0, 255))
        mask = _make_rect_mask(w, h, [(40, 40, 72, 72)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=192, min_pad_px=0, context_pad_ratio=0.0)[0]
        self.assertEqual(roi.crop_bbox, (40, 40, 72, 72))
        gen_rgb = bytes((200, 200, 200)) * (roi.upscaled_w * roi.upscaled_h)

        out = composite_crop_back(base, gen_rgb, roi, feather_px=3)
        # Pixel just inside left border (x=40, y=56) must be feathered (~50) rather than hard 200
        self.assertGreater(out.pixels[(56 * w + 40) * 4], 0)
        self.assertLess(out.pixels[(56 * w + 40) * 4], 100)
        # Interior pixel (x=56, y=56) reaches full 200
        self.assertEqual(out.pixels[(56 * w + 56) * 4], 200)
        # Outside pixel (x=39, y=56) strictly unchanged
        self.assertEqual(out.pixels[(56 * w + 39) * 4], 0)

    def test_overlapping_context_pads_between_components_never_bleed(self) -> None:
        w, h = 192, 192
        base = _make_solid_rgba(w, h, (40, 50, 60, 255))
        # Two small separated fittings 16px apart so their 24px context pads overlap!
        fit_a = (40, 80, 64, 104)
        fit_b = (80, 80, 104, 104)
        mask = _make_rect_mask(w, h, [fit_a, fit_b])
        rois = plan_material_crop_rois(w, h, mask, target_crop_size=256, min_pad_px=24)
        self.assertEqual(len(rois), 2)
        # Verify their context pads actually overlap
        self.assertLess(rois[0].crop_x0, rois[1].crop_x1)
        self.assertLess(rois[1].crop_x0, rois[0].crop_x1)

        # Composite ONLY rois[0] with bright red -> rois[1] mask pixels must have 0 changed pixels!
        gen_red = bytes((250, 20, 20)) * (rois[0].upscaled_w * rois[0].upscaled_h)
        out = composite_crop_back(base, gen_red, rois[0], feather_px=3)
        other_mask = _make_rect_mask(w, h, [rois[1].mask_bbox])
        drift = compute_mask_pixel_drift(base, out, other_mask)
        self.assertEqual(drift["changed_pixels"], 0)

    def test_non_mutation_of_base_image(self) -> None:
        base = _make_solid_rgba(128, 128, (55, 65, 75, 255))
        snapshot = bytes(base.pixels)
        mask = _make_rect_mask(128, 128, [(48, 48, 72, 72)])
        roi = plan_material_crop_rois(128, 128, mask, target_crop_size=192, min_pad_px=12)[0]
        gen_rgb = bytes((200, 180, 160)) * (roi.upscaled_w * roi.upscaled_h)
        _ = composite_crop_back(base, gen_rgb, roi, feather_px=3)
        self.assertEqual(base.pixels, snapshot)


# ---------------------------------------------------------------------------
# Tests: Orchestrator, Stroke Stability & Cancellation
# ---------------------------------------------------------------------------


class TestRunCropDetailRefinement(unittest.TestCase):
    def test_orchestrator_telemetry_selective_skip_and_stroke_stability(self) -> None:
        fixture = render_crop_detail_fixture(size=128)
        base_snapshot = bytes(fixture.image.pixels)

        def _det_gen(crop_img: RgbaImage, _mask: bytes, _roi: CropRoiPlan, mat: CropDetailMaterial) -> bytes:
            # Deterministic local transform depending strictly on crop_img pixels + mat.material_id
            tag = sum(mat.material_id.encode("utf-8")) % 40
            src = crop_img.pixels
            n = crop_img.width * crop_img.height
            out = bytearray(n * 3)
            for i in range(n):
                o4 = i * 4
                o3 = i * 3
                out[o3] = min(255, src[o4] + 20 + tag)
                out[o3 + 1] = min(255, src[o4 + 1] + 15)
                out[o3 + 2] = max(0, src[o4 + 2] - 10)
            return bytes(out)

        res_before = run_crop_detail_refinement(
            fixture.image,
            fixture.detail_materials,
            _det_gen,
            target_crop_size=128,
            min_pad_px=10,
            feather_px=2,
        )
        self.assertEqual(fixture.image.pixels, base_snapshot)
        # Wide band skipped, narrow + edge + 2 fittings processed (4 ROIs!)
        self.assertEqual(res_before.rois_processed, 4)
        self.assertEqual(len(res_before.scale_factors), 4)
        self.assertTrue(all(sf > 1.0 for sf in res_before.scale_factors))
        self.assertIn("area_above_max", res_before.skipped_reasons.values())
        self.assertGreaterEqual(res_before.timing_ms, 0.0)
        self.assertIn("plan_ms", res_before.telemetry.stage_timings_ms)
        self.assertIn("composite_ms", res_before.telemetry.stage_timings_ms)

        # Replay with an unrelated stroke on bottom-left cloth -> 0 drift on all small regions!
        stroked_base = apply_unrelated_stroke(fixture.image, fixture.unrelated_stroke_box)
        res_after = run_crop_detail_refinement(
            stroked_base,
            fixture.detail_materials,
            _det_gen,
            target_crop_size=128,
            min_pad_px=10,
            feather_px=2,
        )
        for reg_name in ("narrow_band", "edge_band", "fitting_a", "fitting_b"):
            drift = compute_mask_pixel_drift(
                res_before.image, res_after.image, fixture.region_masks[reg_name]
            )
            self.assertEqual(drift["changed_pixels"], 0, f"Unexpected drift in {reg_name}")

    def test_supports_3arg_callback_and_rgba_return(self) -> None:
        base = _make_solid_rgba(128, 128, (50, 60, 70, 255))
        mask = _make_rect_mask(128, 128, [(48, 48, 72, 72)])
        mats = [{"id": "m1", "mask_weights": mask, "prompt": "brass"}]

        def _cb_3arg(crop_img: RgbaImage, _crop_mask: bytes, _roi: CropRoiPlan) -> RgbaImage:
            return RgbaImage(
                width=crop_img.width,
                height=crop_img.height,
                pixels=bytes((210, 170, 90, 255)) * (crop_img.width * crop_img.height),
            )

        res = run_crop_detail_refinement(base, mats, _cb_3arg, target_crop_size=128, min_pad_px=10)
        self.assertEqual(res.rois_processed, 1)
        inv = compute_invariance_metrics(base, res.image, allowed_change_mask=mask)
        self.assertEqual(inv["outside_material_changed_pixels"], 0)
        self.assertGreater(inv["inside_allowed_changed_pixels"], 0)

    def test_cancellation_raises_job_cancelled_error(self) -> None:
        base = _make_solid_rgba(128, 128, (50, 60, 70, 255))
        mask = _make_rect_mask(128, 128, [(16, 16, 36, 36), (84, 84, 104, 104)])
        mats = [CropDetailMaterial("m1", mask)]

        # Pre-set cancellation
        ev = threading.Event()
        ev.set()
        with self.assertRaises(JobCancelledError):
            run_crop_detail_refinement(
                base, mats, lambda c, m, r: c, target_crop_size=128, min_pad_px=8, cancel_event=ev
            )

        # Mid-loop cancellation after first ROI
        ev2 = threading.Event()
        calls = 0

        def _gen_cancel(crop_img: RgbaImage, _m: bytes, _r: CropRoiPlan) -> RgbaImage:
            nonlocal calls
            calls += 1
            ev2.set()
            return crop_img

        with self.assertRaises(JobCancelledError):
            run_crop_detail_refinement(
                base, mats, _gen_cancel, target_crop_size=128, min_pad_px=8, cancel_event=ev2
            )
        self.assertEqual(calls, 1)


# ---------------------------------------------------------------------------
# Tests: NumPy / PIL & Pure-Stdlib Fallback Parity
# ---------------------------------------------------------------------------


class TestBackendParity(unittest.TestCase):
    def test_pil_dispatch_and_stdlib_fallback_parity(self) -> None:
        w, h = 128, 128
        base = _make_canvas_with_transparent_border(w, h, border=10, fill_rgb=(95, 110, 125))
        mask = _make_rect_mask(w, h, [(36, 48, 84, 68)])
        roi = plan_material_crop_rois(w, h, mask, target_crop_size=192, min_pad_px=12)[0]

        fake_pil = _FakePilModule()
        crop_pil, mask_pil = extract_upscaled_crop(
            base, mask, roi, resample="auto", pil_module=fake_pil
        )
        crop_std, mask_std = extract_upscaled_crop(
            base, mask, roi, resample="stdlib", use_numpy=False
        )
        self.assertGreaterEqual(len(fake_pil.calls), 2)
        self.assertEqual((crop_pil.width, crop_pil.height), (crop_std.width, crop_std.height))
        self.assertEqual(crop_pil.pixels, crop_std.pixels)
        self.assertEqual(mask_pil, mask_std)

        out_pil = composite_crop_back(base, crop_pil, roi, feather_px=3, pil_module=fake_pil)
        out_std = composite_crop_back(
            base, crop_std, roi, feather_px=3, resample="stdlib", use_numpy=False
        )
        self.assertEqual(out_pil.pixels, out_std.pixels)

        # Also exercise fake_pil on a crop touching the transparent border (F-mode premultiplied path)
        edge_mask = _make_rect_mask(w, h, [(10, 10, 34, 34)])
        edge_roi = plan_material_crop_rois(w, h, edge_mask, target_crop_size=192, min_pad_px=12)[0]
        fake_pil_edge = _FakePilModule()
        edge_pil, edge_mask_pil = extract_upscaled_crop(
            base, edge_mask, edge_roi, resample="auto", pil_module=fake_pil_edge
        )
        edge_std, edge_mask_std = extract_upscaled_crop(
            base, edge_mask, edge_roi, resample="stdlib", use_numpy=False
        )
        self.assertTrue(any(mode == "F" for mode, _ in fake_pil_edge.calls))
        self.assertEqual(edge_pil.pixels, edge_std.pixels)
        self.assertEqual(edge_mask_pil, edge_mask_std)

        # Also exercise real Pillow if installed in this environment
        if crop_detail_backends()["pillow"]:
            crop_real_pil, mask_real_pil = extract_upscaled_crop(base, mask, roi, resample="bicubic")
            self.assertEqual((crop_real_pil.width, crop_real_pil.height), (roi.upscaled_w, roi.upscaled_h))
            self.assertEqual(len(mask_real_pil), roi.upscaled_w * roi.upscaled_h)
            out_real_pil = composite_crop_back(base, crop_real_pil, roi, feather_px=3, resample="lanczos")
            inv = compute_invariance_metrics(base, out_real_pil, allowed_change_mask=mask)
            self.assertEqual(inv["outside_material_changed_pixels"], 0)
            self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
            self.assertEqual(inv["alpha_mismatched_pixels"], 0)

            # Verify Pillow + NumPy (when present) and Pillow-only (with _NP patched to None) match bit-for-bit
            if crop_detail_backends()["numpy"]:
                edge_pil_np, _ = extract_upscaled_crop(
                    base, edge_mask, edge_roi, resample="auto", use_numpy=True
                )
                edge_pil_py, _ = extract_upscaled_crop(
                    base, edge_mask, edge_roi, resample="auto", use_numpy=False
                )
                self.assertEqual(edge_pil_np.pixels, edge_pil_py.pixels)

    def test_numpy_and_stdlib_parity(self) -> None:
        w, h = 128, 128
        base = _make_canvas_with_transparent_border(w, h, border=8, fill_rgb=(75, 88, 102))
        mask = _make_rect_mask(w, h, [(18, 20, 42, 44), (82, 78, 108, 104)])
        lasso = _make_rect_mask(w, h, [(76, 70, 114, 112)])

        # Always verify stdlib path works identically with _NP forced to None
        with mock.patch.object(cd, "_NP", None), mock.patch.object(cd, "_PIL_IMAGE", None):
            rois_std = plan_material_crop_rois(
                w, h, mask, region_mask_weights=lasso, target_crop_size=192, min_pad_px=12
            )
            crop_std, cmask_std = extract_upscaled_crop(base, mask, rois_std[0], region_mask_weights=lasso)
            out_std = composite_crop_back(base, crop_std, rois_std[0], feather_px=3, region_mask_weights=lasso)
            feather_std = _compute_inward_feather_weights(
                rois_std[0].crop_mask_weights or b"",
                cd._slice_rgba_crop(base, rois_std[0]).pixels[3::4],
                rois_std[0].crop_w,
                rois_std[0].crop_h,
                3,
                use_numpy=False,
            )

        # If NumPy is installed, verify exact pixel-for-pixel parity between NumPy and stdlib!
        if crop_detail_backends()["numpy"]:
            rois_np = plan_material_crop_rois(
                w, h, mask, region_mask_weights=lasso, target_crop_size=192, min_pad_px=12, use_numpy=True
            )
            self.assertEqual(len(rois_np), len(rois_std))
            self.assertEqual(rois_np[0].crop_bbox, rois_std[0].crop_bbox)
            self.assertEqual(rois_np[0].mask_bbox, rois_std[0].mask_bbox)
            self.assertEqual(rois_np[0].crop_mask_weights, rois_std[0].crop_mask_weights)

            feather_np = _compute_inward_feather_weights(
                rois_np[0].crop_mask_weights or b"",
                cd._slice_rgba_crop(base, rois_np[0]).pixels[3::4],
                rois_np[0].crop_w,
                rois_np[0].crop_h,
                3,
                use_numpy=True,
            )
            self.assertEqual(feather_np, feather_std)

            with mock.patch.object(cd, "_PIL_IMAGE", None):
                crop_np, cmask_np = extract_upscaled_crop(
                    base, mask, rois_np[0], region_mask_weights=lasso, resample="auto", use_numpy=True
                )
                out_np = composite_crop_back(
                    base, crop_np, rois_np[0], feather_px=3, region_mask_weights=lasso, resample="auto", use_numpy=True
                )
            self.assertEqual(crop_np.pixels, crop_std.pixels)
            self.assertEqual(cmask_np, cmask_std)
            self.assertEqual(out_np.pixels, out_std.pixels)
        else:
            # Verify pure-stdlib fallback ran cleanly with exact invariants even without NumPy/PIL
            self.assertEqual(len(rois_std), 1)
            self.assertGreater(len(feather_std), 0)
            inv = compute_invariance_metrics(
                base,
                out_std,
                allowed_change_mask=bytes(min(a, b) for a, b in zip(mask, lasso)),
                region_mask_weights=lasso,
            )
            self.assertEqual(inv["outside_material_changed_pixels"], 0)
            self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
            self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
            self.assertEqual(inv["alpha_mismatched_pixels"], 0)


# ---------------------------------------------------------------------------
# Tests: Comparison CLI (--dry-run)
# ---------------------------------------------------------------------------


class TestCompareCropDetailCli(unittest.TestCase):
    def test_dry_run_in_process_and_manifest_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_128"
            rc = compare_cli_main(
                [
                    "--dry-run",
                    "--size",
                    "128",
                    "--target-crop-size",
                    "128",
                    "--min-pad-px",
                    "10",
                    "--feather-px",
                    "2",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, EXIT_OK)
            manifest_path = out_dir / "manifest.json"
            summary_path = out_dir / "summary.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue((out_dir / "input_fixture.png").is_file())
            self.assertTrue((out_dir / "whole_canvas.png").is_file())
            self.assertTrue((out_dir / "crop_detail.png").is_file())
            self.assertTrue((out_dir / "crop_detail_lasso.png").is_file())
            self.assertTrue((out_dir / "contact_sheet_crop_detail.png").is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["issue"], 76)
            self.assertEqual(manifest["execution_mode"], "dry_run")
            self.assertFalse(manifest["real_gpu_verified"])
            self.assertEqual(manifest["crop_detail_telemetry"]["rois_processed"], 4)
            self.assertIn(
                "area_above_max",
                manifest["crop_detail_telemetry"]["skipped_reasons"].values(),
            )
            inv = manifest["invariants"]
            self.assertTrue(inv["all_invariants_passed"])
            self.assertEqual(inv["outside_material_changed_pixels"], 0)
            self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
            self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
            self.assertEqual(inv["alpha_mismatched_pixels"], 0)
            self.assertEqual(inv["unrelated_regions_changed_pixels"], 0)
            self.assertFalse(inv["base_image_mutated"])

            # Issue #48 wood/metal boundary check included & zero bleed into wood
            wm = manifest["wood_metal_boundary"]
            self.assertIsNotNone(wm)
            self.assertEqual(wm["wood_side_changed_pixels"], 0)
            self.assertGreaterEqual(wm["clasp_rois_processed"], 1)

    def test_dry_run_subprocess_cli(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        script = repo_root / "experiments" / "compare_crop_detail.py"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sub_run"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(script),
                    "--dry-run",
                    "--size",
                    "128",
                    "--target-crop-size",
                    "128",
                    "--min-pad-px",
                    "10",
                    "--no-wood-metal",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, EXIT_OK, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["execution_mode"], "dry_run")
            self.assertFalse(payload["real_gpu_verified"])
            self.assertTrue(payload["invariants"]["all_invariants_passed"])

    def test_validation_error_exit_code(self) -> None:
        rc = compare_cli_main(["--dry-run", "--size", "16"])
        self.assertEqual(rc, EXIT_VALIDATION_ERROR)


class TestFastpathSpeedAndEdgeCases(unittest.TestCase):
    def test_1024x1024_sparse_crop_speed_and_isolation(self) -> None:
        w, h = 1024, 1024
        buf = bytearray(w * h * 4)
        row_opaque = bytearray(w * 4)
        for x in range(16, w - 16):
            o = x * 4
            a = 128 if (x == 16 or x == w - 17) else 255
            row_opaque[o : o + 4] = bytes((90, 110, 130, a))
        row_rim = bytes((90, 110, 130, 128))
        for y in range(16, h - 16):
            if y == 16 or y == h - 17:
                for x in range(16, w - 16):
                    o = (y * w + x) * 4
                    buf[o : o + 4] = row_rim
            else:
                buf[y * w * 4 : (y + 1) * w * 4] = row_opaque
        base = RgbaImage(width=w, height=h, pixels=bytes(buf))
        base_snapshot = bytes(base.pixels)

        m_fit = _make_rect_mask(w, h, [(20, 20, 56, 56), (w - 70, h - 70, w - 20, h - 20)])
        m_band = _make_rect_mask(w, h, [(w // 4, h // 2 - 12, 3 * w // 4, h // 2 + 12)])
        m_wide = _make_rect_mask(w, h, [(40, 40, w - 40, h - 40)])
        lasso = _make_rect_mask(w, h, [(10, 10, w - 10, h - 10)])
        mats = [
            CropDetailMaterial("metal_fit", m_fit),
            CropDetailMaterial("lace_trim", m_band),
            CropDetailMaterial("wide_cloth", m_wide),
        ]

        def _gen(crop_img: RgbaImage, _mask: bytes, _roi: CropRoiPlan, _mat: CropDetailMaterial) -> bytes:
            # Deterministic RGB edit (brighten slightly) without modifying alpha
            px = crop_img.pixels
            n = crop_img.width * crop_img.height
            out = bytearray(n * 3)
            out[0::3] = bytes(min(255, v + 25) for v in px[0::4])
            out[1::3] = bytes(min(255, v + 15) for v in px[1::4])
            out[2::3] = bytes(max(0, v - 10) for v in px[2::4])
            return bytes(out)

        t0 = time.perf_counter()
        res = run_crop_detail_refinement(
            base,
            mats,
            _gen,
            region_mask_weights=lasso,
            target_crop_size=512,
            feather_px=3,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(base.pixels, base_snapshot)
        self.assertEqual(res.rois_processed, 3)
        self.assertEqual(res.skipped_reasons.get("wide_cloth#c0"), "area_above_max")
        self.assertLess(elapsed_ms, 5000.0)

        allowed = bytearray(w * h)
        for i in range(w * h):
            allowed[i] = max(m_fit[i], m_band[i]) if lasso[i] > 0 else 0
        inv = compute_invariance_metrics(
            base,
            res.image,
            allowed_change_mask=bytes(allowed),
            region_mask_weights=lasso,
        )
        self.assertEqual(inv["outside_material_changed_pixels"], 0)
        self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
        self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv["alpha_mismatched_pixels"], 0)
        self.assertGreater(inv["inside_allowed_changed_pixels"], 0)

    def test_odd_tiny_and_edge_bboxes_0px_outside_isolation(self) -> None:
        w, h = 137, 113
        base = _make_solid_rgba(w, h, (85, 100, 120, 255))
        # Tiny 1x1, odd 3x2 at top-left, odd 3x3 at bottom-right
        rects = [(0, 0, 3, 2), (67, 55, 68, 56), (134, 110, 137, 113)]
        mask = _make_rect_mask(w, h, rects)
        rois = plan_material_crop_rois(w, h, mask, target_crop_size=128, min_pad_px=8)
        self.assertEqual(len(rois), 3)

        for feather_px in (0, 1, 3):
            with self.subTest(feather_px=feather_px):
                res = run_crop_detail_refinement(
                    base,
                    [CropDetailMaterial("tiny_odd", mask)],
                    lambda c, _m, _r: RgbaImage(
                        width=c.width,
                        height=c.height,
                        pixels=bytes((220, 180, 90, 255)) * (c.width * c.height),
                    ),
                    target_crop_size=128,
                    min_pad_px=8,
                    feather_px=feather_px,
                )
                self.assertEqual((res.image.width, res.image.height), (w, h))
                inv = compute_invariance_metrics(base, res.image, allowed_change_mask=mask)
                self.assertEqual(inv["outside_material_changed_pixels"], 0)
                self.assertEqual(inv["alpha_mismatched_pixels"], 0)
                self.assertGreater(inv["inside_allowed_changed_pixels"], 0)

    def test_0lsb_numpy_stdlib_parity_on_semitransparent_and_odd_crops(self) -> None:
        w, h = 99, 87
        base = _make_canvas_with_transparent_border(w, h, border=7, fill_rgb=(210, 195, 175))
        # Soft-weight mask + lasso on odd coordinates touching semi-transparent rim
        mask = _make_rect_mask(w, h, [(7, 7, 29, 27)], value=200)
        lasso = _make_rect_mask(w, h, [(5, 5, 25, 24)], value=180)

        with mock.patch.object(cd, "_NP", None), mock.patch.object(cd, "_PIL_IMAGE", None):
            rois_std = plan_material_crop_rois(
                w, h, mask, region_mask_weights=lasso, target_crop_size=136, min_pad_px=9
            )
            self.assertEqual(len(rois_std), 1)
            crop_std, cmask_std = extract_upscaled_crop(
                base, mask, rois_std[0], region_mask_weights=lasso, resample="stdlib", use_numpy=False
            )
            out_std = composite_crop_back(
                base, crop_std, rois_std[0], feather_px=2, region_mask_weights=lasso, mask_weights=mask, resample="stdlib", use_numpy=False
            )

        if crop_detail_backends()["numpy"]:
            with mock.patch.object(cd, "_PIL_IMAGE", None):
                rois_np = plan_material_crop_rois(
                    w, h, mask, region_mask_weights=lasso, target_crop_size=136, min_pad_px=9, use_numpy=True
                )
                self.assertEqual(rois_np[0].crop_bbox, rois_std[0].crop_bbox)
                self.assertEqual(rois_np[0].crop_mask_weights, rois_std[0].crop_mask_weights)
                crop_np, cmask_np = extract_upscaled_crop(
                    base, mask, rois_np[0], region_mask_weights=lasso, resample="auto", use_numpy=True
                )
                out_np = composite_crop_back(
                    base, crop_np, rois_np[0], feather_px=2, region_mask_weights=lasso, mask_weights=mask, resample="auto", use_numpy=True
                )
            self.assertEqual(crop_np.pixels, crop_std.pixels)
            self.assertEqual(cmask_np, cmask_std)
            self.assertEqual(out_np.pixels, out_std.pixels)

    def test_unpremultiply_rgba_stdlib_zero_halo_and_zero_ghost_alpha(self) -> None:
        w, h = 48, 48
        ivory = (250, 245, 235)
        buf = bytearray(w * h * 4)
        for y in range(12, 36):
            for x in range(12, 36):
                o = (y * w + x) * 4
                # Low-alpha 1px rim (A=8), mid-alpha (A=128), opaque interior (A=255)
                if x in (12, 35) or y in (12, 35):
                    a = 8
                elif x in (13, 34) or y in (13, 34):
                    a = 128
                else:
                    a = 255
                buf[o : o + 4] = bytes((ivory[0], ivory[1], ivory[2], a))
        src = RgbaImage(width=w, height=h, pixels=bytes(buf))

        up = cd._resample_rgba_image(src, 128, 128, resample="stdlib", use_numpy=False)
        dn = cd._resample_rgba_image(up, w, h, resample="stdlib", use_numpy=False)

        for img in (up, dn):
            px = img.pixels
            for i in range(img.width * img.height):
                o = i * 4
                r, g, b, a = px[o], px[o + 1], px[o + 2], px[o + 3]
                if a == 0:
                    self.assertEqual((r, g, b), (0, 0, 0))
                else:
                    # Zero dark halo: straight RGB stays bright ivory
                    self.assertGreaterEqual(r, 235)
                    self.assertGreaterEqual(g, 230)
                    self.assertGreaterEqual(b, 220)


if __name__ == "__main__":
    unittest.main()
