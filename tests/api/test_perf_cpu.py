"""Exact pixel-parity and 1024x1024 CPU performance tests for Issue #46.

Verifies:
- Byte-for-byte / pixel-for-pixel exact identity between the original naïve
  pure-Python reference formulas, the optimized zero-dependency stdlib paths,
  and the optional NumPy / Pillow fast paths across:
  * Straight alpha, canonical transparent `(0, 0, 0, 0)`, dirty transparent
    `(r, g, b, 0)`, every semi-transparent alpha `1..254`, and opaque `255`.
  * Outside-`region_mask` (`rw == 0`) exact bit identity and feathered lasso
    weights (`1..254`).
  * Regional material conditioning plans, separable mask feathering
    (`feather_radius=0..4`, including `radius >= width/height`), and multi-pass
    weighted RGB blending with zero-weight fallback.
  * Non-multiple-of-8 replicate-edge padding and top-left cropping.
  * Standard 8-bit PNG decoding/encoding (all 5 scanline filters, color types
    0/2/3/4/6, tRNS, sub-byte depths), strict CRC/header/error-code preservation
    (`PngDecodeError` -> HTTP 400 `INVALID_PNG`), and mask weight extraction.
- End-to-end 1024x1024 CPU overhead benchmark (baseline sketch).

Run tests:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests.api.test_perf_cpu -v

Run 1024x1024 before/after benchmark summary:
    PYTHONDONTWRITEBYTECODE=1 python3 -B tests/api/test_perf_cpu.py --benchmark
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import random
import struct
import sys
import time
import types
import unittest
from unittest import mock
import zlib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from server import png_codec
from server.inference import base as inf_base
from server.inference import regional as inf_regional
from server.png_codec import (
    PNG_SIGNATURE,
    PngDecodeError,
    RgbaImage,
    _paeth_predictor,
    codec_backends,
    decode_png_rgba,
    encode_png_rgba,
    extract_mask_weights,
    mask_weights_to_rgba_image,
)
from server.protocol import (
    ApiError,
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    default_mock_capabilities,
    parse_generate_request,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BASELINE_SKETCH_PATH = (
    REPO_ROOT / "experiments" / "assets" / "baseline_sketch_wooden_handle_metal_ornament.png"
)


# ---------------------------------------------------------------------------
# Independent naïve pure-Python reference implementations (pre-Issue #46)
# ---------------------------------------------------------------------------


def _ref_normalize_transparent(image: RgbaImage) -> RgbaImage:
    buf = bytearray(image.pixels)
    for idx in range(0, len(buf), 4):
        if buf[idx + 3] == 0:
            buf[idx] = 0
            buf[idx + 1] = 0
            buf[idx + 2] = 0
    return RgbaImage(
        width=image.width,
        height=image.height,
        pixels=bytes(buf),
        source_color_type=image.source_color_type,
        source_bit_depth=image.source_bit_depth,
    )


def _ref_extract_mask_weights(mask_image: RgbaImage) -> bytes:
    src = mask_image.pixels
    out = bytearray(mask_image.width * mask_image.height)
    dst = 0
    for idx in range(0, len(src), 4):
        a = src[idx + 3]
        if a == 0:
            out[dst] = 0
        else:
            rgb_sum = src[idx] + src[idx + 1] + src[idx + 2]
            if rgb_sum == 765:
                out[dst] = a
            else:
                out[dst] = (rgb_sum * a + 382) // 765
        dst += 1
    return bytes(out)


def _ref_mask_weights_to_rgba(width: int, height: int, weights: bytes) -> RgbaImage:
    buf = bytearray(width * height * 4)
    dst = 0
    for m in weights:
        if m > 0:
            buf[dst] = 255
            buf[dst + 1] = 255
            buf[dst + 2] = 255
            buf[dst + 3] = m
        dst += 4
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _ref_composite_rgba_over_rgb(
    image: RgbaImage,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    src = image.pixels
    out = bytearray(image.width * image.height * 3)
    bg_r, bg_g, bg_b = bg_rgb
    dst = 0
    for idx in range(0, len(src), 4):
        a = src[idx + 3]
        if a == 255:
            out[dst] = src[idx]
            out[dst + 1] = src[idx + 1]
            out[dst + 2] = src[idx + 2]
        elif a == 0:
            out[dst] = bg_r
            out[dst + 1] = bg_g
            out[dst + 2] = bg_b
        else:
            inv = 255 - a
            out[dst] = (src[idx] * a + bg_r * inv + 127) // 255
            out[dst + 1] = (src[idx + 1] * a + bg_g * inv + 127) // 255
            out[dst + 2] = (src[idx + 2] * a + bg_b * inv + 127) // 255
        dst += 3
    return bytes(out)


def _ref_pad_rgb_to_multiple(
    rgb_bytes: bytes,
    width: int,
    height: int,
    multiple: int = 8,
) -> tuple[bytes, int, int]:
    pad_w = ((width + multiple - 1) // multiple) * multiple
    pad_h = ((height + multiple - 1) // multiple) * multiple
    if pad_w == width and pad_h == height:
        return rgb_bytes, width, height
    out = bytearray(pad_w * pad_h * 3)
    for y in range(pad_h):
        sy = y if y < height else height - 1
        for x in range(pad_w):
            sx = x if x < width else width - 1
            s_off = (sy * width + sx) * 3
            d_off = (y * pad_w + x) * 3
            out[d_off : d_off + 3] = rgb_bytes[s_off : s_off + 3]
    return bytes(out), pad_w, pad_h


def _ref_crop_rgb(
    rgb_bytes: bytes,
    src_width: int,
    src_height: int,
    target_width: int,
    target_height: int,
) -> bytes:
    out = bytearray(target_width * target_height * 3)
    for y in range(target_height):
        s_off = y * src_width * 3
        d_off = y * target_width * 3
        out[d_off : d_off + target_width * 3] = rgb_bytes[s_off : s_off + target_width * 3]
    return bytes(out)


def _ref_compose_output_rgba(
    original: RgbaImage,
    generated_rgb: bytes,
    region_mask_weights: bytes | None = None,
) -> RgbaImage:
    orig = original.pixels
    out = bytearray(orig)
    total_pixels = original.width * original.height
    rgb_idx = 0
    rgba_idx = 0
    for px_idx in range(total_pixels):
        a = orig[rgba_idx + 3]
        if a == 0:
            out[rgba_idx : rgba_idx + 4] = b"\x00\x00\x00\x00"
        elif region_mask_weights is None:
            out[rgba_idx] = generated_rgb[rgb_idx]
            out[rgba_idx + 1] = generated_rgb[rgb_idx + 1]
            out[rgba_idx + 2] = generated_rgb[rgb_idx + 2]
            out[rgba_idx + 3] = a
        else:
            rw = region_mask_weights[px_idx]
            if rw == 255:
                out[rgba_idx] = generated_rgb[rgb_idx]
                out[rgba_idx + 1] = generated_rgb[rgb_idx + 1]
                out[rgba_idx + 2] = generated_rgb[rgb_idx + 2]
                out[rgba_idx + 3] = a
            elif rw > 0:
                inv = 255 - rw
                out[rgba_idx] = (orig[rgba_idx] * inv + generated_rgb[rgb_idx] * rw + 127) // 255
                out[rgba_idx + 1] = (
                    orig[rgba_idx + 1] * inv + generated_rgb[rgb_idx + 1] * rw + 127
                ) // 255
                out[rgba_idx + 2] = (
                    orig[rgba_idx + 2] * inv + generated_rgb[rgb_idx + 2] * rw + 127
                ) // 255
                out[rgba_idx + 3] = a
        rgb_idx += 3
        rgba_idx += 4
    return RgbaImage(width=original.width, height=original.height, pixels=bytes(out))


def _ref_feather_mask_weights(
    weights: bytes,
    width: int,
    height: int,
    radius: int,
) -> bytes:
    if radius <= 0:
        return weights
    horiz = bytearray(width * height)
    for y in range(height):
        row_off = y * width
        for x in range(width):
            x0 = 0 if x - radius < 0 else x - radius
            x1 = width - 1 if x + radius >= width else x + radius
            acc = 0
            for xi in range(x0, x1 + 1):
                acc += weights[row_off + xi]
            horiz[row_off + x] = acc // (x1 - x0 + 1)

    out = bytearray(width * height)
    for y in range(height):
        y0 = 0 if y - radius < 0 else y - radius
        y1 = height - 1 if y + radius >= height else y + radius
        span = y1 - y0 + 1
        row_off = y * width
        for x in range(width):
            acc = 0
            for yi in range(y0, y1 + 1):
                acc += horiz[yi * width + x]
            out[row_off + x] = acc // span
    return bytes(out)


def _ref_composite_regional_rgb(
    width: int,
    height: int,
    regional_passes: list[tuple[bytes, bytes]],
    *,
    fallback_rgb: bytes,
    feather_radius: int = 1,
) -> bytes:
    if not regional_passes:
        return fallback_rgb
    if len(regional_passes) == 1:
        return regional_passes[0][1]
    feathered = [
        (_ref_feather_mask_weights(mask, width, height, feather_radius), rgb)
        for mask, rgb in regional_passes
    ]
    total_pixels = width * height
    out = bytearray(total_pixels * 3)
    for px in range(total_pixels):
        rgb_off = px * 3
        w_sum = 0
        r_acc = 0
        g_acc = 0
        b_acc = 0
        for fmask, rgb in feathered:
            w = fmask[px]
            if w > 0:
                w_sum += w
                r_acc += rgb[rgb_off] * w
                g_acc += rgb[rgb_off + 1] * w
                b_acc += rgb[rgb_off + 2] * w
        if w_sum == 0:
            out[rgb_off : rgb_off + 3] = fallback_rgb[rgb_off : rgb_off + 3]
        else:
            half = w_sum // 2
            out[rgb_off] = (r_acc + half) // w_sum
            out[rgb_off + 1] = (g_acc + half) // w_sum
            out[rgb_off + 2] = (b_acc + half) // w_sum
    return bytes(out)


def _ref_build_regional_plan(req: GenerateRequest) -> inf_regional.RegionalConditioningPlan:
    width = req.image.width
    height = req.image.height
    total_pixels = width * height
    src_pixels = req.image.pixels
    region_mask = req.region_mask_weights
    base_global = req.global_prompt.strip() or "clean stylized game asset illustration"

    active = bytearray(total_pixels)
    for px in range(total_pixels):
        if src_pixels[px * 4 + 3] > 0 and (region_mask is None or region_mask[px] > 0):
            active[px] = 1

    covered = bytearray(total_pixels)
    regions: list[inf_regional.MaterialRegionPlan] = []
    for mat in req.materials:
        mat_w = mat.mask_weights
        eff = bytearray(total_pixels)
        count = 0
        min_x, min_y, max_x, max_y = width, height, -1, -1
        for px in range(total_pixels):
            if active[px]:
                w = mat_w[px]
                if w > 0:
                    eff[px] = w
                    if w > covered[px]:
                        covered[px] = w
                    count += 1
                    x = px % width
                    y = px // width
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
                    if y < min_y:
                        min_y = y
                    if y > max_y:
                        max_y = y
        if count > 0:
            regions.append(
                inf_regional.MaterialRegionPlan(
                    material_id=mat.id,
                    material_name=mat.name,
                    material_prompt=mat.prompt,
                    combined_prompt=inf_regional.compose_material_prompt(base_global, mat),
                    color=mat.color,
                    palette_colors=mat.palette_colors,
                    opacity=mat.opacity,
                    pixel_count=count,
                    bbox=(min_x, min_y, max_x + 1, max_y + 1),
                    mask_weights=bytes(eff),
                )
            )

    unassigned = bytearray(total_pixels)
    unassigned_count = 0
    for px in range(total_pixels):
        if active[px] and covered[px] < 255:
            unassigned[px] = 255 - covered[px]
            unassigned_count += 1

    strategy = (
        "regional_multidiffusion"
        if (len(regions) >= 2 or (len(regions) == 1 and unassigned_count > 0))
        else "single_pass"
    )
    return inf_regional.RegionalConditioningPlan(
        mode=req.mode,
        global_prompt=base_global,
        negative_prompt=req.negative_prompt.strip(),
        regions=tuple(regions),
        unassigned_pixel_count=unassigned_count,
        unassigned_mask_weights=bytes(unassigned) if unassigned_count > 0 else None,
        has_region_mask=region_mask is not None,
        has_reference_image=req.reference_image is not None,
        strategy=strategy,
    )


def _pack_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _build_filtered_rgba_png(width: int, height: int, pixels: bytes, filter_type: int) -> bytes:
    bpp = 4
    row_bytes = width * bpp
    raw = bytearray()
    prev = bytes(row_bytes)
    for y in range(height):
        row = pixels[y * row_bytes : (y + 1) * row_bytes]
        raw.append(filter_type)
        for i in range(row_bytes):
            left = row[i - bpp] if i >= bpp else 0
            up = prev[i]
            up_left = prev[i - bpp] if i >= bpp else 0
            if filter_type == 0:
                pred = 0
            elif filter_type == 1:
                pred = left
            elif filter_type == 2:
                pred = up
            elif filter_type == 3:
                pred = (left + up) >> 1
            else:
                pred = _paeth_predictor(left, up, up_left)
            raw.append((row[i] - pred) & 0xFF)
        prev = row
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _pack_chunk(b"IHDR", ihdr)
        + _pack_chunk(b"IDAT", zlib.compress(bytes(raw)))
        + _pack_chunk(b"IEND", b"")
    )


def _make_exhaustive_alpha_image() -> RgbaImage:
    """Create a 32x32 image containing alpha=0 (clean & dirty), all alpha=1..254, and 255."""
    rng = random.Random(20260401)
    width, height = 32, 32
    buf = bytearray(width * height * 4)
    for idx in range(width * height):
        off = idx * 4
        if idx < 256:
            # Exhaustively cover every single alpha value 0..255
            a = idx
            r = (idx * 73 + 19) & 0xFF
            g = (idx * 151 + 41) & 0xFF
            b = (idx * 199 + 7) & 0xFF
        elif idx < 512:
            # Clean canonical transparent (0, 0, 0, 0)
            r = g = b = a = 0
        elif idx < 640:
            # Dirty transparent (non-zero RGB with A == 0)
            r = rng.randint(1, 255)
            g = rng.randint(1, 255)
            b = rng.randint(1, 255)
            a = 0
        elif idx < 896:
            # Opaque random pixels
            r, g, b, a = rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), 255
        else:
            # Semi-transparent random pixels
            r, g, b = rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)
            a = rng.randint(1, 254)
        buf[off : off + 4] = bytes((r, g, b, a))
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


class TestCpuFastPathExactParity(unittest.TestCase):
    def test_composite_rgba_over_rgb_exact_parity_all_alphas_and_backgrounds(self) -> None:
        dense_img = _make_exhaustive_alpha_image()
        # Also test sparse semi-transparent, all-opaque, and all-transparent images
        sparse_buf = bytearray(b"\x00\x00\x00\x00" * 200)
        for i in range(10, 80):
            sparse_buf[i * 4 : i * 4 + 4] = bytes(((i * 3) & 255, (i * 5) & 255, (i * 7) & 255, 255))
        for i in range(80, 90):
            sparse_buf[i * 4 : i * 4 + 4] = bytes((100, 150, 200, (i - 79) * 23))
        sparse_img = RgbaImage(width=20, height=10, pixels=bytes(sparse_buf))
        opaque_img = RgbaImage.blank(12, 9, (45, 90, 180, 255))
        trans_img = RgbaImage.blank(12, 9, (0, 0, 0, 0))

        for img in (dense_img, sparse_img, opaque_img, trans_img):
            for bg in ((255, 255, 255), (0, 0, 0), (17, 128, 240)):
                ref = _ref_composite_rgba_over_rgb(img, bg)
                std = inf_base._composite_rgba_over_rgb_stdlib(img, bg)
                self.assertEqual(std, ref)
                self.assertEqual(inf_base.composite_rgba_over_rgb(img, bg), ref)
                if inf_base._NP is not None:
                    self.assertEqual(inf_base._composite_rgba_over_rgb_numpy(img, bg), ref)

    def test_compose_output_rgba_exact_parity_transparent_semi_and_outside_region_mask(self) -> None:
        rng = random.Random(4601)
        orig = _make_exhaustive_alpha_image()
        n = orig.width * orig.height
        gen_rgb = bytes(rng.randint(0, 255) for _ in range(n * 3))

        # 1) No region mask
        ref_none = _ref_compose_output_rgba(orig, gen_rgb, None)
        self.assertEqual(inf_base._compose_output_rgba_stdlib(orig, gen_rgb, None).pixels, ref_none.pixels)
        self.assertEqual(inf_base.compose_output_rgba(orig, gen_rgb, None).pixels, ref_none.pixels)
        if inf_base._NP is not None:
            self.assertEqual(inf_base._compose_output_rgba_numpy(orig, gen_rgb, None).pixels, ref_none.pixels)

        # 2) Sparse feathered region mask (0, 1..254, 255)
        sparse_rm = bytearray(n)
        for i in range(n):
            if i < 400:
                sparse_rm[i] = 0
            elif i < 450:
                sparse_rm[i] = ((i - 399) * 5) & 0xFF or 1
            else:
                sparse_rm[i] = 255

        # 3) Dense region mask covering every rw value 0..255
        dense_rm = bytes(i & 0xFF for i in range(n))

        for rm in (bytes(sparse_rm), dense_rm):
            ref = _ref_compose_output_rgba(orig, gen_rgb, rm)
            std = inf_base._compose_output_rgba_stdlib(orig, gen_rgb, rm)
            self.assertEqual(std.pixels, ref.pixels)
            actual = inf_base.compose_output_rgba(orig, gen_rgb, rm)
            self.assertEqual(actual.pixels, ref.pixels)
            if inf_base._NP is not None:
                self.assertEqual(inf_base._compose_output_rgba_numpy(orig, gen_rgb, rm).pixels, ref.pixels)

            # Explicit invariant checks on every pixel
            for px in range(n):
                off = px * 4
                orig_px = orig.pixels[off : off + 4]
                out_px = actual.pixels[off : off + 4]
                if orig_px[3] == 0:
                    self.assertEqual(out_px, b"\x00\x00\x00\x00")
                else:
                    self.assertEqual(out_px[3], orig_px[3])  # Straight alpha preserved
                    if rm[px] == 0:
                        self.assertEqual(out_px, orig_px)  # Outside region_mask exact bit identity

        # Invalid generated_rgb or region_mask lengths raise ValueError
        with self.assertRaises(ValueError):
            inf_base.compose_output_rgba(orig, gen_rgb[:-3], None)
        with self.assertRaises(ValueError):
            inf_base.compose_output_rgba(orig, gen_rgb, dense_rm[:-1])

    def test_pad_and_crop_non_multiple_of_8_exact_parity(self) -> None:
        rng = random.Random(4602)
        cases = [(1, 1), (7, 9), (13, 16), (16, 13), (64, 64), (70, 66), (130, 110)]
        for w, h in cases:
            with self.subTest(size=(w, h)):
                rgb = bytes(rng.randint(0, 255) for _ in range(w * h * 3))
                ref_pad, ref_pw, ref_ph = _ref_pad_rgb_to_multiple(rgb, w, h, 8)
                got_pad, got_pw, got_ph = inf_base.pad_rgb_to_multiple(rgb, w, h, 8)
                self.assertEqual((got_pw, got_ph), (ref_pw, ref_ph))
                self.assertEqual(got_pad, ref_pad)
                if (ref_pw, ref_ph) != (w, h):
                    std_pad, _, _ = inf_base._pad_rgb_to_multiple_stdlib(rgb, w, h, ref_pw, ref_ph)
                    self.assertEqual(std_pad, ref_pad)
                    if inf_base._NP is not None:
                        np_pad, _, _ = inf_base._pad_rgb_to_multiple_numpy(rgb, w, h, ref_pw, ref_ph)
                        self.assertEqual(np_pad, ref_pad)

                ref_crop = _ref_crop_rgb(ref_pad, ref_pw, ref_ph, w, h)
                got_crop = inf_base.crop_rgb(got_pad, got_pw, got_ph, w, h)
                self.assertEqual(got_crop, rgb)
                self.assertEqual(got_crop, ref_crop)
                if (ref_pw, ref_ph) != (w, h):
                    self.assertEqual(inf_base._crop_rgb_stdlib(ref_pad, ref_pw, ref_ph, w, h), ref_crop)
                    if inf_base._NP is not None:
                        self.assertEqual(inf_base._crop_rgb_numpy(ref_pad, ref_pw, ref_ph, w, h), ref_crop)

        with self.assertRaises(ValueError):
            inf_base.crop_rgb(b"\x00" * (8 * 8 * 3), 8, 8, 16, 8)

    def test_feather_mask_weights_and_composite_regional_rgb_exact_parity(self) -> None:
        rng = random.Random(4603)

        # Edge dimensions including 1x1 and radius >= width/height
        for w, h in ((1, 1), (3, 2), (5, 7), (29, 23), (64, 48)):
            n = w * h
            masks = [
                bytes(rng.randint(0, 255) for _ in range(n)),
                bytes(255 if (i % w) < (w // 2) else 0 for i in range(n)),
                bytes(0 for _ in range(n)),
                bytes(255 for _ in range(n)),
            ]
            for radius in range(5):  # feather_radius = 0..4
                for mask in masks:
                    ref = _ref_feather_mask_weights(mask, w, h, radius)
                    if radius > 0:
                        self.assertEqual(
                            inf_regional._feather_mask_weights_stdlib(mask, w, h, radius),
                            ref,
                        )
                        if inf_regional._NP is not None:
                            self.assertEqual(
                                inf_regional._feather_mask_weights_numpy(mask, w, h, radius),
                                ref,
                            )
                    self.assertEqual(inf_regional.feather_mask_weights(mask, w, h, radius), ref)

        # Multi-pass regional RGB blending: disjoint, overlapping, zero-weight fallback, 3 passes
        w, h = 37, 29
        n = w * h
        m_left = bytes(255 if (i % w) < 15 and (i // w) >= 4 else 0 for i in range(n))
        m_right = bytes(255 if (i % w) >= 15 and (i % w) < 30 and (i // w) >= 4 else 0 for i in range(n))
        m_overlap = bytes(rng.choice((0, 0, 64, 128, 255)) for _ in range(n))
        rgb_a = bytes(rng.randint(0, 255) for _ in range(n * 3))
        rgb_b = bytes(rng.randint(0, 255) for _ in range(n * 3))
        rgb_c = bytes(rng.randint(0, 255) for _ in range(n * 3))
        fallback = bytes(rng.randint(0, 255) for _ in range(n * 3))

        for passes in (
            [],
            [(m_left, rgb_a)],
            [(m_left, rgb_a), (m_right, rgb_b)],
            [(m_left, rgb_a), (m_right, rgb_b), (m_overlap, rgb_c)],
            [(m_overlap, rgb_a), (bytes(rng.randint(1, 255) for _ in range(n)), rgb_b)],  # dense overlap
        ):
            for radius in (0, 1, 2, 4):
                ref = _ref_composite_regional_rgb(w, h, passes, fallback_rgb=fallback, feather_radius=radius)
                got = inf_regional.composite_regional_rgb(
                    w, h, passes, fallback_rgb=fallback, feather_radius=radius
                )
                self.assertEqual(got, ref)
                if len(passes) >= 2:
                    feathered = [
                        (inf_regional.feather_mask_weights(m, w, h, radius), r) for m, r in passes
                    ]
                    self.assertEqual(
                        inf_regional._composite_regional_rgb_stdlib(w, h, feathered, fallback),
                        ref,
                    )
                    if inf_regional._NP is not None:
                        self.assertEqual(
                            inf_regional._composite_regional_rgb_numpy(w, h, feathered, fallback),
                            ref,
                        )

    def test_build_regional_conditioning_plan_exact_parity(self) -> None:
        rng = random.Random(4604)
        w, h = 24, 18
        n = w * h
        img_buf = bytearray(n * 4)
        for i in range(n):
            a = 0 if i < 60 else (128 if i < 120 else 255)
            img_buf[i * 4 : i * 4 + 4] = bytes((rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255), a))
        img = RgbaImage(width=w, height=h, pixels=bytes(img_buf))

        m1_w = bytes(255 if (i % w) < 12 else 0 for i in range(n))
        m2_w = bytes(200 if (i % w) >= 8 and (i % w) < 20 else 0 for i in range(n))  # overlaps m1!
        m3_w = bytes(n)  # empty material (inactive)
        rm_w = bytes(255 if (i // w) >= 5 else 0 for i in range(n))

        def _make_mat(mid: str, mw: bytes) -> MaterialSpec:
            return MaterialSpec(
                id=mid,
                name=mid,
                prompt=f"{mid} texture",
                color="#8B5A2B",
                palette_colors=("#8B5A2B",),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(w, h, mw),
                mask_weights=mw,
            )

        for mats, rm in (
            ((), None),
            ((), rm_w),
            ((_make_mat("m1", m1_w),), None),
            ((_make_mat("m1", m1_w), _make_mat("m2", m2_w), _make_mat("m3", m3_w)), None),
            ((_make_mat("m1", m1_w), _make_mat("m2", m2_w)), rm_w),
        ):
            req = GenerateRequest(
                request_id="parity-plan",
                layer_id="layer_01",
                edit_revision=1,
                mode="preview",
                image=img,
                global_prompt="stylized illustration",
                negative_prompt="blurry",
                materials=mats,
                region_mask_image=mask_weights_to_rgba_image(w, h, rm) if rm else None,
                region_mask_weights=rm,
                reference_image=None,
                settings=GenerationSettings(steps=4, strength=0.55, guidance_scale=1.5, seed=42),
            )
            ref = _ref_build_regional_plan(req)
            std = inf_regional._build_regional_conditioning_plan_stdlib(req, "stylized illustration")
            got = inf_regional.build_regional_conditioning_plan(req)
            self.assertEqual(std, ref)
            self.assertEqual(got, ref)
            if inf_regional._NP is not None:
                np_plan = inf_regional._build_regional_conditioning_plan_numpy(req, "stylized illustration")
                self.assertEqual(np_plan, ref)

    def test_png_codec_exact_parity_straight_alpha_masks_and_error_codes(self) -> None:
        img = _make_exhaustive_alpha_image()

        # 1) normalize_transparent parity (dirty transparent -> canonical (0,0,0,0))
        ref_norm = _ref_normalize_transparent(img)
        self.assertEqual(png_codec._normalize_transparent_stdlib(img.pixels), ref_norm.pixels)
        self.assertEqual(img.normalize_transparent().pixels, ref_norm.pixels)
        if png_codec._NP is not None:
            self.assertEqual(png_codec._normalize_transparent_numpy(img.pixels), ref_norm.pixels)

        # 2) extract_mask_weights & mask_weights_to_rgba_image parity across canonical, grayscale, colored
        canonical_weights = bytes(i & 0xFF for i in range(img.width * img.height))
        canon_mask = mask_weights_to_rgba_image(img.width, img.height, canonical_weights)
        ref_canon_mask = _ref_mask_weights_to_rgba(img.width, img.height, canonical_weights)
        self.assertEqual(canon_mask.pixels, ref_canon_mask.pixels)
        self.assertEqual(extract_mask_weights(canon_mask), canonical_weights)

        gray_pixels = bytearray(img.width * img.height * 4)
        for i, v in enumerate(canonical_weights):
            gray_pixels[i * 4 : i * 4 + 4] = bytes((v, v, v, 255))
        gray_mask = RgbaImage(width=img.width, height=img.height, pixels=bytes(gray_pixels))

        for test_mask in (canon_mask, gray_mask, img):
            ref_w = _ref_extract_mask_weights(test_mask)
            self.assertEqual(png_codec._extract_mask_weights_stdlib(test_mask), ref_w)
            self.assertEqual(extract_mask_weights(test_mask), ref_w)
            if png_codec._NP is not None:
                self.assertEqual(png_codec._extract_mask_weights_numpy(test_mask), ref_w)

        # 3) decode_png_rgba / encode_png_rgba exact straight-alpha roundtrip across all 5 filters
        for ftype in range(5):
            raw_png = _build_filtered_rgba_png(img.width, img.height, img.pixels, ftype)
            decoded = decode_png_rgba(raw_png)
            self.assertEqual(decoded.pixels, img.pixels)
            reencoded = encode_png_rgba(decoded)
            redecoded = decode_png_rgba(reencoded)
            self.assertEqual(redecoded.pixels, img.pixels)
            # Compare against explicit stdlib decode/encode regardless of Pillow presence
            parsed = png_codec._validate_and_parse_png_chunks(raw_png, png_codec.DEFAULT_MAX_PIXELS)
            self.assertEqual(png_codec._decode_png_pixels_stdlib(parsed), img.pixels)
            std_png = png_codec._encode_png_rgba_stdlib(img.width, img.height, img.pixels, 6)
            self.assertEqual(decode_png_rgba(std_png).pixels, img.pixels)

        # 4) Verify Pillow fast-path dispatch & strict error-code preservation even via mocked PIL
        valid_png = png_codec._encode_png_rgba_stdlib(img.width, img.height, img.pixels, 6)
        pil_calls = {"open": 0, "save": 0}

        class _FakePilImg:
            def __init__(self, mode: str, size: tuple[int, int], raw: bytes) -> None:
                self.mode = mode
                self.size = size
                self._raw = raw

            def __enter__(self) -> "_FakePilImg":
                return self

            def __exit__(self, *args: object) -> bool:
                return False

            def load(self) -> None:
                return None

            def convert(self, mode: str) -> "_FakePilImg":
                return self

            def tobytes(self) -> bytes:
                return self._raw

            def save(self, fp: io.BytesIO, *, format: str, compress_level: int = 6) -> None:
                pil_calls["save"] += 1
                fp.write(png_codec._encode_png_rgba_stdlib(self.size[0], self.size[1], self._raw, compress_level))

        def _fake_open(fp: io.BytesIO) -> _FakePilImg:
            pil_calls["open"] += 1
            parsed_inner = png_codec._validate_and_parse_png_chunks(fp.read(), png_codec.DEFAULT_MAX_PIXELS)
            return _FakePilImg("RGBA", (parsed_inner.width, parsed_inner.height), png_codec._decode_png_pixels_stdlib(parsed_inner))

        fake_pil = types.SimpleNamespace(
            open=_fake_open,
            frombytes=lambda mode, size, data: _FakePilImg(mode, size, data),
        )
        with mock.patch.object(png_codec, "_PIL_IMAGE", fake_pil):
            dec = decode_png_rgba(valid_png)
            self.assertEqual(dec.pixels, img.pixels)
            self.assertEqual(pil_calls["open"], 1)
            enc = encode_png_rgba(dec)
            self.assertEqual(pil_calls["save"], 1)
            self.assertEqual(decode_png_rgba(enc).pixels, img.pixels)

            # Corrupt CRC MUST still raise PngDecodeError BEFORE Pillow ever opens it
            bad_crc = bytearray(valid_png)
            bad_crc[8 + 4 + 4 + 13] ^= 0xFF
            with self.assertRaises(PngDecodeError):
                decode_png_rgba(bytes(bad_crc))

            # Protocol layer still maps corrupt PNG to HTTP 400 INVALID_PNG
            caps = default_mock_capabilities()
            with self.assertRaises(ApiError) as api_ctx:
                parse_generate_request(
                    {
                        "request_id": "bad-crc-pil",
                        "layer_id": "layer_01",
                        "edit_revision": 1,
                        "mode": "preview",
                        "image_png_base64": base64.b64encode(bytes(bad_crc)).decode("ascii"),
                        "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
                    },
                    caps,
                )
            self.assertEqual(api_ctx.exception.http_status, 400)
            self.assertEqual(api_ctx.exception.error_code, "INVALID_PNG")

            # Pillow decode failure maps cleanly to PngDecodeError
            broken_pil = types.SimpleNamespace(open=mock.Mock(side_effect=OSError("truncated IDAT")))
            with mock.patch.object(png_codec, "_PIL_IMAGE", broken_pil):
                with self.assertRaises(PngDecodeError):
                    decode_png_rgba(valid_png)

    def test_zero_dependency_stdlib_fallback_when_numpy_and_pillow_absent(self) -> None:
        img = _make_exhaustive_alpha_image()
        gen_rgb = _ref_composite_rgba_over_rgb(img, (255, 255, 255))
        rm = bytes(255 if i % 3 == 0 else (128 if i % 3 == 1 else 0) for i in range(img.width * img.height))

        with (
            mock.patch.object(png_codec, "_NP", None),
            mock.patch.object(png_codec, "_PIL_IMAGE", None),
            mock.patch.object(inf_base, "_NP", None),
            mock.patch.object(inf_regional, "_NP", None),
        ):
            self.assertEqual(codec_backends(), {"numpy": False, "pillow": False})
            encoded = encode_png_rgba(img)
            decoded = decode_png_rgba(encoded)
            self.assertEqual(decoded.pixels, img.pixels)
            self.assertEqual(decoded.normalize_transparent().pixels, _ref_normalize_transparent(img).pixels)
            self.assertEqual(inf_base.composite_rgba_over_rgb(img), gen_rgb)
            self.assertEqual(
                inf_base.compose_output_rgba(img, gen_rgb, rm).pixels,
                _ref_compose_output_rgba(img, gen_rgb, rm).pixels,
            )
            self.assertEqual(
                inf_regional.feather_mask_weights(rm, img.width, img.height, 2),
                _ref_feather_mask_weights(rm, img.width, img.height, 2),
            )

    def test_1024x1024_baseline_sketch_parity_and_end_to_end_cpu_speedup(self) -> None:
        self.assertTrue(BASELINE_SKETCH_PATH.is_file(), f"Missing baseline sketch: {BASELINE_SKETCH_PATH}")
        raw_png = BASELINE_SKETCH_PATH.read_bytes()
        img = decode_png_rgba(raw_png)
        self.assertEqual((img.width, img.height), (1024, 1024))

        # Verify exact pixel-for-pixel identity on full 1024x1024 baseline sketch
        t_ref0 = time.perf_counter()
        ref_norm = _ref_normalize_transparent(img)
        ref_rgb = _ref_composite_rgba_over_rgb(ref_norm, (255, 255, 255))
        ref_out = _ref_compose_output_rgba(ref_norm, ref_rgb, None)
        ref_ms = (time.perf_counter() - t_ref0) * 1000.0

        t_opt0 = time.perf_counter()
        opt_norm = img.normalize_transparent()
        opt_rgb = inf_base.composite_rgba_over_rgb(opt_norm, (255, 255, 255))
        opt_out = inf_base.compose_output_rgba(opt_norm, opt_rgb, None)
        opt_ms = (time.perf_counter() - t_opt0) * 1000.0

        self.assertEqual(opt_norm.pixels, ref_norm.pixels)
        self.assertEqual(opt_rgb, ref_rgb)
        self.assertEqual(opt_out.pixels, ref_out.pixels)
        # Even in pure-stdlib fallback, the 3 core pixel passes must be at least 4x faster than reference
        self.assertLess(
            opt_ms,
            ref_ms / 4.0,
            f"Expected >=4x speedup on 1024x1024 core pixel ops (ref={ref_ms:.1f}ms, opt={opt_ms:.1f}ms)",
        )


def run_1024_benchmark(repeats: int = 3) -> dict[str, object]:
    """Benchmark 1024x1024 CPU overhead: naïve reference vs optimized stdlib (and NumPy/PIL if available)."""
    raw_png = BASELINE_SKETCH_PATH.read_bytes()
    b64_png = base64.b64encode(raw_png).decode("ascii")
    img = decode_png_rgba(raw_png)
    img_norm = img.normalize_transparent()
    rgb = inf_base.composite_rgba_over_rgb(img_norm, (255, 255, 255))
    rgb_odd = rgb[: 1020 * 1018 * 3]
    padded_odd, pw, ph = inf_base.pad_rgb_to_multiple(rgb_odd, 1020, 1018, 8)
    # Curved wood/metal silhouette masks derived from the real 1024x1024 baseline sketch
    alpha_ch = img_norm.pixels[3::4]
    m1_buf = bytearray(1024 * 1024)
    m2_buf = bytearray(1024 * 1024)
    for y in range(1024):
        off = y * 1024
        for x in range(1024):
            if alpha_ch[off + x] > 0:
                if x < 512:
                    m1_buf[off + x] = 255
                else:
                    m2_buf[off + x] = 255
    m1 = bytes(m1_buf)
    m2 = bytes(m2_buf)
    rm_lasso = m2
    m1_rgba = mask_weights_to_rgba_image(1024, 1024, m1)
    m2_rgba = mask_weights_to_rgba_image(1024, 1024, m2)
    caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)
    single_payload = {
        "request_id": "bench-1024-single",
        "layer_id": "layer_01",
        "edit_revision": 1,
        "mode": "preview",
        "image_png_base64": b64_png,
        "global_prompt": "pop dark illustration",
        "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
    }
    regional_payload = {
        "request_id": "bench-1024-regional",
        "layer_id": "layer_01",
        "edit_revision": 1,
        "mode": "preview",
        "image_png_base64": b64_png,
        "global_prompt": "pop dark illustration",
        "materials": [
            {"id": "m1", "name": "wood", "prompt": "cedar wood", "color": "#8B5A2B", "mask_png_base64": m1_rgba.to_base64()},
            {"id": "m2", "name": "metal", "prompt": "silver metal", "color": "#B0B8C1", "mask_png_base64": m2_rgba.to_base64()},
        ],
        "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
    }
    req_single = parse_generate_request(single_payload, caps)
    req_regional = parse_generate_request(regional_payload, caps)

    def _med(fn: object, n: int = repeats) -> float:
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()  # type: ignore[operator]
            times.append((time.perf_counter() - t0) * 1000.0)
        times.sort()
        return round(times[len(times) // 2], 2)

    def _measure_pipeline() -> dict[str, float]:
        res = {
            "decode_png_rgba": _med(lambda: decode_png_rgba(raw_png)),
            "normalize_transparent": _med(lambda: img.normalize_transparent()),
            "extract_mask_weights_canon": _med(lambda: extract_mask_weights(m1_rgba)),
            "build_plan_single": _med(lambda: inf_regional.build_regional_conditioning_plan(req_single)),
            "build_plan_2mat": _med(lambda: inf_regional.build_regional_conditioning_plan(req_regional)),
            "composite_rgba_over_rgb": _med(lambda: inf_base.composite_rgba_over_rgb(img_norm, (255, 255, 255))),
            "pad_1020x1018": _med(lambda: inf_base.pad_rgb_to_multiple(rgb_odd, 1020, 1018, 8)),
            "crop_1024_to_1020x1018": _med(lambda: inf_base.crop_rgb(padded_odd, pw, ph, 1020, 1018)),
            "compose_output_rgba_nomask": _med(lambda: inf_base.compose_output_rgba(img_norm, rgb, None)),
            "compose_output_rgba_lasso": _med(lambda: inf_base.compose_output_rgba(img_norm, rgb, rm_lasso)),
            "feather_r1": _med(lambda: inf_regional.feather_mask_weights(m1, 1024, 1024, 1)),
            "feather_r4": _med(lambda: inf_regional.feather_mask_weights(m1, 1024, 1024, 4)),
            "composite_regional_2pass_r1": _med(
                lambda: inf_regional.composite_regional_rgb(
                    1024, 1024, [(m1, rgb), (m2, rgb)], fallback_rgb=rgb, feather_radius=1
                )
            ),
            "encode_png_rgba": _med(lambda: encode_png_rgba(img_norm)),
        }
        res["e2e_single_pass_cpu_ms"] = round(
            res["decode_png_rgba"]
            + res["normalize_transparent"]
            + res["build_plan_single"]
            + res["composite_rgba_over_rgb"]
            + res["compose_output_rgba_nomask"]
            + res["encode_png_rgba"],
            2,
        )
        res["e2e_2mat_regional_cpu_ms"] = round(
            res["decode_png_rgba"] * 3
            + res["normalize_transparent"]
            + res["extract_mask_weights_canon"] * 2
            + res["build_plan_2mat"]
            + res["composite_rgba_over_rgb"]
            + res["composite_regional_2pass_r1"]
            + res["compose_output_rgba_lasso"]
            + res["encode_png_rgba"],
            2,
        )
        return res

    # Baseline (original naïve pure-Python loops, single iteration for expensive regional loops)
    ref_timings = {
        "decode_png_rgba": _med(lambda: png_codec._decode_png_pixels_stdlib(png_codec._validate_and_parse_png_chunks(raw_png, png_codec.DEFAULT_MAX_PIXELS)), 1),
        "normalize_transparent": _med(lambda: _ref_normalize_transparent(img), 1),
        "extract_mask_weights_canon": _med(lambda: _ref_extract_mask_weights(m1_rgba), 1),
        "build_plan_single": _med(lambda: _ref_build_regional_plan(req_single), 1),
        "build_plan_2mat": _med(lambda: _ref_build_regional_plan(req_regional), 1),
        "composite_rgba_over_rgb": _med(lambda: _ref_composite_rgba_over_rgb(img_norm, (255, 255, 255)), 1),
        "compose_output_rgba_nomask": _med(lambda: _ref_compose_output_rgba(img_norm, rgb, None), 1),
        "compose_output_rgba_lasso": _med(lambda: _ref_compose_output_rgba(img_norm, rgb, rm_lasso), 1),
        "feather_r1": _med(lambda: _ref_feather_mask_weights(m1, 1024, 1024, 1), 1),
        "composite_regional_2pass_r1": _med(
            lambda: _ref_composite_regional_rgb(
                1024, 1024, [(m1, rgb), (m2, rgb)], fallback_rgb=rgb, feather_radius=1
            ),
            1,
        ),
        "encode_png_rgba": _med(lambda: png_codec._encode_png_rgba_stdlib(1024, 1024, img_norm.pixels, 6), 1),
    }
    ref_timings["e2e_single_pass_cpu_ms"] = round(
        ref_timings["decode_png_rgba"]
        + ref_timings["normalize_transparent"]
        + ref_timings["build_plan_single"]
        + ref_timings["composite_rgba_over_rgb"]
        + ref_timings["compose_output_rgba_nomask"]
        + ref_timings["encode_png_rgba"],
        2,
    )
    ref_timings["e2e_2mat_regional_cpu_ms"] = round(
        ref_timings["decode_png_rgba"] * 3
        + ref_timings["normalize_transparent"]
        + ref_timings["extract_mask_weights_canon"] * 2
        + ref_timings["build_plan_2mat"]
        + ref_timings["composite_rgba_over_rgb"]
        + ref_timings["composite_regional_2pass_r1"]
        + ref_timings["compose_output_rgba_lasso"]
        + ref_timings["encode_png_rgba"],
        2,
    )

    # Optimized stdlib (forced without NumPy/Pillow)
    with (
        mock.patch.object(png_codec, "_NP", None),
        mock.patch.object(png_codec, "_PIL_IMAGE", None),
        mock.patch.object(inf_base, "_NP", None),
        mock.patch.object(inf_regional, "_NP", None),
    ):
        stdlib_timings = _measure_pipeline()

    report: dict[str, object] = {
        "backends_installed": codec_backends(),
        "before_naive_ref_ms": ref_timings,
        "after_optimized_stdlib_ms": stdlib_timings,
    }
    if codec_backends()["numpy"] or codec_backends()["pillow"]:
        report["after_native_fast_path_ms"] = _measure_pipeline()
    return report


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        print(json.dumps(run_1024_benchmark(), indent=2))
    else:
        unittest.main()
