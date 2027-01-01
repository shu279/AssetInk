"""Unit tests for the pure-Python stdlib PNG codec (`server/png_codec.py`)."""

from __future__ import annotations

import base64
import struct
import unittest
import zlib

from server.png_codec import (
    PNG_SIGNATURE,
    Base64DecodeError,
    PngDecodeError,
    RgbaImage,
    _can_use_pillow_decode,
    _decode_png_pixels_pillow,
    _decode_png_pixels_stdlib,
    _paeth_predictor,
    _unfilter_scanlines,
    _validate_and_parse_png_chunks,
    codec_backends,
    extract_mask_weights,
    mask_weights_to_rgba_image,
)


def _pack_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_custom_png(
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
    scanlines: bytes,
    *,
    extra_chunks: list[tuple[bytes, bytes]] | None = None,
    split_idat: bool = False,
) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    compressed = zlib.compress(scanlines)
    parts = [PNG_SIGNATURE, _pack_chunk(b"IHDR", ihdr)]
    for ctype, cdata in extra_chunks or []:
        parts.append(_pack_chunk(ctype, cdata))
    if split_idat and len(compressed) > 4:
        mid = len(compressed) // 2
        parts.append(_pack_chunk(b"IDAT", compressed[:mid]))
        parts.append(_pack_chunk(b"IDAT", compressed[mid:]))
    else:
        parts.append(_pack_chunk(b"IDAT", compressed))
    parts.append(_pack_chunk(b"IEND", b""))
    return b"".join(parts)


class TestPngCodec(unittest.TestCase):
    def test_rgba_straight_alpha_roundtrip(self) -> None:
        pixels = bytes(
            [
                0, 0, 0, 0,
                139, 90, 43, 128,
                176, 184, 193, 160,
                255, 255, 255, 255,
            ]
        )
        img = RgbaImage(width=2, height=2, pixels=pixels)
        encoded = img.to_png_bytes()
        decoded = RgbaImage.from_png_bytes(encoded)
        self.assertEqual(decoded.width, 2)
        self.assertEqual(decoded.height, 2)
        self.assertEqual(decoded.pixels, pixels)
        self.assertEqual(decoded.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(decoded.get_pixel(1, 0), (139, 90, 43, 128))
        self.assertEqual(decoded.get_pixel(0, 1), (176, 184, 193, 160))
        self.assertEqual(decoded.get_pixel(1, 1), (255, 255, 255, 255))

    def test_all_five_png_scanline_filters_and_split_idat(self) -> None:
        # 5 rows x 3 pixels RGBA, each row encoded using a different filter type (0..4)
        width, height, bpp = 3, 5, 4
        row_bytes = width * bpp
        rows = [
            bytes([(y * 37 + x * 19 + c * 11) & 0xFF for x in range(width) for c in range(4)])
            for y in range(height)
        ]
        raw_scanlines = bytearray()
        prev = bytes(row_bytes)
        for y, row in enumerate(rows):
            ftype = y  # 0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth
            raw_scanlines.append(ftype)
            for i in range(row_bytes):
                left = row[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                if ftype == 0:
                    val = row[i]
                elif ftype == 1:
                    val = (row[i] - left) & 0xFF
                elif ftype == 2:
                    val = (row[i] - up) & 0xFF
                elif ftype == 3:
                    val = (row[i] - ((left + up) >> 1)) & 0xFF
                else:
                    val = (row[i] - _paeth_predictor(left, up, up_left)) & 0xFF
                raw_scanlines.append(val)
            prev = row

        png = _encode_custom_png(
            width,
            height,
            8,
            6,
            bytes(raw_scanlines),
            extra_chunks=[(b"tEXt", b"Software\x00AssetInkTest")],
            split_idat=True,
        )
        decoded = RgbaImage.from_png_bytes(png)
        self.assertEqual(decoded.width, width)
        self.assertEqual(decoded.height, height)
        self.assertEqual(decoded.pixels, b"".join(rows))

    def test_grayscale_rgb_gray_alpha_and_indexed_decoding(self) -> None:
        # 1) 8-bit grayscale (color type 0)
        gray_scan = b"\x00\x00\x80\xff"
        gray_png = _encode_custom_png(3, 1, 8, 0, gray_scan)
        g_img = RgbaImage.from_png_bytes(gray_png)
        self.assertEqual(g_img.get_pixel(0, 0), (0, 0, 0, 255))
        self.assertEqual(g_img.get_pixel(1, 0), (128, 128, 128, 255))
        self.assertEqual(g_img.get_pixel(2, 0), (255, 255, 255, 255))
        self.assertEqual(extract_mask_weights(g_img), bytes([0, 128, 255]))

        # 2) 1-bit grayscale (color type 0, bit depth 1): bits 1010_0000 for width=3
        gray1_png = _encode_custom_png(3, 1, 1, 0, b"\x00\xa0")
        g1_img = RgbaImage.from_png_bytes(gray1_png)
        self.assertEqual(g1_img.get_pixel(0, 0), (255, 255, 255, 255))
        self.assertEqual(g1_img.get_pixel(1, 0), (0, 0, 0, 255))
        self.assertEqual(g1_img.get_pixel(2, 0), (255, 255, 255, 255))

        # 3) RGB (color type 2) with tRNS transparent key
        rgb_png = _encode_custom_png(
            2,
            1,
            8,
            2,
            b"\x00\x01\x02\x03\x10\x20\x30",
            extra_chunks=[(b"tRNS", struct.pack(">HHH", 1, 2, 3))],
        )
        rgb_img = RgbaImage.from_png_bytes(rgb_png)
        self.assertEqual(rgb_img.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(rgb_img.get_pixel(1, 0), (16, 32, 48, 255))

        # 4) Grayscale + Alpha (color type 4)
        ga_png = _encode_custom_png(2, 1, 8, 4, b"\x00\xff\x80\x00\x00")
        ga_img = RgbaImage.from_png_bytes(ga_png)
        self.assertEqual(ga_img.get_pixel(0, 0), (255, 255, 255, 128))
        self.assertEqual(ga_img.get_pixel(1, 0), (0, 0, 0, 0))

        # 5) Indexed (color type 3) with PLTE + tRNS
        plte = bytes([10, 20, 30, 200, 100, 50])
        trns = bytes([0, 180])
        idx_png = _encode_custom_png(
            2,
            1,
            8,
            3,
            b"\x00\x00\x01",
            extra_chunks=[(b"PLTE", plte), (b"tRNS", trns)],
        )
        idx_img = RgbaImage.from_png_bytes(idx_png)
        self.assertEqual(idx_img.get_pixel(0, 0), (10, 20, 30, 0))
        self.assertEqual(idx_img.get_pixel(1, 0), (200, 100, 50, 180))

    def test_mask_weights_roundtrip(self) -> None:
        weights = bytes([0, 1, 64, 128, 254, 255])
        mask_img = mask_weights_to_rgba_image(3, 2, weights)
        self.assertEqual(mask_img.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(mask_img.get_pixel(2, 1), (255, 255, 255, 255))
        decoded = RgbaImage.from_base64(mask_img.to_base64())
        self.assertEqual(extract_mask_weights(decoded), weights)

    def test_corrupt_png_and_base64_errors(self) -> None:
        valid_png = RgbaImage.blank(4, 4, (10, 20, 30, 255)).to_png_bytes()

        # Bad signature
        with self.assertRaises(PngDecodeError):
            RgbaImage.from_png_bytes(b"NOTAPNG!" + valid_png[8:])

        # Corrupted CRC (flip last byte of IHDR chunk CRC)
        bad_crc = bytearray(valid_png)
        bad_crc[8 + 4 + 4 + 13] ^= 0xFF
        with self.assertRaises(PngDecodeError):
            RgbaImage.from_png_bytes(bytes(bad_crc))

        # Truncated PNG
        with self.assertRaises(PngDecodeError):
            RgbaImage.from_png_bytes(valid_png[:-10])

        # Pixel limit protection
        with self.assertRaises(PngDecodeError):
            RgbaImage.from_png_bytes(valid_png, max_pixels=8)

        # Data URI prefix rejected in from_base64
        with self.assertRaises(Base64DecodeError):
            RgbaImage.from_base64("data:image/png;base64," + base64.b64encode(valid_png).decode())

        # Invalid base64 characters
        with self.assertRaises(Base64DecodeError):
            RgbaImage.from_base64("!!!not-base64!!!")

    def test_swar_unfilter_zero_lsb_parity_all_bpp_and_filters(self) -> None:
        # Verify SWAR Filter 1 (Sub) & Filter 2 (Up) + mixed filters match reference exact math
        for bpp in (1, 2, 3, 4):
            width, height = 37, 25
            row_bytes = width * bpp
            rows = [
                bytes([(y * 41 + i * 17 + (i ^ y)) & 0xFF for i in range(row_bytes)])
                for y in range(height)
            ]
            # Test uniform Filter 1, uniform Filter 2, and mixed Filter 0..4
            for pattern in ("all_sub", "all_up", "mixed"):
                raw_scanlines = bytearray()
                prev = bytes(row_bytes)
                for y, row in enumerate(rows):
                    if pattern == "all_sub":
                        ftype = 1
                    elif pattern == "all_up":
                        ftype = 2
                    else:
                        ftype = y % 5
                    raw_scanlines.append(ftype)
                    for i in range(row_bytes):
                        left = row[i - bpp] if i >= bpp else 0
                        up = prev[i]
                        up_left = prev[i - bpp] if i >= bpp else 0
                        if ftype == 0:
                            val = row[i]
                        elif ftype == 1:
                            val = (row[i] - left) & 0xFF
                        elif ftype == 2:
                            val = (row[i] - up) & 0xFF
                        elif ftype == 3:
                            val = (row[i] - ((left + up) >> 1)) & 0xFF
                        else:
                            val = (row[i] - _paeth_predictor(left, up, up_left)) & 0xFF
                        raw_scanlines.append(val)
                    prev = row

                unfiltered = _unfilter_scanlines(
                    bytes(raw_scanlines), height=height, row_bytes=row_bytes, bpp=bpp
                )
                self.assertEqual(
                    bytes(unfiltered),
                    b"".join(rows),
                    f"Mismatch for bpp={bpp}, pattern={pattern}",
                )

    def test_indexed_out_of_range_palette_index_rejected(self) -> None:
        plte = bytes([10, 20, 30, 40, 50, 60])
        bad_idx_png = _encode_custom_png(
            2,
            1,
            8,
            3,
            b"\x00\x00\x05",
            extra_chunks=[(b"PLTE", plte)],
        )
        with self.assertRaises(PngDecodeError):
            RgbaImage.from_png_bytes(bad_idx_png)

    def test_pillow_vs_stdlib_zero_lsb_parity_if_installed(self) -> None:
        backends = codec_backends()
        if not backends["pillow"]:
            self.skipTest("Pillow not installed on this host")
        from PIL import Image as pil_image_mod  # type: ignore[import-not-found]

        # Test color types 6 (RGBA), 4 (Gray+Alpha), 2 (RGB), 0 (Grayscale)
        cases = [
            (6, 4, bytes([(i * 13) & 0xFF for i in range(16 * 16 * 4)])),
            (4, 2, bytes([(i * 19) & 0xFF for i in range(16 * 16 * 2)])),
            (2, 3, bytes([(i * 23) & 0xFF for i in range(16 * 16 * 3)])),
            (0, 1, bytes([(i * 29) & 0xFF for i in range(16 * 16)])),
        ]
        for color_type, bpp, pixels in cases:
            row_bytes = 16 * bpp
            raw = bytearray()
            for y in range(16):
                raw.append(y % 5)
                row = pixels[y * row_bytes : (y + 1) * row_bytes]
                prev = pixels[(y - 1) * row_bytes : y * row_bytes] if y > 0 else bytes(row_bytes)
                ftype = y % 5
                for i in range(row_bytes):
                    left = row[i - bpp] if i >= bpp else 0
                    up = prev[i]
                    up_left = prev[i - bpp] if i >= bpp else 0
                    if ftype == 0:
                        val = row[i]
                    elif ftype == 1:
                        val = (row[i] - left) & 0xFF
                    elif ftype == 2:
                        val = (row[i] - up) & 0xFF
                    elif ftype == 3:
                        val = (row[i] - ((left + up) >> 1)) & 0xFF
                    else:
                        val = (row[i] - _paeth_predictor(left, up, up_left)) & 0xFF
                    raw.append(val)
            png_bytes = _encode_custom_png(16, 16, 8, color_type, bytes(raw))
            parsed = _validate_and_parse_png_chunks(png_bytes, max_pixels=1024)
            self.assertTrue(_can_use_pillow_decode(parsed))
            stdlib_px = _decode_png_pixels_stdlib(parsed)
            pillow_px = _decode_png_pixels_pillow(png_bytes, parsed, pil_image_mod)
            self.assertEqual(pillow_px, stdlib_px, f"0-LSB parity mismatch for color_type={color_type}")


if __name__ == "__main__":
    unittest.main()
