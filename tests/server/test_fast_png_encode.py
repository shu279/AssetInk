"""Tests for mode-aware fast lossless PNG encoding in server.protocol."""

from __future__ import annotations

import base64
import struct
import time
import unittest
import zlib

from server.png_codec import PNG_SIGNATURE, RgbaImage, decode_png_rgba, encode_png_rgba
from server.protocol import (
    DEFAULT_PNG_COMPRESS_LEVEL,
    FAST_PNG_COMPRESS_LEVEL,
    GenerateResponse,
    StageTimings,
    default_mock_capabilities,
    parse_generate_request,
    parse_generate_response,
    png_compress_level_for_mode,
    serialize_generate_request,
)


def _make_rich_rgba_image(width: int, height: int) -> RgbaImage:
    """Build a deterministic rich RGBA image with alpha=0, semi-transparent gradients, and textures."""
    buf = bytearray(width * height * 4)
    idx = 0
    for y in range(height):
        for x in range(width):
            if (x < width // 8 and y < height // 8) or ((x + y) % 97 == 0):
                # Fully transparent pixels with varied RGB to test 0-LSB straight-alpha identity
                buf[idx] = (x * 7) & 0xFF
                buf[idx + 1] = (y * 13) & 0xFF
                buf[idx + 2] = ((x ^ y) * 5) & 0xFF
                buf[idx + 3] = 0
            elif y < height // 2:
                # Semi-transparent gradient
                buf[idx] = (x * 255 // max(1, width - 1)) & 0xFF
                buf[idx + 1] = (y * 255 // max(1, height - 1)) & 0xFF
                buf[idx + 2] = ((x * 3 + y * 5) ^ (x >> 2)) & 0xFF
                buf[idx + 3] = 1 + ((x + y) % 254)
            else:
                # Opaque textured region
                buf[idx] = ((x * 11 + y * 3) ^ (y >> 1)) & 0xFF
                buf[idx + 1] = ((x * 5 + y * 17) ^ (x >> 1)) & 0xFF
                buf[idx + 2] = ((x ^ y) * 9 + (x & 0x1F)) & 0xFF
                buf[idx + 3] = 255
            idx += 4
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _assert_valid_rgba_png_chunks(
    testcase: unittest.TestCase,
    png_bytes: bytes,
    expected_width: int,
    expected_height: int,
) -> None:
    testcase.assertTrue(png_bytes.startswith(PNG_SIGNATURE))
    pos = len(PNG_SIGNATURE)
    chunk_types: list[bytes] = []
    ihdr_data = b""
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        pos += 4
        ctype = png_bytes[pos : pos + 4]
        pos += 4
        cdata = png_bytes[pos : pos + length]
        pos += length
        expected_crc = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        pos += 4
        actual_crc = (zlib.crc32(cdata, zlib.crc32(ctype)) & 0xFFFFFFFF)
        testcase.assertEqual(actual_crc, expected_crc, f"CRC mismatch on chunk {ctype!r}")
        chunk_types.append(ctype)
        if ctype == b"IHDR":
            ihdr_data = cdata
    testcase.assertEqual(pos, len(png_bytes))
    testcase.assertEqual(chunk_types[0], b"IHDR")
    testcase.assertIn(b"IDAT", chunk_types)
    testcase.assertEqual(chunk_types[-1], b"IEND")
    w, h, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", ihdr_data)
    testcase.assertEqual((w, h, bit_depth, color_type, comp, filt, interlace), (expected_width, expected_height, 8, 6, 0, 0, 0))


class FastPngEncodeTests(unittest.TestCase):
    def test_png_compress_level_for_mode(self) -> None:
        self.assertEqual(png_compress_level_for_mode("preview"), FAST_PNG_COMPRESS_LEVEL)
        self.assertEqual(png_compress_level_for_mode("stream_preview"), FAST_PNG_COMPRESS_LEVEL)
        self.assertEqual(png_compress_level_for_mode("finish"), DEFAULT_PNG_COMPRESS_LEVEL)
        self.assertEqual(png_compress_level_for_mode("final_render"), DEFAULT_PNG_COMPRESS_LEVEL)
        self.assertEqual(png_compress_level_for_mode("preview", compress_level=6), 6)
        self.assertEqual(png_compress_level_for_mode("finish", compress_level=1), 1)
        for bad in (-1, 10, True, "1"):
            with self.assertRaises(ValueError):
                png_compress_level_for_mode("preview", compress_level=bad)  # type: ignore[arg-type]

    def test_zero_lsb_lossless_roundtrip_512_and_1024(self) -> None:
        for size in (512, 1024):
            with self.subTest(size=size):
                img = _make_rich_rgba_image(size, size)
                png_l1 = encode_png_rgba(img, compress_level=1)
                png_l6 = encode_png_rgba(img, compress_level=6)

                _assert_valid_rgba_png_chunks(self, png_l1, size, size)
                _assert_valid_rgba_png_chunks(self, png_l6, size, size)

                dec_l1 = decode_png_rgba(png_l1)
                dec_l6 = decode_png_rgba(png_l6)
                self.assertEqual(dec_l1.width, size)
                self.assertEqual(dec_l1.height, size)
                self.assertEqual(dec_l1.pixels, img.pixels)
                self.assertEqual(dec_l6.pixels, img.pixels)
                self.assertEqual(dec_l1.pixels, dec_l6.pixels)

    def test_generate_response_to_dict_mode_aware_encoding(self) -> None:
        img = _make_rich_rgba_image(128, 128)
        timings = StageTimings(queue_ms=0.5, preprocess_ms=1.0, gpu_ms=10.0, encode_ms=2.0, total_ms=13.5)

        expected_fast_b64 = img.to_base64(compress_level=1)
        expected_default_b64 = img.to_base64(compress_level=6)

        for mode, expected_b64 in (
            ("preview", expected_fast_b64),
            ("stream_preview", expected_fast_b64),
            ("finish", expected_default_b64),
            ("final_render", expected_default_b64),
        ):
            with self.subTest(mode=mode):
                resp = GenerateResponse(
                    request_id=f"req-{mode}",
                    layer_id="layer_1",
                    edit_revision=1,
                    mode=mode,
                    status="ok",
                    image=img,
                    applied_settings={"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
                    timings=timings,
                )
                payload = resp.to_dict()
                self.assertEqual(payload["image_png_base64"], expected_b64)
                raw_png = base64.b64decode(payload["image_png_base64"], validate=True)
                _assert_valid_rgba_png_chunks(self, raw_png, 128, 128)
                parsed = parse_generate_response(payload)
                self.assertEqual(parsed.image.pixels, img.pixels)

        # Explicit compress_level override and pre-encoded image_png_base64 passthrough
        resp_preview = GenerateResponse(
            request_id="req-override",
            layer_id="layer_1",
            edit_revision=2,
            mode="preview",
            status="ok",
            image=img,
            applied_settings={},
            timings=timings,
        )
        self.assertEqual(resp_preview.to_dict(compress_level=6)["image_png_base64"], expected_default_b64)
        self.assertEqual(
            resp_preview.to_dict(image_png_base64=expected_default_b64)["image_png_base64"],
            expected_default_b64,
        )

    def test_serialize_generate_request_mode_aware_lossless(self) -> None:
        caps = default_mock_capabilities(enable_stream_preview=True)
        img = _make_rich_rgba_image(64, 64)
        for mode, expected_level in (("preview", 1), ("stream_preview", 1), ("finish", 6)):
            with self.subTest(mode=mode):
                req_dict = {
                    "request_id": f"req-ser-{mode}",
                    "layer_id": "layer_1",
                    "edit_revision": 1,
                    "mode": mode,
                    "image_png_base64": img.to_base64(compress_level=expected_level),
                    "global_prompt": "matte ceramic",
                    "materials": [],
                    "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
                }
                parsed = parse_generate_request(req_dict, caps)
                serialized = serialize_generate_request(parsed)
                self.assertEqual(
                    serialized["image_png_base64"],
                    parsed.image.to_base64(compress_level=expected_level),
                )
                reparsed = parse_generate_request(serialized, caps)
                self.assertEqual(reparsed.image.pixels, parsed.image.pixels)

    def test_cpu_encode_speedup_measurement(self) -> None:
        for size in (512, 1024):
            img = _make_rich_rgba_image(size, size)
            t0 = time.perf_counter()
            b6 = img.to_png_bytes(compress_level=6)
            ms_l6 = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            b1 = img.to_png_bytes(compress_level=1)
            ms_l1 = (time.perf_counter() - t1) * 1000.0

            self.assertGreater(len(b6), 0)
            self.assertGreater(len(b1), 0)
            self.assertEqual(decode_png_rgba(b1).pixels, img.pixels)
            self.assertLess(ms_l1, ms_l6)

    def test_filtered_512_decode_zero_lsb_parity(self) -> None:
        width, height = 512, 16
        row_bytes = width * 4
        img = _make_rich_rgba_image(width, height)
        for ftype in (1, 2):
            raw = bytearray()
            prev = bytes(row_bytes)
            for y in range(height):
                row = img.pixels[y * row_bytes : (y + 1) * row_bytes]
                raw.append(ftype)
                if ftype == 1:
                    for i in range(row_bytes):
                        left = row[i - 4] if i >= 4 else 0
                        raw.append((row[i] - left) & 0xFF)
                else:
                    for i in range(row_bytes):
                        raw.append((row[i] - prev[i]) & 0xFF)
                prev = row
            ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
            idat = zlib.compress(bytes(raw), 1)
            png_bytes = (
                PNG_SIGNATURE
                + struct.pack(">I", len(ihdr))
                + b"IHDR"
                + ihdr
                + struct.pack(">I", zlib.crc32(ihdr, zlib.crc32(b"IHDR")) & 0xFFFFFFFF)
                + struct.pack(">I", len(idat))
                + b"IDAT"
                + idat
                + struct.pack(">I", zlib.crc32(idat, zlib.crc32(b"IDAT")) & 0xFFFFFFFF)
                + struct.pack(">I", 0)
                + b"IEND"
                + struct.pack(">I", zlib.crc32(b"", zlib.crc32(b"IEND")) & 0xFFFFFFFF)
            )
            decoded = decode_png_rgba(png_bytes)
            self.assertEqual(decoded.pixels, img.pixels, f"0-LSB mismatch on filter={ftype}")


if __name__ == "__main__":
    unittest.main()
