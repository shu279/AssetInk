"""Pure-Python 3.12 standard-library PNG encoder and decoder for AssetInk.

Supports:
- Decoding 8-bit RGBA (color type 6), RGB (2), Grayscale (0), Grayscale+Alpha (4),
  and Indexed/PLTE (3) PNGs, plus 1/2/4-bit Grayscale and Indexed PNGs, with all
  five PNG scanline filters (None, Sub, Up, Average, Paeth) and optional tRNS.
- Encoding canonical 8-bit RGBA straight-alpha PNGs (color type 6, bit depth 8,
  sRGB chunk) with deterministic output.
- Extracting mask coverage weights (0..255) from canonical RGBA white-with-alpha
  masks `(255, 255, 255, m)` / `(0, 0, 0, 0)` as well as 8-bit grayscale masks.
"""

from __future__ import annotations

import base64
import binascii
import struct
import zlib
from dataclasses import dataclass

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_MAX_PIXELS = 4096 * 4096


class PngDecodeError(ValueError):
    """Raised when PNG bytes or base64 data are malformed or unsupported."""


class Base64DecodeError(ValueError):
    """Raised when a base64 PNG field is malformed or uses a data URI prefix."""


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _pack_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _unfilter_scanlines(
    raw: bytes,
    height: int,
    row_bytes: int,
    bpp: int,
) -> bytearray:
    expected = (row_bytes + 1) * height
    if len(raw) != expected:
        raise PngDecodeError(
            f"Decompressed PNG image data size mismatch: got {len(raw)}, expected {expected}"
        )

    out = bytearray(height * row_bytes)
    prev = bytes(row_bytes)
    in_pos = 0
    out_pos = 0

    for _ in range(height):
        filter_type = raw[in_pos]
        in_pos += 1
        scan = raw[in_pos : in_pos + row_bytes]
        in_pos += row_bytes

        if filter_type == 0:
            recon = bytearray(scan)
        elif filter_type == 1:
            recon = bytearray(row_bytes)
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + left) & 0xFF
        elif filter_type == 2:
            recon = bytearray(row_bytes)
            for i in range(row_bytes):
                recon[i] = (scan[i] + prev[i]) & 0xFF
        elif filter_type == 3:
            recon = bytearray(row_bytes)
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            recon = bytearray(row_bytes)
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev[i]
                up_left = prev[i - bpp] if i >= bpp else 0
                recon[i] = (scan[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise PngDecodeError(f"Unsupported PNG filter type: {filter_type}")

        out[out_pos : out_pos + row_bytes] = recon
        out_pos += row_bytes
        prev = recon

    return out


def _unpack_subbyte_row(
    row: memoryview,
    width: int,
    bit_depth: int,
) -> list[int]:
    values: list[int] = []
    mask = (1 << bit_depth) - 1
    samples_per_byte = 8 // bit_depth
    for byte in row:
        for shift_idx in range(samples_per_byte):
            if len(values) == width:
                return values
            shift = 8 - bit_depth * (shift_idx + 1)
            values.append((byte >> shift) & mask)
    return values


def decode_base64_png_bytes(b64_str: str) -> bytes:
    """Decode raw standard Base64 string to PNG bytes (rejects data URI prefixes)."""
    if not isinstance(b64_str, str) or not b64_str.strip():
        raise Base64DecodeError("Base64 PNG string must be a non-empty string")
    stripped = b64_str.strip()
    if stripped.startswith("data:"):
        raise Base64DecodeError(
            "Base64 PNG field must be raw standard Base64 without a 'data:image/png;base64,' prefix"
        )
    try:
        return base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Base64DecodeError(f"Invalid Base64 data: {exc}") from exc


@dataclass(frozen=True)
class RgbaImage:
    """8-bit/channel straight-alpha RGBA image in row-major top-left order."""

    width: int
    height: int
    pixels: bytes
    source_color_type: int = 6
    source_bit_depth: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.width, int) or isinstance(self.width, bool) or self.width <= 0:
            raise ValueError(f"width must be a positive integer, got {self.width!r}")
        if not isinstance(self.height, int) or isinstance(self.height, bool) or self.height <= 0:
            raise ValueError(f"height must be a positive integer, got {self.height!r}")
        expected_len = self.width * self.height * 4
        if not isinstance(self.pixels, (bytes, bytearray)) or len(self.pixels) != expected_len:
            raise ValueError(
                f"pixels must be {expected_len} bytes for {self.width}x{self.height} RGBA, "
                f"got {len(self.pixels) if isinstance(self.pixels, (bytes, bytearray)) else type(self.pixels).__name__}"
            )
        if isinstance(self.pixels, bytearray):
            object.__setattr__(self, "pixels", bytes(self.pixels))

    @classmethod
    def blank(cls, width: int, height: int, rgba: tuple[int, int, int, int] = (0, 0, 0, 0)) -> "RgbaImage":
        pixel = bytes(rgba)
        return cls(width=width, height=height, pixels=pixel * (width * height))

    def get_pixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError(f"Pixel ({x}, {y}) out of bounds for {self.width}x{self.height}")
        idx = (y * self.width + x) * 4
        p = self.pixels
        return (p[idx], p[idx + 1], p[idx + 2], p[idx + 3])

    def normalize_transparent(self) -> "RgbaImage":
        """Normalize every fully transparent pixel (A == 0) to (0, 0, 0, 0)."""
        src = self.pixels
        buf = bytearray(src)
        for idx in range(0, len(buf), 4):
            if buf[idx + 3] == 0:
                buf[idx] = 0
                buf[idx + 1] = 0
                buf[idx + 2] = 0
        return RgbaImage(
            width=self.width,
            height=self.height,
            pixels=bytes(buf),
            source_color_type=self.source_color_type,
            source_bit_depth=self.source_bit_depth,
        )

    def to_png_bytes(self, compress_level: int = 6) -> bytes:
        """Encode as canonical 8-bit RGBA straight-alpha PNG with sRGB chunk."""
        row_bytes = self.width * 4
        raw = bytearray(self.height * (row_bytes + 1))
        src = memoryview(self.pixels)
        dst_pos = 0
        for y in range(self.height):
            raw[dst_pos] = 0  # Filter type 0 (None) for speed and determinism
            dst_pos += 1
            row_start = y * row_bytes
            raw[dst_pos : dst_pos + row_bytes] = src[row_start : row_start + row_bytes]
            dst_pos += row_bytes

        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 6, 0, 0, 0)
        srgb = b"\x00"  # Perceptual rendering intent
        idat = zlib.compress(bytes(raw), level=compress_level)
        return (
            PNG_SIGNATURE
            + _pack_chunk(b"IHDR", ihdr)
            + _pack_chunk(b"sRGB", srgb)
            + _pack_chunk(b"IDAT", idat)
            + _pack_chunk(b"IEND", b"")
        )

    def to_base64(self, compress_level: int = 6) -> str:
        return base64.b64encode(self.to_png_bytes(compress_level=compress_level)).decode("ascii")

    @classmethod
    def from_png_bytes(
        cls,
        data: bytes,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> "RgbaImage":
        if not isinstance(data, (bytes, bytearray)) or len(data) < len(PNG_SIGNATURE) + 12:
            raise PngDecodeError("Input is too short to be a valid PNG")
        if data[:8] != PNG_SIGNATURE:
            raise PngDecodeError("Invalid PNG signature")

        pos = 8
        total_len = len(data)
        ihdr_parsed = False
        width = 0
        height = 0
        bit_depth = 0
        color_type = 0
        palette: list[tuple[int, int, int]] | None = None
        trns: bytes | None = None
        idat_parts: list[bytes] = []
        seen_iend = False

        while pos < total_len:
            if pos + 12 > total_len:
                raise PngDecodeError("Truncated PNG chunk header")
            chunk_len = struct.unpack(">I", data[pos : pos + 4])[0]
            chunk_type = bytes(data[pos + 4 : pos + 8])
            data_start = pos + 8
            data_end = data_start + chunk_len
            crc_end = data_end + 4
            if crc_end > total_len:
                raise PngDecodeError(f"Truncated PNG chunk {chunk_type!r}")

            chunk_data = bytes(data[data_start:data_end])
            expected_crc = struct.unpack(">I", data[data_end:crc_end])[0]
            actual_crc = zlib.crc32(chunk_data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise PngDecodeError(
                    f"CRC mismatch in PNG chunk {chunk_type!r}: "
                    f"expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
                )
            pos = crc_end

            if not ihdr_parsed:
                if chunk_type != b"IHDR" or chunk_len != 13:
                    raise PngDecodeError("First PNG chunk must be a 13-byte IHDR")
                width, height, bit_depth, color_type, compression, filter_method, interlace = (
                    struct.unpack(">IIBBBBB", chunk_data)
                )
                if width <= 0 or height <= 0:
                    raise PngDecodeError(f"Invalid PNG dimensions: {width}x{height}")
                if width * height > max_pixels:
                    raise PngDecodeError(
                        f"PNG pixel count {width * height} exceeds limit {max_pixels}"
                    )
                if compression != 0 or filter_method != 0:
                    raise PngDecodeError(
                        f"Unsupported PNG compression/filter method: {compression}/{filter_method}"
                    )
                if interlace != 0:
                    raise PngDecodeError("Interlaced (Adam7) PNGs are not supported")
                if color_type == 6 and bit_depth != 8:
                    raise PngDecodeError(f"Unsupported RGBA bit depth: {bit_depth}")
                elif color_type == 2 and bit_depth != 8:
                    raise PngDecodeError(f"Unsupported RGB bit depth: {bit_depth}")
                elif color_type == 4 and bit_depth != 8:
                    raise PngDecodeError(f"Unsupported Grayscale+Alpha bit depth: {bit_depth}")
                elif color_type in (0, 3) and bit_depth not in (1, 2, 4, 8):
                    raise PngDecodeError(
                        f"Unsupported bit depth {bit_depth} for color type {color_type}"
                    )
                elif color_type not in (0, 2, 3, 4, 6):
                    raise PngDecodeError(f"Unsupported PNG color type: {color_type}")
                ihdr_parsed = True
                continue

            if chunk_type == b"PLTE":
                if chunk_len == 0 or chunk_len % 3 != 0:
                    raise PngDecodeError("Invalid PLTE chunk length")
                palette = [
                    (chunk_data[i], chunk_data[i + 1], chunk_data[i + 2])
                    for i in range(0, chunk_len, 3)
                ]
            elif chunk_type == b"tRNS":
                trns = chunk_data
            elif chunk_type == b"IDAT":
                idat_parts.append(chunk_data)
            elif chunk_type == b"IEND":
                if chunk_len != 0:
                    raise PngDecodeError("IEND chunk must be empty")
                seen_iend = True
                break

        if not ihdr_parsed or not seen_iend:
            raise PngDecodeError("PNG missing required IHDR or IEND chunk")
        if not idat_parts:
            raise PngDecodeError("PNG missing IDAT image data")
        if color_type == 3 and palette is None:
            raise PngDecodeError("Indexed PNG (color type 3) missing PLTE chunk")

        channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
        channels = channels_map[color_type]
        bits_per_pixel = channels * bit_depth
        row_bytes = (width * bits_per_pixel + 7) // 8
        bpp = max(1, (bits_per_pixel + 7) // 8)
        expected_decompressed = (row_bytes + 1) * height

        decompressor = zlib.decompressobj()
        try:
            raw = decompressor.decompress(b"".join(idat_parts), expected_decompressed + 1)
            raw += decompressor.flush()
        except zlib.error as exc:
            raise PngDecodeError(f"Corrupt PNG zlib stream: {exc}") from exc

        if len(raw) > expected_decompressed or not decompressor.eof:
            raise PngDecodeError("Corrupt or oversized decompressed PNG IDAT stream")

        unfiltered = _unfilter_scanlines(raw, height=height, row_bytes=row_bytes, bpp=bpp)

        if color_type == 6:
            rgba = bytes(unfiltered)
        elif color_type == 2:
            trns_rgb: tuple[int, int, int] | None = None
            if trns is not None and len(trns) == 6:
                trns_rgb = (
                    struct.unpack(">H", trns[0:2])[0] & 0xFF,
                    struct.unpack(">H", trns[2:4])[0] & 0xFF,
                    struct.unpack(">H", trns[4:6])[0] & 0xFF,
                )
            out = bytearray(width * height * 4)
            dst = 0
            for i in range(0, len(unfiltered), 3):
                r, g, b = unfiltered[i], unfiltered[i + 1], unfiltered[i + 2]
                if trns_rgb is not None and (r, g, b) == trns_rgb:
                    out[dst : dst + 4] = b"\x00\x00\x00\x00"
                else:
                    out[dst] = r
                    out[dst + 1] = g
                    out[dst + 2] = b
                    out[dst + 3] = 255
                dst += 4
            rgba = bytes(out)
        elif color_type == 4:
            out = bytearray(width * height * 4)
            dst = 0
            for i in range(0, len(unfiltered), 2):
                g = unfiltered[i]
                a = unfiltered[i + 1]
                out[dst] = g
                out[dst + 1] = g
                out[dst + 2] = g
                out[dst + 3] = a
                dst += 4
            rgba = bytes(out)
        elif color_type == 0:
            trns_gray: int | None = None
            if trns is not None and len(trns) == 2:
                trns_gray = struct.unpack(">H", trns)[0]
            out = bytearray(width * height * 4)
            dst = 0
            max_val = (1 << bit_depth) - 1
            view = memoryview(unfiltered)
            for y in range(height):
                row_slice = view[y * row_bytes : (y + 1) * row_bytes]
                samples = (
                    list(row_slice)
                    if bit_depth == 8
                    else _unpack_subbyte_row(row_slice, width, bit_depth)
                )
                for s in samples:
                    if trns_gray is not None and s == trns_gray:
                        out[dst : dst + 4] = b"\x00\x00\x00\x00"
                    else:
                        g = s if bit_depth == 8 else round(s * 255 / max_val)
                        out[dst] = g
                        out[dst + 1] = g
                        out[dst + 2] = g
                        out[dst + 3] = 255
                    dst += 4
            rgba = bytes(out)
        elif color_type == 3:
            assert palette is not None
            pal_len = len(palette)
            out = bytearray(width * height * 4)
            dst = 0
            view = memoryview(unfiltered)
            for y in range(height):
                row_slice = view[y * row_bytes : (y + 1) * row_bytes]
                indices = (
                    list(row_slice)
                    if bit_depth == 8
                    else _unpack_subbyte_row(row_slice, width, bit_depth)
                )
                for idx_val in indices:
                    if idx_val >= pal_len:
                        raise PngDecodeError(f"Palette index {idx_val} out of range ({pal_len})")
                    r, g, b = palette[idx_val]
                    a = trns[idx_val] if (trns is not None and idx_val < len(trns)) else 255
                    out[dst] = r
                    out[dst + 1] = g
                    out[dst + 2] = b
                    out[dst + 3] = a
                    dst += 4
            rgba = bytes(out)
        else:
            raise PngDecodeError(f"Unsupported PNG color type: {color_type}")

        return cls(
            width=width,
            height=height,
            pixels=rgba,
            source_color_type=color_type,
            source_bit_depth=bit_depth,
        )

    @classmethod
    def from_base64(
        cls,
        b64_str: str,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> "RgbaImage":
        raw_bytes = decode_base64_png_bytes(b64_str)
        return cls.from_png_bytes(raw_bytes, max_pixels=max_pixels)


def extract_mask_weights(mask_image: RgbaImage) -> bytes:
    """Extract per-pixel 0..255 mask weights from canonical RGBA or grayscale mask PNG.

    Uses exact rounded `((R + G + B) / 3) * A / 255`:
    - Canonical RGBA `(255, 255, 255, m)` -> `m`
    - Transparent outside `(0, 0, 0, 0)` -> `0`
    - Opaque B&W `(m, m, m, 255)` -> `m`
    - 8-bit Grayscale PNG decoded to `(m, m, m, 255)` -> `m`
    """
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


def mask_weights_to_rgba_image(width: int, height: int, weights: bytes) -> RgbaImage:
    """Encode 0..255 mask weights into canonical RGBA `(255, 255, 255, m)` / `(0, 0, 0, 0)`."""
    if len(weights) != width * height:
        raise ValueError(f"weights length {len(weights)} does not match {width}x{height}")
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
