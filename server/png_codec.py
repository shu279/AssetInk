"""PNG encoder/decoder and mask helpers for AssetInk with optional Pillow/NumPy fast paths.

Supports:
- Decoding 8-bit RGBA (color type 6), RGB (2), Grayscale (0), Grayscale+Alpha (4),
  and Indexed/PLTE (3) PNGs, plus 1/2/4-bit Grayscale and Indexed PNGs, with all
  five PNG scanline filters (None, Sub, Up, Average, Paeth) and optional tRNS.
- Encoding canonical 8-bit RGBA straight-alpha PNGs (color type 6, bit depth 8)
  with deterministic output.
- Extracting mask coverage weights (0..255) from canonical RGBA white-with-alpha
  masks `(255, 255, 255, m)` / `(0, 0, 0, 0)` as well as 8-bit grayscale masks.
- Automatic Pillow / NumPy acceleration when installed while preserving full
  chunk/CRC/IHDR validation, exact error types, straight-alpha bit identity,
  and a zero-dependency Python 3.12 standard-library fallback.
"""

from __future__ import annotations

import base64
import binascii
import io
import struct
import zlib
from dataclasses import dataclass
from typing import Any

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

try:
    from PIL import Image as _PIL_IMAGE  # type: ignore[import-not-found]
except ImportError:
    _PIL_IMAGE = None

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_MAX_PIXELS = 4096 * 4096
_PIL_SAFE_MAX_PIXELS = 89_000_000

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255


class PngDecodeError(ValueError):
    """Raised when PNG bytes or base64 data are malformed or unsupported."""


class Base64DecodeError(ValueError):
    """Raised when a base64 PNG field is malformed or uses a data URI prefix."""


def codec_backends() -> dict[str, bool]:
    """Report which optional native acceleration libraries are currently active."""
    return {
        "numpy": _NP is not None,
        "pillow": _PIL_IMAGE is not None,
    }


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
) -> bytes | bytearray:
    expected = (row_bytes + 1) * height
    if len(raw) != expected:
        raise PngDecodeError(
            f"Decompressed PNG image data size mismatch: got {len(raw)}, expected {expected}"
        )

    # Fast path when every scanline uses Filter 0 (None) — common for AssetInk / canonical PNGs
    stride = row_bytes + 1
    if raw[0::stride] == b"\x00" * height:
        if _NP is not None:
            arr = _NP.frombuffer(raw, dtype=_NP.uint8).reshape(height, stride)[:, 1:]
            return arr.tobytes()
        out = bytearray(height * row_bytes)
        raw_view = memoryview(raw)
        in_pos = 1
        out_pos = 0
        for _ in range(height):
            out[out_pos : out_pos + row_bytes] = raw_view[in_pos : in_pos + row_bytes]
            in_pos += stride
            out_pos += row_bytes
        return out

    # Fast path when every scanline uses Filter 2 (Up) and NumPy is available
    if _NP is not None and raw[0::stride] == b"\x02" * height:
        arr = _NP.frombuffer(raw, dtype=_NP.uint8).reshape(height, stride)[:, 1:]
        return _NP.cumsum(arr, axis=0, dtype=_NP.uint8).tobytes()

    out = bytearray(height * row_bytes)
    raw_view = memoryview(raw)
    prev: bytes | bytearray = bytes(row_bytes)
    prev_i: int | None = 0
    in_pos = 0
    out_pos = 0

    # Lazily initialized SWAR constants for C-speed bytewise Filter 1 (Sub) & Filter 2 (Up)
    mask7 = 0
    mask8 = 0
    full_mask = 0
    sub_shifts: list[int] | None = None

    for _ in range(height):
        filter_type = raw[in_pos]
        in_pos += 1
        scan_end = in_pos + row_bytes

        if filter_type == 0:
            recon_slice = raw_view[in_pos:scan_end]
            out[out_pos : out_pos + row_bytes] = recon_slice
            prev = out[out_pos : out_pos + row_bytes]
            prev_i = None
            in_pos = scan_end
            out_pos += row_bytes
            continue

        if filter_type == 1:
            if _NP is not None and row_bytes % bpp == 0:
                scan_arr = _NP.frombuffer(
                    raw_view[in_pos:scan_end], dtype=_NP.uint8
                ).reshape(-1, bpp)
                recon_bytes = _NP.cumsum(scan_arr, axis=0, dtype=_NP.uint8).tobytes()
            else:
                if sub_shifts is None:
                    if mask7 == 0:
                        mask7 = int.from_bytes(b"\x7f" * row_bytes, "little")
                        mask8 = int.from_bytes(b"\x80" * row_bytes, "little")
                    total_bits = row_bytes * 8
                    full_mask = (1 << total_bits) - 1
                    sub_shifts = []
                    step = bpp * 8
                    while step < total_bits:
                        sub_shifts.append(step)
                        step <<= 1
                x = int.from_bytes(raw_view[in_pos:scan_end], "little")
                for sh in sub_shifts:
                    y = (x << sh) & full_mask
                    x = ((x & mask7) + (y & mask7)) ^ ((x ^ y) & mask8)
                prev_i = x
                recon_bytes = x.to_bytes(row_bytes, "little")
            out[out_pos : out_pos + row_bytes] = recon_bytes
            prev = recon_bytes
            if _NP is not None:
                prev_i = None
            in_pos = scan_end
            out_pos += row_bytes
            continue

        if filter_type == 2:
            if mask7 == 0:
                mask7 = int.from_bytes(b"\x7f" * row_bytes, "little")
                mask8 = int.from_bytes(b"\x80" * row_bytes, "little")
            if prev_i is None:
                prev_i = int.from_bytes(prev, "little")
            si = int.from_bytes(raw_view[in_pos:scan_end], "little")
            prev_i = ((si & mask7) + (prev_i & mask7)) ^ ((si ^ prev_i) & mask8)
            recon_bytes = prev_i.to_bytes(row_bytes, "little")
            out[out_pos : out_pos + row_bytes] = recon_bytes
            prev = recon_bytes
            in_pos = scan_end
            out_pos += row_bytes
            continue

        scan = raw_view[in_pos:scan_end]
        in_pos = scan_end
        recon = bytearray(row_bytes)

        if filter_type == 3:
            for i in range(bpp):
                recon[i] = (scan[i] + (prev[i] >> 1)) & 0xFF
            for i in range(bpp, row_bytes):
                recon[i] = (scan[i] + ((recon[i - bpp] + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            for i in range(bpp):
                recon[i] = (scan[i] + prev[i]) & 0xFF
            for i in range(bpp, row_bytes):
                a = recon[i - bpp]
                b = prev[i]
                c = prev[i - bpp]
                p = a + b - c
                pa = p - a
                if pa < 0:
                    pa = -pa
                pb = p - b
                if pb < 0:
                    pb = -pb
                pc = p - c
                if pc < 0:
                    pc = -pc
                if pa <= pb and pa <= pc:
                    pred = a
                elif pb <= pc:
                    pred = b
                else:
                    pred = c
                recon[i] = (scan[i] + pred) & 0xFF
        else:
            raise PngDecodeError(f"Unsupported PNG filter type: {filter_type}")

        out[out_pos : out_pos + row_bytes] = recon
        out_pos += row_bytes
        prev = recon
        prev_i = None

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
    if not isinstance(b64_str, str):
        raise Base64DecodeError("Base64 PNG string must be a non-empty string")
    stripped = b64_str.strip()
    if not stripped:
        raise Base64DecodeError("Base64 PNG string must be a non-empty string")
    if stripped.startswith("data:"):
        raise Base64DecodeError(
            "Base64 PNG field must be raw standard Base64 without a 'data:image/png;base64,' prefix"
        )
    try:
        return base64.b64decode(stripped, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise Base64DecodeError(f"Invalid Base64 data: {exc}") from exc


@dataclass(frozen=True)
class _ParsedPngChunks:
    width: int
    height: int
    bit_depth: int
    color_type: int
    palette: list[tuple[int, int, int]] | None
    trns: bytes | None
    idat_parts: list[bytes]
    iend_end: int


def _validate_and_parse_png_chunks(
    data: bytes | bytearray,
    max_pixels: int,
) -> _ParsedPngChunks:
    """Strictly validate PNG signature, IHDR, every chunk CRC32, PLTE/IDAT/IEND."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < len(PNG_SIGNATURE) + 12:
        raise PngDecodeError("Input is too short to be a valid PNG")
    if data[:8] != PNG_SIGNATURE:
        raise PngDecodeError("Invalid PNG signature")

    view = memoryview(data)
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
        chunk_len = struct.unpack_from(">I", view, pos)[0]
        chunk_type = bytes(view[pos + 4 : pos + 8])
        data_start = pos + 8
        data_end = data_start + chunk_len
        crc_end = data_end + 4
        if crc_end > total_len:
            raise PngDecodeError(f"Truncated PNG chunk {chunk_type!r}")

        chunk_view = view[data_start:data_end]
        expected_crc = struct.unpack_from(">I", view, data_end)[0]
        actual_crc = zlib.crc32(chunk_view, zlib.crc32(chunk_type)) & 0xFFFFFFFF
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
                struct.unpack_from(">IIBBBBB", chunk_view, 0)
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
            chunk_data = bytes(chunk_view)
            palette = [
                (chunk_data[i], chunk_data[i + 1], chunk_data[i + 2])
                for i in range(0, chunk_len, 3)
            ]
        elif chunk_type == b"tRNS":
            trns = bytes(chunk_view)
        elif chunk_type == b"IDAT":
            idat_parts.append(bytes(chunk_view))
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

    return _ParsedPngChunks(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        palette=palette,
        trns=trns,
        idat_parts=idat_parts,
        iend_end=pos,
    )


def _can_use_pillow_decode(parsed: _ParsedPngChunks) -> bool:
    """Return True only when Pillow produces 100% bit-for-bit identical straight-alpha RGBA."""
    if parsed.width * parsed.height > _PIL_SAFE_MAX_PIXELS:
        return False
    if parsed.bit_depth != 8:
        return False
    if parsed.color_type in (6, 4):
        return True
    if parsed.color_type in (2, 0) and parsed.trns is None:
        return True
    return False


def _decode_png_pixels_pillow(
    data: bytes | bytearray,
    parsed: _ParsedPngChunks,
    pil_image_mod: Any,
) -> bytes:
    """Decode validated standard 8-bit PNG pixels via Pillow while preserving straight alpha."""
    png_slice = (
        data
        if (parsed.iend_end == len(data) and isinstance(data, bytes))
        else bytes(memoryview(data)[: parsed.iend_end])
    )
    try:
        with pil_image_mod.open(io.BytesIO(png_slice)) as pil_img:
            pil_img.load()
            if pil_img.size != (parsed.width, parsed.height):
                raise PngDecodeError(
                    f"Decoded PNG dimensions {pil_img.size} do not match IHDR "
                    f"{(parsed.width, parsed.height)}"
                )
            rgba_img = pil_img if pil_img.mode == "RGBA" else pil_img.convert("RGBA")
            rgba = rgba_img.tobytes()
    except PngDecodeError:
        raise
    except (OSError, ValueError, SyntaxError, EOFError, zlib.error) as exc:
        raise PngDecodeError(f"Failed to decode PNG image data: {exc}") from exc

    expected_len = parsed.width * parsed.height * 4
    if len(rgba) != expected_len:
        raise PngDecodeError(
            f"Decoded RGBA byte count mismatch: got {len(rgba)}, expected {expected_len}"
        )
    return rgba


def _decode_png_pixels_stdlib(parsed: _ParsedPngChunks) -> bytes:
    """Decode validated PNG chunks to 8-bit straight-alpha RGBA bytes via stdlib/NumPy."""
    width = parsed.width
    height = parsed.height
    bit_depth = parsed.bit_depth
    color_type = parsed.color_type
    palette = parsed.palette
    trns = parsed.trns

    channels_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    channels = channels_map[color_type]
    bits_per_pixel = channels * bit_depth
    row_bytes = (width * bits_per_pixel + 7) // 8
    bpp = max(1, (bits_per_pixel + 7) // 8)
    expected_decompressed = (row_bytes + 1) * height

    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(b"".join(parsed.idat_parts), expected_decompressed + 1)
        raw += decompressor.flush()
    except zlib.error as exc:
        raise PngDecodeError(f"Corrupt PNG zlib stream: {exc}") from exc

    if len(raw) > expected_decompressed or not decompressor.eof:
        raise PngDecodeError("Corrupt or oversized decompressed PNG IDAT stream")

    unfiltered = _unfilter_scanlines(raw, height=height, row_bytes=row_bytes, bpp=bpp)
    total_pixels = width * height

    if color_type == 6:
        return unfiltered if isinstance(unfiltered, bytes) else bytes(unfiltered)

    if color_type == 2:
        trns_rgb: tuple[int, int, int] | None = None
        if trns is not None and len(trns) == 6:
            trns_rgb = (
                struct.unpack(">H", trns[0:2])[0] & 0xFF,
                struct.unpack(">H", trns[2:4])[0] & 0xFF,
                struct.unpack(">H", trns[4:6])[0] & 0xFF,
            )
        if trns_rgb is None:
            if _NP is not None:
                rgb_arr = _NP.frombuffer(unfiltered, dtype=_NP.uint8).reshape(total_pixels, 3)
                out_arr = _NP.empty((total_pixels, 4), dtype=_NP.uint8)
                out_arr[:, :3] = rgb_arr
                out_arr[:, 3] = 255
                return out_arr.tobytes()
            out = bytearray(total_pixels * 4)
            out[0::4] = unfiltered[0::3]
            out[1::4] = unfiltered[1::3]
            out[2::4] = unfiltered[2::3]
            out[3::4] = b"\xff" * total_pixels
            return bytes(out)
        if _NP is not None:
            rgb_arr = _NP.frombuffer(unfiltered, dtype=_NP.uint8).reshape(total_pixels, 3)
            out_arr = _NP.empty((total_pixels, 4), dtype=_NP.uint8)
            out_arr[:, :3] = rgb_arr
            out_arr[:, 3] = 255
            key_match = (
                (rgb_arr[:, 0] == trns_rgb[0])
                & (rgb_arr[:, 1] == trns_rgb[1])
                & (rgb_arr[:, 2] == trns_rgb[2])
            )
            out_arr[key_match] = 0
            return out_arr.tobytes()
        out = bytearray(total_pixels * 4)
        dst = 0
        for i in range(0, len(unfiltered), 3):
            r, g, b = unfiltered[i], unfiltered[i + 1], unfiltered[i + 2]
            if (r, g, b) == trns_rgb:
                out[dst : dst + 4] = b"\x00\x00\x00\x00"
            else:
                out[dst] = r
                out[dst + 1] = g
                out[dst + 2] = b
                out[dst + 3] = 255
            dst += 4
        return bytes(out)

    if color_type == 4:
        if _NP is not None:
            ga_arr = _NP.frombuffer(unfiltered, dtype=_NP.uint8).reshape(total_pixels, 2)
            out_arr = _NP.empty((total_pixels, 4), dtype=_NP.uint8)
            out_arr[:, 0] = ga_arr[:, 0]
            out_arr[:, 1] = ga_arr[:, 0]
            out_arr[:, 2] = ga_arr[:, 0]
            out_arr[:, 3] = ga_arr[:, 1]
            return out_arr.tobytes()
        out = bytearray(total_pixels * 4)
        gray = unfiltered[0::2]
        out[0::4] = gray
        out[1::4] = gray
        out[2::4] = gray
        out[3::4] = unfiltered[1::2]
        return bytes(out)

    if color_type == 0:
        trns_gray: int | None = None
        if trns is not None and len(trns) == 2:
            trns_gray = struct.unpack(">H", trns)[0]
        if bit_depth == 8 and trns_gray is None:
            if _NP is not None:
                g_arr = _NP.frombuffer(unfiltered, dtype=_NP.uint8)
                out_arr = _NP.empty((total_pixels, 4), dtype=_NP.uint8)
                out_arr[:, 0] = g_arr
                out_arr[:, 1] = g_arr
                out_arr[:, 2] = g_arr
                out_arr[:, 3] = 255
                return out_arr.tobytes()
            out = bytearray(total_pixels * 4)
            out[0::4] = unfiltered
            out[1::4] = unfiltered
            out[2::4] = unfiltered
            out[3::4] = b"\xff" * total_pixels
            return bytes(out)
        out = bytearray(total_pixels * 4)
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
        return bytes(out)

    if color_type == 3:
        assert palette is not None
        pal_len = len(palette)
        if bit_depth == 8:
            if unfiltered and max(unfiltered) >= pal_len:
                raise PngDecodeError(
                    f"Palette index {max(unfiltered)} out of range ({pal_len})"
                )
            lut = [
                bytes((
                    palette[i][0],
                    palette[i][1],
                    palette[i][2],
                    trns[i] if (trns is not None and i < len(trns)) else 255,
                ))
                for i in range(pal_len)
            ]
            return b"".join(lut[idx_val] for idx_val in unfiltered)
        out = bytearray(total_pixels * 4)
        dst = 0
        view = memoryview(unfiltered)
        for y in range(height):
            row_slice = view[y * row_bytes : (y + 1) * row_bytes]
            indices = _unpack_subbyte_row(row_slice, width, bit_depth)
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
        return bytes(out)

    raise PngDecodeError(f"Unsupported PNG color type: {color_type}")


def _normalize_transparent_numpy(pixels: bytes) -> bytes:
    assert _NP is not None
    arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(-1, 4)
    zero_alpha = arr[:, 3] == 0
    if not _NP.any(zero_alpha):
        return pixels
    out = arr.copy()
    out[zero_alpha, :3] = 0
    return out.tobytes()


def _normalize_transparent_stdlib(pixels: bytes) -> bytes:
    alpha = pixels[3::4]
    if b"\x00" not in alpha:
        return pixels
    n = len(alpha)
    keep_i = int.from_bytes(alpha.translate(_NONZERO_TO_FF), "little")
    out = bytearray(len(pixels))
    out[0::4] = (int.from_bytes(pixels[0::4], "little") & keep_i).to_bytes(n, "little")
    out[1::4] = (int.from_bytes(pixels[1::4], "little") & keep_i).to_bytes(n, "little")
    out[2::4] = (int.from_bytes(pixels[2::4], "little") & keep_i).to_bytes(n, "little")
    out[3::4] = alpha
    return bytes(out)


def _encode_png_rgba_pillow(
    width: int,
    height: int,
    pixels: bytes,
    compress_level: int,
    pil_image_mod: Any,
) -> bytes:
    buf = io.BytesIO()
    pil_img = pil_image_mod.frombytes("RGBA", (width, height), pixels)
    pil_img.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def _encode_png_rgba_stdlib(
    width: int,
    height: int,
    pixels: bytes,
    compress_level: int,
) -> bytes:
    row_bytes = width * 4
    if _NP is not None:
        arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(height, row_bytes)
        raw_arr = _NP.empty((height, row_bytes + 1), dtype=_NP.uint8)
        raw_arr[:, 0] = 0
        raw_arr[:, 1:] = arr
        idat = zlib.compress(memoryview(raw_arr).cast("B"), level=compress_level)
    else:
        raw = bytearray(height * (row_bytes + 1))
        src = memoryview(pixels)
        dst_pos = 0
        for y in range(height):
            raw[dst_pos] = 0  # Filter type 0 (None) for speed and determinism
            dst_pos += 1
            row_start = y * row_bytes
            raw[dst_pos : dst_pos + row_bytes] = src[row_start : row_start + row_bytes]
            dst_pos += row_bytes
        idat = zlib.compress(raw, level=compress_level)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    srgb = b"\x00"  # Perceptual rendering intent
    return (
        PNG_SIGNATURE
        + _pack_chunk(b"IHDR", ihdr)
        + _pack_chunk(b"sRGB", srgb)
        + _pack_chunk(b"IDAT", idat)
        + _pack_chunk(b"IEND", b"")
    )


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
        if _NP is not None:
            normalized = _normalize_transparent_numpy(self.pixels)
        else:
            normalized = _normalize_transparent_stdlib(self.pixels)
        if normalized is self.pixels:
            return self
        return RgbaImage(
            width=self.width,
            height=self.height,
            pixels=normalized,
            source_color_type=self.source_color_type,
            source_bit_depth=self.source_bit_depth,
        )

    def to_png_bytes(self, compress_level: int = 6) -> bytes:
        """Encode as canonical 8-bit RGBA straight-alpha PNG."""
        if _PIL_IMAGE is not None:
            return _encode_png_rgba_pillow(
                self.width,
                self.height,
                self.pixels,
                compress_level,
                _PIL_IMAGE,
            )
        return _encode_png_rgba_stdlib(self.width, self.height, self.pixels, compress_level)

    def to_base64(self, compress_level: int = 6) -> str:
        return base64.b64encode(self.to_png_bytes(compress_level=compress_level)).decode("ascii")

    @classmethod
    def from_png_bytes(
        cls,
        data: bytes,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> "RgbaImage":
        parsed = _validate_and_parse_png_chunks(data, max_pixels=max_pixels)
        if _PIL_IMAGE is not None and _can_use_pillow_decode(parsed):
            rgba = _decode_png_pixels_pillow(data, parsed, _PIL_IMAGE)
        else:
            rgba = _decode_png_pixels_stdlib(parsed)
        return cls(
            width=parsed.width,
            height=parsed.height,
            pixels=rgba,
            source_color_type=parsed.color_type,
            source_bit_depth=parsed.bit_depth,
        )

    @classmethod
    def from_base64(
        cls,
        b64_str: str,
        max_pixels: int = DEFAULT_MAX_PIXELS,
    ) -> "RgbaImage":
        raw_bytes = decode_base64_png_bytes(b64_str)
        return cls.from_png_bytes(raw_bytes, max_pixels=max_pixels)


def decode_png_rgba(
    data: bytes,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> RgbaImage:
    """Decode PNG bytes into an 8-bit straight-alpha `RgbaImage` with strict validation."""
    return RgbaImage.from_png_bytes(data, max_pixels=max_pixels)


def encode_png_rgba(
    image: RgbaImage,
    compress_level: int = 6,
) -> bytes:
    """Encode an `RgbaImage` into deterministic 8-bit straight-alpha PNG bytes."""
    return image.to_png_bytes(compress_level=compress_level)


def _extract_mask_weights_numpy(mask_image: RgbaImage) -> bytes:
    assert _NP is not None
    arr = _NP.frombuffer(mask_image.pixels, dtype=_NP.uint8).reshape(-1, 4)
    a = arr[:, 3].astype(_NP.uint32)
    rgb_sum = (
        arr[:, 0].astype(_NP.uint32)
        + arr[:, 1].astype(_NP.uint32)
        + arr[:, 2].astype(_NP.uint32)
    )
    out = ((rgb_sum * a + _NP.uint32(382)) // _NP.uint32(765)).astype(_NP.uint8)
    return out.tobytes()


def _extract_mask_weights_stdlib(mask_image: RgbaImage) -> bytes:
    src = mask_image.pixels
    n = mask_image.width * mask_image.height
    r = src[0::4]
    g = src[1::4]
    b = src[2::4]
    a = src[3::4]

    # Fast path 1: canonical white-with-alpha mask (255, 255, 255, m) / (0, 0, 0, 0)
    if r == g and r == b:
        expected_white = a.translate(_NONZERO_TO_FF)
        if r == expected_white:
            return a
        # Fast path 2: opaque grayscale mask (m, m, m, 255)
        if a == b"\xff" * n:
            return r

    # General exact fallback for arbitrary colored / semi-transparent masks
    out = bytearray(n)
    for idx in range(n):
        av = a[idx]
        if av == 0:
            out[idx] = 0
        else:
            rgb_sum = r[idx] + g[idx] + b[idx]
            if rgb_sum == 765:
                out[idx] = av
            else:
                out[idx] = (rgb_sum * av + 382) // 765
    return bytes(out)


def extract_mask_weights(mask_image: RgbaImage) -> bytes:
    """Extract per-pixel 0..255 mask weights from canonical RGBA or grayscale mask PNG.

    Uses exact rounded `((R + G + B) / 3) * A / 255`:
    - Canonical RGBA `(255, 255, 255, m)` -> `m`
    - Transparent outside `(0, 0, 0, 0)` -> `0`
    - Opaque B&W `(m, m, m, 255)` -> `m`
    - 8-bit Grayscale PNG decoded to `(m, m, m, 255)` -> `m`
    """
    if _NP is not None:
        return _extract_mask_weights_numpy(mask_image)
    return _extract_mask_weights_stdlib(mask_image)


def _mask_weights_to_rgba_numpy(width: int, height: int, weights: bytes) -> RgbaImage:
    assert _NP is not None
    w = _NP.frombuffer(weights, dtype=_NP.uint8)
    rgb_val = _NP.where(w > 0, _NP.uint8(255), _NP.uint8(0))
    out = _NP.empty((w.size, 4), dtype=_NP.uint8)
    out[:, 0] = rgb_val
    out[:, 1] = rgb_val
    out[:, 2] = rgb_val
    out[:, 3] = w
    return RgbaImage(width=width, height=height, pixels=out.tobytes())


def _mask_weights_to_rgba_stdlib(width: int, height: int, weights: bytes) -> RgbaImage:
    w_bytes = bytes(weights) if not isinstance(weights, bytes) else weights
    rgb_ch = w_bytes.translate(_NONZERO_TO_FF)
    buf = bytearray(width * height * 4)
    buf[0::4] = rgb_ch
    buf[1::4] = rgb_ch
    buf[2::4] = rgb_ch
    buf[3::4] = w_bytes
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def mask_weights_to_rgba_image(width: int, height: int, weights: bytes) -> RgbaImage:
    """Encode 0..255 mask weights into canonical RGBA `(255, 255, 255, m)` / `(0, 0, 0, 0)`."""
    if len(weights) != width * height:
        raise ValueError(f"weights length {len(weights)} does not match {width}x{height}")
    if _NP is not None:
        return _mask_weights_to_rgba_numpy(width, height, weights)
    return _mask_weights_to_rgba_stdlib(width, height, weights)
