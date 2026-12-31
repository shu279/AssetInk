"""Pure-Python 8-bit PNG decoder, encoder, and pixel helpers (stdlib only).

Used for deterministic synthetic asset generation, CPU dry-run verification,
and strict PNG validation without requiring Pillow or NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PngFormatError(ValueError):
    """Raised when a PNG file is unreadable, truncated, corrupted, or unsupported."""


@dataclass(frozen=True)
class RgbaImage:
    """In-memory 8-bit RGBA image with straight (unpremultiplied) alpha."""

    width: int
    height: int
    pixels: bytes  # length == width * height * 4
    source_color_type: int = 6

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise PngFormatError(f"Image dimensions must be positive, got {self.width}x{self.height}.")
        expected = self.width * self.height * 4
        if len(self.pixels) != expected:
            raise PngFormatError(
                f"RGBA buffer length mismatch: expected {expected} bytes, got {len(self.pixels)}."
            )

    @property
    def has_alpha(self) -> bool:
        return self.source_color_type in (4, 6) or any(
            self.pixels[i] < 255 for i in range(3, len(self.pixels), 4)
        )


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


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


def _unfilter_scanlines(raw: bytes, width: int, height: int, bpp: int) -> bytearray:
    stride = width * bpp
    expected_len = height * (1 + stride)
    if len(raw) != expected_len:
        raise PngFormatError(
            f"Decompressed PNG data length mismatch: expected {expected_len}, got {len(raw)}."
        )

    out = bytearray(height * stride)
    pos = 0
    for row in range(height):
        ftype = raw[pos]
        pos += 1
        row_start = row * stride
        prev_start = (row - 1) * stride

        if ftype == 0:  # None
            out[row_start : row_start + stride] = raw[pos : pos + stride]
        elif ftype == 1:  # Sub
            for i in range(stride):
                left = out[row_start + i - bpp] if i >= bpp else 0
                out[row_start + i] = (raw[pos + i] + left) & 0xFF
        elif ftype == 2:  # Up
            if row == 0:
                out[row_start : row_start + stride] = raw[pos : pos + stride]
            else:
                for i in range(stride):
                    out[row_start + i] = (raw[pos + i] + out[prev_start + i]) & 0xFF
        elif ftype == 3:  # Average
            for i in range(stride):
                left = out[row_start + i - bpp] if i >= bpp else 0
                up = out[prev_start + i] if row > 0 else 0
                out[row_start + i] = (raw[pos + i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:  # Paeth
            for i in range(stride):
                left = out[row_start + i - bpp] if i >= bpp else 0
                up = out[prev_start + i] if row > 0 else 0
                up_left = out[prev_start + i - bpp] if (row > 0 and i >= bpp) else 0
                out[row_start + i] = (raw[pos + i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise PngFormatError(f"Unsupported PNG scanline filter type: {ftype}.")
        pos += stride
    return out


def decode_png_bytes(data: bytes) -> RgbaImage:
    """Decode 8-bit non-interlaced PNG bytes into an RgbaImage."""
    if len(data) < len(PNG_SIGNATURE) + 12 or data[:8] != PNG_SIGNATURE:
        raise PngFormatError("File does not start with a valid PNG signature.")

    pos = 8
    ihdr_seen = False
    iend_seen = False
    width = height = bit_depth = color_type = compression = filter_method = interlace = 0
    idat_parts: list[bytes] = []
    palette: bytes | None = None
    trns: bytes | None = None

    while pos < len(data):
        if pos + 12 > len(data):
            raise PngFormatError("Truncated PNG chunk header.")
        chunk_len = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_data_start = pos + 8
        chunk_data_end = chunk_data_start + chunk_len
        crc_end = chunk_data_end + 4
        if crc_end > len(data):
            raise PngFormatError(f"Truncated PNG chunk payload for {chunk_type!r}.")

        chunk_payload = data[chunk_data_start:chunk_data_end]
        stored_crc = struct.unpack(">I", data[chunk_data_end:crc_end])[0]
        computed_crc = zlib.crc32(chunk_type)
        computed_crc = zlib.crc32(chunk_payload, computed_crc) & 0xFFFFFFFF
        if stored_crc != computed_crc:
            raise PngFormatError(
                f"CRC mismatch in PNG chunk {chunk_type.decode('latin1', errors='replace')}: "
                f"expected 0x{computed_crc:08x}, got 0x{stored_crc:08x}."
            )

        if chunk_type == b"IHDR":
            if ihdr_seen or chunk_len != 13:
                raise PngFormatError("Invalid or duplicate IHDR chunk.")
            (
                width,
                height,
                bit_depth,
                color_type,
                compression,
                filter_method,
                interlace,
            ) = struct.unpack(">IIBBBBB", chunk_payload)
            ihdr_seen = True
        elif chunk_type == b"PLTE":
            if chunk_len % 3 != 0 or chunk_len == 0:
                raise PngFormatError("Invalid PLTE chunk length.")
            palette = chunk_payload
        elif chunk_type == b"tRNS":
            trns = chunk_payload
        elif chunk_type == b"IDAT":
            if not ihdr_seen:
                raise PngFormatError("IDAT chunk appeared before IHDR.")
            idat_parts.append(chunk_payload)
        elif chunk_type == b"IEND":
            iend_seen = True
            pos = crc_end
            break

        pos = crc_end

    if not ihdr_seen:
        raise PngFormatError("Missing IHDR chunk.")
    if not iend_seen:
        raise PngFormatError("Missing IEND chunk (file appears truncated).")
    if not idat_parts:
        raise PngFormatError("Missing IDAT image data.")
    if width <= 0 or height <= 0:
        raise PngFormatError(f"Invalid PNG dimensions in IHDR: {width}x{height}.")
    if compression != 0 or filter_method != 0:
        raise PngFormatError(
            f"Unsupported PNG compression/filter method: {compression}/{filter_method}."
        )
    if interlace != 0:
        raise PngFormatError("Interlaced (Adam7) PNG is not supported by pure-Python decoder.")
    if bit_depth != 8:
        raise PngFormatError(f"Only 8-bit PNG is supported by pure-Python decoder, got {bit_depth}-bit.")

    channels_by_type = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if color_type not in channels_by_type:
        raise PngFormatError(f"Unsupported PNG color type: {color_type}.")
    bpp = channels_by_type[color_type]

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise PngFormatError(f"Corrupted zlib stream in PNG IDAT: {exc}") from exc

    unfiltered = _unfilter_scanlines(raw, width, height, bpp)
    pixel_count = width * height

    if color_type == 6:
        rgba = bytes(unfiltered)
    elif color_type == 2:
        rgba_buf = bytearray(pixel_count * 4)
        rgba_buf[0::4] = unfiltered[0::3]
        rgba_buf[1::4] = unfiltered[1::3]
        rgba_buf[2::4] = unfiltered[2::3]
        rgba_buf[3::4] = b"\xff" * pixel_count
        rgba = bytes(rgba_buf)
    elif color_type == 0:
        rgba_buf = bytearray(pixel_count * 4)
        rgba_buf[0::4] = unfiltered
        rgba_buf[1::4] = unfiltered
        rgba_buf[2::4] = unfiltered
        rgba_buf[3::4] = b"\xff" * pixel_count
        rgba = bytes(rgba_buf)
    elif color_type == 4:
        rgba_buf = bytearray(pixel_count * 4)
        gray = unfiltered[0::2]
        alpha = unfiltered[1::2]
        rgba_buf[0::4] = gray
        rgba_buf[1::4] = gray
        rgba_buf[2::4] = gray
        rgba_buf[3::4] = alpha
        rgba = bytes(rgba_buf)
    elif color_type == 3:
        if palette is None:
            raise PngFormatError("Indexed PNG (color_type=3) is missing PLTE chunk.")
        num_entries = len(palette) // 3
        rgba_buf = bytearray(pixel_count * 4)
        for idx, pal_idx in enumerate(unfiltered):
            if pal_idx >= num_entries:
                raise PngFormatError(f"Palette index {pal_idx} out of range ({num_entries}).")
            base = idx * 4
            pbase = pal_idx * 3
            rgba_buf[base] = palette[pbase]
            rgba_buf[base + 1] = palette[pbase + 1]
            rgba_buf[base + 2] = palette[pbase + 2]
            rgba_buf[base + 3] = trns[pal_idx] if (trns is not None and pal_idx < len(trns)) else 255
        rgba = bytes(rgba_buf)
    else:
        raise PngFormatError(f"Unsupported PNG color type: {color_type}.")

    return RgbaImage(width=width, height=height, pixels=rgba, source_color_type=color_type)


def read_png_file(path: Path) -> RgbaImage:
    """Read and decode a PNG file from disk."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PngFormatError(f"Unable to read image file '{path}': {exc}") from exc
    return decode_png_bytes(data)


def _pack_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def encode_png_bytes(
    width: int,
    height: int,
    pixels: bytes,
    *,
    color_type: int = 6,
    compression_level: int = 6,
) -> bytes:
    """Encode 8-bit RGB (color_type=2) or RGBA (color_type=6) pixels into PNG bytes."""
    if width <= 0 or height <= 0:
        raise PngFormatError(f"Invalid PNG dimensions: {width}x{height}.")
    if color_type not in (2, 6):
        raise PngFormatError(f"encode_png_bytes supports color_type 2 (RGB) or 6 (RGBA), got {color_type}.")
    bpp = 3 if color_type == 2 else 4
    expected = width * height * bpp
    if len(pixels) != expected:
        raise PngFormatError(
            f"Pixel buffer length mismatch for {width}x{height} (bpp={bpp}): "
            f"expected {expected}, got {len(pixels)}."
        )

    stride = width * bpp
    raw = bytearray(height * (1 + stride))
    mv = memoryview(pixels)
    for row in range(height):
        dst = row * (1 + stride)
        src = row * stride
        raw[dst] = 0  # Filter None (fast & deterministic)
        raw[dst + 1 : dst + 1 + stride] = mv[src : src + stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=compression_level)
    return (
        PNG_SIGNATURE
        + _pack_chunk(b"IHDR", ihdr)
        + _pack_chunk(b"IDAT", idat)
        + _pack_chunk(b"IEND", b"")
    )


def write_png_file(
    path: Path,
    width: int,
    height: int,
    pixels: bytes,
    *,
    color_type: int = 6,
    compression_level: int = 6,
) -> None:
    """Encode and atomically-ish write a PNG file to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    png_bytes = encode_png_bytes(
        width,
        height,
        pixels,
        color_type=color_type,
        compression_level=compression_level,
    )
    path.write_bytes(png_bytes)


def composite_rgba_over_rgb(
    image: RgbaImage, background_rgb: tuple[int, int, int] = (255, 255, 255)
) -> bytes:
    """Composite straight-alpha RGBA image over an opaque RGB background -> RGB bytes."""
    bg_r, bg_g, bg_b = background_rgb
    src = image.pixels
    n = image.width * image.height
    out = bytearray(n * 3)
    for i in range(n):
        s = i * 4
        d = i * 3
        a = src[s + 3]
        if a == 255:
            out[d] = src[s]
            out[d + 1] = src[s + 1]
            out[d + 2] = src[s + 2]
        elif a == 0:
            out[d] = bg_r
            out[d + 1] = bg_g
            out[d + 2] = bg_b
        else:
            inv = 255 - a
            out[d] = (src[s] * a + bg_r * inv + 127) // 255
            out[d + 1] = (src[s + 1] * a + bg_g * inv + 127) // 255
            out[d + 2] = (src[s + 2] * a + bg_b * inv + 127) // 255
    return bytes(out)


def pad_rgb_to_multiple(
    rgb: bytes, width: int, height: int, multiple: int = 8
) -> tuple[bytes, int, int, tuple[int, int]]:
    """Edge-pad an RGB buffer on right/bottom so dimensions are divisible by `multiple`."""
    pad_w = (multiple - (width % multiple)) % multiple
    pad_h = (multiple - (height % multiple)) % multiple
    if pad_w == 0 and pad_h == 0:
        return rgb, width, height, (0, 0)

    new_w = width + pad_w
    new_h = height + pad_h
    out = bytearray(new_w * new_h * 3)
    src_stride = width * 3
    dst_stride = new_w * 3

    for y in range(height):
        src_row_start = y * src_stride
        dst_row_start = y * dst_stride
        out[dst_row_start : dst_row_start + src_stride] = rgb[
            src_row_start : src_row_start + src_stride
        ]
        if pad_w > 0:
            edge_px = rgb[src_row_start + src_stride - 3 : src_row_start + src_stride]
            for px in range(pad_w):
                dst_px = dst_row_start + src_stride + px * 3
                out[dst_px : dst_px + 3] = edge_px

    if pad_h > 0:
        last_row = out[(height - 1) * dst_stride : height * dst_stride]
        for y in range(height, new_h):
            out[y * dst_stride : (y + 1) * dst_stride] = last_row

    return bytes(out), new_w, new_h, (pad_w, pad_h)


def crop_rgb(rgb: bytes, width: int, height: int, target_w: int, target_h: int) -> bytes:
    """Crop top-left `(target_w, target_h)` from an RGB buffer of `(width, height)`."""
    if target_w == width and target_h == height:
        return rgb
    if target_w > width or target_h > height:
        raise PngFormatError(
            f"Cannot crop {target_w}x{target_h} from smaller image {width}x{height}."
        )
    out = bytearray(target_w * target_h * 3)
    src_stride = width * 3
    dst_stride = target_w * 3
    for y in range(target_h):
        out[y * dst_stride : (y + 1) * dst_stride] = rgb[
            y * src_stride : y * src_stride + dst_stride
        ]
    return bytes(out)


def apply_alpha_to_rgb(rgb: bytes, alpha_source: RgbaImage) -> bytes:
    """Attach straight alpha from `alpha_source` onto an RGB buffer of equal size.

    Fully transparent pixels (`A == 0`) are normalized to `(0, 0, 0, 0)` per the
    AssetInk shared canvas/API contract.
    """
    n = alpha_source.width * alpha_source.height
    if len(rgb) != n * 3:
        raise PngFormatError("RGB buffer size does not match alpha source dimensions.")
    src_a = alpha_source.pixels
    out = bytearray(n * 4)
    for i in range(n):
        a = src_a[i * 4 + 3]
        if a == 0:
            continue  # bytearray already zero-initialized -> (0, 0, 0, 0)
        d = i * 4
        s = i * 3
        out[d] = rgb[s]
        out[d + 1] = rgb[s + 1]
        out[d + 2] = rgb[s + 2]
        out[d + 3] = a
    return bytes(out)
