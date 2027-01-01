"""Shape-guided silhouette refinement and straight-alpha matte extraction (Issue #70).

Treats the user's drawn color strokes as a reference for overall shape, scale,
position, and color rather than a pixel-locked stencil:
- `select_studio_backdrop_rgb()`: chooses pure white `(255, 255, 255)` by default,
  switching to flat dark slate `(38, 44, 56)` when the sketch foreground is
  predominantly bright white/cream so bright subjects stay cleanly separable.
- `prepare_shape_guide_rgb()`: softens hard sketch contours proportionally with
  outward foreground color bleed before compositing onto the studio backdrop so
  brushstroke pixel steps do not stencil-lock SDXL.
- `expand_material_masks_for_refinement()`: dilates active foreground masks into
  the refinement halo using simultaneous octagonal Voronoi propagation (clipped to
  `region_mask` when present) without modifying original material interiors.
- `build_silhouette_refinement_prompts()`: appends lightweight non-redundant
  isolation cues on whole-canvas refinement (skipping lasso and full-bleed edits).
- `extract_refined_foreground_alpha()`: estimates actual rendered background color
  and noise tolerance from outer borders, applies border-seeded 4-connected
  background flood fill (zero Swiss-cheese holes on interior white highlights),
  keeps 8-connected foreground components overlapping the sketch core inside the
  refinement envelope, computes anti-aliased straight alpha via color-line
  projection + background color decontamination (zero fringe halos on white, black,
  or green backgrounds), respects intentional semi-transparent user strokes, and
  guarantees byte-for-byte invariance outside `region_mask`.

Zero new third-party dependencies: uses NumPy when installed and falls back to
fast C-level Python stdlib byte/bitmask operations with matching semantics.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import re
from typing import Any

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.base import compose_output_rgba, composite_rgba_over_rgb
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest

VALID_SILHOUETTE_MODES = ("refine", "preserve")
DEFAULT_SILHOUETTE_MODE = "refine"

DEFAULT_LIGHT_BACKDROP_RGB: tuple[int, int, int] = (255, 255, 255)
DEFAULT_DARK_BACKDROP_RGB: tuple[int, int, int] = (38, 44, 56)

FULL_BLEED_COVERAGE_THRESHOLD = 0.85
BRIGHT_WHITE_LUMINANCE_THRESHOLD = 215
BRIGHT_WHITE_CHROMA_MAX = 42
BRIGHT_WHITE_RATIO_THRESHOLD = 0.40
TRANSLUCENT_ALPHA_THRESHOLD = 220

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_NONZERO_TO_01 = b"\x00" + b"\x01" * 255
_ZERO_TO_FF = b"\xff" + b"\x00" * 255
_GE_175_TO_FF = b"\x00" * 175 + b"\xff" * (256 - 175)
_GE_216_TO_FF = b"\x00" * 216 + b"\xff" * (256 - 216)
_GE_245_TO_FF = b"\x00" * 245 + b"\xff" * (256 - 245)
_TRANSLUCENT_TO_FF = b"\x00" + b"\xff" * (TRANSLUCENT_ALPHA_THRESHOLD - 1) + b"\x00" * (
    256 - TRANSLUCENT_ALPHA_THRESHOLD
)
_SEMI_1_TO_254 = b"\x00" + b"\xff" * 254 + b"\x00"

_RE_FF_RUNS = re.compile(b"\xff+")
_RE_SEMI_RUNS = re.compile(b"[\x01-\xfe]+")

_NEGATIVE_ISOLATION_TERMS = (
    "messy background",
    "drop shadow",
    "cast shadow",
    "frame",
    "border",
    "background scenery",
)


@dataclass(frozen=True)
class SilhouetteContext:
    """Summary of input canvas coverage & region-mask interaction."""

    width: int
    height: int
    is_empty: bool
    is_full_bleed: bool
    has_region_mask: bool
    is_interior_only_region: bool
    is_background_only_region: bool
    fg_pixel_count: int
    bbox: tuple[int, int, int, int] | None  # (x0, y0, x1_excl, y1_excl)
    margin_px: int


# ---------------------------------------------------------------------------
# Low-level morphological & scanline helpers (stdlib + NumPy)
# ---------------------------------------------------------------------------


def _bbox_from_nonzero_bytes(mask: bytes, width: int, height: int) -> tuple[int, int, int, int] | None:
    """Return tight `(x0, y0, x1_excl, y1_excl)` bounding box of non-zero bytes, or None."""
    if _NP is not None:
        arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
        nz = arr > 0
        if not bool(nz.any()):
            return None
        ys = _NP.flatnonzero(nz.any(axis=1))
        xs = _NP.flatnonzero(nz.any(axis=0))
        return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)

    nz_b = mask.translate(_NONZERO_TO_01)
    first_nz = nz_b.find(1)
    if first_nz == -1:
        return None
    last_nz = nz_b.rfind(1)
    min_y = first_nz // width
    max_y = last_nz // width
    zero_row = b"\x00" * width
    min_x = width
    max_x = -1
    off = min_y * width
    for _ in range(min_y, max_y + 1):
        row = nz_b[off : off + width]
        off += width
        if row != zero_row:
            fx = row.find(1)
            if fx < min_x:
                min_x = fx
            lx = row.rfind(1)
            if lx > max_x:
                max_x = lx
            if min_x == 0 and max_x == width - 1:
                break
    return (min_x, min_y, max_x + 1, max_y + 1)


@lru_cache(maxsize=64)
def _all_ones_int(n: int) -> int:
    """Return `int.from_bytes(b'\\xff' * n, 'little')` without allocating `n` bytes."""
    return (1 << (n * 8)) - 1


@lru_cache(maxsize=64)
def _bitmask_borders(width: int, height: int) -> tuple[int, int, int]:
    """Build 1-byte-per-pixel integer masks `(all_mask, not_left_col, not_right_col)`."""
    n = width * height
    all_mask = _all_ones_int(n)
    if width <= 1:
        return all_mask, 0, 0
    not_left = int.from_bytes((b"\x00" + b"\xff" * (width - 1)) * height, "little")
    not_right = int.from_bytes((b"\xff" * (width - 1) + b"\x00") * height, "little")
    return all_mask, not_left, not_right


@lru_cache(maxsize=128)
def _box_shift_masks(width: int, height: int, d: int) -> tuple[int, int]:
    """Cached `(not_left_d, not_right_d)` bitmasks for `_dilate_box_bytes`."""
    nl = int.from_bytes((b"\x00" * d + b"\xff" * (width - d)) * height, "little")
    nr = int.from_bytes((b"\xff" * (width - d) + b"\x00" * d) * height, "little")
    return nl, nr


def _dilate_box_bytes(mask_ff: bytes, width: int, height: int, radius: int) -> bytes:
    """Fast O(log radius) Chebyshev square dilation of a `0x00`/`0xFF` mask."""
    if radius <= 0 or width <= 0 or height <= 0:
        return mask_ff
    if b"\xff" not in mask_ff:
        return mask_ff

    if _NP is not None:
        arr = _NP.frombuffer(mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        r = min(radius, max(width, height))
        # Horizontal separable prefix-sum dilation
        csum_h = _NP.empty((height, width + 1), dtype=_NP.int32)
        csum_h[:, 0] = 0
        _NP.cumsum(arr, axis=1, dtype=_NP.int32, out=csum_h[:, 1:])
        xs = _NP.arange(width, dtype=_NP.int32)
        x0 = _NP.maximum(0, xs - r)
        x1 = _NP.minimum(width, xs + r + 1)
        horiz = (csum_h[:, x1] - csum_h[:, x0]) > 0
        # Vertical separable prefix-sum dilation
        csum_v = _NP.empty((height + 1, width), dtype=_NP.int32)
        csum_v[0, :] = 0
        _NP.cumsum(horiz, axis=0, dtype=_NP.int32, out=csum_v[1:, :])
        ys = _NP.arange(height, dtype=_NP.int32)
        y0 = _NP.maximum(0, ys - r)
        y1 = _NP.minimum(height, ys + r + 1)
        vert = (csum_v[y1, :] - csum_v[y0, :]) > 0
        return _NP.where(vert, _NP.uint8(255), _NP.uint8(0)).tobytes()

    n = width * height
    all_mask = _all_ones_int(n)
    m = int.from_bytes(mask_ff, "little")
    row_bits = width * 8

    # Horizontal O(log r) doubling shifts
    rem = min(radius, width - 1)
    step = 1
    while rem > 0:
        d = step if step <= rem else rem
        rem -= d
        nl, nr = _box_shift_masks(width, height, d)
        shift = d * 8
        m = m | ((m & nr) << shift) | ((m & nl) >> shift)
        step <<= 1

    # Vertical O(log r) doubling shifts
    rem = min(radius, height - 1)
    step = 1
    while rem > 0:
        d = step if step <= rem else rem
        rem -= d
        shift = d * row_bits
        m = m | ((m << shift) & all_mask) | (m >> shift)
        step <<= 1

    return m.to_bytes(n, "little")


def _dilate4_bytes(mask_ff: bytes, width: int, height: int) -> bytes:
    """Single-step 4-connected dilation of a `0x00`/`0xFF` byte mask."""
    if _NP is not None:
        arr = _NP.frombuffer(mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        out = arr.copy()
        if width > 1:
            out[:, 1:] |= arr[:, :-1]
            out[:, :-1] |= arr[:, 1:]
        if height > 1:
            out[1:, :] |= arr[:-1, :]
            out[:-1, :] |= arr[1:, :]
        return _NP.where(out, _NP.uint8(255), _NP.uint8(0)).tobytes()

    n = width * height
    all_mask, not_l, not_r = _bitmask_borders(width, height)
    m = int.from_bytes(mask_ff, "little")
    row_bits = width * 8
    out = m | ((m & not_r) << 8) | ((m & not_l) >> 8) | ((m << row_bits) & all_mask) | (m >> row_bits)
    return out.to_bytes(n, "little")


def _erode8_bytes(mask_ff: bytes, width: int, height: int, radius: int = 1) -> bytes:
    """Fast O(log radius) 8-connected (Chebyshev box) erosion of a `0x00`/`0xFF` byte mask.

    Guarantees surviving pixels are at least `radius` Euclidean pixels inside foreground
    even along 45-degree diagonals (so 1-3 px anti-aliased rims are cleanly excluded
    from unmixed `solid_fg`).
    """
    if radius <= 0 or width <= 0 or height <= 0:
        return mask_ff
    if b"\xff" not in mask_ff:
        return mask_ff

    if _NP is not None:
        arr = _NP.frombuffer(mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        r = min(radius, max(width, height))
        # Separable box erosion: pixel survives iff ALL pixels in (2r+1)x(2r+1) window are True
        inv = ~arr
        csum_h = _NP.empty((height, width + 1), dtype=_NP.int32)
        csum_h[:, 0] = 0
        _NP.cumsum(inv, axis=1, dtype=_NP.int32, out=csum_h[:, 1:])
        xs = _NP.arange(width, dtype=_NP.int32)
        x0 = _NP.maximum(0, xs - r)
        x1 = _NP.minimum(width, xs + r + 1)
        horiz_any_zero = (csum_h[:, x1] - csum_h[:, x0]) > 0
        csum_v = _NP.empty((height + 1, width), dtype=_NP.int32)
        csum_v[0, :] = 0
        _NP.cumsum(horiz_any_zero, axis=0, dtype=_NP.int32, out=csum_v[1:, :])
        ys = _NP.arange(height, dtype=_NP.int32)
        y0 = _NP.maximum(0, ys - r)
        y1 = _NP.minimum(height, ys + r + 1)
        vert_any_zero = (csum_v[y1, :] - csum_v[y0, :]) > 0
        return _NP.where(~vert_any_zero, _NP.uint8(255), _NP.uint8(0)).tobytes()

    # Exact duality: erode8(M, r) == ~dilate_box(~M, r)
    n = width * height
    all_m = _all_ones_int(n)
    inv_ff = (all_m ^ int.from_bytes(mask_ff, "little")).to_bytes(n, "little")
    dil_inv = _dilate_box_bytes(inv_ff, width, height, radius)
    return (all_m ^ int.from_bytes(dil_inv, "little")).to_bytes(n, "little")


def _scanline_flood_fill(
    cand_01: bytes,
    width: int,
    height: int,
    seeds: list[tuple[int, int]],
    *,
    connectivity: int = 4,
) -> bytes:
    """Fast C-level scanline flood fill over a `0x00`/`0x01` byte grid.

    Returns a `0x00`/`0x01` `bytes` mask of all pixels reachable from `seeds`
    within `cand_01`. Uses `bytes.find`/`rfind` in C so 512x512 completes in ~3 ms.
    """
    if not seeds or width <= 0 or height <= 0:
        return b"\x00" * (width * height)

    rows = [cand_01[y * width : (y + 1) * width] for y in range(height)]
    vis = [bytearray(width) for _ in range(height)]
    ones_mv = memoryview(b"\x01" * width)
    stack: list[tuple[int, int, int]] = []

    for sy, sx in seeds:
        if 0 <= sy < height and 0 <= sx < width:
            rc = rows[sy]
            rv = vis[sy]
            if rc[sx] and not rv[sx]:
                lx = rc.rfind(0, 0, sx) + 1
                rx = rc.find(0, sx)
                rx = width - 1 if rx == -1 else rx - 1
                rv[lx : rx + 1] = ones_mv[: rx - lx + 1]
                stack.append((sy, lx, rx))

    is_8 = connectivity == 8
    while stack:
        y, x0, x1 = stack.pop()
        scan_start = (x0 - 1 if x0 > 0 else 0) if is_8 else x0
        scan_end = (x1 + 2 if x1 + 1 < width else width) if is_8 else (x1 + 1)
        for ny in (y - 1, y + 1):
            if 0 <= ny < height:
                rc = rows[ny]
                rv = vis[ny]
                x = scan_start
                while x < scan_end:
                    nx = rc.find(1, x, scan_end)
                    if nx == -1:
                        break
                    if rv[nx]:
                        nxt = rv.find(0, nx, scan_end)
                        if nxt == -1:
                            break
                        x = nxt
                        continue
                    lx = rc.rfind(0, 0, nx) + 1
                    rx = rc.find(0, nx)
                    rx = width - 1 if rx == -1 else rx - 1
                    rv[lx : rx + 1] = ones_mv[: rx - lx + 1]
                    stack.append((ny, lx, rx))
                    x = rx + 1

    return b"".join(vis)


def _crop_mask_roi(
    mask_bytes: bytes,
    width: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> bytes:
    if _NP is not None:
        h = len(mask_bytes) // width
        arr = _NP.frombuffer(mask_bytes, dtype=_NP.uint8).reshape(h, width)
        return _NP.ascontiguousarray(arr[y0:y1, x0:x1]).tobytes()
    rw = x1 - x0
    mv = memoryview(mask_bytes)
    out = bytearray(rw * (y1 - y0))
    dst = 0
    src = y0 * width + x0
    for _ in range(y0, y1):
        out[dst : dst + rw] = mv[src : src + rw]
        dst += rw
        src += width
    return bytes(out)


def _paste_mask_roi(
    roi_bytes: bytes,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> bytes:
    if _NP is not None:
        out = _NP.zeros((height, width), dtype=_NP.uint8)
        out[y0:y1, x0:x1] = _NP.frombuffer(roi_bytes, dtype=_NP.uint8).reshape(y1 - y0, x1 - x0)
        return out.tobytes()
    rw = x1 - x0
    mv = memoryview(roi_bytes)
    out = bytearray(width * height)
    src = 0
    dst = y0 * width + x0
    for _ in range(y0, y1):
        out[dst : dst + rw] = mv[src : src + rw]
        src += rw
        dst += width
    return bytes(out)


# ---------------------------------------------------------------------------
# Context analysis & backdrop selection
# ---------------------------------------------------------------------------


def analyze_silhouette_context(
    image: RgbaImage,
    region_mask_weights: bytes | None = None,
) -> SilhouetteContext:
    """Classify the canvas (empty, full-bleed, interior-only lasso, or normal refinement)."""
    width, height = image.width, image.height
    total = width * height
    if total == 0:
        return SilhouetteContext(
            width=width,
            height=height,
            is_empty=True,
            is_full_bleed=False,
            has_region_mask=region_mask_weights is not None,
            is_interior_only_region=False,
            is_background_only_region=False,
            fg_pixel_count=0,
            bbox=None,
            margin_px=0,
        )

    if _NP is not None:
        alpha = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(height, width, 4)[:, :, 3]
        fg = alpha > 0
        fg_count = int(_NP.count_nonzero(fg))
        if fg_count == 0:
            return SilhouetteContext(
                width=width,
                height=height,
                is_empty=True,
                is_full_bleed=False,
                has_region_mask=region_mask_weights is not None,
                is_interior_only_region=False,
                is_background_only_region=region_mask_weights is not None,
                fg_pixel_count=0,
                bbox=None,
                margin_px=0,
            )
        ys = _NP.flatnonzero(fg.any(axis=1))
        xs = _NP.flatnonzero(fg.any(axis=0))
        bbox = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)

        is_full_bleed = (region_mask_weights is None) and (
            (fg_count / float(total)) > FULL_BLEED_COVERAGE_THRESHOLD
        )
        is_interior_only = False
        is_bg_only = False
        if region_mask_weights is not None:
            rm = _NP.frombuffer(region_mask_weights, dtype=_NP.uint8).reshape(height, width) > 0
            rm_count = int(_NP.count_nonzero(rm))
            if rm_count == 0:
                is_bg_only = True
            else:
                rm_fg = int(_NP.count_nonzero(rm & fg))
                is_interior_only = rm_fg == rm_count
                is_bg_only = rm_fg == 0
    else:
        alpha_bytes = image.pixels[3::4]
        fg_count = total - alpha_bytes.count(0)
        if fg_count == 0:
            return SilhouetteContext(
                width=width,
                height=height,
                is_empty=True,
                is_full_bleed=False,
                has_region_mask=region_mask_weights is not None,
                is_interior_only_region=False,
                is_background_only_region=region_mask_weights is not None,
                fg_pixel_count=0,
                bbox=None,
                margin_px=0,
            )
        bbox = _bbox_from_nonzero_bytes(alpha_bytes, width, height)
        is_full_bleed = (region_mask_weights is None) and (
            (fg_count / float(total)) > FULL_BLEED_COVERAGE_THRESHOLD
        )
        is_interior_only = False
        is_bg_only = False
        if region_mask_weights is not None:
            rm_b = (
                bytes(region_mask_weights)
                if not isinstance(region_mask_weights, bytes)
                else region_mask_weights
            )
            rm_nz = rm_b.translate(_NONZERO_TO_01)
            rm_count = rm_nz.count(1)
            if rm_count == 0:
                is_bg_only = True
            else:
                fg_i = int.from_bytes(alpha_bytes.translate(_NONZERO_TO_01), "little")
                rm_i = int.from_bytes(rm_nz, "little")
                rm_fg_bytes = (rm_i & fg_i).to_bytes(total, "little")
                rm_fg = rm_fg_bytes.count(1)
                is_interior_only = rm_fg == rm_count
                is_bg_only = rm_fg == 0

    if is_full_bleed or is_interior_only or is_bg_only or bbox is None:
        margin_px = 0
    else:
        bbox_w = bbox[2] - bbox[0]
        bbox_h = bbox[3] - bbox[1]
        raw_margin = int(round(max(bbox_w, bbox_h) * 0.22))
        margin_px = min(max(width, height), max(16, min(128, raw_margin)))

    return SilhouetteContext(
        width=width,
        height=height,
        is_empty=False,
        is_full_bleed=is_full_bleed,
        has_region_mask=region_mask_weights is not None,
        is_interior_only_region=is_interior_only,
        is_background_only_region=is_bg_only,
        fg_pixel_count=fg_count,
        bbox=bbox,
        margin_px=margin_px,
    )


def compute_refinement_margin_px(
    image: RgbaImage,
    region_mask_weights: bytes | None = None,
) -> int:
    """Compute proportional refinement margin `clamp(round(max(bbox_w, bbox_h) * 0.22), 16, 128)`."""
    return analyze_silhouette_context(image, region_mask_weights).margin_px


def select_studio_backdrop_rgb(image: RgbaImage) -> tuple[int, int, int]:
    """Select clean studio backdrop RGB (`(255,255,255)` or dark slate `(38,44,56)` for white subjects).

    Switches automatically to flat dark slate `(38, 44, 56)` when more than 40% of
    visible foreground pixels are bright low-saturation white/cream
    (`luminance > 215` and `max(R,G,B) - min(R,G,B) <= 42`), keeping clouds, snow,
    and white characters cleanly separable from the backdrop.
    """
    n = image.width * image.height
    if n == 0:
        return DEFAULT_LIGHT_BACKDROP_RGB

    if _NP is not None:
        arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(n, 4)
        fg = arr[arr[:, 3] > 0]
        if fg.shape[0] == 0:
            return DEFAULT_LIGHT_BACKDROP_RGB
        r = fg[:, 0].astype(_NP.int32)
        g = fg[:, 1].astype(_NP.int32)
        b = fg[:, 2].astype(_NP.int32)
        lum = (77 * r + 150 * g + 29 * b) >> 8
        c_max = _NP.maximum(_NP.maximum(r, g), b)
        c_min = _NP.minimum(_NP.minimum(r, g), b)
        chroma = c_max - c_min
        bright_white = int(_NP.count_nonzero((lum > BRIGHT_WHITE_LUMINANCE_THRESHOLD) & (chroma <= BRIGHT_WHITE_CHROMA_MAX)))
        if (bright_white / float(fg.shape[0])) > BRIGHT_WHITE_RATIO_THRESHOLD:
            return DEFAULT_DARK_BACKDROP_RGB
        return DEFAULT_LIGHT_BACKDROP_RGB

    src = image.pixels
    a = src[3::4]
    fg_count = n - a.count(0)
    if fg_count == 0:
        return DEFAULT_LIGHT_BACKDROP_RGB

    r = src[0::4]
    g = src[1::4]
    b = src[2::4]
    fg_i = int.from_bytes(a.translate(_NONZERO_TO_FF), "little")

    # Fast C-level bounds:
    # - Any pixel with R,G,B >= 216 has lum >= 216 > 215 and chroma <= 39 <= 42 (sure bright-white).
    # - Any pixel with min(R,G,B) < 175 cannot simultaneously satisfy lum > 215 and chroma <= 42.
    sure_i = (
        fg_i
        & int.from_bytes(r.translate(_GE_216_TO_FF), "little")
        & int.from_bytes(g.translate(_GE_216_TO_FF), "little")
        & int.from_bytes(b.translate(_GE_216_TO_FF), "little")
    )
    cand_i = (
        fg_i
        & int.from_bytes(r.translate(_GE_175_TO_FF), "little")
        & int.from_bytes(g.translate(_GE_175_TO_FF), "little")
        & int.from_bytes(b.translate(_GE_175_TO_FF), "little")
    )

    bright_count = sure_i.to_bytes(n, "little").count(255) if sure_i else 0
    ambig_i = cand_i ^ sure_i
    if ambig_i:
        ambig_b = ambig_i.to_bytes(n, "little")
        pos = ambig_b.find(255, 0)
        while pos != -1:
            rv = r[pos]
            gv = g[pos]
            bv = b[pos]
            lum = (77 * rv + 150 * gv + 29 * bv) >> 8
            if lum > BRIGHT_WHITE_LUMINANCE_THRESHOLD:
                c_hi = rv if rv >= gv else gv
                if bv > c_hi:
                    c_hi = bv
                c_lo = rv if rv <= gv else gv
                if bv < c_lo:
                    c_lo = bv
                if (c_hi - c_lo) <= BRIGHT_WHITE_CHROMA_MAX:
                    bright_count += 1
            pos = ambig_b.find(255, pos + 1)

    if (bright_count / float(fg_count)) > BRIGHT_WHITE_RATIO_THRESHOLD:
        return DEFAULT_DARK_BACKDROP_RGB
    return DEFAULT_LIGHT_BACKDROP_RGB


# ---------------------------------------------------------------------------
# Shape-guide input preparation
# ---------------------------------------------------------------------------


def _box_blur_u8_2d(channel: bytes, width: int, height: int, radius: int) -> bytes:
    """Fast separable box blur on a single uint8 channel (matches regional.feather_mask_weights)."""
    from server.inference.regional import feather_mask_weights

    return feather_mask_weights(channel, width, height, radius)


def _propagate_rgb_outward_fast(
    r_bytes: bytes,
    g_bytes: bytes,
    b_bytes: bytes,
    valid_ff: bytes,
    width: int,
    height: int,
    steps: int,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Propagate valid RGB values outward into empty pixels for `steps` cardinal steps at C/NumPy speed.

    Returns `(out_r, out_g, out_b, out_valid_ff)`. Used both for shape-guide contour color bleed
    and for O(1) nearest-unmixed-foreground lookup in the anti-aliased boundary band.
    """
    n = width * height
    if steps <= 0 or n == 0 or b"\xff" not in valid_ff:
        return r_bytes, g_bytes, b_bytes, valid_ff

    if _NP is not None:
        r = _NP.frombuffer(r_bytes, dtype=_NP.uint8).reshape(height, width).copy()
        g = _NP.frombuffer(g_bytes, dtype=_NP.uint8).reshape(height, width).copy()
        b = _NP.frombuffer(b_bytes, dtype=_NP.uint8).reshape(height, width).copy()
        valid = _NP.frombuffer(valid_ff, dtype=_NP.uint8).reshape(height, width) > 0

        for _ in range(steps):
            if bool(valid.all()):
                break
            prev_any = int(_NP.count_nonzero(valid))
            # Horizontal then vertical (chaining `valid` gives 8-connected Chebyshev reach in 1 step!)
            if width > 1:
                cur_h = valid.copy()
                take_l = (~valid[:, 1:]) & cur_h[:, :-1]
                if bool(take_l.any()):
                    r[:, 1:][take_l] = r[:, :-1][take_l]
                    g[:, 1:][take_l] = g[:, :-1][take_l]
                    b[:, 1:][take_l] = b[:, :-1][take_l]
                    valid[:, 1:] |= take_l
                take_r = (~valid[:, :-1]) & cur_h[:, 1:]
                if bool(take_r.any()):
                    r[:, :-1][take_r] = r[:, 1:][take_r]
                    g[:, :-1][take_r] = g[:, 1:][take_r]
                    b[:, :-1][take_r] = b[:, 1:][take_r]
                    valid[:, :-1] |= take_r
            if height > 1:
                cur_v = valid.copy()
                take_u = (~valid[1:, :]) & cur_v[:-1, :]
                if bool(take_u.any()):
                    r[1:, :][take_u] = r[:-1, :][take_u]
                    g[1:, :][take_u] = g[:-1, :][take_u]
                    b[1:, :][take_u] = b[:-1, :][take_u]
                    valid[1:, :] |= take_u
                take_d = (~valid[:-1, :]) & cur_v[1:, :]
                if bool(take_d.any()):
                    r[:-1, :][take_d] = r[1:, :][take_d]
                    g[:-1, :][take_d] = g[1:, :][take_d]
                    b[:-1, :][take_d] = b[1:, :][take_d]
                    valid[:-1, :] |= take_d
            if int(_NP.count_nonzero(valid)) == prev_any:
                break
        return (
            r.tobytes(),
            g.tobytes(),
            b.tobytes(),
            _NP.where(valid, _NP.uint8(255), _NP.uint8(0)).tobytes(),
        )

    # Pure-Python C-speed 1-byte-per-pixel integer shifts (zero per-pixel Python loop!)
    all_m, not_l, not_r = _bitmask_borders(width, height)
    row_bits = width * 8
    vi = int.from_bytes(valid_ff, "little")
    ri = int.from_bytes(r_bytes, "little") & vi
    gi = int.from_bytes(g_bytes, "little") & vi
    bi = int.from_bytes(b_bytes, "little") & vi

    not_vi = all_m ^ vi
    for _ in range(steps):
        if not_vi == 0:
            break
        start_v = vi
        # Horizontal pass (from start_v) then vertical pass (from updated vi) -> 8-connected reach per step!
        f_r = ((start_v & not_r) << 8) & not_vi
        if f_r:
            ri |= (ri << 8) & f_r
            gi |= (gi << 8) & f_r
            bi |= (bi << 8) & f_r
            vi |= f_r
            not_vi ^= f_r
        f_l = ((start_v & not_l) >> 8) & not_vi
        if f_l:
            ri |= (ri >> 8) & f_l
            gi |= (gi >> 8) & f_l
            bi |= (bi >> 8) & f_l
            vi |= f_l
            not_vi ^= f_l
        mid_v = vi
        f_d = ((mid_v << row_bits) & all_m) & not_vi
        if f_d:
            ri |= (ri << row_bits) & f_d
            gi |= (gi << row_bits) & f_d
            bi |= (bi << row_bits) & f_d
            vi |= f_d
            not_vi ^= f_d
        f_u = (mid_v >> row_bits) & not_vi
        if f_u:
            ri |= (ri >> row_bits) & f_u
            gi |= (gi >> row_bits) & f_u
            bi |= (bi >> row_bits) & f_u
            vi |= f_u
            not_vi ^= f_u
        if vi == start_v:
            break

    return (
        ri.to_bytes(n, "little"),
        gi.to_bytes(n, "little"),
        bi.to_bytes(n, "little"),
        vi.to_bytes(n, "little"),
    )


def prepare_shape_guide_rgb(
    image: RgbaImage,
    backdrop_rgb: tuple[int, int, int] = DEFAULT_LIGHT_BACKDROP_RGB,
    *,
    edge_blur_radius_px: int | None = None,
    color_bleed_px: int | None = None,
    region_mask_weights: bytes | None = None,
) -> bytes:
    """Soften hard rough sketch contours with outward color bleed before compositing over `backdrop_rgb`.

    Preserves interior color detail, position, and scale while removing crisp pixel-step
    edges that otherwise stencil-lock SDXL img2img to the raw brush contour.
    """
    ctx = analyze_silhouette_context(image, region_mask_weights)
    if (
        ctx.is_empty
        or ctx.is_full_bleed
        or ctx.is_interior_only_region
        or ctx.is_background_only_region
        or ctx.bbox is None
    ):
        return composite_rgba_over_rgb(image, backdrop_rgb)

    width, height = image.width, image.height
    bbox_w = ctx.bbox[2] - ctx.bbox[0]
    bbox_h = ctx.bbox[3] - ctx.bbox[1]
    if edge_blur_radius_px is None:
        blur_r = max(1, min(6, int(round(max(bbox_w, bbox_h) * 0.012))))
    else:
        blur_r = max(0, min(16, int(edge_blur_radius_px)))

    if blur_r == 0:
        return composite_rgba_over_rgb(image, backdrop_rgb)

    bleed_r = (blur_r + 2) if color_bleed_px is None else max(0, min(20, int(color_bleed_px)))
    pad = max(blur_r, bleed_r) + 1
    rx0 = max(0, ctx.bbox[0] - pad)
    ry0 = max(0, ctx.bbox[1] - pad)
    rx1 = min(width, ctx.bbox[2] + pad)
    ry1 = min(height, ctx.bbox[3] + pad)
    rw, rh = rx1 - rx0, ry1 - ry0

    # Operate strictly on tight ROI around sketch contour, leaving outside ROI flat backdrop_rgb
    src = image.pixels
    if rx0 == 0 and rx1 == width:
        src_roi = src[ry0 * width * 4 : ry1 * width * 4]
    else:
        src_mv = memoryview(src)
        roi_b4 = rw * 4
        full_b4 = width * 4
        buf4 = bytearray(roi_b4 * rh)
        s_off = ry0 * full_b4 + rx0 * 4
        d_off = 0
        for _ in range(ry0, ry1):
            buf4[d_off : d_off + roi_b4] = src_mv[s_off : s_off + roi_b4]
            s_off += full_b4
            d_off += roi_b4
        src_roi = bytes(buf4)
    r_roi = src_roi[0::4]
    g_roi = src_roi[1::4]
    b_roi = src_roi[2::4]
    a_roi = src_roi[3::4]
    v_roi = a_roi.translate(_NONZERO_TO_FF)

    br_roi, bg_roi, bb_roi, _ = _propagate_rgb_outward_fast(
        r_roi, g_roi, b_roi, v_roi, rw, rh, bleed_r
    )
    soft_alpha_roi = _box_blur_u8_2d(a_roi, rw, rh, blur_r)

    if _NP is not None:
        r_arr = _NP.frombuffer(br_roi, dtype=_NP.uint8).astype(_NP.uint16)
        g_arr = _NP.frombuffer(bg_roi, dtype=_NP.uint8).astype(_NP.uint16)
        b_arr = _NP.frombuffer(bb_roi, dtype=_NP.uint8).astype(_NP.uint16)
        a_arr = _NP.frombuffer(soft_alpha_roi, dtype=_NP.uint8).astype(_NP.uint16)
        inv = _NP.uint16(255) - a_arr
        bg_r, bg_g, bg_b = backdrop_rgb
        roi_out = _NP.empty((rh, rw, 3), dtype=_NP.uint8)
        roi_out[:, :, 0] = ((r_arr * a_arr + _NP.uint16(bg_r) * inv + _NP.uint16(127)) // _NP.uint16(255)).reshape(rh, rw).astype(_NP.uint8)
        roi_out[:, :, 1] = ((g_arr * a_arr + _NP.uint16(bg_g) * inv + _NP.uint16(127)) // _NP.uint16(255)).reshape(rh, rw).astype(_NP.uint8)
        roi_out[:, :, 2] = ((b_arr * a_arr + _NP.uint16(bg_b) * inv + _NP.uint16(127)) // _NP.uint16(255)).reshape(rh, rw).astype(_NP.uint8)
        if rx0 == 0 and ry0 == 0 and rx1 == width and ry1 == height:
            return roi_out.tobytes()
        full_out = _NP.empty((height, width, 3), dtype=_NP.uint8)
        full_out[:, :, 0] = bg_r
        full_out[:, :, 1] = bg_g
        full_out[:, :, 2] = bg_b
        full_out[ry0:ry1, rx0:rx1, :] = roi_out
        return full_out.tobytes()

    roi_n = rw * rh
    bg_r, bg_g, bg_b = backdrop_rgb
    keep_i = int.from_bytes(soft_alpha_roi.translate(_NONZERO_TO_FF), "little")
    bg_mask_i = int.from_bytes(soft_alpha_roi.translate(_ZERO_TO_FF), "little")

    def _merge_ch(ch: bytes, bg_c: int) -> bytearray:
        val = int.from_bytes(ch, "little") & keep_i
        if bg_c == 255:
            val |= bg_mask_i
        elif bg_c != 0:
            val |= int.from_bytes(bytes((bg_c,)) * roi_n, "little") & bg_mask_i
        return bytearray(val.to_bytes(roi_n, "little"))

    out_r = _merge_ch(br_roi, bg_r)
    out_g = _merge_ch(bg_roi, bg_g)
    out_b = _merge_ch(bb_roi, bg_b)

    for m in _RE_SEMI_RUNS.finditer(soft_alpha_roi):
        for pos in range(m.start(), m.end()):
            av = soft_alpha_roi[pos]
            inv = 255 - av
            out_r[pos] = (br_roi[pos] * av + bg_r * inv + 127) // 255
            out_g[pos] = (bg_roi[pos] * av + bg_g * inv + 127) // 255
            out_b[pos] = (bb_roi[pos] * av + bg_b * inv + 127) // 255

    roi_rgb = bytearray(roi_n * 3)
    roi_rgb[0::3] = out_r
    roi_rgb[1::3] = out_g
    roi_rgb[2::3] = out_b
    if rx0 == 0 and ry0 == 0 and rx1 == width and ry1 == height:
        return bytes(roi_rgb)

    out = bytearray(bytes(backdrop_rgb) * (width * height))
    roi_mv = memoryview(roi_rgb)
    roi_stride = rw * 3
    full_stride = width * 3
    src_off = 0
    dst_off = ry0 * full_stride + rx0 * 3
    for _ in range(ry0, ry1):
        out[dst_off : dst_off + roi_stride] = roi_mv[src_off : src_off + roi_stride]
        src_off += roi_stride
        dst_off += full_stride
    return bytes(out)


# ---------------------------------------------------------------------------
# Multi-material Voronoi halo expansion
# ---------------------------------------------------------------------------


def expand_material_masks_for_refinement(
    req: GenerateRequest,
    width: int,
    height: int,
    margin_px: int,
) -> dict[str, bytes]:
    """Expand active material masks into a `margin_px` refinement halo via Voronoi propagation.

    Guarantees:
    - Original active foreground pixels (`orig_alpha > 0` inside `region_mask`) keep
      their EXACT original per-material mask weights (zero cross-interior bleed!).
    - Pixels outside `region_mask` (when present) strictly remain `0`.
    - Halo pixels (`dilated_fg & ~orig_fg`, clipped to `region_mask`) receive `255`
      strictly for the nearest material (alternating 4/8-connected octagonal Voronoi).
    - If unassigned active foreground pixels exist, they compete fairly in Voronoi so
      unassigned edges remain unassigned instead of being stolen by distant materials.
    """
    if not req.materials:
        return {}
    if req.image.width != width or req.image.height != height:
        raise ValueError(
            f"expand_material_masks_for_refinement dimensions ({width}x{height}) "
            f"do not match req.image ({req.image.width}x{req.image.height})"
        )

    total = width * height
    region_mask = req.region_mask_weights
    ctx = analyze_silhouette_context(req.image, region_mask)

    # Compute effective original masks clipped to active foreground
    if _NP is not None:
        orig_alpha = _NP.frombuffer(req.image.pixels, dtype=_NP.uint8).reshape(height, width, 4)[:, :, 3]
        active_fg = orig_alpha > 0
        allowed = (
            _NP.frombuffer(region_mask, dtype=_NP.uint8).reshape(height, width) > 0
            if region_mask is not None
            else _NP.ones((height, width), dtype=bool)
        )
        active_fg = active_fg & allowed

        base_masks: dict[str, Any] = {}
        for mat in req.materials:
            mw = _NP.frombuffer(mat.mask_weights, dtype=_NP.uint8).reshape(height, width)
            base_masks[mat.id] = _NP.where(active_fg, mw, _NP.uint8(0))

        if (
            margin_px <= 0
            or ctx.is_empty
            or ctx.is_full_bleed
            or ctx.is_interior_only_region
            or ctx.is_background_only_region
            or not bool(active_fg.any())
        ):
            return {mid: arr.tobytes() for mid, arr in base_masks.items()}

        ys = _NP.flatnonzero(active_fg.any(axis=1))
        xs = _NP.flatnonzero(active_fg.any(axis=0))
        rx0 = max(0, int(xs[0]) - margin_px)
        ry0 = max(0, int(ys[0]) - margin_px)
        rx1 = min(width, int(xs[-1]) + 1 + margin_px)
        ry1 = min(height, int(ys[-1]) + 1 + margin_px)

        allowed_roi = allowed[ry0:ry1, rx0:rx1]
        active_roi = active_fg[ry0:ry1, rx0:rx1]

        # Build simultaneous wavefront seeds (materials in order, optional unassigned last)
        mat_ids = [m.id for m in req.materials]
        frontiers: list[Any] = []
        claimed = _NP.zeros_like(active_roi)
        any_mat_seed = _NP.zeros_like(active_roi)
        for mid in mat_ids:
            seed = base_masks[mid][ry0:ry1, rx0:rx1] > 0
            frontiers.append(seed)
            claimed |= seed
            any_mat_seed |= seed

        unassigned_seed = active_roi & (~any_mat_seed)
        has_unassigned = bool(unassigned_seed.any())
        if has_unassigned:
            frontiers.append(unassigned_seed)
            claimed |= unassigned_seed

        halo_owners = [_NP.zeros_like(active_roi) for _ in range(len(frontiers))]

        def _step_dilate_np(mask: Any, diag: bool) -> Any:
            out = mask.copy()
            if mask.shape[1] > 1:
                out[:, 1:] |= mask[:, :-1]
                out[:, :-1] |= mask[:, 1:]
            if diag:
                h_exp = out
                out = h_exp.copy()
                if h_exp.shape[0] > 1:
                    out[1:, :] |= h_exp[:-1, :]
                    out[:-1, :] |= h_exp[1:, :]
            elif mask.shape[0] > 1:
                out[1:, :] |= mask[:-1, :]
                out[:-1, :] |= mask[1:, :]
            return out

        for step in range(margin_px):
            diag = (step & 1) == 1
            unclaimed = (~claimed) & allowed_roi
            if not bool(unclaimed.any()):
                break
            any_grew = False
            step_won: list[Any] = []
            step_taken = _NP.zeros_like(active_roi)
            for k, fr in enumerate(frontiers):
                if not bool(fr.any()):
                    step_won.append(fr)
                    continue
                grown = _step_dilate_np(fr, diag) & unclaimed & (~step_taken)
                if bool(grown.any()):
                    any_grew = True
                    halo_owners[k] |= grown
                    step_taken |= grown
                step_won.append(grown)
            if not any_grew:
                break
            claimed |= step_taken
            frontiers = step_won

        result: dict[str, bytes] = {}
        for k, mid in enumerate(mat_ids):
            out_arr = base_masks[mid].copy()
            roi_view = out_arr[ry0:ry1, rx0:rx1]
            # Strictly preserve original active_fg interior; write 255 only into won halo pixels
            halo_k = halo_owners[k] & (~active_roi)
            roi_view[halo_k] = _NP.uint8(255)
            result[mid] = out_arr.tobytes()
        return result

    # Pure-Python stdlib implementation (exact same octagonal Voronoi semantics)
    alpha_bytes = req.image.pixels[3::4]
    active_i = int.from_bytes(alpha_bytes.translate(_NONZERO_TO_FF), "little")
    allowed_i = int.from_bytes(b"\xff" * total, "little")
    if region_mask is not None:
        rm_b = bytes(region_mask) if not isinstance(region_mask, bytes) else region_mask
        allowed_i = int.from_bytes(rm_b.translate(_NONZERO_TO_FF), "little")
        active_i &= allowed_i

    base_eff: dict[str, bytes] = {}
    for mat in req.materials:
        eff_i = int.from_bytes(mat.mask_weights, "little") & active_i
        base_eff[mat.id] = eff_i.to_bytes(total, "little")

    if (
        margin_px <= 0
        or ctx.is_empty
        or ctx.is_full_bleed
        or ctx.is_interior_only_region
        or ctx.is_background_only_region
        or active_i == 0
    ):
        return base_eff

    active_bytes = active_i.to_bytes(total, "little")
    active_bbox = _bbox_from_nonzero_bytes(active_bytes, width, height)
    if active_bbox is None:
        return base_eff

    rx0 = max(0, active_bbox[0] - margin_px)
    ry0 = max(0, active_bbox[1] - margin_px)
    rx1 = min(width, active_bbox[2] + margin_px)
    ry1 = min(height, active_bbox[3] + margin_px)
    rw = rx1 - rx0
    rh = ry1 - ry0
    roi_n = rw * rh

    all_m, not_l, not_r = _bitmask_borders(rw, rh)
    row_bits = rw * 8

    active_roi_b = _crop_mask_roi(active_bytes, width, rx0, ry0, rx1, ry1)
    active_roi_i = int.from_bytes(active_roi_b, "little")
    if region_mask is not None:
        rm_b = bytes(region_mask) if not isinstance(region_mask, bytes) else region_mask
        allowed_roi_b = _crop_mask_roi(rm_b.translate(_NONZERO_TO_FF), width, rx0, ry0, rx1, ry1)
        allowed_roi_i = int.from_bytes(allowed_roi_b, "little")
    else:
        allowed_roi_i = all_m

    mat_ids = [m.id for m in req.materials]
    frontiers_i: list[int] = []
    claimed_i = 0
    any_mat_i = 0
    for mid in mat_ids:
        seed_b = _crop_mask_roi(base_eff[mid].translate(_NONZERO_TO_FF), width, rx0, ry0, rx1, ry1)
        si = int.from_bytes(seed_b, "little")
        frontiers_i.append(si)
        claimed_i |= si
        any_mat_i |= si

    unassigned_i = active_roi_i & (all_m ^ any_mat_i)
    if unassigned_i:
        frontiers_i.append(unassigned_i)
        claimed_i |= unassigned_i

    halo_i = [0] * len(frontiers_i)

    for step in range(margin_px):
        unclaimed_i = (all_m ^ claimed_i) & allowed_roi_i
        if unclaimed_i == 0:
            break
        diag = (step & 1) == 1
        any_grew = False
        step_taken_i = 0
        next_frontiers: list[int] = []
        for k, fr in enumerate(frontiers_i):
            if fr == 0:
                next_frontiers.append(0)
                continue
            if diag:
                h_exp = fr | ((fr & not_r) << 8) | ((fr & not_l) >> 8)
                dil = h_exp | ((h_exp << row_bits) & all_m) | (h_exp >> row_bits)
            else:
                dil = (
                    fr
                    | ((fr & not_r) << 8)
                    | ((fr & not_l) >> 8)
                    | ((fr << row_bits) & all_m)
                    | (fr >> row_bits)
                )
            grown = dil & unclaimed_i & (all_m ^ step_taken_i)
            if grown:
                any_grew = True
                halo_i[k] |= grown
                step_taken_i |= grown
            next_frontiers.append(grown)
        if not any_grew:
            break
        claimed_i |= step_taken_i
        frontiers_i = next_frontiers

    not_active_roi_i = all_m ^ active_roi_i
    result_std: dict[str, bytes] = {}
    for k, mid in enumerate(mat_ids):
        won_halo_i = halo_i[k] & not_active_roi_i
        if won_halo_i == 0:
            result_std[mid] = base_eff[mid]
        else:
            halo_full = _paste_mask_roi(
                won_halo_i.to_bytes(roi_n, "little"),
                width,
                height,
                rx0,
                ry0,
                rx1,
                ry1,
            )
            merged_i = int.from_bytes(base_eff[mid], "little") | int.from_bytes(halo_full, "little")
            result_std[mid] = merged_i.to_bytes(total, "little")
    return result_std


# ---------------------------------------------------------------------------
# Non-redundant isolation prompt cues
# ---------------------------------------------------------------------------


def build_silhouette_refinement_prompts(
    global_prompt: str,
    negative_prompt: str,
    backdrop_rgb: tuple[int, int, int] = DEFAULT_LIGHT_BACKDROP_RGB,
    has_region_mask: bool = False,
    *,
    is_interior_only_region: bool = False,
    is_full_bleed: bool = False,
) -> tuple[str, str]:
    """Append lightweight non-redundant isolation cues for whole-canvas silhouette refinement.

    Leaves prompts unchanged for lasso/region-mask edits and full-bleed canvases so
    interior edits and background paintings are never pushed toward isolated props.
    """
    pos = global_prompt.strip()
    neg = negative_prompt.strip()
    if has_region_mask or is_interior_only_region or is_full_bleed:
        return pos, neg

    lum = (77 * backdrop_rgb[0] + 150 * backdrop_rgb[1] + 29 * backdrop_rgb[2]) >> 8
    is_dark = lum < 128

    pos_lower = pos.lower()
    add_pos: list[str] = []
    if "silhouette" not in pos_lower:
        add_pos.append("clean refined silhouette")
    if is_dark:
        has_bg_cue = (
            "dark slate background" in pos_lower
            or "dark background" in pos_lower
            or "plain background" in pos_lower
        )
        if not has_bg_cue:
            add_pos.append("isolated object on solid plain dark slate background")
    else:
        has_bg_cue = (
            "white background" in pos_lower
            or "plain background" in pos_lower
            or ("isolated" in pos_lower and "background" in pos_lower)
        )
        if not has_bg_cue:
            add_pos.append("isolated object on solid plain white background")

    if add_pos:
        pos = f"{pos}, {', '.join(add_pos)}" if pos else ", ".join(add_pos)

    neg_lower = neg.lower()
    add_neg = [term for term in _NEGATIVE_ISOLATION_TERMS if term not in neg_lower]
    if add_neg:
        neg = f"{neg}, {', '.join(add_neg)}" if neg else ", ".join(add_neg)

    return pos, neg


# ---------------------------------------------------------------------------
# Refined foreground straight-alpha extraction & color decontamination
# ---------------------------------------------------------------------------


def _perceptual_distance(
    r: int,
    g: int,
    b: int,
    bg_r: int,
    bg_g: int,
    bg_b: int,
    chroma_bg: int,
) -> float:
    """Redmean-weighted perceptual color distance + chroma separation from neutral backdrop."""
    dr = r - bg_r
    dg = g - bg_g
    db = b - bg_b
    r_bar = 0.5 * (r + bg_r)
    w_r = 2.0 + r_bar / 256.0
    w_b = 2.0 + (255.0 - r_bar) / 256.0
    rgb_d = math.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)
    c_hi = r if r >= g else g
    if b > c_hi:
        c_hi = b
    c_lo = r if r <= g else g
    if b < c_lo:
        c_lo = b
    chroma_px = c_hi - c_lo
    chroma_bonus = 0.35 * (chroma_px - chroma_bg) if chroma_px > chroma_bg else 0.0
    return rgb_d + chroma_bonus


def _median_int(values: list[int]) -> int:
    values.sort()
    n = len(values)
    mid = n >> 1
    if n & 1:
        return values[mid]
    return (values[mid - 1] + values[mid]) >> 1


def _estimate_rendered_background(
    generated_rgb: bytes,
    width: int,
    height: int,
    envelope_ff: bytes,
    orig_alpha: bytes,
    backdrop_rgb: tuple[int, int, int],
) -> tuple[tuple[int, int, int], float]:
    """Estimate actual rendered background color and noise MAD from outer border samples."""
    band = max(2, min(4, min(width, height) // 32))
    br, bg, bb = backdrop_rgb

    # Collect ~256 representative border samples strictly outside envelope (fallback: orig_alpha == 0)
    def _collect_border(exclude_mask: bytes) -> tuple[list[int], list[int], list[int]]:
        rs: list[int] = []
        gs: list[int] = []
        bs: list[int] = []
        step_x = max(1, width // 32)
        step_y = max(1, height // 32)

        for y in list(range(0, band)) + list(range(max(band, height - band), height)):
            row_off = y * width
            for x in range(0, width, step_x):
                p = row_off + x
                if exclude_mask[p] == 0:
                    off = p * 3
                    rs.append(generated_rgb[off])
                    gs.append(generated_rgb[off + 1])
                    bs.append(generated_rgb[off + 2])

        for y in range(band, max(band, height - band), step_y):
            row_off = y * width
            for x in list(range(0, band)) + list(range(max(band, width - band), width)):
                p = row_off + x
                if exclude_mask[p] == 0:
                    off = p * 3
                    rs.append(generated_rgb[off])
                    gs.append(generated_rgb[off + 1])
                    bs.append(generated_rgb[off + 2])
        return rs, gs, bs

    rs, gs, bs = _collect_border(envelope_ff)
    if len(rs) < 8:
        rs, gs, bs = _collect_border(orig_alpha)
    if len(rs) < 4:
        return backdrop_rgb, 0.0

    # Filter out egregious clutter far (> 90 Euclidean RGB) from intended studio backdrop
    in_r: list[int] = []
    in_g: list[int] = []
    in_b: list[int] = []
    max_sq = 90 * 90
    for r, g, b in zip(rs, gs, bs):
        dr = r - br
        dg = g - bg
        db = b - bb
        if (dr * dr + dg * dg + db * db) <= max_sq:
            in_r.append(r)
            in_g.append(g)
            in_b.append(b)

    if len(in_r) >= 8:
        est_rgb = (_median_int(in_r), _median_int(in_g), _median_int(in_b))
        use_r, use_g, use_b = in_r, in_g, in_b
    else:
        # Check if raw median is reasonably close to backdrop; else trust backdrop_rgb
        med = (_median_int(list(rs)), _median_int(list(gs)), _median_int(list(bs)))
        dr = med[0] - br
        dg = med[1] - bg
        db = med[2] - bb
        if (dr * dr + dg * dg + db * db) <= max_sq:
            est_rgb = med
            use_r, use_g, use_b = rs, gs, bs
        else:
            return backdrop_rgb, 0.0

    er, eg, eb = est_rgb
    chroma_bg = max(er, eg, eb) - min(er, eg, eb)
    dists = sorted(_perceptual_distance(r, g, b, er, eg, eb, chroma_bg) for r, g, b in zip(use_r, use_g, use_b))
    # Use 80th percentile of inlier border distance as robust noise spread
    p80 = dists[min(len(dists) - 1, int(len(dists) * 0.80))]
    return est_rgb, float(p80)


def _compute_bg_candidate_01(
    generated_rgb: bytes,
    width: int,
    height: int,
    bg_rgb: tuple[int, int, int],
    bg_low: float,
    *,
    gen_planes: tuple[bytes, bytes, bytes] | None = None,
) -> bytes:
    """Compute `0x00`/`0x01` background-candidate mask where perceptual distance <= `bg_low`."""
    n = width * height
    er, eg, eb = bg_rgb
    chroma_bg = max(er, eg, eb) - min(er, eg, eb)

    if bg_low < 0.0:
        return b"\x00" * n

    # Upper bound on single-channel delta that can ever have rgb_d <= bg_low:
    # sqrt(2/3) * d <= bg_low => d <= bg_low * 1.23
    near_ch = min(255, int(math.ceil(bg_low * 1.25)) + 1)
    # Lower bound guaranteeing dist <= bg_low even with max chroma diff:
    # rgb_d <= sqrt(3)*d_max and chroma_px <= chroma_bg + 2*d_max => (1.732 + 0.7)*d_max <= bg_low
    sure_ch = max(0, int(math.floor(bg_low / 2.45)))

    if _NP is not None:
        arr = _NP.frombuffer(generated_rgb, dtype=_NP.uint8).reshape(n, 3)
        r_u = arr[:, 0]
        g_u = arr[:, 1]
        b_u = arr[:, 2]
        near = (
            (r_u >= max(0, er - near_ch))
            & (r_u <= min(255, er + near_ch))
            & (g_u >= max(0, eg - near_ch))
            & (g_u <= min(255, eg + near_ch))
            & (b_u >= max(0, eb - near_ch))
            & (b_u <= min(255, eb + near_ch))
        )
        sure = (
            (r_u >= max(0, er - sure_ch))
            & (r_u <= min(255, er + sure_ch))
            & (g_u >= max(0, eg - sure_ch))
            & (g_u <= min(255, eg + sure_ch))
            & (b_u >= max(0, eb - sure_ch))
            & (b_u <= min(255, eb + sure_ch))
        )
        out = sure.astype(_NP.uint8)
        ambig_idx = _NP.flatnonzero(near & (~sure))
        if ambig_idx.size > 0:
            sub = arr[ambig_idx].astype(_NP.float64)
            r = sub[:, 0]
            g = sub[:, 1]
            b = sub[:, 2]
            dr = r - float(er)
            dg = g - float(eg)
            db = b - float(eb)
            r_bar = 0.5 * (r + float(er))
            w_r = 2.0 + r_bar / 256.0
            w_b = 2.0 + (255.0 - r_bar) / 256.0
            rgb_d = _NP.sqrt((w_r * dr * dr + 4.0 * dg * dg + w_b * db * db) / 3.0)
            c_max = _NP.maximum(_NP.maximum(r, g), b)
            c_min = _NP.minimum(_NP.minimum(r, g), b)
            chroma_bonus = _NP.maximum(0.0, (c_max - c_min) - float(chroma_bg)) * 0.35
            out[ambig_idx[(rgb_d + chroma_bonus) <= bg_low]] = _NP.uint8(1)
        return out.tobytes()

    # Pure-Python C-speed pre-filter:
    # - Any pixel with |dr|, |dg|, |db| <= sure_ch AND chroma_bonus small is definite bg.
    # - Any pixel with max(|dr|, |dg|, |db|) > near_ch is guaranteed NOT bg (since min channel weight >= 2/3 -> sqrt(2/3)*d > bg_low).
    if gen_planes is not None:
        gen_r, gen_g, gen_b = gen_planes
    else:
        gen_r = generated_rgb[0::3]
        gen_g = generated_rgb[1::3]
        gen_b = generated_rgb[2::3]

    def _lut(center: int, thresh: int) -> bytes:
        lo = center - thresh
        if lo < 0:
            lo = 0
        hi = center + thresh
        if hi > 255:
            hi = 255
        return b"\x00" * lo + b"\xff" * (hi - lo + 1) + b"\x00" * (255 - hi)

    near_i = (
        int.from_bytes(gen_r.translate(_lut(er, near_ch)), "little")
        & int.from_bytes(gen_g.translate(_lut(eg, near_ch)), "little")
        & int.from_bytes(gen_b.translate(_lut(eb, near_ch)), "little")
    )
    sure_i = (
        int.from_bytes(gen_r.translate(_lut(er, sure_ch)), "little")
        & int.from_bytes(gen_g.translate(_lut(eg, sure_ch)), "little")
        & int.from_bytes(gen_b.translate(_lut(eb, sure_ch)), "little")
    )
    ambig_i = near_i ^ sure_i

    out = bytearray(sure_i.to_bytes(n, "little").translate(_NONZERO_TO_01))
    if ambig_i:
        ambig_b = ambig_i.to_bytes(n, "little")
        for m in _RE_FF_RUNS.finditer(ambig_b):
            for pos in range(m.start(), m.end()):
                if (
                    _perceptual_distance(gen_r[pos], gen_g[pos], gen_b[pos], er, eg, eb, chroma_bg)
                    <= bg_low
                ):
                    out[pos] = 1
    return bytes(out)


def _detect_translucent_target_opacity(
    orig_alpha: bytes,
    width: int,
    height: int,
    fg_mask_ff: bytes,
) -> bytes | None:
    """Detect intentionally translucent painted regions (`1 <= orig_alpha < 220`) and build target opacity map.

    Distinguishes genuine translucent strokes/materials (e.g., 50% opacity glass/ghost)
    from normal HTML5-Canvas 1-2 px anti-aliasing rims on opaque strokes by dilating
    both `orig_alpha == 0` (bg) and `orig_alpha >= 245` (opaque interior) by Chebyshev
    radius 2 (`_dilate_box_bytes(..., radius=2)`): any translucent pixel within 2 px of
    BOTH background and opaque interior is an AA rim pixel, NOT an intentional translucent
    region. Standalone translucent strokes (no `>= 245` nearby) and genuine translucent
    regions (`> 2 px` interior) remain cleanly detected.
    """
    n = width * height
    if _NP is not None:
        a = _NP.frombuffer(orig_alpha, dtype=_NP.uint8).reshape(height, width)
        painted = a > 0
        painted_cnt = int(_NP.count_nonzero(painted))
        if painted_cnt == 0:
            return None
        trans = (a > 0) & (a < TRANSLUCENT_ALPHA_THRESHOLD)
        trans_cnt = int(_NP.count_nonzero(trans))
        if trans_cnt == 0:
            return None

        # Exclude 1-2 px HTML5-Canvas AA rims (Chebyshev radius 2 from BOTH bg and opaque)
        bg_ff = _NP.where(a == 0, _NP.uint8(255), _NP.uint8(0)).tobytes()
        op_ff = _NP.where(a >= 245, _NP.uint8(255), _NP.uint8(0)).tobytes()
        adj_bg = _NP.frombuffer(_dilate_box_bytes(bg_ff, width, height, 2), dtype=_NP.uint8).reshape(height, width) > 0
        adj_op = _NP.frombuffer(_dilate_box_bytes(op_ff, width, height, 2), dtype=_NP.uint8).reshape(height, width) > 0

        # Intentional translucent seeds: translucent pixels NOT part of an opaque stroke's AA rim
        intentional = trans & (~(adj_bg & adj_op))
        if not bool(intentional.any()):
            return None

        # Build target opacity map (255 for opaque regions, orig_alpha for intentional translucent)
        target = _NP.full((height, width), 255, dtype=_NP.uint8)
        target[intentional] = a[intentional]
        # Propagate translucent opacity into newly expanded foreground halo adjacent to translucent seeds
        fg_b = _NP.frombuffer(fg_mask_ff, dtype=_NP.uint8).reshape(height, width) > 0
        known = painted.copy()
        halo_unassigned = fg_b & (~known)
        if bool(halo_unassigned.any()):
            cur_known = known
            cur_val = target.copy()
            # Expand up to 24 steps inside refined foreground halo so refined edge of translucent shape inherits opacity
            for _ in range(24):
                rem = fg_b & (~cur_known)
                if not bool(rem.any()):
                    break
                nxt_known = cur_known.copy()
                nxt_val = cur_val.copy()
                # Match stdlib neighbor tie-break priority: (x-1,y), (x+1,y), (x,y-1), (x,y+1)
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    src_y = slice(max(0, -dy), height - max(0, dy))
                    dst_y = slice(max(0, dy), height - max(0, -dy))
                    src_x = slice(max(0, -dx), width - max(0, dx))
                    dst_x = slice(max(0, dx), width - max(0, -dx))
                    take = rem[dst_y, dst_x] & cur_known[src_y, src_x] & (~nxt_known[dst_y, dst_x])
                    if bool(take.any()):
                        nxt_val[dst_y, dst_x][take] = cur_val[src_y, src_x][take]
                        nxt_known[dst_y, dst_x] |= take
                if not bool((nxt_known ^ cur_known).any()):
                    break
                cur_known = nxt_known
                cur_val = nxt_val
            target = cur_val
        return target.tobytes()

    # Stdlib path (exact parity with NumPy via Chebyshev radius-2 box dilation)
    painted_cnt = n - orig_alpha.count(0)
    if painted_cnt == 0:
        return None
    trans_ff = orig_alpha.translate(_TRANSLUCENT_TO_FF)
    trans_cnt = trans_ff.count(255)
    if trans_cnt == 0:
        return None

    bg_ff = orig_alpha.translate(_ZERO_TO_FF)
    op_ff = orig_alpha.translate(_GE_245_TO_FF)
    adj_bg_i = int.from_bytes(_dilate_box_bytes(bg_ff, width, height, 2), "little")
    adj_op_i = int.from_bytes(_dilate_box_bytes(op_ff, width, height, 2), "little")
    all_m = int.from_bytes(b"\xff" * n, "little")
    trans_i = int.from_bytes(trans_ff, "little")
    intentional_i = trans_i & (all_m ^ (adj_bg_i & adj_op_i))
    if intentional_i == 0:
        return None

    intentional_b = intentional_i.to_bytes(n, "little")
    target = bytearray(b"\xff" * n)
    pos = intentional_b.find(255, 0)
    while pos != -1:
        target[pos] = orig_alpha[pos]
        pos = intentional_b.find(255, pos + 1)

    # Propagate nearest painted pixel's target opacity into newly expanded foreground halo
    fg_i = int.from_bytes(fg_mask_ff, "little")
    known_i = int.from_bytes(orig_alpha.translate(_NONZERO_TO_FF), "little")
    rem_i = fg_i & (all_m ^ known_i)
    if rem_i:
        known_b = bytearray(known_i.to_bytes(n, "little"))
        all_b_m, not_l, not_r = _bitmask_borders(width, height)
        row_bits = width * 8
        for _ in range(24):
            dil_i = (
                known_i
                | ((known_i & not_r) << 8)
                | ((known_i & not_l) >> 8)
                | ((known_i << row_bits) & all_b_m)
                | (known_i >> row_bits)
            )
            ring_i = dil_i & rem_i
            if ring_i == 0:
                break
            ring_b = ring_i.to_bytes(n, "little")
            updates: list[tuple[int, int]] = []
            p = ring_b.find(255, 0)
            while p != -1:
                y = p // width
                x = p - y * width
                val = 255
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= nx < width and 0 <= ny < height:
                        np_idx = ny * width + nx
                        if known_b[np_idx]:
                            val = target[np_idx]
                            break
                updates.append((p, val))
                p = ring_b.find(255, p + 1)
            for p_idx, val in updates:
                target[p_idx] = val
                known_b[p_idx] = 255
            known_i |= ring_i
            rem_i &= all_m ^ ring_i
            if rem_i == 0:
                break

    return bytes(target)


def extract_refined_foreground_alpha(
    original: RgbaImage,
    generated_rgb: bytes,
    backdrop_rgb: tuple[int, int, int] = DEFAULT_LIGHT_BACKDROP_RGB,
    region_mask_weights: bytes | None = None,
    *,
    margin_px: int | None = None,
) -> RgbaImage:
    """Extract clean refined straight-alpha 8-bit RGBA foreground from SDXL RGB output.

    Guarantees:
    - Exact `(width, height)` match with `original`.
    - Empty input layer -> canonical all-transparent `(0, 0, 0, 0)`.
    - Full-bleed background canvas (>85% painted) -> preserves opacity cleanly.
    - Border-seeded 4-connected background flood fill -> zero Swiss-cheese holes
      on bright white highlights / eyes / clouds inside objects.
    - 8-connected foreground component filtering inside proportional refinement
      envelope -> stray corner smudges & disconnected background specks removed.
    - Smooth anti-aliased boundary alpha via color-line projection + background
      color decontamination with low-alpha nearest-opaque pullback -> zero white
      or dark fringe halos over white, black, or green backgrounds.
    - Respects intentional translucent user strokes/materials.
    - When `region_mask_weights` is provided: EVERY pixel where `rw == 0` stays
      byte-for-byte identical to `original`; interior-only selections keep opacity;
      edge-straddling selections refine silhouette strictly inside `region_mask`.
    - Every pixel with `A == 0` is canonical `(0, 0, 0, 0)`.
    """
    width, height = original.width, original.height
    n = width * height
    expected_rgb = n * 3
    if len(generated_rgb) != expected_rgb:
        raise ValueError(
            f"generated_rgb length {len(generated_rgb)} does not match "
            f"{width}x{height} RGB ({expected_rgb})"
        )
    if region_mask_weights is not None and len(region_mask_weights) != n:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match "
            f"{width}x{height} ({n})"
        )

    ctx = analyze_silhouette_context(original, region_mask_weights)

    # 1. Empty layer -> canonical all-transparent (0, 0, 0, 0)
    if ctx.is_empty:
        return RgbaImage(width=width, height=height, pixels=b"\x00" * (n * 4))

    # 2. Full-bleed canvas or interior-only lasso or background-only lasso
    if ctx.is_full_bleed or ctx.is_interior_only_region or ctx.is_background_only_region:
        return compose_output_rgba(original, generated_rgb, region_mask_weights)

    orig_pixels = original.pixels
    orig_alpha = orig_pixels[3::4]
    eff_margin = ctx.margin_px if margin_px is None else max(0, min(max(width, height), int(margin_px)))

    # 3. Build refinement envelope & sketch core strictly within tight ROI for speed
    assert ctx.bbox is not None
    orig_fg_ff = orig_alpha.translate(_NONZERO_TO_FF)
    roi_pad = eff_margin + 4
    rx0 = max(0, ctx.bbox[0] - roi_pad)
    ry0 = max(0, ctx.bbox[1] - roi_pad)
    rx1 = min(width, ctx.bbox[2] + roi_pad)
    ry1 = min(height, ctx.bbox[3] + roi_pad)
    rw_roi = rx1 - rx0
    rh_roi = ry1 - ry0
    is_full_roi = rx0 == 0 and ry0 == 0 and rx1 == width and ry1 == height

    orig_fg_roi = orig_fg_ff if is_full_roi else _crop_mask_roi(orig_fg_ff, width, rx0, ry0, rx1, ry1)
    env_roi_ff = _dilate_box_bytes(orig_fg_roi, rw_roi, rh_roi, eff_margin)
    core_r = max(2, min(8, eff_margin // 6)) if eff_margin > 0 else 0
    core_roi_ff = _dilate_box_bytes(orig_fg_roi, rw_roi, rh_roi, core_r) if core_r > 0 else orig_fg_roi
    envelope_ff = env_roi_ff if is_full_roi else _paste_mask_roi(env_roi_ff, width, height, rx0, ry0, rx1, ry1)
    all_m = _all_ones_int(n) if (_NP is None and region_mask_weights is not None) else 0

    # 4. Estimate actual rendered background color & noise spread from outer borders
    bg_rgb, bg_noise = _estimate_rendered_background(
        generated_rgb,
        width,
        height,
        envelope_ff,
        orig_alpha,
        backdrop_rgb,
    )
    er, eg, eb = bg_rgb
    chroma_bg = max(er, eg, eb) - min(er, eg, eb)
    bg_low = max(10.0, min(28.0, 10.0 + 2.2 * bg_noise))
    bg_high = max(bg_low + 18.0, min(58.0, bg_low + 24.0 + 1.5 * bg_noise))
    noise_floor = max(4.0, 1.5 * bg_noise)

    # 5. Compute background candidates & border-seeded 4-connected background flood fill
    gen_r = generated_rgb[0::3] if _NP is None else b""
    gen_g = generated_rgb[1::3] if _NP is None else b""
    gen_b = generated_rgb[2::3] if _NP is None else b""
    bg_cand_01 = _compute_bg_candidate_01(
        generated_rgb,
        width,
        height,
        bg_rgb,
        bg_low,
        gen_planes=(gen_r, gen_g, gen_b) if _NP is None else None,
    )

    bg_seeds: list[tuple[int, int]] = []
    # Seed from all 4 outer canvas borders
    top_row = bg_cand_01[:width]
    x = top_row.find(1, 0)
    while x != -1:
        bg_seeds.append((0, x))
        nx = top_row.find(0, x)
        if nx == -1:
            break
        x = top_row.find(1, nx)
    if height > 1:
        bot_off = (height - 1) * width
        bot_row = bg_cand_01[bot_off : bot_off + width]
        x = bot_row.find(1, 0)
        while x != -1:
            bg_seeds.append((height - 1, x))
            nx = bot_row.find(0, x)
            if nx == -1:
                break
            x = bot_row.find(1, nx)
    for y in range(1, height - 1):
        row_off = y * width
        if bg_cand_01[row_off]:
            bg_seeds.append((y, 0))
        if width > 1 and bg_cand_01[row_off + width - 1]:
            bg_seeds.append((y, width - 1))

    # For edge-straddling region masks, also seed from background-matching transparent pixels
    # just outside the region mask so isolated interior-canvas selections flood cleanly.
    if region_mask_weights is not None:
        rm_b = (
            bytes(region_mask_weights)
            if not isinstance(region_mask_weights, bytes)
            else region_mask_weights
        )
        rm_ff = rm_b.translate(_NONZERO_TO_FF)
        rm_dil_ff = _dilate4_bytes(rm_ff, width, height)
        if _NP is not None:
            ring_mask = (
                (_NP.frombuffer(rm_dil_ff, dtype=_NP.uint8) > 0)
                & (_NP.frombuffer(rm_ff, dtype=_NP.uint8) == 0)
                & (_NP.frombuffer(orig_alpha, dtype=_NP.uint8) == 0)
                & (_NP.frombuffer(bg_cand_01, dtype=_NP.uint8) > 0)
            )
            ring_idxs = _NP.flatnonzero(ring_mask)
            for p in ring_idxs.tolist():
                bg_seeds.append((p // width, p % width))
        else:
            outer_rm_ring_i = (
                int.from_bytes(rm_dil_ff, "little")
                & (all_m ^ int.from_bytes(rm_ff, "little"))
                & int.from_bytes(orig_alpha.translate(_ZERO_TO_FF), "little")
                & int.from_bytes(bg_cand_01.translate(_NONZERO_TO_FF), "little")
            )
            if outer_rm_ring_i:
                ring_b = outer_rm_ring_i.to_bytes(n, "little")
                p = ring_b.find(255, 0)
                while p != -1:
                    bg_seeds.append((p // width, p % width))
                    p = ring_b.find(255, p + 1)

    bg_reached_01 = _scanline_flood_fill(bg_cand_01, width, height, bg_seeds, connectivity=4)

    # 6. Keep 8-connected foreground components overlapping `sketch_core` inside `envelope`,
    #    computed strictly within the tight ROI `(rx0, ry0, rx1, ry1)` since `envelope` is 0 outside!
    bg_roi_01 = bg_reached_01 if is_full_roi else _crop_mask_roi(bg_reached_01, width, rx0, ry0, rx1, ry1)
    roi_n = rw_roi * rh_roi
    if _NP is not None:
        bg_r_arr = _NP.frombuffer(bg_roi_01, dtype=_NP.uint8)
        env_r_arr = _NP.frombuffer(env_roi_ff, dtype=_NP.uint8)
        core_r_arr = _NP.frombuffer(core_roi_ff, dtype=_NP.uint8)
        fg_raw_roi_01 = _NP.where((bg_r_arr == 0) & (env_r_arr > 0), _NP.uint8(1), _NP.uint8(0)).tobytes()
        seed_r_arr = ((bg_r_arr == 0) & (env_r_arr > 0) & (core_r_arr > 0)).reshape(rh_roi, rw_roi)
        run_starts = seed_r_arr.copy()
        if rw_roi > 1:
            run_starts[:, 1:] &= ~seed_r_arr[:, :-1]
        seed_ys, seed_xs = _NP.nonzero(run_starts)
        fg_seeds: list[tuple[int, int]] = list(zip(seed_ys.tolist(), seed_xs.tolist()))
    else:
        roi_all_m = int.from_bytes(b"\xff" * roi_n, "little")
        fg_raw_roi_i = (
            roi_all_m ^ int.from_bytes(bg_roi_01.translate(_NONZERO_TO_FF), "little")
        ) & int.from_bytes(env_roi_ff, "little")
        fg_raw_roi_01 = fg_raw_roi_i.to_bytes(roi_n, "little").translate(_NONZERO_TO_01)
        seed_roi_i = fg_raw_roi_i & int.from_bytes(core_roi_ff, "little")
        fg_seeds = []
        if seed_roi_i:
            seed_b = seed_roi_i.to_bytes(roi_n, "little")
            p = seed_b.find(255, 0)
            while p != -1:
                sy = p // rw_roi
                sx = p - sy * rw_roi
                fg_seeds.append((sy, sx))
                row_end = (sy + 1) * rw_roi
                nxt_zero = seed_b.find(0, p + 1, row_end)
                if nxt_zero == -1:
                    p = seed_b.find(255, row_end)
                else:
                    p = seed_b.find(255, nxt_zero + 1)

    fg_kept_roi_01 = _scanline_flood_fill(fg_raw_roi_01, rw_roi, rh_roi, fg_seeds, connectivity=8)
    fg_roi_ff = fg_kept_roi_01.translate(_NONZERO_TO_FF)

    # 7. Partition into solid interior foreground (>= 3 px inside via 8-connected box erosion so even
    #    45-degree diagonal 3px AA rims stay inside edge_band) within tight ROI.
    solid_roi_ff = _erode8_bytes(fg_roi_ff, rw_roi, rh_roi, radius=3)
    fg_dil1_roi_ff = _dilate4_bytes(fg_roi_ff, rw_roi, rh_roi)

    if _NP is not None:
        solid_r_arr = _NP.frombuffer(solid_roi_ff, dtype=_NP.uint8)
        dil1_r_arr = _NP.frombuffer(fg_dil1_roi_ff, dtype=_NP.uint8)
        env_r_arr = _NP.frombuffer(env_roi_ff, dtype=_NP.uint8)
        edge_roi_ff = _NP.where(
            (dil1_r_arr > 0) & (solid_r_arr == 0) & (env_r_arr > 0), _NP.uint8(255), _NP.uint8(0)
        ).tobytes()
    else:
        edge_roi_i = (
            int.from_bytes(fg_dil1_roi_ff, "little")
            & (roi_all_m ^ int.from_bytes(solid_roi_ff, "little"))
            & int.from_bytes(env_roi_ff, "little")
        )
        edge_roi_ff = edge_roi_i.to_bytes(roi_n, "little")

    # Initialize refined straight-alpha RGBA ROI buffers in C bulk:
    # - solid_roi pixels get generated RGB + alpha 255
    # - everything outside solid_roi starts as (0, 0, 0, 0) and edge_band pixels are solved below
    if _NP is not None:
        gen_r = generated_rgb[0::3]
        gen_g = generated_rgb[1::3]
        gen_b = generated_rgb[2::3]
    gr_roi = gen_r if is_full_roi else _crop_mask_roi(gen_r, width, rx0, ry0, rx1, ry1)
    gg_roi = gen_g if is_full_roi else _crop_mask_roi(gen_g, width, rx0, ry0, rx1, ry1)
    gb_roi = gen_b if is_full_roi else _crop_mask_roi(gen_b, width, rx0, ry0, rx1, ry1)

    if _NP is not None:
        solid_rm = _NP.frombuffer(solid_roi_ff, dtype=_NP.uint8) > 0
        ref_r_roi = bytearray(_NP.where(solid_rm, _NP.frombuffer(gr_roi, dtype=_NP.uint8), _NP.uint8(0)).tobytes())
        ref_g_roi = bytearray(_NP.where(solid_rm, _NP.frombuffer(gg_roi, dtype=_NP.uint8), _NP.uint8(0)).tobytes())
        ref_b_roi = bytearray(_NP.where(solid_rm, _NP.frombuffer(gb_roi, dtype=_NP.uint8), _NP.uint8(0)).tobytes())
        ref_a_roi = bytearray(solid_roi_ff)
    else:
        solid_roi_i = int.from_bytes(solid_roi_ff, "little")
        ref_r_roi = bytearray((int.from_bytes(gr_roi, "little") & solid_roi_i).to_bytes(roi_n, "little"))
        ref_g_roi = bytearray((int.from_bytes(gg_roi, "little") & solid_roi_i).to_bytes(roi_n, "little"))
        ref_b_roi = bytearray((int.from_bytes(gb_roi, "little") & solid_roi_i).to_bytes(roi_n, "little"))
        ref_a_roi = bytearray(solid_roi_ff)

    # 8. Pre-propagate nearest unmixed solid_fg RGB outward by 4 steps in C/NumPy (~3 ms)
    #    so every boundary pixel gets O(1) color-line projection & decontamination!
    nf_r, nf_g, nf_b, nf_valid = _propagate_rgb_outward_fast(
        gr_roi, gg_roi, gb_roi, solid_roi_ff, rw_roi, rh_roi, steps=4
    )

    _NEIGHBORS_8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1))
    sqrt_fn = math.sqrt
    round_fn = round
    f_er = float(er)
    f_eg = float(eg)
    f_eb = float(eb)
    bg_span = bg_high - bg_low
    inv_bg_span = 1.0 / bg_span
    inv_bg_span_safe = 1.0 / (1.0 if bg_span < 1.0 else bg_span)
    inv_256 = 1.0 / 256.0
    fg_roi_b = fg_roi_ff

    for match in _RE_FF_RUNS.finditer(edge_roi_ff):
        start = match.start()
        end = match.end()
        ry, rx = divmod(start, rw_roi)
        for rpos in range(start, end):
            in_fg = fg_roi_b[rpos] != 0
            pr = gr_roi[rpos]
            pg = gg_roi[rpos]
            pb = gb_roi[rpos]

            # Fast path: inner edge-band pixels already matching unmixed solid_fg stay crisp opaque
            if in_fg and nf_valid[rpos] and pr == nf_r[rpos] and pg == nf_g[rpos] and pb == nf_b[rpos]:
                ref_r_roi[rpos] = pr
                ref_g_roi[rpos] = pg
                ref_b_roi[rpos] = pb
                ref_a_roi[rpos] = 255
                rx += 1
                if rx == rw_roi:
                    rx = 0
                    ry += 1
                continue

            ux = pr - f_er
            uy = pg - f_eg
            uz = pb - f_eb
            u_sq = ux * ux + uy * uy + uz * uz

            # Quick skip for pure background pixels in the 1px exterior ring (lazy p_dist)
            p_dist = -1.0
            if not in_fg:
                r_bar = 0.5 * (pr + er)
                w_r = 2.0 + r_bar * inv_256
                w_b = 2.0 + (255.0 - r_bar) * inv_256
                p_dist = sqrt_fn((w_r * ux * ux + 4.0 * uy * uy + w_b * uz * uz) / 3.0)
                c_hi = pr if pr >= pg else pg
                if pb > c_hi:
                    c_hi = pb
                c_lo = pr if pr <= pg else pg
                if pb < c_lo:
                    c_lo = pb
                c_diff = (c_hi - c_lo) - chroma_bg
                if c_diff > 0:
                    p_dist += 0.35 * c_diff
                if p_dist <= noise_floor:
                    rx += 1
                    if rx == rw_roi:
                        rx = 0
                        ry += 1
                    continue

            has_best_fg = False
            b_fr = 0
            b_fg = 0
            b_fb = 0
            best_v_sq = 0.0
            best_perp_sq = 1e18

            if nf_valid[rpos]:
                fr = nf_r[rpos]
                fg_c = nf_g[rpos]
                fb = nf_b[rpos]
                vx = fr - f_er
                vy = fg_c - f_eg
                vz = fb - f_eb
                v_sq = vx * vx + vy * vy + vz * vz
                has_best_fg = True
                b_fr, b_fg, b_fb = fr, fg_c, fb
                best_v_sq = v_sq
                if v_sq >= 1.0:
                    t = (ux * vx + uy * vy + uz * vz) / v_sq
                    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                    dx_r = ux - t * vx
                    dy_r = uy - t * vy
                    dz_r = uz - t * vz
                    best_perp_sq = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r
                else:
                    best_perp_sq = u_sq

            # Fallback / refinement when no solid_fg nearby (ultra-thin 1-3 px shapes) OR high residual
            # (e.g. AA edge next to a dark ink outline whose color differs from the interior fill).
            if not has_best_fg or best_perp_sq > 900.0:
                for dx, dy in _NEIGHBORS_8:
                    nx = rx + dx
                    ny = ry + dy
                    if 0 <= nx < rw_roi and 0 <= ny < rh_roi:
                        ni = ny * rw_roi + nx
                        if fg_roi_b[ni]:
                            fr = gr_roi[ni]
                            fg_c = gg_roi[ni]
                            fb = gb_roi[ni]
                            vx = fr - f_er
                            vy = fg_c - f_eg
                            vz = fb - f_eb
                            v_sq = vx * vx + vy * vy + vz * vz
                            if v_sq > u_sq:
                                t = (ux * vx + uy * vy + uz * vz) / v_sq
                                t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
                                dx_r = ux - t * vx
                                dy_r = uy - t * vy
                                dz_r = uz - t * vz
                                perp_sq = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r
                                if perp_sq < best_perp_sq:
                                    best_perp_sq = perp_sq
                                    best_v_sq = v_sq
                                    has_best_fg = True
                                    b_fr, b_fg, b_fb = fr, fg_c, fb

            if not has_best_fg:
                if in_fg:
                    if p_dist < 0.0:
                        p_dist = _perceptual_distance(pr, pg, pb, er, eg, eb, chroma_bg)
                    if p_dist >= bg_high:
                        ref_r_roi[rpos] = pr
                        ref_g_roi[rpos] = pg
                        ref_b_roi[rpos] = pb
                        ref_a_roi[rpos] = 255
                    elif p_dist > bg_low:
                        a_lin = (p_dist - bg_low) * inv_bg_span
                        av = round_fn(a_lin * 255.0)
                        av = 1 if av < 1 else (255 if av > 255 else av)
                        inv_a = 1.0 - a_lin
                        denom = a_lin if a_lin > 0.15 else 0.15
                        cr = round_fn((pr - inv_a * er) / denom)
                        cg = round_fn((pg - inv_a * eg) / denom)
                        cb = round_fn((pb - inv_a * eb) / denom)
                        ref_r_roi[rpos] = 0 if cr < 0 else (255 if cr > 255 else cr)
                        ref_g_roi[rpos] = 0 if cg < 0 else (255 if cg > 255 else cg)
                        ref_b_roi[rpos] = 0 if cb < 0 else (255 if cb > 255 else cb)
                        ref_a_roi[rpos] = av
                rx += 1
                if rx == rw_roi:
                    rx = 0
                    ry += 1
                continue

            if in_fg and (
                u_sq >= best_v_sq * 0.985
                or (
                    best_perp_sq > 2704.0
                    and (p_dist if p_dist >= 0.0 else _perceptual_distance(pr, pg, pb, er, eg, eb, chroma_bg)) > bg_high
                )
            ):
                ref_r_roi[rpos] = pr
                ref_g_roi[rpos] = pg
                ref_b_roi[rpos] = pb
                ref_a_roi[rpos] = 255
                rx += 1
                if rx == rw_roi:
                    rx = 0
                    ry += 1
                continue

            if best_v_sq >= 64.0:
                vx = b_fr - f_er
                vy = b_fg - f_eg
                vz = b_fb - f_eb
                a_proj = (ux * vx + uy * vy + uz * vz) / best_v_sq
                if a_proj < 0.0:
                    a_proj = 0.0
                elif a_proj > 1.0:
                    a_proj = 1.0

                if (not in_fg) and (a_proj < 0.04 or best_perp_sq > 900.0):
                    rx += 1
                    if rx == rw_roi:
                        rx = 0
                        ry += 1
                    continue
                if a_proj < 0.04:
                    rx += 1
                    if rx == rw_roi:
                        rx = 0
                        ry += 1
                    continue
                if a_proj >= 0.992:
                    ref_r_roi[rpos] = pr
                    ref_g_roi[rpos] = pg
                    ref_b_roi[rpos] = pb
                    ref_a_roi[rpos] = 255
                else:
                    av = round_fn(a_proj * 255.0)
                    av = 1 if av < 1 else (254 if av > 254 else av)
                    inv_a = 1.0 - a_proj
                    denom = a_proj if a_proj > 0.04 else 0.04
                    ur = (pr - inv_a * er) / denom
                    ug = (pg - inv_a * eg) / denom
                    ub = (pb - inv_a * eb) / denom
                    ur = 0.0 if ur < 0.0 else (255.0 if ur > 255.0 else ur)
                    ug = 0.0 if ug < 0.0 else (255.0 if ug > 255.0 else ug)
                    ub = 0.0 if ub < 0.0 else (255.0 if ub > 255.0 else ub)
                    if a_proj < 0.25:
                        pull = (0.25 - a_proj) * 4.0
                        keep = 1.0 - pull
                        ur = keep * ur + pull * b_fr
                        ug = keep * ug + pull * b_fg
                        ub = keep * ub + pull * b_fb
                    ir = round_fn(ur)
                    ig = round_fn(ug)
                    ib = round_fn(ub)
                    ref_r_roi[rpos] = 0 if ir < 0 else (255 if ir > 255 else ir)
                    ref_g_roi[rpos] = 0 if ig < 0 else (255 if ig > 255 else ig)
                    ref_b_roi[rpos] = 0 if ib < 0 else (255 if ib > 255 else ib)
                    ref_a_roi[rpos] = av
            else:
                if p_dist < 0.0:
                    p_dist = _perceptual_distance(pr, pg, pb, er, eg, eb, chroma_bg)
                if p_dist > bg_low:
                    a_lin = (p_dist - bg_low) * inv_bg_span_safe
                    if a_lin > 1.0:
                        a_lin = 1.0
                    av = round_fn(a_lin * 255.0)
                    av = 1 if av < 1 else (255 if av > 255 else av)
                    if av >= 250:
                        ref_r_roi[rpos] = pr
                        ref_g_roi[rpos] = pg
                        ref_b_roi[rpos] = pb
                        ref_a_roi[rpos] = 255
                    else:
                        ref_r_roi[rpos] = b_fr
                        ref_g_roi[rpos] = b_fg
                        ref_b_roi[rpos] = b_fb
                        ref_a_roi[rpos] = av

            rx += 1
            if rx == rw_roi:
                rx = 0
                ry += 1

    # 9. Respect intentional translucent user strokes/materials and static semi-transparent boundary pixels
    has_any_translucent = b"\xff" in orig_alpha.translate(_TRANSLUCENT_TO_FF)
    target_opacity: bytes | None = None
    if has_any_translucent:
        fg_mask_ff = fg_roi_ff if is_full_roi else _paste_mask_roi(fg_roi_ff, width, height, rx0, ry0, rx1, ry1)
        target_opacity = _detect_translucent_target_opacity(orig_alpha, width, height, fg_mask_ff)
    if target_opacity is not None:
        to_roi = target_opacity if is_full_roi else _crop_mask_roi(target_opacity, width, rx0, ry0, rx1, ry1)
        if _NP is not None:
            ra = _NP.frombuffer(ref_a_roi, dtype=_NP.uint8).astype(_NP.uint16)
            to = _NP.frombuffer(to_roi, dtype=_NP.uint8).astype(_NP.uint16)
            mod = ((ra * to + _NP.uint16(127)) // _NP.uint16(255)).astype(_NP.uint8)
            mod = _NP.where((ra > 0) & (to > 0) & (mod == 0), _NP.uint8(1), mod)
            ref_a_roi = bytearray(mod.tobytes())
        else:
            for idx in range(roi_n):
                ra_v = ref_a_roi[idx]
                to_v = to_roi[idx]
                if ra_v > 0 and to_v < 255:
                    if to_v == 0:
                        ref_r_roi[idx] = ref_g_roi[idx] = ref_b_roi[idx] = ref_a_roi[idx] = 0
                    else:
                        mv = (ra_v * to_v + 127) // 255
                        ref_a_roi[idx] = 1 if mv == 0 else mv
    else:
        # Preserve exact straight alpha for static semi-transparent edge pixels (`1 <= orig_alpha <= 254`)
        # ONLY when the pixel itself is still semi-transparent on the refined boundary (`32 <= ref_a <= 245`),
        # so solid +1..2px expanded pixels (`ref_a == 255`) are NEVER downgraded into ghost rings.
        orig_a_roi = orig_alpha if is_full_roi else _crop_mask_roi(orig_alpha, width, rx0, ry0, rx1, ry1)
        semi_orig_roi_ff = orig_a_roi.translate(_SEMI_1_TO_254)
        if b"\xff" in semi_orig_roi_ff:
            for m in _RE_FF_RUNS.finditer(semi_orig_roi_ff):
                for p in range(m.start(), m.end()):
                    if solid_roi_ff[p] == 0 and 32 <= ref_a_roi[p] <= 245:
                        ref_a_roi[p] = orig_a_roi[p]

    # 10. Assemble final straight-alpha RGBA, enforcing canonical (0,0,0,0) and strict region_mask invariance
    if region_mask_weights is None:
        if _NP is not None:
            roi_out = _NP.empty((rh_roi, rw_roi, 4), dtype=_NP.uint8)
            a_arr = _NP.frombuffer(ref_a_roi, dtype=_NP.uint8).reshape(rh_roi, rw_roi)
            nz = a_arr > 0
            roi_out[:, :, 0] = _NP.where(nz, _NP.frombuffer(ref_r_roi, dtype=_NP.uint8).reshape(rh_roi, rw_roi), _NP.uint8(0))
            roi_out[:, :, 1] = _NP.where(nz, _NP.frombuffer(ref_g_roi, dtype=_NP.uint8).reshape(rh_roi, rw_roi), _NP.uint8(0))
            roi_out[:, :, 2] = _NP.where(nz, _NP.frombuffer(ref_b_roi, dtype=_NP.uint8).reshape(rh_roi, rw_roi), _NP.uint8(0))
            roi_out[:, :, 3] = a_arr
            if is_full_roi:
                return RgbaImage(width=width, height=height, pixels=roi_out.tobytes())
            full_out = _NP.zeros((height, width, 4), dtype=_NP.uint8)
            full_out[ry0:ry1, rx0:rx1, :] = roi_out
            return RgbaImage(width=width, height=height, pixels=full_out.tobytes())

        # Exact invariant: every pixel with ref_a_roi == 0 already has ref_r == ref_g == ref_b == 0
        roi_rgba = bytearray(roi_n * 4)
        roi_rgba[0::4] = ref_r_roi
        roi_rgba[1::4] = ref_g_roi
        roi_rgba[2::4] = ref_b_roi
        roi_rgba[3::4] = ref_a_roi
        if is_full_roi:
            return RgbaImage(width=width, height=height, pixels=bytes(roi_rgba))
        out_b = bytearray(n * 4)
        roi_mv = memoryview(roi_rgba)
        roi_stride = rw_roi * 4
        full_stride = width * 4
        src_off = 0
        dst_off = ry0 * full_stride + rx0 * 4
        for _ in range(ry0, ry1):
            out_b[dst_off : dst_off + roi_stride] = roi_mv[src_off : src_off + roi_stride]
            src_off += roi_stride
            dst_off += full_stride
        return RgbaImage(width=width, height=height, pixels=bytes(out_b))

    ref_r = ref_r_roi if is_full_roi else bytearray(_paste_mask_roi(bytes(ref_r_roi), width, height, rx0, ry0, rx1, ry1))
    ref_g = ref_g_roi if is_full_roi else bytearray(_paste_mask_roi(bytes(ref_g_roi), width, height, rx0, ry0, rx1, ry1))
    ref_b = ref_b_roi if is_full_roi else bytearray(_paste_mask_roi(bytes(ref_b_roi), width, height, rx0, ry0, rx1, ry1))
    ref_a = ref_a_roi if is_full_roi else bytearray(_paste_mask_roi(bytes(ref_a_roi), width, height, rx0, ry0, rx1, ry1))

    # Edge-straddling region_mask: rw == 0 MUST remain byte-for-byte identical to original!
    rm_b = bytes(region_mask_weights) if not isinstance(region_mask_weights, bytes) else region_mask_weights
    if _NP is not None:
        orig_arr = _NP.frombuffer(orig_pixels, dtype=_NP.uint8).reshape(n, 4)
        rw_arr = _NP.frombuffer(rm_b, dtype=_NP.uint8)
        ref_arr = _NP.empty((n, 4), dtype=_NP.uint8)
        ref_a_arr = _NP.frombuffer(ref_a, dtype=_NP.uint8)
        ref_nz = ref_a_arr > 0
        ref_arr[:, 0] = _NP.where(ref_nz, _NP.frombuffer(ref_r, dtype=_NP.uint8), _NP.uint8(0))
        ref_arr[:, 1] = _NP.where(ref_nz, _NP.frombuffer(ref_g, dtype=_NP.uint8), _NP.uint8(0))
        ref_arr[:, 2] = _NP.where(ref_nz, _NP.frombuffer(ref_b, dtype=_NP.uint8), _NP.uint8(0))
        ref_arr[:, 3] = ref_a_arr

        out = orig_arr.copy()
        full_in = rw_arr == 255
        out[full_in] = ref_arr[full_in]

        semi_rm = (rw_arr > 0) & (rw_arr < 255)
        if bool(semi_rm.any()):
            rw_s = rw_arr[semi_rm].astype(_NP.int32)
            inv_s = 255 - rw_s
            oa = orig_arr[semi_rm, 3].astype(_NP.int32)
            ra_s = ref_arr[semi_rm, 3].astype(_NP.int32)
            a_out = (oa * inv_s + ra_s * rw_s + 127) // 255
            w_o = oa * inv_s
            w_r = ra_s * rw_s
            w_tot = w_o + w_r
            safe_w = _NP.where(w_tot > 0, w_tot, 1)[:, None]
            rgb_blend = (
                orig_arr[semi_rm, :3].astype(_NP.int32) * w_o[:, None]
                + ref_arr[semi_rm, :3].astype(_NP.int32) * w_r[:, None]
                + (safe_w >> 1)
            ) // safe_w
            a_nz = a_out > 0
            out[semi_rm, :3] = _NP.where(a_nz[:, None], rgb_blend.astype(_NP.uint8), _NP.uint8(0))
            out[semi_rm, 3] = a_out.astype(_NP.uint8)
        return RgbaImage(width=width, height=height, pixels=out.tobytes())

    # Stdlib region_mask composition
    ref_a_b = bytes(ref_a)
    keep_ref_i = int.from_bytes(ref_a_b.translate(_NONZERO_TO_FF), "little")
    clean_r = (int.from_bytes(ref_r, "little") & keep_ref_i).to_bytes(n, "little")
    clean_g = (int.from_bytes(ref_g, "little") & keep_ref_i).to_bytes(n, "little")
    clean_b = (int.from_bytes(ref_b, "little") & keep_ref_i).to_bytes(n, "little")

    rw_0_i = int.from_bytes(rm_b.translate(_ZERO_TO_FF), "little")
    rw_255_i = int.from_bytes(rm_b.translate(b"\x00" * 255 + b"\xff"), "little")

    orig_r = orig_pixels[0::4]
    orig_g = orig_pixels[1::4]
    orig_b = orig_pixels[2::4]

    out_r = bytearray(((int.from_bytes(orig_r, "little") & rw_0_i) | (int.from_bytes(clean_r, "little") & rw_255_i)).to_bytes(n, "little"))
    out_g = bytearray(((int.from_bytes(orig_g, "little") & rw_0_i) | (int.from_bytes(clean_g, "little") & rw_255_i)).to_bytes(n, "little"))
    out_b = bytearray(((int.from_bytes(orig_b, "little") & rw_0_i) | (int.from_bytes(clean_b, "little") & rw_255_i)).to_bytes(n, "little"))
    out_a = bytearray(((int.from_bytes(orig_alpha, "little") & rw_0_i) | (int.from_bytes(ref_a_b, "little") & rw_255_i)).to_bytes(n, "little"))

    semi_rm_ff = rm_b.translate(_SEMI_1_TO_254)
    p = semi_rm_ff.find(255, 0)
    while p != -1:
        rv = rm_b[p]
        inv = 255 - rv
        oa_v = orig_alpha[p]
        ra_v = ref_a_b[p]
        ao = (oa_v * inv + ra_v * rv + 127) // 255
        if ao == 0:
            out_r[p] = out_g[p] = out_b[p] = out_a[p] = 0
        else:
            wo = oa_v * inv
            wr = ra_v * rv
            wt = wo + wr
            if wt > 0:
                half = wt >> 1
                out_r[p] = (orig_r[p] * wo + clean_r[p] * wr + half) // wt
                out_g[p] = (orig_g[p] * wo + clean_g[p] * wr + half) // wt
                out_b[p] = (orig_b[p] * wo + clean_b[p] * wr + half) // wt
            out_a[p] = ao
        p = semi_rm_ff.find(255, p + 1)

    out_px = bytearray(n * 4)
    out_px[0::4] = out_r
    out_px[1::4] = out_g
    out_px[2::4] = out_b
    out_px[3::4] = out_a
    return RgbaImage(width=width, height=height, pixels=bytes(out_px))
