"""Quantitative material-detail evaluation metrics for AssetInk Issue #75 (parent #72).

Provides pure Python 3.12 stdlib implementations with optional NumPy fast paths
(maintaining mathematical parity between both backends) for evaluating fine
material detail on 8-bit straight-alpha RGBA images + per-pixel masks:

- `compute_high_freq_texture_energy`: Laplacian and Sobel high-frequency spatial
  texture energy strictly inside a material mask (zero boundary bleed from outer
  edges or transparent background).
- `compute_directional_anisotropy`: Horizontal vs vertical gradient anisotropy and
  rotation-invariant structure-tensor coherence for directional wood grain clarity.
- `compute_highlight_contrast`: Upper-95th vs median luminance dynamic range and
  mask-perimeter rim specular highlight score for metallic sheen.
- `compute_contrast_pair_separability`: Pixel L1 + high-frequency texture delta
  between floral lace vs plain cloth on an identical `#FFD4D4` pink base.
- `compute_untouched_region_stability`: Drift measurement in untouched regions
  across incremental stroke additions.
- `evaluate_material_detail_report`: Structured JSON-serializable summary report.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Protocol, Sequence

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

_EPS = 1e-12
_ANISOTROPY_NOISE_FLOOR = 0.001


class RgbaImageLike(Protocol):
    """Duck-typed 8-bit RGBA image matching `server.png_codec.RgbaImage` and `experiments.png_utils.RgbaImage`."""

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def pixels(self) -> bytes: ...


def detail_metrics_backend() -> str:
    """Return active numeric backend (`'numpy'` when NumPy is installed, else `'stdlib'`)."""
    return "numpy" if _NP is not None else "stdlib"


def _resolve_use_numpy(use_numpy: bool | None) -> bool:
    if use_numpy is None:
        return _NP is not None
    if use_numpy and _NP is None:
        raise RuntimeError("NumPy backend explicitly requested, but numpy is not installed.")
    return bool(use_numpy)


def _normalize_mask_bytes(
    mask_weights: bytes | bytearray | memoryview | Sequence[int],
    expected_len: int,
    name: str = "mask_weights",
) -> bytes:
    if isinstance(mask_weights, bytes):
        out = mask_weights
    elif isinstance(mask_weights, (bytearray, memoryview)):
        out = bytes(mask_weights)
    else:
        try:
            out = bytes(int(v) for v in mask_weights)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must contain integer mask weights in 0..255: {exc}") from exc
    if len(out) != expected_len:
        raise ValueError(
            f"{name} length mismatch: expected {expected_len} bytes, got {len(out)}."
        )
    return out


def _validate_image(image: RgbaImageLike, name: str = "image") -> tuple[int, int, bytes]:
    w = int(getattr(image, "width", 0))
    h = int(getattr(image, "height", 0))
    pixels = getattr(image, "pixels", None)
    if w <= 0 or h <= 0:
        raise ValueError(f"{name} dimensions must be positive, got {w}x{h}.")
    if not isinstance(pixels, (bytes, bytearray, memoryview)):
        raise ValueError(f"{name}.pixels must be bytes-like.")
    raw = pixels if isinstance(pixels, bytes) else bytes(pixels)
    expected = w * h * 4
    if len(raw) != expected:
        raise ValueError(
            f"{name}.pixels length mismatch for {w}x{h} RGBA: expected {expected}, got {len(raw)}."
        )
    return w, h, raw


def _percentile_sorted(sorted_vals: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile matching `numpy.percentile(..., method='linear')`."""
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    rank = (pct / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = rank - lo
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def _active_bbox_stdlib(
    pixels: bytes,
    mask: bytes,
    width: int,
    height: int,
    *,
    prefer_opaque: bool = True,
) -> tuple[int, int, int, int, int, int]:
    """Return `(x0, y0, x1_excl, y1_excl, count, min_alpha)` of active pixels.

    When `prefer_opaque=True` and the mask contains opaque (`alpha == 255`) pixels,
    uses `min_alpha = 255` so 1-2px anti-aliased stroke fringes (which may carry
    white-backdrop bleed after img2img compositing) never corrupt interior texture,
    grain anisotropy, or rim specular metrics. Fully semi-transparent masks fall
    back cleanly to `min_alpha = 1` (`alpha > 0`).
    """
    zero_row = b"\x00" * width
    min_x_255 = width
    max_x_255 = -1
    min_y_255 = height
    max_y_255 = -1
    count_255 = 0

    min_x_any = width
    max_x_any = -1
    min_y_any = height
    max_y_any = -1
    count_any = 0

    for y in range(height):
        m_row = y * width
        if mask[m_row : m_row + width] == zero_row:
            continue
        p_row = m_row * 4
        row_has_255 = False
        row_has_any = False
        for x in range(width):
            if mask[m_row + x] == 0:
                continue
            a = pixels[p_row + x * 4 + 3]
            if a == 0:
                continue
            if prefer_opaque and a == 255:
                count_255 += 1
                row_has_255 = True
                if x < min_x_255:
                    min_x_255 = x
                if x > max_x_255:
                    max_x_255 = x
            elif count_255 == 0:
                count_any += 1
                row_has_any = True
                if x < min_x_any:
                    min_x_any = x
                if x > max_x_any:
                    max_x_any = x
        if row_has_255:
            if y < min_y_255:
                min_y_255 = y
            max_y_255 = y
        if row_has_any and count_255 == 0:
            if y < min_y_any:
                min_y_any = y
            max_y_any = y

    if prefer_opaque and count_255 > 0:
        return (min_x_255, min_y_255, max_x_255 + 1, max_y_255 + 1, count_255, 255)
    if count_any > 0:
        return (min_x_any, min_y_any, max_x_any + 1, max_y_any + 1, count_any, 1)
    return (0, 0, 0, 0, 0, 1)


def _active_mask_numpy(arr: Any, mask_arr: Any, *, prefer_opaque: bool = True) -> Any:
    assert _NP is not None
    if prefer_opaque:
        opaque = (mask_arr > 0) & (arr[:, :, 3] == 255)
        if bool(_NP.any(opaque)):
            return opaque
    return (mask_arr > 0) & (arr[:, :, 3] > 0)


def _extract_subregion_stdlib(
    pixels: bytes,
    mask: bytes,
    width: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    min_alpha: int = 1,
    need_rgb: bool = True,
) -> tuple[bytearray, list[int], list[int], list[int], list[float]]:
    """Extract cropped active flags, optional R/G/B ints, and Rec.601 luminance floats in bbox."""
    bw = x1 - x0
    bh = y1 - y0
    n = bw * bh
    act = bytearray(n)
    r_arr = [0] * n if need_rgb else []
    g_arr = [0] * n if need_rgb else []
    b_arr = [0] * n if need_rgb else []
    lum_arr = [0.0] * n

    for ry in range(bh):
        sy = y0 + ry
        m_base = sy * width + x0
        p_base = m_base * 4
        dst_row = ry * bw
        for rx in range(bw):
            if mask[m_base + rx] == 0:
                continue
            p = p_base + rx * 4
            a = pixels[p + 3]
            if a >= min_alpha:
                idx = dst_row + rx
                act[idx] = 1
                rv = pixels[p]
                gv = pixels[p + 1]
                bv = pixels[p + 2]
                if need_rgb:
                    r_arr[idx] = rv
                    g_arr[idx] = gv
                    b_arr[idx] = bv
                lum_arr[idx] = 0.299 * rv + 0.587 * gv + 0.114 * bv
    return act, r_arr, g_arr, b_arr, lum_arr


# ---------------------------------------------------------------------------
# 1. High-frequency spatial texture energy (Laplacian + Sobel)
# ---------------------------------------------------------------------------


def _empty_high_freq_report(mask_pixel_count: int = 0) -> dict[str, Any]:
    return {
        "high_freq_energy": 0.0,
        "laplacian_mean": 0.0,
        "laplacian_rms": 0.0,
        "sobel_mean": 0.0,
        "sobel_p90": 0.0,
        "luminance_laplacian_mean": 0.0,
        "luminance_sobel_mean": 0.0,
        "interior_pixel_count": 0,
        "mask_pixel_count": int(mask_pixel_count),
        "used_thin_mask_fallback": False,
    }


def _compute_high_freq_texture_energy_numpy(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
) -> dict[str, Any]:
    assert _NP is not None
    arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(height, width, 4)
    mask_arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
    active = _active_mask_numpy(arr, mask_arr, prefer_opaque=True)
    mask_count = int(_NP.count_nonzero(active))
    if mask_count < 2:
        return _empty_high_freq_report(mask_count)

    ys = _NP.flatnonzero(active.any(axis=1))
    xs = _NP.flatnonzero(active.any(axis=0))
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    bh, bw = y1 - y0, x1 - x0

    sub_rgb = arr[y0:y1, x0:x1, :3].astype(_NP.float64)
    sub_act = active[y0:y1, x0:x1]
    lum = 0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2]

    interior_count = 0
    if bh >= 3 and bw >= 3:
        interior = (
            sub_act[0:-2, 0:-2]
            & sub_act[0:-2, 1:-1]
            & sub_act[0:-2, 2:]
            & sub_act[1:-1, 0:-2]
            & sub_act[1:-1, 1:-1]
            & sub_act[1:-1, 2:]
            & sub_act[2:, 0:-2]
            & sub_act[2:, 1:-1]
            & sub_act[2:, 2:]
        )
        interior_count = int(_NP.count_nonzero(interior))
    else:
        interior = None

    if interior is not None and interior_count > 0:
        inv_lap = 1.0 / (4.0 * 255.0)
        inv_sob = 1.0 / (8.0 * 255.0)

        c = sub_rgb[1:-1, 1:-1]
        lap_rgb = _NP.abs(
            4.0 * c
            - sub_rgb[1:-1, 0:-2]
            - sub_rgb[1:-1, 2:]
            - sub_rgb[0:-2, 1:-1]
            - sub_rgb[2:, 1:-1]
        ) * inv_lap
        lap_px = lap_rgb.mean(axis=2)[interior]

        gx_rgb = (
            -sub_rgb[0:-2, 0:-2]
            + sub_rgb[0:-2, 2:]
            - 2.0 * sub_rgb[1:-1, 0:-2]
            + 2.0 * sub_rgb[1:-1, 2:]
            - sub_rgb[2:, 0:-2]
            + sub_rgb[2:, 2:]
        ) * inv_sob
        gy_rgb = (
            -sub_rgb[0:-2, 0:-2]
            - 2.0 * sub_rgb[0:-2, 1:-1]
            - sub_rgb[0:-2, 2:]
            + sub_rgb[2:, 0:-2]
            + 2.0 * sub_rgb[2:, 1:-1]
            + sub_rgb[2:, 2:]
        ) * inv_sob
        sobel_px = _NP.hypot(gx_rgb, gy_rgb).mean(axis=2)[interior]

        lum_lap = (
            _NP.abs(
                4.0 * lum[1:-1, 1:-1]
                - lum[1:-1, 0:-2]
                - lum[1:-1, 2:]
                - lum[0:-2, 1:-1]
                - lum[2:, 1:-1]
            )
            * inv_lap
        )[interior]
        lum_gx = (
            -lum[0:-2, 0:-2]
            + lum[0:-2, 2:]
            - 2.0 * lum[1:-1, 0:-2]
            + 2.0 * lum[1:-1, 2:]
            - lum[2:, 0:-2]
            + lum[2:, 2:]
        ) * inv_sob
        lum_gy = (
            -lum[0:-2, 0:-2]
            - 2.0 * lum[0:-2, 1:-1]
            - lum[0:-2, 2:]
            + lum[2:, 0:-2]
            + 2.0 * lum[2:, 1:-1]
            + lum[2:, 2:]
        ) * inv_sob
        lum_sobel = _NP.hypot(lum_gx, lum_gy)[interior]

        lap_mean = float(_NP.mean(lap_px))
        lap_rms = float(_NP.sqrt(_NP.mean(lap_px * lap_px)))
        sobel_mean = float(_NP.mean(sobel_px))
        sobel_p90 = float(_NP.percentile(sobel_px, 90.0))
        lum_lap_mean = float(_NP.mean(lum_lap))
        lum_sobel_mean = float(_NP.mean(lum_sobel))
        hf = 0.6 * lap_mean + 0.4 * sobel_mean
        return {
            "high_freq_energy": round(hf, 6),
            "laplacian_mean": round(lap_mean, 6),
            "laplacian_rms": round(lap_rms, 6),
            "sobel_mean": round(sobel_mean, 6),
            "sobel_p90": round(sobel_p90, 6),
            "luminance_laplacian_mean": round(lum_lap_mean, 6),
            "luminance_sobel_mean": round(lum_sobel_mean, 6),
            "interior_pixel_count": interior_count,
            "mask_pixel_count": mask_count,
            "used_thin_mask_fallback": False,
        }

    # Thin-mask fallback: evaluate only pairs of adjacent active pixels (zero outer-edge bleed)
    rgb_diffs: list[Any] = []
    lum_diffs: list[Any] = []
    if bw >= 2:
        hp = sub_act[:, :-1] & sub_act[:, 1:]
        if _NP.any(hp):
            rgb_diffs.append(_NP.abs(sub_rgb[:, 1:] - sub_rgb[:, :-1]).mean(axis=2)[hp] / 255.0)
            lum_diffs.append(_NP.abs(lum[:, 1:] - lum[:, :-1])[hp] / 255.0)
    if bh >= 2:
        vp = sub_act[:-1, :] & sub_act[1:, :]
        if _NP.any(vp):
            rgb_diffs.append(_NP.abs(sub_rgb[1:, :] - sub_rgb[:-1, :]).mean(axis=2)[vp] / 255.0)
            lum_diffs.append(_NP.abs(lum[1:, :] - lum[:-1, :])[vp] / 255.0)

    if not rgb_diffs:
        return _empty_high_freq_report(mask_count)

    all_rgb = _NP.concatenate(rgb_diffs)
    all_lum = _NP.concatenate(lum_diffs)
    d_mean = float(_NP.mean(all_rgb))
    d_rms = float(_NP.sqrt(_NP.mean(all_rgb * all_rgb)))
    d_p90 = float(_NP.percentile(all_rgb, 90.0))
    l_mean = float(_NP.mean(all_lum))
    return {
        "high_freq_energy": round(d_mean, 6),
        "laplacian_mean": round(d_mean, 6),
        "laplacian_rms": round(d_rms, 6),
        "sobel_mean": round(d_mean, 6),
        "sobel_p90": round(d_p90, 6),
        "luminance_laplacian_mean": round(l_mean, 6),
        "luminance_sobel_mean": round(l_mean, 6),
        "interior_pixel_count": 0,
        "mask_pixel_count": mask_count,
        "used_thin_mask_fallback": True,
    }


def _compute_high_freq_texture_energy_stdlib(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
) -> dict[str, Any]:
    x0, y0, x1, y1, mask_count, min_alpha = _active_bbox_stdlib(
        pixels, mask, width, height, prefer_opaque=True
    )
    if mask_count < 2:
        return _empty_high_freq_report(mask_count)

    bw = x1 - x0
    bh = y1 - y0
    act, r_arr, g_arr, b_arr, lum_arr = _extract_subregion_stdlib(
        pixels, mask, width, x0, y0, x1, y1, min_alpha=min_alpha
    )

    inv_lap = 1.0 / (4.0 * 255.0)
    inv_sob = 1.0 / (8.0 * 255.0)
    hypot = math.hypot

    lap_sum = 0.0
    lap_sq_sum = 0.0
    sobel_sum = 0.0
    lum_lap_sum = 0.0
    lum_sobel_sum = 0.0
    sobel_vals: list[float] = []
    interior_count = 0

    if bh >= 3 and bw >= 3:
        a = act
        r = r_arr
        g = g_arr
        b = b_arr
        lum = lum_arr
        for ry in range(1, bh - 1):
            r0 = (ry - 1) * bw
            r1 = ry * bw
            r2 = (ry + 1) * bw
            for rx in range(1, bw - 1):
                c_idx = r1 + rx
                if not a[c_idx]:
                    continue
                i00 = r0 + rx - 1
                i01 = r0 + rx
                i02 = r0 + rx + 1
                i10 = c_idx - 1
                i12 = c_idx + 1
                i20 = r2 + rx - 1
                i21 = r2 + rx
                i22 = r2 + rx + 1
                if not (
                    a[i00]
                    and a[i01]
                    and a[i02]
                    and a[i10]
                    and a[i12]
                    and a[i20]
                    and a[i21]
                    and a[i22]
                ):
                    continue

                interior_count += 1
                # R channel
                r00, r01, r02 = r[i00], r[i01], r[i02]
                r10, r12 = r[i10], r[i12]
                r20, r21, r22 = r[i20], r[i21], r[i22]
                lap_r = abs(4 * r[c_idx] - r10 - r12 - r01 - r21)
                gx_r = -r00 + r02 - 2 * r10 + 2 * r12 - r20 + r22
                gy_r = -r00 - 2 * r01 - r02 + r20 + 2 * r21 + r22
                # G channel
                g00, g01, g02 = g[i00], g[i01], g[i02]
                g10, g12 = g[i10], g[i12]
                g20, g21, g22 = g[i20], g[i21], g[i22]
                lap_g = abs(4 * g[c_idx] - g10 - g12 - g01 - g21)
                gx_g = -g00 + g02 - 2 * g10 + 2 * g12 - g20 + g22
                gy_g = -g00 - 2 * g01 - g02 + g20 + 2 * g21 + g22
                # B channel
                b00, b01, b02 = b[i00], b[i01], b[i02]
                b10, b12 = b[i10], b[i12]
                b20, b21, b22 = b[i20], b[i21], b[i22]
                lap_b = abs(4 * b[c_idx] - b10 - b12 - b01 - b21)
                gx_b = -b00 + b02 - 2 * b10 + 2 * b12 - b20 + b22
                gy_b = -b00 - 2 * b01 - b02 + b20 + 2 * b21 + b22

                lap_v = ((lap_r + lap_g + lap_b) / 3.0) * inv_lap
                sob_v = ((hypot(gx_r, gy_r) + hypot(gx_g, gy_g) + hypot(gx_b, gy_b)) / 3.0) * inv_sob

                lap_sum += lap_v
                lap_sq_sum += lap_v * lap_v
                sobel_sum += sob_v
                sobel_vals.append(sob_v)

                l00, l01, l02 = lum[i00], lum[i01], lum[i02]
                l10, l12 = lum[i10], lum[i12]
                l20, l21, l22 = lum[i20], lum[i21], lum[i22]
                ll = abs(4.0 * lum[c_idx] - l10 - l12 - l01 - l21) * inv_lap
                lgx = (-l00 + l02 - 2.0 * l10 + 2.0 * l12 - l20 + l22) * inv_sob
                lgy = (-l00 - 2.0 * l01 - l02 + l20 + 2.0 * l21 + l22) * inv_sob
                lum_lap_sum += ll
                lum_sobel_sum += hypot(lgx, lgy)

    if interior_count > 0:
        inv_n = 1.0 / float(interior_count)
        lap_mean = lap_sum * inv_n
        lap_rms = math.sqrt(lap_sq_sum * inv_n)
        sobel_mean = sobel_sum * inv_n
        sobel_vals.sort()
        sobel_p90 = _percentile_sorted(sobel_vals, 90.0)
        lum_lap_mean = lum_lap_sum * inv_n
        lum_sobel_mean = lum_sobel_sum * inv_n
        hf = 0.6 * lap_mean + 0.4 * sobel_mean
        return {
            "high_freq_energy": round(hf, 6),
            "laplacian_mean": round(lap_mean, 6),
            "laplacian_rms": round(lap_rms, 6),
            "sobel_mean": round(sobel_mean, 6),
            "sobel_p90": round(sobel_p90, 6),
            "luminance_laplacian_mean": round(lum_lap_mean, 6),
            "luminance_sobel_mean": round(lum_sobel_mean, 6),
            "interior_pixel_count": interior_count,
            "mask_pixel_count": mask_count,
            "used_thin_mask_fallback": False,
        }

    # Thin-mask fallback matching NumPy exactly
    pair_rgb: list[float] = []
    pair_lum: list[float] = []
    inv_3_255 = 1.0 / (3.0 * 255.0)
    inv_255 = 1.0 / 255.0
    if bw >= 2:
        for ry in range(bh):
            row = ry * bw
            for rx in range(bw - 1):
                a = row + rx
                b = a + 1
                if act[a] and act[b]:
                    pair_rgb.append(
                        (abs(r_arr[b] - r_arr[a]) + abs(g_arr[b] - g_arr[a]) + abs(b_arr[b] - b_arr[a]))
                        * inv_3_255
                    )
                    pair_lum.append(abs(lum_arr[b] - lum_arr[a]) * inv_255)
    if bh >= 2:
        for ry in range(bh - 1):
            row = ry * bw
            next_row = row + bw
            for rx in range(bw):
                a = row + rx
                b = next_row + rx
                if act[a] and act[b]:
                    pair_rgb.append(
                        (abs(r_arr[b] - r_arr[a]) + abs(g_arr[b] - g_arr[a]) + abs(b_arr[b] - b_arr[a]))
                        * inv_3_255
                    )
                    pair_lum.append(abs(lum_arr[b] - lum_arr[a]) * inv_255)

    if not pair_rgb:
        return _empty_high_freq_report(mask_count)

    inv_p = 1.0 / float(len(pair_rgb))
    d_mean = sum(pair_rgb) * inv_p
    d_rms = math.sqrt(sum(v * v for v in pair_rgb) * inv_p)
    pair_rgb.sort()
    d_p90 = _percentile_sorted(pair_rgb, 90.0)
    l_mean = sum(pair_lum) * inv_p
    return {
        "high_freq_energy": round(d_mean, 6),
        "laplacian_mean": round(d_mean, 6),
        "laplacian_rms": round(d_rms, 6),
        "sobel_mean": round(d_mean, 6),
        "sobel_p90": round(d_p90, 6),
        "luminance_laplacian_mean": round(l_mean, 6),
        "luminance_sobel_mean": round(l_mean, 6),
        "interior_pixel_count": 0,
        "mask_pixel_count": mask_count,
        "used_thin_mask_fallback": True,
    }


def compute_high_freq_texture_energy(
    image: RgbaImageLike,
    mask_weights: bytes | bytearray | memoryview | Sequence[int],
    *,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Compute Laplacian & Sobel high-frequency spatial texture energy inside `mask_weights`.

    Restricts 3x3 stencils strictly to interior mask pixels (all 9 neighbors active
    and opaque/non-transparent) so outer silhouette edges never inflate flat fills.
    """
    width, height, pixels = _validate_image(image)
    mask = _normalize_mask_bytes(mask_weights, width * height)
    if _resolve_use_numpy(use_numpy):
        return _compute_high_freq_texture_energy_numpy(width, height, pixels, mask)
    return _compute_high_freq_texture_energy_stdlib(width, height, pixels, mask)


# ---------------------------------------------------------------------------
# 2. Directional gradient anisotropy (wood grain clarity)
# ---------------------------------------------------------------------------


def _empty_anisotropy_report(mask_pixel_count: int = 0) -> dict[str, Any]:
    return {
        "anisotropy": 0.0,
        "raw_hv_anisotropy": 0.0,
        "structure_coherence": 0.0,
        "directional_grain_score": 0.0,
        "mean_abs_gx": 0.0,
        "mean_abs_gy": 0.0,
        "gx_to_gy_ratio": None,
        "dominant_grain_orientation": "flat",
        "interior_pixel_count": 0,
        "mask_pixel_count": int(mask_pixel_count),
    }


def _finalize_anisotropy_stats(
    mean_abs_gx: float,
    mean_abs_gy: float,
    jxx: float,
    jyy: float,
    jxy: float,
    interior_count: int,
    mask_count: int,
) -> dict[str, Any]:
    total_abs = mean_abs_gx + mean_abs_gy
    diff_abs = abs(mean_abs_gx - mean_abs_gy)

    anisotropy = diff_abs / (total_abs + _ANISOTROPY_NOISE_FLOOR) if total_abs > _EPS else 0.0
    raw_hv = (diff_abs / total_abs) if total_abs > _EPS else 0.0

    trace = jxx + jyy
    if trace > _EPS:
        coherence = math.hypot(jxx - jyy, 2.0 * jxy) / trace
        coherence = max(0.0, min(1.0, coherence))
    else:
        coherence = 0.0

    # Gate coherence by gradient presence so flat or near-flat fills score near 0
    strength_gate = min(1.0, total_abs / 0.015)
    directional_grain_score = coherence * strength_gate

    if total_abs < 0.002:
        orientation = "flat"
    elif anisotropy >= 0.20:
        # Horizontal fibers change rapidly along Y (|Gy| > |Gx|); vertical fibers change along X.
        orientation = "horizontal" if mean_abs_gy > mean_abs_gx else "vertical"
    elif coherence >= 0.35:
        orientation = "diagonal"
    else:
        orientation = "isotropic"

    gx_to_gy: float | None
    if mean_abs_gy > _EPS:
        gx_to_gy = round(mean_abs_gx / mean_abs_gy, 4)
    elif mean_abs_gx > _EPS:
        gx_to_gy = None
    else:
        gx_to_gy = None

    return {
        "anisotropy": round(anisotropy, 6),
        "raw_hv_anisotropy": round(raw_hv, 6),
        "structure_coherence": round(coherence, 6),
        "directional_grain_score": round(directional_grain_score, 6),
        "mean_abs_gx": round(mean_abs_gx, 6),
        "mean_abs_gy": round(mean_abs_gy, 6),
        "gx_to_gy_ratio": gx_to_gy,
        "dominant_grain_orientation": orientation,
        "interior_pixel_count": interior_count,
        "mask_pixel_count": mask_count,
    }


def _compute_directional_anisotropy_numpy(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
) -> dict[str, Any]:
    assert _NP is not None
    arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(height, width, 4)
    mask_arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
    active = _active_mask_numpy(arr, mask_arr, prefer_opaque=True)
    mask_count = int(_NP.count_nonzero(active))
    if mask_count < 3:
        return _empty_anisotropy_report(mask_count)

    ys = _NP.flatnonzero(active.any(axis=1))
    xs = _NP.flatnonzero(active.any(axis=0))
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    bh, bw = y1 - y0, x1 - x0
    if bh < 3 or bw < 3:
        return _empty_anisotropy_report(mask_count)

    sub_rgb = arr[y0:y1, x0:x1, :3].astype(_NP.float64)
    sub_act = active[y0:y1, x0:x1]
    interior = (
        sub_act[0:-2, 0:-2]
        & sub_act[0:-2, 1:-1]
        & sub_act[0:-2, 2:]
        & sub_act[1:-1, 0:-2]
        & sub_act[1:-1, 1:-1]
        & sub_act[1:-1, 2:]
        & sub_act[2:, 0:-2]
        & sub_act[2:, 1:-1]
        & sub_act[2:, 2:]
    )
    interior_count = int(_NP.count_nonzero(interior))
    if interior_count == 0:
        return _empty_anisotropy_report(mask_count)

    lum = 0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2]
    inv_sob = 1.0 / (8.0 * 255.0)
    gx = (
        -lum[0:-2, 0:-2]
        + lum[0:-2, 2:]
        - 2.0 * lum[1:-1, 0:-2]
        + 2.0 * lum[1:-1, 2:]
        - lum[2:, 0:-2]
        + lum[2:, 2:]
    )[interior] * inv_sob
    gy = (
        -lum[0:-2, 0:-2]
        - 2.0 * lum[0:-2, 1:-1]
        - lum[0:-2, 2:]
        + lum[2:, 0:-2]
        + 2.0 * lum[2:, 1:-1]
        + lum[2:, 2:]
    )[interior] * inv_sob

    return _finalize_anisotropy_stats(
        mean_abs_gx=float(_NP.mean(_NP.abs(gx))),
        mean_abs_gy=float(_NP.mean(_NP.abs(gy))),
        jxx=float(_NP.mean(gx * gx)),
        jyy=float(_NP.mean(gy * gy)),
        jxy=float(_NP.mean(gx * gy)),
        interior_count=interior_count,
        mask_count=mask_count,
    )


def _compute_directional_anisotropy_stdlib(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
) -> dict[str, Any]:
    x0, y0, x1, y1, mask_count, min_alpha = _active_bbox_stdlib(
        pixels, mask, width, height, prefer_opaque=True
    )
    if mask_count < 3:
        return _empty_anisotropy_report(mask_count)

    bw = x1 - x0
    bh = y1 - y0
    if bh < 3 or bw < 3:
        return _empty_anisotropy_report(mask_count)

    act, _, _, _, lum_arr = _extract_subregion_stdlib(
        pixels, mask, width, x0, y0, x1, y1, min_alpha=min_alpha, need_rgb=False
    )
    inv_sob = 1.0 / (8.0 * 255.0)

    abs_gx_sum = 0.0
    abs_gy_sum = 0.0
    jxx_sum = 0.0
    jyy_sum = 0.0
    jxy_sum = 0.0
    interior_count = 0

    for ry in range(1, bh - 1):
        r0 = (ry - 1) * bw
        r1 = ry * bw
        r2 = (ry + 1) * bw
        for rx in range(1, bw - 1):
            c_idx = r1 + rx
            if not act[c_idx]:
                continue
            i00 = r0 + rx - 1
            i01 = r0 + rx
            i02 = r0 + rx + 1
            i10 = c_idx - 1
            i12 = c_idx + 1
            i20 = r2 + rx - 1
            i21 = r2 + rx
            i22 = r2 + rx + 1
            if not (
                act[i00]
                and act[i01]
                and act[i02]
                and act[i10]
                and act[i12]
                and act[i20]
                and act[i21]
                and act[i22]
            ):
                continue

            interior_count += 1
            gx = (
                -lum_arr[i00]
                + lum_arr[i02]
                - 2.0 * lum_arr[i10]
                + 2.0 * lum_arr[i12]
                - lum_arr[i20]
                + lum_arr[i22]
            ) * inv_sob
            gy = (
                -lum_arr[i00]
                - 2.0 * lum_arr[i01]
                - lum_arr[i02]
                + lum_arr[i20]
                + 2.0 * lum_arr[i21]
                + lum_arr[i22]
            ) * inv_sob
            abs_gx_sum += abs(gx)
            abs_gy_sum += abs(gy)
            jxx_sum += gx * gx
            jyy_sum += gy * gy
            jxy_sum += gx * gy

    if interior_count == 0:
        return _empty_anisotropy_report(mask_count)

    inv_n = 1.0 / float(interior_count)
    return _finalize_anisotropy_stats(
        mean_abs_gx=abs_gx_sum * inv_n,
        mean_abs_gy=abs_gy_sum * inv_n,
        jxx=jxx_sum * inv_n,
        jyy=jyy_sum * inv_n,
        jxy=jxy_sum * inv_n,
        interior_count=interior_count,
        mask_count=mask_count,
    )


def compute_directional_anisotropy(
    image: RgbaImageLike,
    mask_weights: bytes | bytearray | memoryview | Sequence[int],
    *,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Compute horizontal vs vertical gradient anisotropy and structure-tensor coherence.

    High `anisotropy` & `directional_grain_score` indicate clear directional fibers
    such as wood grain; flat fills and isotropic noise score near `0.0`.
    """
    width, height, pixels = _validate_image(image)
    mask = _normalize_mask_bytes(mask_weights, width * height)
    if _resolve_use_numpy(use_numpy):
        return _compute_directional_anisotropy_numpy(width, height, pixels, mask)
    return _compute_directional_anisotropy_stdlib(width, height, pixels, mask)


# ---------------------------------------------------------------------------
# 3. Metallic highlight contrast & rim specular score
# ---------------------------------------------------------------------------


def _empty_highlight_report(mask_pixel_count: int = 0) -> dict[str, Any]:
    return {
        "highlight_contrast_score": 0.0,
        "upper_95_vs_median": 0.0,
        "dynamic_range_p95_p05": 0.0,
        "specular_tail_p99_p50": 0.0,
        "rim_highlight_contrast": 0.0,
        "rim_specular_fraction": 0.0,
        "rim_specular_score": 0.0,
        "p05_luminance": 0.0,
        "p50_luminance": 0.0,
        "p95_luminance": 0.0,
        "p99_luminance": 0.0,
        "rim_p95_luminance": 0.0,
        "core_p50_luminance": 0.0,
        "rim_width_px": 0,
        "rim_pixel_count": 0,
        "core_pixel_count": 0,
        "mask_pixel_count": int(mask_pixel_count),
    }


def _resolve_rim_width(bh: int, bw: int, rim_width_px: int | None) -> int:
    if rim_width_px is not None:
        if rim_width_px < 1:
            raise ValueError(f"rim_width_px must be >= 1, got {rim_width_px}.")
        return int(rim_width_px)
    return max(2, min(8, min(bh, bw) // 10))


def _compute_highlight_contrast_numpy(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
    rim_width_px: int | None,
) -> dict[str, Any]:
    assert _NP is not None
    arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(height, width, 4)
    mask_arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
    active = _active_mask_numpy(arr, mask_arr, prefer_opaque=True)
    mask_count = int(_NP.count_nonzero(active))
    if mask_count == 0:
        return _empty_highlight_report(0)

    ys = _NP.flatnonzero(active.any(axis=1))
    xs = _NP.flatnonzero(active.any(axis=0))
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    bh, bw = y1 - y0, x1 - x0
    rim_w = _resolve_rim_width(bh, bw, rim_width_px)

    sub_rgb = arr[y0:y1, x0:x1, :3].astype(_NP.float64)
    sub_act = active[y0:y1, x0:x1]
    lum = (0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2]) / 255.0

    all_lum = lum[sub_act]
    p05, p50, p95, p99 = (float(v) for v in _NP.percentile(all_lum, [5.0, 50.0, 95.0, 99.0]))

    ps = _NP.zeros((bh + 1, bw + 1), dtype=_NP.int32)
    ps[1:, 1:] = _NP.cumsum(_NP.cumsum(sub_act.astype(_NP.int32), axis=0), axis=1)
    core = _NP.zeros((bh, bw), dtype=bool)
    if bh > 2 * rim_w and bw > 2 * rim_w:
        win = 2 * rim_w + 1
        need = win * win
        box_sum = ps[win:, win:] - ps[:-win, win:] - ps[win:, :-win] + ps[:-win, :-win]
        core[rim_w : bh - rim_w, rim_w : bw - rim_w] = box_sum == need
    rim = sub_act & (~core)

    rim_lum = lum[rim]
    core_lum = lum[core]
    rim_count = int(rim_lum.size)
    core_count = int(core_lum.size)

    rim_p95 = float(_NP.percentile(rim_lum, 95.0)) if rim_count > 0 else p95
    core_p50 = float(_NP.percentile(core_lum, 50.0)) if core_count > 0 else p50

    upper_95_vs_median = max(0.0, p95 - p50)
    dyn_range = max(0.0, p95 - p05)
    spec_tail = max(0.0, p99 - p50)
    rim_contrast = max(0.0, rim_p95 - core_p50)
    spec_thresh = min(0.98, p50 + 0.12)
    rim_spec_frac = (
        float(_NP.count_nonzero(rim_lum >= spec_thresh)) / float(rim_count)
        if rim_count > 0
        else 0.0
    )
    rim_specular_score = 0.7 * rim_contrast + 0.3 * spec_tail
    highlight_score = 0.5 * upper_95_vs_median + 0.5 * rim_specular_score

    return {
        "highlight_contrast_score": round(highlight_score, 6),
        "upper_95_vs_median": round(upper_95_vs_median, 6),
        "dynamic_range_p95_p05": round(dyn_range, 6),
        "specular_tail_p99_p50": round(spec_tail, 6),
        "rim_highlight_contrast": round(rim_contrast, 6),
        "rim_specular_fraction": round(rim_spec_frac, 6),
        "rim_specular_score": round(rim_specular_score, 6),
        "p05_luminance": round(p05, 6),
        "p50_luminance": round(p50, 6),
        "p95_luminance": round(p95, 6),
        "p99_luminance": round(p99, 6),
        "rim_p95_luminance": round(rim_p95, 6),
        "core_p50_luminance": round(core_p50, 6),
        "rim_width_px": rim_w,
        "rim_pixel_count": rim_count,
        "core_pixel_count": core_count,
        "mask_pixel_count": mask_count,
    }


def _compute_highlight_contrast_stdlib(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
    rim_width_px: int | None,
) -> dict[str, Any]:
    x0, y0, x1, y1, mask_count, min_alpha = _active_bbox_stdlib(
        pixels, mask, width, height, prefer_opaque=True
    )
    if mask_count == 0:
        return _empty_highlight_report(0)

    bw = x1 - x0
    bh = y1 - y0
    rim_w = _resolve_rim_width(bh, bw, rim_width_px)
    act, _, _, _, lum_255 = _extract_subregion_stdlib(
        pixels, mask, width, x0, y0, x1, y1, min_alpha=min_alpha, need_rgb=False
    )

    # 2D integral image over sub_act for exact O(bh*bw) Chebyshev rim/core split
    ps_w = bw + 1
    ps = [0] * ((bh + 1) * ps_w)
    for ry in range(bh):
        row_acc = 0
        src_row = ry * bw
        cur_ps_row = (ry + 1) * ps_w
        prev_ps_row = ry * ps_w
        for rx in range(bw):
            row_acc += act[src_row + rx]
            ps[cur_ps_row + rx + 1] = ps[prev_ps_row + rx + 1] + row_acc

    inv_255 = 1.0 / 255.0
    all_lum: list[float] = []
    rim_lum: list[float] = []
    core_lum: list[float] = []
    has_core_window = bh > 2 * rim_w and bw > 2 * rim_w
    win = 2 * rim_w + 1
    need = win * win

    for ry in range(bh):
        src_row = ry * bw
        in_y_core = has_core_window and (rim_w <= ry < bh - rim_w)
        if in_y_core:
            r_top = (ry - rim_w) * ps_w
            r_bot = (ry + rim_w + 1) * ps_w
        else:
            r_top = 0
            r_bot = 0
        for rx in range(bw):
            idx = src_row + rx
            if not act[idx]:
                continue
            lv = lum_255[idx] * inv_255
            all_lum.append(lv)
            is_core = False
            if in_y_core and (rim_w <= rx < bw - rim_w):
                c_left = rx - rim_w
                c_right = rx + rim_w + 1
                box_sum = (
                    ps[r_bot + c_right]
                    - ps[r_top + c_right]
                    - ps[r_bot + c_left]
                    + ps[r_top + c_left]
                )
                is_core = box_sum == need
            if is_core:
                core_lum.append(lv)
            else:
                rim_lum.append(lv)

    all_lum.sort()
    p05 = _percentile_sorted(all_lum, 5.0)
    p50 = _percentile_sorted(all_lum, 50.0)
    p95 = _percentile_sorted(all_lum, 95.0)
    p99 = _percentile_sorted(all_lum, 99.0)

    rim_count = len(rim_lum)
    core_count = len(core_lum)
    if rim_count > 0:
        rim_lum.sort()
        rim_p95 = _percentile_sorted(rim_lum, 95.0)
    else:
        rim_p95 = p95

    if core_count > 0:
        core_lum.sort()
        core_p50 = _percentile_sorted(core_lum, 50.0)
    else:
        core_p50 = p50

    upper_95_vs_median = max(0.0, p95 - p50)
    dyn_range = max(0.0, p95 - p05)
    spec_tail = max(0.0, p99 - p50)
    rim_contrast = max(0.0, rim_p95 - core_p50)
    spec_thresh = min(0.98, p50 + 0.12)
    rim_spec_frac = (
        sum(1 for v in rim_lum if v >= spec_thresh) / float(rim_count)
        if rim_count > 0
        else 0.0
    )
    rim_specular_score = 0.7 * rim_contrast + 0.3 * spec_tail
    highlight_score = 0.5 * upper_95_vs_median + 0.5 * rim_specular_score

    return {
        "highlight_contrast_score": round(highlight_score, 6),
        "upper_95_vs_median": round(upper_95_vs_median, 6),
        "dynamic_range_p95_p05": round(dyn_range, 6),
        "specular_tail_p99_p50": round(spec_tail, 6),
        "rim_highlight_contrast": round(rim_contrast, 6),
        "rim_specular_fraction": round(rim_spec_frac, 6),
        "rim_specular_score": round(rim_specular_score, 6),
        "p05_luminance": round(p05, 6),
        "p50_luminance": round(p50, 6),
        "p95_luminance": round(p95, 6),
        "p99_luminance": round(p99, 6),
        "rim_p95_luminance": round(rim_p95, 6),
        "core_p50_luminance": round(core_p50, 6),
        "rim_width_px": rim_w,
        "rim_pixel_count": rim_count,
        "core_pixel_count": core_count,
        "mask_pixel_count": mask_count,
    }


def compute_highlight_contrast(
    image: RgbaImageLike,
    mask_weights: bytes | bytearray | memoryview | Sequence[int],
    *,
    rim_width_px: int | None = None,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Compute upper-95th vs median luminance dynamic range and rim specular score.

    Measures metallic sheen & beveled rim highlights inside `mask_weights`.
    """
    width, height, pixels = _validate_image(image)
    mask = _normalize_mask_bytes(mask_weights, width * height)
    if _resolve_use_numpy(use_numpy):
        return _compute_highlight_contrast_numpy(width, height, pixels, mask, rim_width_px)
    return _compute_highlight_contrast_stdlib(width, height, pixels, mask, rim_width_px)


# ---------------------------------------------------------------------------
# 4. Contrast-pair separability (floral lace vs plain cloth on #FFD4D4)
# ---------------------------------------------------------------------------


def compute_contrast_pair_separability(
    img_a: RgbaImageLike,
    img_b: RgbaImageLike,
    mask_weights: bytes | bytearray | memoryview | Sequence[int],
    *,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Measure pixel L1 + high-frequency texture delta between two outputs on the same mask.

    Intended for `#72/#75` contrast control: `img_a` = floral lace (`#FFD4D4`) vs
    `img_b` = plain pink cloth (`#FFD4D4`). Positive `high_freq_delta` means `img_a`
    exhibits richer fine texture detail than `img_b`.
    """
    return _compute_contrast_pair_separability_impl(
        img_a, img_b, mask_weights, use_numpy=use_numpy
    )


def _compute_contrast_pair_separability_impl(
    img_a: RgbaImageLike,
    img_b: RgbaImageLike,
    mask_weights: bytes | bytearray | memoryview | Sequence[int],
    *,
    use_numpy: bool | None = None,
    precomputed_hf_a: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wa, ha, pa = _validate_image(img_a, name="img_a")
    wb, hb, pb = _validate_image(img_b, name="img_b")
    if (wa, ha) != (wb, hb):
        raise ValueError(
            f"Image dimensions must match for contrast-pair comparison: {wa}x{ha} vs {wb}x{hb}."
        )
    mask = _normalize_mask_bytes(mask_weights, wa * ha)
    np_active = _resolve_use_numpy(use_numpy)

    hf_a = (
        precomputed_hf_a
        if precomputed_hf_a is not None
        else (
            _compute_high_freq_texture_energy_numpy(wa, ha, pa, mask)
            if np_active
            else _compute_high_freq_texture_energy_stdlib(wa, ha, pa, mask)
        )
    )
    hf_b = (
        _compute_high_freq_texture_energy_numpy(wb, hb, pb, mask)
        if np_active
        else _compute_high_freq_texture_energy_stdlib(wb, hb, pb, mask)
    )

    if np_active:
        assert _NP is not None
        aa = _NP.frombuffer(pa, dtype=_NP.uint8).reshape(ha * wa, 4)
        ab = _NP.frombuffer(pb, dtype=_NP.uint8).reshape(ha * wa, 4)
        m = _NP.frombuffer(mask, dtype=_NP.uint8)
        sel = (m > 0) & ((aa[:, 3] > 0) | (ab[:, 3] > 0))
        count = int(_NP.count_nonzero(sel))
        if count == 0:
            mean_l1 = p95_l1 = mean_lum_l1 = base_drift = 0.0
            mean_rgb_a = [0.0, 0.0, 0.0]
            mean_rgb_b = [0.0, 0.0, 0.0]
        else:
            ra = aa[sel, :3].astype(_NP.float64)
            rb = ab[sel, :3].astype(_NP.float64)
            per_px_l1 = _NP.abs(ra - rb).mean(axis=1) / 255.0
            mean_l1 = float(_NP.mean(per_px_l1))
            p95_l1 = float(_NP.percentile(per_px_l1, 95.0))
            la = 0.299 * ra[:, 0] + 0.587 * ra[:, 1] + 0.114 * ra[:, 2]
            lb = 0.299 * rb[:, 0] + 0.587 * rb[:, 1] + 0.114 * rb[:, 2]
            mean_lum_l1 = float(_NP.mean(_NP.abs(la - lb)) / 255.0)
            mra = _NP.mean(ra, axis=0)
            mrb = _NP.mean(rb, axis=0)
            mean_rgb_a = [round(float(v), 3) for v in mra]
            mean_rgb_b = [round(float(v), 3) for v in mrb]
            base_drift = float(_NP.mean(_NP.abs(mra - mrb)) / 255.0)
    else:
        inv_3_255 = 1.0 / (3.0 * 255.0)
        inv_255 = 1.0 / 255.0
        l1_vals: list[float] = []
        lum_l1_sum = 0.0
        sum_a = [0, 0, 0]
        sum_b = [0, 0, 0]
        count = 0
        for idx in range(wa * ha):
            if mask[idx] == 0:
                continue
            off = idx * 4
            if pa[off + 3] == 0 and pb[off + 3] == 0:
                continue
            count += 1
            ra0, ga0, ba0 = pa[off], pa[off + 1], pa[off + 2]
            rb0, gb0, bb0 = pb[off], pb[off + 1], pb[off + 2]
            sum_a[0] += ra0
            sum_a[1] += ga0
            sum_a[2] += ba0
            sum_b[0] += rb0
            sum_b[1] += gb0
            sum_b[2] += bb0
            l1_vals.append((abs(ra0 - rb0) + abs(ga0 - gb0) + abs(ba0 - bb0)) * inv_3_255)
            la0 = 0.299 * ra0 + 0.587 * ga0 + 0.114 * ba0
            lb0 = 0.299 * rb0 + 0.587 * gb0 + 0.114 * bb0
            lum_l1_sum += abs(la0 - lb0) * inv_255

        if count == 0:
            mean_l1 = p95_l1 = mean_lum_l1 = base_drift = 0.0
            mean_rgb_a = [0.0, 0.0, 0.0]
            mean_rgb_b = [0.0, 0.0, 0.0]
        else:
            inv_c = 1.0 / float(count)
            mean_l1 = sum(l1_vals) * inv_c
            l1_vals.sort()
            p95_l1 = _percentile_sorted(l1_vals, 95.0)
            mean_lum_l1 = lum_l1_sum * inv_c
            mra_l = [s * inv_c for s in sum_a]
            mrb_l = [s * inv_c for s in sum_b]
            mean_rgb_a = [round(v, 3) for v in mra_l]
            mean_rgb_b = [round(v, 3) for v in mrb_l]
            base_drift = (
                abs(mra_l[0] - mrb_l[0]) + abs(mra_l[1] - mrb_l[1]) + abs(mra_l[2] - mrb_l[2])
            ) * inv_3_255

    hf_a_val = float(hf_a["high_freq_energy"])
    hf_b_val = float(hf_b["high_freq_energy"])
    hf_delta = hf_a_val - hf_b_val
    abs_hf_delta = abs(hf_delta)
    lap_delta = float(hf_a["laplacian_mean"]) - float(hf_b["laplacian_mean"])
    hf_ratio = round(hf_a_val / hf_b_val, 4) if hf_b_val > 1e-9 else None
    separability = 0.5 * mean_l1 + 0.5 * abs_hf_delta

    return {
        "separability_score": round(separability, 6),
        "mean_l1_rgb": round(mean_l1, 6),
        "p95_l1_rgb": round(p95_l1, 6),
        "mean_l1_luminance": round(mean_lum_l1, 6),
        "high_freq_energy_a": round(hf_a_val, 6),
        "high_freq_energy_b": round(hf_b_val, 6),
        "high_freq_delta": round(hf_delta, 6),
        "abs_high_freq_delta": round(abs_hf_delta, 6),
        "laplacian_delta": round(lap_delta, 6),
        "high_freq_ratio": hf_ratio,
        "mean_rgb_a": mean_rgb_a,
        "mean_rgb_b": mean_rgb_b,
        "base_color_drift_l1": round(base_drift, 6),
        "mask_pixel_count": count,
    }


# ---------------------------------------------------------------------------
# 5. Untouched-region stability across incremental stroke additions
# ---------------------------------------------------------------------------


def compute_untouched_region_stability(
    prev_img: RgbaImageLike,
    next_img: RgbaImageLike,
    untouched_mask_weights: bytes | bytearray | memoryview | Sequence[int],
    *,
    change_threshold_l1_255: int = 6,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Measure pixel & texture drift inside untouched regions after adding a new stroke.

    Checks EVERY pixel where `untouched_mask_weights > 0` (including alpha channel
    so unexpected transparent-pixel corruption is also captured).
    `stability_score == 1.0` means zero drift; lower values indicate stronger drift.
    """
    if change_threshold_l1_255 < 0:
        raise ValueError(
            f"change_threshold_l1_255 must be >= 0, got {change_threshold_l1_255}."
        )
    wp, hp, pp = _validate_image(prev_img, name="prev_img")
    wn, hn, pn = _validate_image(next_img, name="next_img")
    if (wp, hp) != (wn, hn):
        raise ValueError(
            f"Image dimensions must match for stability comparison: {wp}x{hp} vs {wn}x{hn}."
        )
    mask = _normalize_mask_bytes(untouched_mask_weights, wp * hp, name="untouched_mask_weights")
    np_active = _resolve_use_numpy(use_numpy)

    if pp == pn:
        hf_delta = 0.0
    else:
        hf_prev = compute_high_freq_texture_energy(prev_img, mask, use_numpy=np_active)
        hf_next = compute_high_freq_texture_energy(next_img, mask, use_numpy=np_active)
        hf_delta = abs(float(hf_next["high_freq_energy"]) - float(hf_prev["high_freq_energy"]))

    if np_active:
        assert _NP is not None
        ap = _NP.frombuffer(pp, dtype=_NP.uint8).reshape(hp * wp, 4)
        an = _NP.frombuffer(pn, dtype=_NP.uint8).reshape(hp * wp, 4)
        m = _NP.frombuffer(mask, dtype=_NP.uint8)
        sel = m > 0
        count = int(_NP.count_nonzero(sel))
        if count == 0:
            return {
                "stability_score": 1.0,
                "mean_l1_rgb_drift": 0.0,
                "p95_l1_rgb_drift": 0.0,
                "max_l1_rgb_drift": 0.0,
                "mean_l1_rgba_drift": 0.0,
                "alpha_changed_pixels": 0,
                "changed_pixel_count": 0,
                "changed_pixel_fraction": 0.0,
                "exact_changed_pixel_fraction": 0.0,
                "high_freq_drift": 0.0,
                "untouched_pixel_count": 0,
            }

        sp = ap[sel].astype(_NP.int32)
        sn = an[sel].astype(_NP.int32)
        abs_rgba = _NP.abs(sp - sn)
        rgb_sum_255 = abs_rgba[:, 0] + abs_rgba[:, 1] + abs_rgba[:, 2]
        rgba_sum_255 = rgb_sum_255 + abs_rgba[:, 3]
        rgb_l1 = rgb_sum_255.astype(_NP.float64) / (3.0 * 255.0)

        mean_rgb = float(_NP.mean(rgb_l1))
        p95_rgb = float(_NP.percentile(rgb_l1, 95.0))
        max_rgb = float(_NP.max(rgb_l1))
        mean_rgba = float(_NP.mean(rgba_sum_255.astype(_NP.float64) / (4.0 * 255.0)))
        alpha_changed = int(_NP.count_nonzero(abs_rgba[:, 3] > 0))
        changed_cnt = int(_NP.count_nonzero((rgb_sum_255 > change_threshold_l1_255) | (abs_rgba[:, 3] > 0)))
        exact_changed = int(_NP.count_nonzero(rgba_sum_255 > 0))
    else:
        inv_3_255 = 1.0 / (3.0 * 255.0)
        inv_4_255 = 1.0 / (4.0 * 255.0)
        rgb_l1_vals: list[float] = []
        rgba_sum_acc = 0.0
        alpha_changed = 0
        changed_cnt = 0
        exact_changed = 0
        max_rgb = 0.0

        for idx in range(wp * hp):
            if mask[idx] == 0:
                continue
            off = idx * 4
            dr = abs(pp[off] - pn[off])
            dg = abs(pp[off + 1] - pn[off + 1])
            db = abs(pp[off + 2] - pn[off + 2])
            da = abs(pp[off + 3] - pn[off + 3])
            rgb_255 = dr + dg + db
            rgba_255 = rgb_255 + da
            v_rgb = rgb_255 * inv_3_255
            rgb_l1_vals.append(v_rgb)
            if v_rgb > max_rgb:
                max_rgb = v_rgb
            rgba_sum_acc += rgba_255 * inv_4_255
            if da > 0:
                alpha_changed += 1
            if rgb_255 > change_threshold_l1_255 or da > 0:
                changed_cnt += 1
            if rgba_255 > 0:
                exact_changed += 1

        count = len(rgb_l1_vals)
        if count == 0:
            return {
                "stability_score": 1.0,
                "mean_l1_rgb_drift": 0.0,
                "p95_l1_rgb_drift": 0.0,
                "max_l1_rgb_drift": 0.0,
                "mean_l1_rgba_drift": 0.0,
                "alpha_changed_pixels": 0,
                "changed_pixel_count": 0,
                "changed_pixel_fraction": 0.0,
                "exact_changed_pixel_fraction": 0.0,
                "high_freq_drift": 0.0,
                "untouched_pixel_count": 0,
            }

        inv_c = 1.0 / float(count)
        mean_rgb = sum(rgb_l1_vals) * inv_c
        rgb_l1_vals.sort()
        p95_rgb = _percentile_sorted(rgb_l1_vals, 95.0)
        mean_rgba = rgba_sum_acc * inv_c

    stability_score = max(0.0, min(1.0, 1.0 - mean_rgb))
    return {
        "stability_score": round(stability_score, 6),
        "mean_l1_rgb_drift": round(mean_rgb, 6),
        "p95_l1_rgb_drift": round(p95_rgb, 6),
        "max_l1_rgb_drift": round(max_rgb, 6),
        "mean_l1_rgba_drift": round(mean_rgba, 6),
        "alpha_changed_pixels": alpha_changed,
        "changed_pixel_count": changed_cnt,
        "changed_pixel_fraction": round(changed_cnt / float(count), 6),
        "exact_changed_pixel_fraction": round(exact_changed / float(count), 6),
        "high_freq_drift": round(hf_delta, 6),
        "untouched_pixel_count": count,
    }


# ---------------------------------------------------------------------------
# 6. Structured JSON-serializable material-detail summary report
# ---------------------------------------------------------------------------


def _infer_material_role(material_id: str, explicit_roles: Mapping[str, str] | None) -> str:
    if explicit_roles and material_id in explicit_roles:
        return str(explicit_roles[material_id]).strip().lower()
    low = material_id.lower()
    if "lace" in low or "floral" in low or "cloth" in low or "fabric" in low:
        return "lace"
    if "wood" in low or "timber" in low or "grain" in low:
        return "wood"
    if "metal" in low or "steel" in low or "gold" in low or "iron" in low:
        return "metal"
    return "generic"


def _compute_highlight_from_subregion_stdlib(
    act: bytearray,
    lum_255: list[float],
    bw: int,
    bh: int,
    mask_count: int,
    rim_width_px: int | None,
) -> dict[str, Any]:
    rim_w = _resolve_rim_width(bh, bw, rim_width_px)
    ps_w = bw + 1
    ps = [0] * ((bh + 1) * ps_w)
    for ry in range(bh):
        row_acc = 0
        src_row = ry * bw
        cur_ps_row = (ry + 1) * ps_w
        prev_ps_row = ry * ps_w
        for rx in range(bw):
            row_acc += act[src_row + rx]
            ps[cur_ps_row + rx + 1] = ps[prev_ps_row + rx + 1] + row_acc

    inv_255 = 1.0 / 255.0
    all_lum: list[float] = []
    rim_lum: list[float] = []
    core_lum: list[float] = []
    has_core_window = bh > 2 * rim_w and bw > 2 * rim_w
    win = 2 * rim_w + 1
    need = win * win

    for ry in range(bh):
        src_row = ry * bw
        in_y_core = has_core_window and (rim_w <= ry < bh - rim_w)
        if in_y_core:
            r_top = (ry - rim_w) * ps_w
            r_bot = (ry + rim_w + 1) * ps_w
        else:
            r_top = 0
            r_bot = 0
        for rx in range(bw):
            idx = src_row + rx
            if not act[idx]:
                continue
            lv = lum_255[idx] * inv_255
            all_lum.append(lv)
            is_core = False
            if in_y_core and (rim_w <= rx < bw - rim_w):
                c_left = rx - rim_w
                c_right = rx + rim_w + 1
                box_sum = (
                    ps[r_bot + c_right]
                    - ps[r_top + c_right]
                    - ps[r_bot + c_left]
                    + ps[r_top + c_left]
                )
                is_core = box_sum == need
            if is_core:
                core_lum.append(lv)
            else:
                rim_lum.append(lv)

    all_lum.sort()
    p05 = _percentile_sorted(all_lum, 5.0)
    p50 = _percentile_sorted(all_lum, 50.0)
    p95 = _percentile_sorted(all_lum, 95.0)
    p99 = _percentile_sorted(all_lum, 99.0)

    rim_count = len(rim_lum)
    core_count = len(core_lum)
    if rim_count > 0:
        rim_lum.sort()
        rim_p95 = _percentile_sorted(rim_lum, 95.0)
    else:
        rim_p95 = p95

    if core_count > 0:
        core_lum.sort()
        core_p50 = _percentile_sorted(core_lum, 50.0)
    else:
        core_p50 = p50

    upper_95_vs_median = max(0.0, p95 - p50)
    dyn_range = max(0.0, p95 - p05)
    spec_tail = max(0.0, p99 - p50)
    rim_contrast = max(0.0, rim_p95 - core_p50)
    spec_thresh = min(0.98, p50 + 0.12)
    rim_spec_frac = (
        sum(1 for v in rim_lum if v >= spec_thresh) / float(rim_count)
        if rim_count > 0
        else 0.0
    )
    rim_specular_score = 0.7 * rim_contrast + 0.3 * spec_tail
    highlight_score = 0.5 * upper_95_vs_median + 0.5 * rim_specular_score

    return {
        "highlight_contrast_score": round(highlight_score, 6),
        "upper_95_vs_median": round(upper_95_vs_median, 6),
        "dynamic_range_p95_p05": round(dyn_range, 6),
        "specular_tail_p99_p50": round(spec_tail, 6),
        "rim_highlight_contrast": round(rim_contrast, 6),
        "rim_specular_fraction": round(rim_spec_frac, 6),
        "rim_specular_score": round(rim_specular_score, 6),
        "p05_luminance": round(p05, 6),
        "p50_luminance": round(p50, 6),
        "p95_luminance": round(p95, 6),
        "p99_luminance": round(p99, 6),
        "rim_p95_luminance": round(rim_p95, 6),
        "core_p50_luminance": round(core_p50, 6),
        "rim_width_px": rim_w,
        "rim_pixel_count": rim_count,
        "core_pixel_count": core_count,
        "mask_pixel_count": mask_count,
    }


def _compute_material_metrics_bundle_stdlib(
    width: int,
    height: int,
    pixels: bytes,
    mask: bytes,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute (texture, anisotropy, highlight) in a single bbox + subregion + stencil pass."""
    x0, y0, x1, y1, mask_count, min_alpha = _active_bbox_stdlib(
        pixels, mask, width, height, prefer_opaque=True
    )
    if mask_count == 0:
        return (
            _empty_high_freq_report(0),
            _empty_anisotropy_report(0),
            _empty_highlight_report(0),
        )

    bw = x1 - x0
    bh = y1 - y0
    act, r_arr, g_arr, b_arr, lum_arr = _extract_subregion_stdlib(
        pixels, mask, width, x0, y0, x1, y1, min_alpha=min_alpha, need_rgb=True
    )
    hl = _compute_highlight_from_subregion_stdlib(act, lum_arr, bw, bh, mask_count, None)
    if mask_count < 2:
        return _empty_high_freq_report(mask_count), _empty_anisotropy_report(mask_count), hl

    inv_lap = 1.0 / (4.0 * 255.0)
    inv_sob = 1.0 / (8.0 * 255.0)
    hypot = math.hypot

    lap_sum = 0.0
    lap_sq_sum = 0.0
    sobel_sum = 0.0
    lum_lap_sum = 0.0
    lum_sobel_sum = 0.0
    sobel_vals: list[float] = []

    abs_gx_sum = 0.0
    abs_gy_sum = 0.0
    jxx_sum = 0.0
    jyy_sum = 0.0
    jxy_sum = 0.0
    interior_count = 0

    if bh >= 3 and bw >= 3:
        a = act
        r = r_arr
        g = g_arr
        b = b_arr
        lum = lum_arr
        for ry in range(1, bh - 1):
            r0 = (ry - 1) * bw
            r1 = ry * bw
            r2 = (ry + 1) * bw
            for rx in range(1, bw - 1):
                c_idx = r1 + rx
                if not a[c_idx]:
                    continue
                i00 = r0 + rx - 1
                i01 = r0 + rx
                i02 = r0 + rx + 1
                i10 = c_idx - 1
                i12 = c_idx + 1
                i20 = r2 + rx - 1
                i21 = r2 + rx
                i22 = r2 + rx + 1
                if not (
                    a[i00]
                    and a[i01]
                    and a[i02]
                    and a[i10]
                    and a[i12]
                    and a[i20]
                    and a[i21]
                    and a[i22]
                ):
                    continue

                interior_count += 1
                r00, r01, r02 = r[i00], r[i01], r[i02]
                r10, r12 = r[i10], r[i12]
                r20, r21, r22 = r[i20], r[i21], r[i22]
                lap_r = abs(4 * r[c_idx] - r10 - r12 - r01 - r21)
                gx_r = -r00 + r02 - 2 * r10 + 2 * r12 - r20 + r22
                gy_r = -r00 - 2 * r01 - r02 + r20 + 2 * r21 + r22

                g00, g01, g02 = g[i00], g[i01], g[i02]
                g10, g12 = g[i10], g[i12]
                g20, g21, g22 = g[i20], g[i21], g[i22]
                lap_g = abs(4 * g[c_idx] - g10 - g12 - g01 - g21)
                gx_g = -g00 + g02 - 2 * g10 + 2 * g12 - g20 + g22
                gy_g = -g00 - 2 * g01 - g02 + g20 + 2 * g21 + g22

                b00, b01, b02 = b[i00], b[i01], b[i02]
                b10, b12 = b[i10], b[i12]
                b20, b21, b22 = b[i20], b[i21], b[i22]
                lap_b = abs(4 * b[c_idx] - b10 - b12 - b01 - b21)
                gx_b = -b00 + b02 - 2 * b10 + 2 * b12 - b20 + b22
                gy_b = -b00 - 2 * b01 - b02 + b20 + 2 * b21 + b22

                lap_v = ((lap_r + lap_g + lap_b) / 3.0) * inv_lap
                sob_v = ((hypot(gx_r, gy_r) + hypot(gx_g, gy_g) + hypot(gx_b, gy_b)) / 3.0) * inv_sob

                lap_sum += lap_v
                lap_sq_sum += lap_v * lap_v
                sobel_sum += sob_v
                sobel_vals.append(sob_v)

                l00, l01, l02 = lum[i00], lum[i01], lum[i02]
                l10, l12 = lum[i10], lum[i12]
                l20, l21, l22 = lum[i20], lum[i21], lum[i22]
                ll = abs(4.0 * lum[c_idx] - l10 - l12 - l01 - l21) * inv_lap
                lgx = (-l00 + l02 - 2.0 * l10 + 2.0 * l12 - l20 + l22) * inv_sob
                lgy = (-l00 - 2.0 * l01 - l02 + l20 + 2.0 * l21 + l22) * inv_sob
                lum_lap_sum += ll
                lum_sobel_sum += hypot(lgx, lgy)

                abs_gx_sum += abs(lgx)
                abs_gy_sum += abs(lgy)
                jxx_sum += lgx * lgx
                jyy_sum += lgy * lgy
                jxy_sum += lgx * lgy

    if interior_count > 0:
        inv_n = 1.0 / float(interior_count)
        lap_mean = lap_sum * inv_n
        lap_rms = math.sqrt(lap_sq_sum * inv_n)
        sobel_mean = sobel_sum * inv_n
        sobel_vals.sort()
        sobel_p90 = _percentile_sorted(sobel_vals, 90.0)
        lum_lap_mean = lum_lap_sum * inv_n
        lum_sobel_mean = lum_sobel_sum * inv_n
        hf = 0.6 * lap_mean + 0.4 * sobel_mean
        tex = {
            "high_freq_energy": round(hf, 6),
            "laplacian_mean": round(lap_mean, 6),
            "laplacian_rms": round(lap_rms, 6),
            "sobel_mean": round(sobel_mean, 6),
            "sobel_p90": round(sobel_p90, 6),
            "luminance_laplacian_mean": round(lum_lap_mean, 6),
            "luminance_sobel_mean": round(lum_sobel_mean, 6),
            "interior_pixel_count": interior_count,
            "mask_pixel_count": mask_count,
            "used_thin_mask_fallback": False,
        }
        aniso = (
            _finalize_anisotropy_stats(
                mean_abs_gx=abs_gx_sum * inv_n,
                mean_abs_gy=abs_gy_sum * inv_n,
                jxx=jxx_sum * inv_n,
                jyy=jyy_sum * inv_n,
                jxy=jxy_sum * inv_n,
                interior_count=interior_count,
                mask_count=mask_count,
            )
            if mask_count >= 3
            else _empty_anisotropy_report(mask_count)
        )
        return tex, aniso, hl

    # Thin-mask fallback for texture; anisotropy is empty when interior_count == 0
    pair_rgb: list[float] = []
    pair_lum: list[float] = []
    inv_3_255 = 1.0 / (3.0 * 255.0)
    inv_255 = 1.0 / 255.0
    if bw >= 2:
        for ry in range(bh):
            row = ry * bw
            for rx in range(bw - 1):
                a_idx = row + rx
                b_idx = a_idx + 1
                if act[a_idx] and act[b_idx]:
                    pair_rgb.append(
                        (
                            abs(r_arr[b_idx] - r_arr[a_idx])
                            + abs(g_arr[b_idx] - g_arr[a_idx])
                            + abs(b_arr[b_idx] - b_arr[a_idx])
                        )
                        * inv_3_255
                    )
                    pair_lum.append(abs(lum_arr[b_idx] - lum_arr[a_idx]) * inv_255)
    if bh >= 2:
        for ry in range(bh - 1):
            row = ry * bw
            next_row = row + bw
            for rx in range(bw):
                a_idx = row + rx
                b_idx = next_row + rx
                if act[a_idx] and act[b_idx]:
                    pair_rgb.append(
                        (
                            abs(r_arr[b_idx] - r_arr[a_idx])
                            + abs(g_arr[b_idx] - g_arr[a_idx])
                            + abs(b_arr[b_idx] - b_arr[a_idx])
                        )
                        * inv_3_255
                    )
                    pair_lum.append(abs(lum_arr[b_idx] - lum_arr[a_idx]) * inv_255)

    if not pair_rgb:
        return _empty_high_freq_report(mask_count), _empty_anisotropy_report(mask_count), hl

    inv_p = 1.0 / float(len(pair_rgb))
    d_mean = sum(pair_rgb) * inv_p
    d_rms = math.sqrt(sum(v * v for v in pair_rgb) * inv_p)
    pair_rgb.sort()
    d_p90 = _percentile_sorted(pair_rgb, 90.0)
    l_mean = sum(pair_lum) * inv_p
    tex = {
        "high_freq_energy": round(d_mean, 6),
        "laplacian_mean": round(d_mean, 6),
        "laplacian_rms": round(d_rms, 6),
        "sobel_mean": round(d_mean, 6),
        "sobel_p90": round(d_p90, 6),
        "luminance_laplacian_mean": round(l_mean, 6),
        "luminance_sobel_mean": round(l_mean, 6),
        "interior_pixel_count": 0,
        "mask_pixel_count": mask_count,
        "used_thin_mask_fallback": True,
    }
    return tex, _empty_anisotropy_report(mask_count), hl


def _compute_material_metrics_bundle_numpy(
    arr: Any,
    width: int,
    height: int,
    mask: bytes,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Compute (texture, anisotropy, highlight) in NumPy sharing bbox, luma, and Sobel."""
    assert _NP is not None
    mask_arr = _NP.frombuffer(mask, dtype=_NP.uint8).reshape(height, width)
    active = _active_mask_numpy(arr, mask_arr, prefer_opaque=True)
    mask_count = int(_NP.count_nonzero(active))
    if mask_count == 0:
        return (
            _empty_high_freq_report(0),
            _empty_anisotropy_report(0),
            _empty_highlight_report(0),
        )

    ys = _NP.flatnonzero(active.any(axis=1))
    xs = _NP.flatnonzero(active.any(axis=0))
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    bh, bw = y1 - y0, x1 - x0

    sub_rgb = arr[y0:y1, x0:x1, :3].astype(_NP.float64)
    sub_act = active[y0:y1, x0:x1]
    lum_255 = 0.299 * sub_rgb[:, :, 0] + 0.587 * sub_rgb[:, :, 1] + 0.114 * sub_rgb[:, :, 2]

    # Highlight contrast
    rim_w = _resolve_rim_width(bh, bw, None)
    lum_norm = lum_255 / 255.0
    all_lum = lum_norm[sub_act]
    p05, p50, p95, p99 = (float(v) for v in _NP.percentile(all_lum, [5.0, 50.0, 95.0, 99.0]))

    ps = _NP.zeros((bh + 1, bw + 1), dtype=_NP.int32)
    ps[1:, 1:] = _NP.cumsum(_NP.cumsum(sub_act.astype(_NP.int32), axis=0), axis=1)
    core = _NP.zeros((bh, bw), dtype=bool)
    if bh > 2 * rim_w and bw > 2 * rim_w:
        win = 2 * rim_w + 1
        need = win * win
        box_sum = ps[win:, win:] - ps[:-win, win:] - ps[win:, :-win] + ps[:-win, :-win]
        core[rim_w : bh - rim_w, rim_w : bw - rim_w] = box_sum == need
    rim = sub_act & (~core)
    rim_lum = lum_norm[rim]
    core_lum = lum_norm[core]
    rim_count = int(rim_lum.size)
    core_count = int(core_lum.size)
    rim_p95 = float(_NP.percentile(rim_lum, 95.0)) if rim_count > 0 else p95
    core_p50 = float(_NP.percentile(core_lum, 50.0)) if core_count > 0 else p50
    upper_95_vs_median = max(0.0, p95 - p50)
    dyn_range = max(0.0, p95 - p05)
    spec_tail = max(0.0, p99 - p50)
    rim_contrast = max(0.0, rim_p95 - core_p50)
    spec_thresh = min(0.98, p50 + 0.12)
    rim_spec_frac = (
        float(_NP.count_nonzero(rim_lum >= spec_thresh)) / float(rim_count)
        if rim_count > 0
        else 0.0
    )
    rim_specular_score = 0.7 * rim_contrast + 0.3 * spec_tail
    highlight_score = 0.5 * upper_95_vs_median + 0.5 * rim_specular_score
    hl = {
        "highlight_contrast_score": round(highlight_score, 6),
        "upper_95_vs_median": round(upper_95_vs_median, 6),
        "dynamic_range_p95_p05": round(dyn_range, 6),
        "specular_tail_p99_p50": round(spec_tail, 6),
        "rim_highlight_contrast": round(rim_contrast, 6),
        "rim_specular_fraction": round(rim_spec_frac, 6),
        "rim_specular_score": round(rim_specular_score, 6),
        "p05_luminance": round(p05, 6),
        "p50_luminance": round(p50, 6),
        "p95_luminance": round(p95, 6),
        "p99_luminance": round(p99, 6),
        "rim_p95_luminance": round(rim_p95, 6),
        "core_p50_luminance": round(core_p50, 6),
        "rim_width_px": rim_w,
        "rim_pixel_count": rim_count,
        "core_pixel_count": core_count,
        "mask_pixel_count": mask_count,
    }

    if mask_count < 2:
        return _empty_high_freq_report(mask_count), _empty_anisotropy_report(mask_count), hl

    interior_count = 0
    if bh >= 3 and bw >= 3:
        interior = (
            sub_act[0:-2, 0:-2]
            & sub_act[0:-2, 1:-1]
            & sub_act[0:-2, 2:]
            & sub_act[1:-1, 0:-2]
            & sub_act[1:-1, 1:-1]
            & sub_act[1:-1, 2:]
            & sub_act[2:, 0:-2]
            & sub_act[2:, 1:-1]
            & sub_act[2:, 2:]
        )
        interior_count = int(_NP.count_nonzero(interior))
    else:
        interior = None

    if interior is not None and interior_count > 0:
        inv_lap = 1.0 / (4.0 * 255.0)
        inv_sob = 1.0 / (8.0 * 255.0)

        c = sub_rgb[1:-1, 1:-1]
        lap_rgb = _NP.abs(
            4.0 * c
            - sub_rgb[1:-1, 0:-2]
            - sub_rgb[1:-1, 2:]
            - sub_rgb[0:-2, 1:-1]
            - sub_rgb[2:, 1:-1]
        ) * inv_lap
        lap_px = lap_rgb.mean(axis=2)[interior]

        gx_rgb = (
            -sub_rgb[0:-2, 0:-2]
            + sub_rgb[0:-2, 2:]
            - 2.0 * sub_rgb[1:-1, 0:-2]
            + 2.0 * sub_rgb[1:-1, 2:]
            - sub_rgb[2:, 0:-2]
            + sub_rgb[2:, 2:]
        ) * inv_sob
        gy_rgb = (
            -sub_rgb[0:-2, 0:-2]
            - 2.0 * sub_rgb[0:-2, 1:-1]
            - sub_rgb[0:-2, 2:]
            + sub_rgb[2:, 0:-2]
            + 2.0 * sub_rgb[2:, 1:-1]
            + sub_rgb[2:, 2:]
        ) * inv_sob
        sobel_px = _NP.hypot(gx_rgb, gy_rgb).mean(axis=2)[interior]

        lum_lap = (
            _NP.abs(
                4.0 * lum_255[1:-1, 1:-1]
                - lum_255[1:-1, 0:-2]
                - lum_255[1:-1, 2:]
                - lum_255[0:-2, 1:-1]
                - lum_255[2:, 1:-1]
            )
            * inv_lap
        )[interior]
        lum_gx = (
            -lum_255[0:-2, 0:-2]
            + lum_255[0:-2, 2:]
            - 2.0 * lum_255[1:-1, 0:-2]
            + 2.0 * lum_255[1:-1, 2:]
            - lum_255[2:, 0:-2]
            + lum_255[2:, 2:]
        )[interior] * inv_sob
        lum_gy = (
            -lum_255[0:-2, 0:-2]
            - 2.0 * lum_255[0:-2, 1:-1]
            - lum_255[0:-2, 2:]
            + lum_255[2:, 0:-2]
            + 2.0 * lum_255[2:, 1:-1]
            + lum_255[2:, 2:]
        )[interior] * inv_sob
        lum_sobel = _NP.hypot(lum_gx, lum_gy)

        lap_mean = float(_NP.mean(lap_px))
        lap_rms = float(_NP.sqrt(_NP.mean(lap_px * lap_px)))
        sobel_mean = float(_NP.mean(sobel_px))
        sobel_p90 = float(_NP.percentile(sobel_px, 90.0))
        lum_lap_mean = float(_NP.mean(lum_lap))
        lum_sobel_mean = float(_NP.mean(lum_sobel))
        hf = 0.6 * lap_mean + 0.4 * sobel_mean
        tex = {
            "high_freq_energy": round(hf, 6),
            "laplacian_mean": round(lap_mean, 6),
            "laplacian_rms": round(lap_rms, 6),
            "sobel_mean": round(sobel_mean, 6),
            "sobel_p90": round(sobel_p90, 6),
            "luminance_laplacian_mean": round(lum_lap_mean, 6),
            "luminance_sobel_mean": round(lum_sobel_mean, 6),
            "interior_pixel_count": interior_count,
            "mask_pixel_count": mask_count,
            "used_thin_mask_fallback": False,
        }
        aniso = (
            _finalize_anisotropy_stats(
                mean_abs_gx=float(_NP.mean(_NP.abs(lum_gx))),
                mean_abs_gy=float(_NP.mean(_NP.abs(lum_gy))),
                jxx=float(_NP.mean(lum_gx * lum_gx)),
                jyy=float(_NP.mean(lum_gy * lum_gy)),
                jxy=float(_NP.mean(lum_gx * lum_gy)),
                interior_count=interior_count,
                mask_count=mask_count,
            )
            if mask_count >= 3
            else _empty_anisotropy_report(mask_count)
        )
        return tex, aniso, hl

    # Thin-mask fallback
    rgb_diffs: list[Any] = []
    lum_diffs: list[Any] = []
    if bw >= 2:
        hp = sub_act[:, :-1] & sub_act[:, 1:]
        if _NP.any(hp):
            rgb_diffs.append(_NP.abs(sub_rgb[:, 1:] - sub_rgb[:, :-1]).mean(axis=2)[hp] / 255.0)
            lum_diffs.append(_NP.abs(lum_255[:, 1:] - lum_255[:, :-1])[hp] / 255.0)
    if bh >= 2:
        vp = sub_act[:-1, :] & sub_act[1:, :]
        if _NP.any(vp):
            rgb_diffs.append(_NP.abs(sub_rgb[1:, :] - sub_rgb[:-1, :]).mean(axis=2)[vp] / 255.0)
            lum_diffs.append(_NP.abs(lum_255[1:, :] - lum_255[:-1, :])[vp] / 255.0)

    if not rgb_diffs:
        return _empty_high_freq_report(mask_count), _empty_anisotropy_report(mask_count), hl

    all_rgb = _NP.concatenate(rgb_diffs)
    all_lum = _NP.concatenate(lum_diffs)
    d_mean = float(_NP.mean(all_rgb))
    d_rms = float(_NP.sqrt(_NP.mean(all_rgb * all_rgb)))
    d_p90 = float(_NP.percentile(all_rgb, 90.0))
    l_mean = float(_NP.mean(all_lum))
    tex = {
        "high_freq_energy": round(d_mean, 6),
        "laplacian_mean": round(d_mean, 6),
        "laplacian_rms": round(d_rms, 6),
        "sobel_mean": round(d_mean, 6),
        "sobel_p90": round(d_p90, 6),
        "luminance_laplacian_mean": round(l_mean, 6),
        "luminance_sobel_mean": round(l_mean, 6),
        "interior_pixel_count": 0,
        "mask_pixel_count": mask_count,
        "used_thin_mask_fallback": True,
    }
    return tex, _empty_anisotropy_report(mask_count), hl


def evaluate_material_detail_report(
    image: RgbaImageLike,
    material_masks: Mapping[str, bytes | bytearray | memoryview | Sequence[int]],
    *,
    material_roles: Mapping[str, str] | None = None,
    contrast_control_image: RgbaImageLike | None = None,
    contrast_mask_key: str | None = None,
    contrast_mask_weights: bytes | bytearray | memoryview | Sequence[int] | None = None,
    previous_stroke_image: RgbaImageLike | None = None,
    next_stroke_image: RgbaImageLike | None = None,
    untouched_mask_weights: bytes | bytearray | memoryview | Sequence[int] | None = None,
    metadata: Mapping[str, Any] | None = None,
    use_numpy: bool | None = None,
) -> dict[str, Any]:
    """Build a structured JSON-serializable material-detail report across all regions.

    Evaluates:
    - Per-material `texture`, `anisotropy`, and `highlight` metrics.
    - Optional floral-lace vs plain-cloth `contrast_pair` separability.
    - Optional incremental-stroke `stroke_stability` on untouched regions
      (supply either `previous_stroke_image` for `prev -> image` or
      `next_stroke_image` for `image -> next`, paired with `untouched_mask_weights`).
    - Top-level `summary` aggregating role-specific scores into a reproducible proxy.
    """
    width, height, pixels = _validate_image(image)
    np_active = _resolve_use_numpy(use_numpy)
    expected_len = width * height

    materials_out: dict[str, dict[str, Any]] = {}
    role_index: dict[str, str] = {}

    if np_active:
        assert _NP is not None
        arr = _NP.frombuffer(pixels, dtype=_NP.uint8).reshape(height, width, 4)
        for mat_id, mask_w in material_masks.items():
            role = _infer_material_role(mat_id, material_roles)
            if role not in role_index:
                role_index[role] = mat_id
            mask = _normalize_mask_bytes(mask_w, expected_len)
            tex, aniso, hl = _compute_material_metrics_bundle_numpy(arr, width, height, mask)
            materials_out[mat_id] = {
                "role": role,
                "texture": tex,
                "anisotropy": aniso,
                "highlight": hl,
            }
    else:
        for mat_id, mask_w in material_masks.items():
            role = _infer_material_role(mat_id, material_roles)
            if role not in role_index:
                role_index[role] = mat_id
            mask = _normalize_mask_bytes(mask_w, expected_len)
            tex, aniso, hl = _compute_material_metrics_bundle_stdlib(width, height, pixels, mask)
            materials_out[mat_id] = {
                "role": role,
                "texture": tex,
                "anisotropy": aniso,
                "highlight": hl,
            }

    contrast_report: dict[str, Any] | None = None
    if contrast_control_image is not None:
        resolved_cmask = contrast_mask_weights
        resolved_key = contrast_mask_key
        precomputed_hf_a: dict[str, Any] | None = None
        if resolved_cmask is None:
            if resolved_key is None:
                resolved_key = role_index.get("lace")
            if resolved_key is None or resolved_key not in material_masks:
                raise ValueError(
                    "contrast_control_image requires contrast_mask_weights or a valid contrast_mask_key."
                )
            resolved_cmask = material_masks[resolved_key]
            precomputed_hf_a = materials_out[resolved_key]["texture"]
        elif resolved_key is not None and resolved_key in materials_out:
            if resolved_cmask is material_masks[resolved_key]:
                precomputed_hf_a = materials_out[resolved_key]["texture"]
        contrast_report = _compute_contrast_pair_separability_impl(
            image,
            contrast_control_image,
            resolved_cmask,
            use_numpy=np_active,
            precomputed_hf_a=precomputed_hf_a,
        )
        contrast_report["material_id"] = resolved_key

    stability_report: dict[str, Any] | None = None
    if previous_stroke_image is not None and next_stroke_image is not None:
        raise ValueError(
            "Provide at most one of previous_stroke_image or next_stroke_image."
        )
    if (
        previous_stroke_image is not None
        or next_stroke_image is not None
        or untouched_mask_weights is not None
    ):
        if untouched_mask_weights is None or (
            previous_stroke_image is None and next_stroke_image is None
        ):
            raise ValueError(
                "untouched_mask_weights must be paired with previous_stroke_image or next_stroke_image."
            )
        if previous_stroke_image is not None:
            stability_report = compute_untouched_region_stability(
                previous_stroke_image,
                image,
                untouched_mask_weights,
                use_numpy=np_active,
            )
        else:
            assert next_stroke_image is not None
            stability_report = compute_untouched_region_stability(
                image,
                next_stroke_image,
                untouched_mask_weights,
                use_numpy=np_active,
            )

    lace_id = role_index.get("lace")
    wood_id = role_index.get("wood")
    metal_id = role_index.get("metal")

    lace_hf = (
        float(materials_out[lace_id]["texture"]["high_freq_energy"]) if lace_id else None
    )
    wood_aniso = (
        float(materials_out[wood_id]["anisotropy"]["anisotropy"]) if wood_id else None
    )
    wood_coh = (
        float(materials_out[wood_id]["anisotropy"]["structure_coherence"]) if wood_id else None
    )
    wood_grain_score = (
        float(materials_out[wood_id]["anisotropy"]["directional_grain_score"]) if wood_id else None
    )
    metal_hl = (
        float(materials_out[metal_id]["highlight"]["highlight_contrast_score"])
        if metal_id
        else None
    )
    metal_rim = (
        float(materials_out[metal_id]["highlight"]["rim_specular_score"]) if metal_id else None
    )

    components: list[float] = []
    if lace_hf is not None:
        components.append(min(1.0, lace_hf * 5.0))
    if wood_grain_score is not None:
        components.append(wood_grain_score)
    if metal_hl is not None:
        components.append(min(1.0, metal_hl * 2.5))
    if contrast_report is not None:
        components.append(min(1.0, float(contrast_report["separability_score"]) * 4.0))
    composite = round(sum(components) / len(components), 6) if components else 0.0

    summary: dict[str, Any] = {
        "lace_material_id": lace_id,
        "lace_high_freq_energy": lace_hf,
        "wood_material_id": wood_id,
        "wood_directional_anisotropy": wood_aniso,
        "wood_structure_coherence": wood_coh,
        "wood_directional_grain_score": wood_grain_score,
        "metal_material_id": metal_id,
        "metal_highlight_contrast": metal_hl,
        "metal_rim_specular_score": metal_rim,
        "contrast_pair_separability": (
            float(contrast_report["separability_score"]) if contrast_report is not None else None
        ),
        "contrast_pair_high_freq_delta": (
            float(contrast_report["high_freq_delta"]) if contrast_report is not None else None
        ),
        "untouched_stability_score": (
            float(stability_report["stability_score"]) if stability_report is not None else None
        ),
        "untouched_mean_l1_drift": (
            float(stability_report["mean_l1_rgb_drift"]) if stability_report is not None else None
        ),
        "composite_detail_score": composite,
        "proxy_note": (
            "Quantitative detail proxy metrics assist sweep comparisons and regression "
            "checks; final adoption decisions must be paired with 1x and zoomed visual inspection."
        ),
    }

    return {
        "schema_version": 1,
        "backend": "numpy" if np_active else "stdlib",
        "dimensions": {"width": width, "height": height},
        "metadata": dict(metadata) if metadata else {},
        "materials": materials_out,
        "contrast_pair": contrast_report,
        "stroke_stability": stability_report,
        "summary": summary,
    }
