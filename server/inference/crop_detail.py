"""Small-region crop-upscale-detail & inward-feathered composite engine (Issue #76).

Narrow lace bands, embroidered trims, or small metal fittings on a 512x512 or
1024x1024 canvas often span too few pixels at whole-canvas scale for diffusion
models to render fine textures (floral embroidery, thread crossings, beveled
metallic highlights).

This standalone module provides a deterministic, zero-conflict pipeline:
1. `plan_material_crop_rois(...)`:
   - Intersects a material mask with optional `region_mask_weights` (Lasso/Rect)
     and optional foreground alpha so pixels outside lasso are never planned.
   - Splits spatially separated regions into 8-connected components via fast
     scanline run-length union-find (O(runs), <5 ms on 1024x1024 in stdlib).
   - Computes context-padded, square/aspect-bounded, 8-aligned crop bounding
     boxes strictly clamped to `[0, width] x [0, height]` (including regions
     touching canvas edges).
   - Classifies whether each component qualifies as a "small" region and
     computes exact `upscale_factor > 1.0` with multiple-of-8 target dimensions.
2. `extract_upscaled_crop(...)`:
   - Extracts the exact `(roi.crop_w, roi.crop_h)` sub-image and aligned
     component mask (intersected with optional `region_mask_weights`).
   - Upsacles both with exact pixel-center coordinate alignment
     `src = (dst + 0.5) * (src_len / dst_len) - 0.5` (zero 1px/0.5px drift)
     and premultiplied straight-alpha handling (zero dark halo from transparent
     `(0, 0, 0, 0)` pixels).
3. `composite_crop_back(...)`:
   - Downscales `generated_crop_rgb` back to exact `(roi.crop_w, roi.crop_h)`
     with pixel-center-aligned anti-aliased resampling.
   - Computes an **inward-only** seam feather ramp (`feather_px` pixels strictly
     inside the material mask along boundaries facing adjacent opaque pixels),
     guaranteeing:
     * 0 changed pixels outside the material mask,
     * 0 changed pixels outside `region_mask_weights`,
     * 0 changed transparent background pixels (`A == 0`),
     * Exact straight-alpha preservation (`1 <= A <= 254` and `255`),
     * Exact `(width, height)` coordinate alignment with zero shift.
4. `run_crop_detail_refinement(...)`:
   - Reusable orchestrator across one or more materials returning final
     composited `RgbaImage` (never mutating `base_image`) plus structured
     telemetry (`rois_processed`, `scale_factors`, `skipped_reasons`,
     `timing_ms`, `stage_timings_ms`).

Uses pure Python 3.12 stdlib with optional NumPy and Pillow (`PIL.Image`)
acceleration while maintaining clean fallback parity when neither is installed.
"""

from __future__ import annotations

import array
from dataclasses import dataclass
import inspect
import math
import operator
import threading
import time
from typing import Any, Callable, Sequence

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

try:
    from PIL import Image as _PIL_IMAGE  # type: ignore[import-not-found]
except ImportError:
    _PIL_IMAGE = None

from server.inference.base import JobCancelledError
from server.png_codec import RgbaImage

_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_INV255_TABLE = tuple(i * (1.0 / 255.0) for i in range(256))
VALID_RESAMPLE_MODES = ("auto", "lanczos", "bicubic", "bilinear", "stdlib")


def crop_detail_backends() -> dict[str, bool]:
    """Report which optional acceleration libraries are currently available."""
    return {
        "numpy": _NP is not None,
        "pillow": _PIL_IMAGE is not None,
    }


@dataclass(frozen=True)
class CropRoiPlan:
    """Planned crop & upscale geometry for a single connected material component."""

    material_id: str
    component_index: int
    canvas_width: int
    canvas_height: int
    mask_bbox: tuple[int, int, int, int]  # (mx0, my0, mx1_excl, my1_excl)
    mask_pixel_count: int
    area_ratio: float
    crop_x0: int
    crop_y0: int
    crop_x1: int  # exclusive
    crop_y1: int  # exclusive
    upscaled_w: int
    upscaled_h: int
    upscale_factor: float
    qualifies: bool = True
    skip_reason: str | None = None
    crop_mask_weights: bytes | None = None  # length == crop_w * crop_h

    @property
    def crop_w(self) -> int:
        return self.crop_x1 - self.crop_x0

    @property
    def crop_h(self) -> int:
        return self.crop_y1 - self.crop_y0

    @property
    def crop_bbox(self) -> tuple[int, int, int, int]:
        return (self.crop_x0, self.crop_y0, self.crop_x1, self.crop_y1)

    @property
    def mask_w(self) -> int:
        return self.mask_bbox[2] - self.mask_bbox[0]

    @property
    def mask_h(self) -> int:
        return self.mask_bbox[3] - self.mask_bbox[1]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "component_index": self.component_index,
            "canvas_width": self.canvas_width,
            "canvas_height": self.canvas_height,
            "mask_bbox": list(self.mask_bbox),
            "mask_pixel_count": self.mask_pixel_count,
            "area_ratio": round(self.area_ratio, 6),
            "crop_bbox": [self.crop_x0, self.crop_y0, self.crop_x1, self.crop_y1],
            "crop_w": self.crop_w,
            "crop_h": self.crop_h,
            "upscaled_w": self.upscaled_w,
            "upscaled_h": self.upscaled_h,
            "upscale_factor": round(self.upscale_factor, 4),
            "qualifies": self.qualifies,
            "skip_reason": self.skip_reason,
        }


@dataclass(frozen=True)
class CropDetailMaterial:
    """Normalized material input accepted by `run_crop_detail_refinement`."""

    material_id: str
    mask_weights: bytes
    prompt: str = ""
    name: str = ""
    color: str | None = None
    opacity: float = 1.0


@dataclass(frozen=True)
class CropDetailTelemetry:
    """Structured telemetry emitted by `run_crop_detail_refinement`."""

    rois_processed: int
    rois_skipped: int
    scale_factors: tuple[float, ...]
    skipped_reasons: dict[str, str]
    timing_ms: float
    stage_timings_ms: dict[str, float]
    roi_records: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "rois_processed": self.rois_processed,
            "rois_skipped": self.rois_skipped,
            "scale_factors": [round(s, 4) for s in self.scale_factors],
            "skipped_reasons": dict(self.skipped_reasons),
            "timing_ms": round(self.timing_ms, 3),
            "stage_timings_ms": {k: round(v, 3) for k, v in self.stage_timings_ms.items()},
            "roi_records": list(self.roi_records),
        }


@dataclass(frozen=True)
class CropDetailResult:
    """Output image and telemetry returned by `run_crop_detail_refinement`."""

    image: RgbaImage
    telemetry: CropDetailTelemetry
    rois: tuple[CropRoiPlan, ...]

    @property
    def rois_processed(self) -> int:
        return self.telemetry.rois_processed

    @property
    def scale_factors(self) -> tuple[float, ...]:
        return self.telemetry.scale_factors

    @property
    def skipped_reasons(self) -> dict[str, str]:
        return self.telemetry.skipped_reasons

    @property
    def timing_ms(self) -> float:
        return self.telemetry.timing_ms


# ---------------------------------------------------------------------------
# Mask intersection & connected component extraction (NumPy + pure-stdlib)
# ---------------------------------------------------------------------------


def _as_bytes(data: bytes | bytearray | memoryview) -> bytes:
    return data if isinstance(data, bytes) else bytes(data)


def _intersect_mask_bytes_numpy(
    mask_a: bytes,
    mask_b: bytes,
) -> bytes:
    assert _NP is not None
    a = _NP.frombuffer(mask_a, dtype=_NP.uint8)
    b = _NP.frombuffer(mask_b, dtype=_NP.uint8)
    return _NP.minimum(a, b).tobytes()


def _intersect_mask_bytes_stdlib(
    mask_a: bytes,
    mask_b: bytes,
) -> bytes:
    a = _as_bytes(mask_a)
    b = _as_bytes(mask_b)
    n = len(a)
    if n == 0:
        return b""

    # Fast exact paths for all-0x00 or all-0xff masks (common in sparse/full-canvas masks)
    if b"\x00" not in b:
        return a
    if b"\x00" not in a:
        return b
    b_nz = b.translate(_NONZERO_TO_FF)
    if b"\xff" not in b_nz:
        return b"\x00" * n
    a_nz = a.translate(_NONZERO_TO_FF)
    if b"\xff" not in a_nz:
        return b"\x00" * n

    active_i = int.from_bytes(a_nz, "little") & int.from_bytes(b_nz, "little")
    if active_i == 0:
        return b"\x00" * n

    if b == b_nz:
        # b is strictly 0 or 255 -> min(a, b) == a where b == 255 else 0
        return (int.from_bytes(a, "little") & active_i).to_bytes(n, "little")
    if a == a_nz:
        # a is strictly 0 or 255 -> min(a, b) == b where a == 255 else 0
        return (int.from_bytes(b, "little") & active_i).to_bytes(n, "little")

    # General soft-weight intersection: only iterate over pixels where both > 0
    active_bytes = active_i.to_bytes(n, "little")
    out = bytearray(n)
    pos = active_bytes.find(255, 0)
    while pos != -1:
        av = a[pos]
        bv = b[pos]
        out[pos] = av if av <= bv else bv
        pos = active_bytes.find(255, pos + 1)
    return bytes(out)


def _intersect_mask_bytes(mask_a: bytes, mask_b: bytes, *, use_numpy: bool = True) -> bytes:
    if len(mask_a) != len(mask_b):
        raise ValueError(f"Mask length mismatch: {len(mask_a)} vs {len(mask_b)}")
    if use_numpy and _NP is not None:
        return _intersect_mask_bytes_numpy(mask_a, mask_b)
    return _intersect_mask_bytes_stdlib(mask_a, mask_b)


def _zero_where_alpha_zero(
    mask: bytes,
    rgba_pixels: bytes | bytearray | memoryview,
    *,
    use_numpy: bool = True,
    _alpha_nz_cache: bytes | None = None,
) -> bytes:
    n = len(mask)
    if len(rgba_pixels) != n * 4:
        raise ValueError("RGBA pixel buffer size does not match mask size")
    if n == 0:
        return b""
    if use_numpy and _NP is not None:
        m = _NP.frombuffer(mask, dtype=_NP.uint8)
        a = _NP.frombuffer(rgba_pixels, dtype=_NP.uint8).reshape(n, 4)[:, 3]
        return _NP.where(a > 0, m, _NP.uint8(0)).tobytes()
    m_bytes = _as_bytes(mask)
    alpha_nz = (
        _alpha_nz_cache
        if _alpha_nz_cache is not None
        else _as_bytes(rgba_pixels[3::4]).translate(_NONZERO_TO_FF)
    )
    if b"\x00" not in alpha_nz:
        return m_bytes
    if b"\xff" not in alpha_nz:
        return b"\x00" * n
    return (int.from_bytes(m_bytes, "little") & int.from_bytes(alpha_nz, "little")).to_bytes(
        n, "little"
    )


@dataclass
class _ConnectedComponent:
    pixel_count: int
    min_x: int
    min_y: int
    max_x: int  # exclusive
    max_y: int  # exclusive
    runs: list[tuple[int, int, int]]  # (y, x0, x1_excl)


def _extract_connected_components(
    eff_mask: bytes,
    width: int,
    height: int,
    *,
    connectivity: int = 8,
    use_numpy: bool = True,
) -> list[_ConnectedComponent]:
    """Fast scanline run-length connected component labeling (4- or 8-connected).

    Produces identical components whether NumPy or pure-stdlib row scanning is active.
    """
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")
    total = width * height
    if total == 0:
        return []

    eff_bytes = _as_bytes(eff_mask)
    eff_nz = eff_bytes.translate(_NONZERO_TO_FF)
    if b"\xff" not in eff_nz:
        return []

    # Step 1: Extract (y, x0, x1) horizontal runs per non-empty row
    row_runs: dict[int, list[tuple[int, int, int]]] = {}  # y -> [(x0, x1, run_id), ...]
    all_runs: list[tuple[int, int, int]] = []  # run_id -> (y, x0, x1)

    if use_numpy and _NP is not None:
        grid = _NP.frombuffer(eff_nz, dtype=_NP.uint8).reshape(height, width) > 0
        active_ys = _NP.flatnonzero(grid.any(axis=1))
        padded_grid = _NP.zeros((len(active_ys), width + 2), dtype=_NP.bool_)
        padded_grid[:, 1 : width + 1] = grid[active_ys]
        diffs = padded_grid[:, 1:] != padded_grid[:, :-1]
        for idx_y, y_np in enumerate(active_ys):
            y = int(y_np)
            transitions = _NP.flatnonzero(diffs[idx_y])
            runs_y: list[tuple[int, int, int]] = []
            for idx in range(0, len(transitions), 2):
                x0 = int(transitions[idx])
                x1 = int(transitions[idx + 1])
                rid = len(all_runs)
                all_runs.append((y, x0, x1))
                runs_y.append((x0, x1, rid))
            row_runs[y] = runs_y
    else:
        pos = eff_nz.find(255, 0)
        while pos != -1:
            y = pos // width
            row_start = y * width
            row_end = row_start + width
            runs_y = []
            while pos != -1:
                x0 = pos - row_start
                end = eff_nz.find(0, pos + 1, row_end)
                if end == -1:
                    x1 = width
                    rid = len(all_runs)
                    all_runs.append((y, x0, x1))
                    runs_y.append((x0, x1, rid))
                    break
                x1 = end - row_start
                rid = len(all_runs)
                all_runs.append((y, x0, x1))
                runs_y.append((x0, x1, rid))
                pos = eff_nz.find(255, end + 1, row_end)
            row_runs[y] = runs_y
            pos = eff_nz.find(255, row_end)

    if not all_runs:
        return []

    # Step 2: Union-Find across consecutive rows via two-pointer sweep
    num_runs = len(all_runs)
    parent = list(range(num_runs))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(a: int, b: int) -> None:
        ra = _find(a)
        rb = _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    pad_touch = 1 if connectivity == 8 else 0
    sorted_ys = sorted(row_runs.keys())
    for idx in range(1, len(sorted_ys)):
        y_curr = sorted_ys[idx]
        if y_curr != sorted_ys[idx - 1] + 1:
            continue
        prev = row_runs[y_curr - 1]
        curr = row_runs[y_curr]
        pi = 0
        ci = 0
        plen = len(prev)
        clen = len(curr)
        while pi < plen and ci < clen:
            px0, px1, prid = prev[pi]
            cx0, cx1, crid = curr[ci]
            # Overlap check: [px0 - pad_touch, px1 + pad_touch) intersects [cx0, cx1)
            if px1 + pad_touch <= cx0:
                pi += 1
            elif cx1 + pad_touch <= px0:
                ci += 1
            else:
                _union(prid, crid)
                if px1 <= cx1:
                    pi += 1
                else:
                    ci += 1

    # Step 3: Aggregate runs by root
    groups: dict[int, list[tuple[int, int, int]]] = {}
    for rid, run in enumerate(all_runs):
        root = _find(rid)
        groups.setdefault(root, []).append(run)

    components: list[_ConnectedComponent] = []
    for runs in groups.values():
        px_count = 0
        min_x = width
        max_x = 0
        min_y = height
        max_y = 0
        for y, x0, x1 in runs:
            px_count += x1 - x0
            if x0 < min_x:
                min_x = x0
            if x1 > max_x:
                max_x = x1
            if y < min_y:
                min_y = y
            if y + 1 > max_y:
                max_y = y + 1
        components.append(
            _ConnectedComponent(
                pixel_count=px_count,
                min_x=min_x,
                min_y=min_y,
                max_x=max_x,
                max_y=max_y,
                runs=runs,
            )
        )

    # Deterministic ordering: largest pixel count first, then top-to-bottom, left-to-right
    components.sort(key=lambda c: (-c.pixel_count, c.min_y, c.min_x))
    return components


def _build_component_crop_mask(
    eff_mask: bytes,
    canvas_width: int,
    crop_x0: int,
    crop_y0: int,
    crop_w: int,
    crop_h: int,
    runs: Sequence[tuple[int, int, int]],
) -> bytes:
    """Build exact `(crop_w * crop_h)` mask containing ONLY the specified component's runs."""
    out = bytearray(crop_w * crop_h)
    mv = memoryview(eff_mask)
    crop_x1 = crop_x0 + crop_w
    crop_y1 = crop_y0 + crop_h
    for y, x0, x1 in runs:
        if y < crop_y0 or y >= crop_y1:
            continue
        cx0 = crop_x0 if x0 < crop_x0 else x0
        cx1 = crop_x1 if x1 > crop_x1 else x1
        if cx0 >= cx1:
            continue
        src_start = y * canvas_width + cx0
        dst_start = (y - crop_y0) * crop_w + (cx0 - crop_x0)
        span = cx1 - cx0
        out[dst_start : dst_start + span] = mv[src_start : src_start + span]
    return bytes(out)


# ---------------------------------------------------------------------------
# Crop box geometry & ROI planning
# ---------------------------------------------------------------------------


def _align_up_multiple(val: int, multiple: int = 8) -> int:
    if val <= 0:
        return multiple
    return ((val + multiple - 1) // multiple) * multiple


def _align_nearest_multiple(val: float, multiple: int = 8) -> int:
    rounded = int(round(val / float(multiple))) * multiple
    return max(multiple, rounded)


def _place_span_clamped(
    center: float,
    desired_len: int,
    limit: int,
    must_cover_0: int,
    must_cover_1: int,
) -> tuple[int, int]:
    """Place an interval of length `min(desired_len, limit)` inside `[0, limit]`.

    Guarantees:
    - Strictly clamped to `[0, limit]`.
    - Strictly covers `[must_cover_0, must_cover_1]`.
    - Shifts inward smoothly when touching canvas boundaries instead of truncating.
    """
    span = min(limit, max(desired_len, must_cover_1 - must_cover_0))
    x0 = int(round(center - span / 2.0))
    x1 = x0 + span

    if x0 < 0:
        x0 = 0
        x1 = span
    if x1 > limit:
        x1 = limit
        x0 = max(0, limit - span)

    # Guarantee tight bbox containment even after rounding
    if x0 > must_cover_0:
        shift = x0 - must_cover_0
        x0 -= shift
        x1 = min(limit, x1 - shift)
    if x1 < must_cover_1:
        shift = must_cover_1 - x1
        x1 += shift
        x0 = max(0, x0 + shift)

    # Final safety clamp
    x0 = max(0, min(x0, must_cover_0))
    x1 = min(limit, max(x1, must_cover_1))
    return x0, x1


def _compute_padded_crop_and_upscale(
    *,
    canvas_width: int,
    canvas_height: int,
    mx0: int,
    my0: int,
    mx1: int,
    my1: int,
    context_pad_ratio: float,
    min_pad_px: int,
    target_crop_size: int,
    min_upscale_factor: float,
    max_crop_aspect: float = 2.0,
) -> tuple[int, int, int, int, int, int, float]:
    """Compute `(crop_x0, crop_y0, crop_x1, crop_y1, upscaled_w, upscaled_h, upscale_factor)`."""
    bw = mx1 - mx0
    bh = my1 - my0
    geom_bbox = math.sqrt(float(bw * bh))
    pad = max(min_pad_px, int(math.ceil(geom_bbox * context_pad_ratio)))

    raw_w = min(canvas_width, bw + 2 * pad)
    raw_h = min(canvas_height, bh + 2 * pad)

    # Prefer square 8-aligned crop when it fits comfortably and provides strong upscale;
    # for elongated narrow bands where squaring would forfeit zoom, cap aspect at 2:1.
    sq_side = min(min(canvas_width, canvas_height), _align_up_multiple(max(raw_w, raw_h), 8))
    if sq_side < max(bw, bh):
        sq_side = min(min(canvas_width, canvas_height), max(bw, bh))

    raw_aspect = max(raw_w, raw_h) / float(max(1, min(raw_w, raw_h)))
    use_square = (
        (raw_aspect <= 1.5 or (target_crop_size / float(max(1, sq_side)) >= 1.5))
        and sq_side >= bw
        and sq_side >= bh
    )

    if use_square:
        desired_w = sq_side
        desired_h = sq_side
    else:
        if raw_w >= raw_h:
            desired_w = min(canvas_width, _align_up_multiple(raw_w, 8))
            min_h_for_aspect = int(math.ceil(desired_w / max_crop_aspect))
            desired_h = min(canvas_height, _align_up_multiple(max(raw_h, min_h_for_aspect), 8))
        else:
            desired_h = min(canvas_height, _align_up_multiple(raw_h, 8))
            min_w_for_aspect = int(math.ceil(desired_h / max_crop_aspect))
            desired_w = min(canvas_width, _align_up_multiple(max(raw_w, min_w_for_aspect), 8))

    cx = (mx0 + mx1) * 0.5
    cy = (my0 + my1) * 0.5
    crop_x0, crop_x1 = _place_span_clamped(cx, desired_w, canvas_width, mx0, mx1)
    crop_y0, crop_y1 = _place_span_clamped(cy, desired_h, canvas_height, my0, my1)

    crop_w = crop_x1 - crop_x0
    crop_h = crop_y1 - crop_y0

    # Area-equivalent target scaling:
    # - For square crops (crop_w == crop_h), target is exact target_crop_size x target_crop_size.
    # - For 2:1 narrow-band crops, upscaled_w * upscaled_h ~= target_crop_size^2 so SDXL
    #   receives the same pixel budget as a square crop while zooming >1.0x on the narrow band.
    geom_crop = math.sqrt(float(crop_w * crop_h))
    raw_scale = float(target_crop_size) / max(1.0, geom_crop)

    if raw_scale < min_upscale_factor:
        upscaled_w = _align_up_multiple(crop_w, 8)
        upscaled_h = _align_up_multiple(crop_h, 8)
        eff_scale = 1.0
        return crop_x0, crop_y0, crop_x1, crop_y1, upscaled_w, upscaled_h, eff_scale

    # Round upscaled dimensions to multiples of 8 while guaranteeing strictly > crop dims
    upscaled_w = _align_nearest_multiple(crop_w * raw_scale, 8)
    upscaled_h = _align_nearest_multiple(crop_h * raw_scale, 8)
    if upscaled_w <= crop_w:
        upscaled_w = _align_up_multiple(crop_w + 1, 8)
    if upscaled_h <= crop_h:
        upscaled_h = _align_up_multiple(crop_h + 1, 8)

    eff_scale = math.sqrt(float(upscaled_w * upscaled_h) / float(crop_w * crop_h))
    return crop_x0, crop_y0, crop_x1, crop_y1, upscaled_w, upscaled_h, eff_scale


def plan_material_crop_rois(
    width: int,
    height: int,
    mask_weights: bytes,
    *,
    region_mask_weights: bytes | None = None,
    min_area_ratio: float = 0.0,
    max_area_ratio: float = 0.20,
    context_pad_ratio: float = 0.35,
    min_pad_px: int = 24,
    target_crop_size: int = 512,
    max_components: int = 4,
    material_id: str = "",
    alpha_pixels: bytes | None = None,
    max_short_side_px: int | None = None,
    min_upscale_factor: float = 1.10,
    include_skipped: bool = False,
    use_numpy: bool = True,
    _alpha_nz_cache: bytes | None = None,
) -> list[CropRoiPlan]:
    """Plan small-region crop ROIs for a single material mask.

    - Intersects `mask_weights` with optional `region_mask_weights` (Lasso/Rect)
      and optional RGBA `alpha_pixels` so pixels outside lasso or transparent
      background are never planned.
    - Splits spatially separated regions into connected components so distant
      small fittings do not collapse into one giant canvas-wide bounding box.
    - Computes context-padded, 8-aligned, canvas-clamped crop boxes and exact
      `upscale_factor > 1.0` up to `target_crop_size` (rounded to multiple of 8).
    - By default returns qualifying ROIs only (`include_skipped=False`). Set
      `include_skipped=True` to also inspect skipped components & reasons.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Canvas dimensions must be positive, got {width}x{height}")
    total_pixels = width * height
    if len(mask_weights) != total_pixels:
        raise ValueError(
            f"mask_weights length {len(mask_weights)} does not match {width}x{height} ({total_pixels})"
        )
    if region_mask_weights is not None and len(region_mask_weights) != total_pixels:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match "
            f"{width}x{height} ({total_pixels})"
        )
    if min_area_ratio < 0.0 or max_area_ratio <= 0.0 or min_area_ratio > max_area_ratio:
        raise ValueError(
            f"Invalid area ratio bounds: min_area_ratio={min_area_ratio}, max_area_ratio={max_area_ratio}"
        )
    if context_pad_ratio < 0.0:
        raise ValueError(f"context_pad_ratio must be >= 0, got {context_pad_ratio}")
    if min_pad_px < 0:
        raise ValueError(f"min_pad_px must be >= 0, got {min_pad_px}")
    if target_crop_size < 16:
        raise ValueError(f"target_crop_size must be >= 16, got {target_crop_size}")
    if max_components < 0:
        raise ValueError(f"max_components must be >= 0, got {max_components}")

    eff_mask = _as_bytes(mask_weights)
    if region_mask_weights is not None:
        eff_mask = _intersect_mask_bytes(eff_mask, region_mask_weights, use_numpy=use_numpy)
    if alpha_pixels is not None:
        eff_mask = _zero_where_alpha_zero(
            eff_mask, alpha_pixels, use_numpy=use_numpy, _alpha_nz_cache=_alpha_nz_cache
        )

    components = _extract_connected_components(
        eff_mask, width, height, connectivity=8, use_numpy=use_numpy
    )
    if not components:
        return []

    target_size_aligned = _align_nearest_multiple(float(target_crop_size), 8)
    plans: list[CropRoiPlan] = []
    qualified_count = 0

    for comp_idx, comp in enumerate(components):
        area_ratio = comp.pixel_count / float(total_pixels)
        bw = comp.max_x - comp.min_x
        bh = comp.max_y - comp.min_y
        short_side = min(bw, bh)

        skip_reason: str | None = None
        if min_area_ratio > 0.0 and area_ratio < min_area_ratio:
            skip_reason = "area_below_min"
        elif area_ratio > max_area_ratio:
            # Allow explicit narrow short-side override only when caller configured max_short_side_px
            if not (max_short_side_px is not None and short_side <= max_short_side_px and area_ratio <= 0.50):
                skip_reason = "area_above_max"

        (
            crop_x0,
            crop_y0,
            crop_x1,
            crop_y1,
            upscaled_w,
            upscaled_h,
            upscale_factor,
        ) = _compute_padded_crop_and_upscale(
            canvas_width=width,
            canvas_height=height,
            mx0=comp.min_x,
            my0=comp.min_y,
            mx1=comp.max_x,
            my1=comp.max_y,
            context_pad_ratio=context_pad_ratio,
            min_pad_px=min_pad_px,
            target_crop_size=target_size_aligned,
            min_upscale_factor=min_upscale_factor,
        )

        if skip_reason is None and upscale_factor < min_upscale_factor:
            skip_reason = "no_upscale_needed"

        if skip_reason is None and qualified_count >= max_components:
            skip_reason = "max_components_exceeded"

        qualifies = skip_reason is None
        if qualifies:
            qualified_count += 1
            crop_mask = _build_component_crop_mask(
                eff_mask,
                width,
                crop_x0,
                crop_y0,
                crop_x1 - crop_x0,
                crop_y1 - crop_y0,
                comp.runs,
            )
        else:
            crop_mask = None

        plan = CropRoiPlan(
            material_id=material_id,
            component_index=comp_idx,
            canvas_width=width,
            canvas_height=height,
            mask_bbox=(comp.min_x, comp.min_y, comp.max_x, comp.max_y),
            mask_pixel_count=comp.pixel_count,
            area_ratio=area_ratio,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
            crop_x1=crop_x1,
            crop_y1=crop_y1,
            upscaled_w=upscaled_w,
            upscaled_h=upscaled_h,
            upscale_factor=upscale_factor,
            qualifies=qualifies,
            skip_reason=skip_reason,
            crop_mask_weights=crop_mask,
        )
        if qualifies or include_skipped:
            plans.append(plan)

    return plans


# ---------------------------------------------------------------------------
# Exact pixel-center-aligned resampling (PIL / NumPy / pure-stdlib)
# ---------------------------------------------------------------------------


def _build_1d_bilinear_table(src_len: int, dst_len: int) -> list[tuple[int, int, int, int]]:
    """Precompute exact pixel-center bilinear gather table with Q8 integer weights.

    Maps destination pixel center `(x + 0.5)` to `(x + 0.5) * (src_len / dst_len) - 0.5`,
    matching PIL / OpenCV / PyTorch `align_corners=False` and AssetInk `pixel_center_offset=0.5`.
    """
    scale = src_len / float(dst_len)
    last = src_len - 1
    table: list[tuple[int, int, int, int]] = []
    for d in range(dst_len):
        s = (d + 0.5) * scale - 0.5
        if s <= 0.0:
            table.append((0, 0, 256, 0))
        elif s >= last:
            table.append((last, last, 256, 0))
        else:
            i0 = int(math.floor(s))
            i1 = i0 + 1 if i0 < last else last
            w1 = int(round((s - i0) * 256.0))
            w0 = 256 - w1
            table.append((i0, i1, w0, w1))
    return table


def _build_1d_area_table(src_len: int, dst_len: int) -> list[list[tuple[int, float]]]:
    """Precompute exact pixel-center area-averaging spans for anti-aliased downscaling."""
    scale = src_len / float(dst_len)
    table: list[list[tuple[int, float]]] = []
    for d in range(dst_len):
        s0 = d * scale
        s1 = (d + 1) * scale
        i0 = max(0, int(math.floor(s0)))
        i1 = min(src_len, int(math.ceil(s1)))
        entries: list[tuple[int, float]] = []
        total_w = 0.0
        for i in range(i0, i1):
            ov = min(float(i + 1), s1) - max(float(i), s0)
            if ov > 1e-12:
                entries.append((i, ov))
                total_w += ov
        if total_w <= 0.0:
            idx = min(src_len - 1, max(0, int(round((s0 + s1) * 0.5 - 0.5))))
            entries = [(idx, 1.0)]
        else:
            inv = 1.0 / total_w
            entries = [(i, w * inv) for i, w in entries]
        table.append(entries)
    return table


def _resample_plane_1d_h_stdlib(
    rows: list[bytes],
    src_w: int,
    dst_w: int,
) -> list[bytes]:
    if src_w == dst_w:
        return rows
    if dst_w > src_w:
        tbl = _build_1d_bilinear_table(src_w, dst_w)
        return [
            bytes([(row[i0] * w0 + row[i1] * w1 + 128) >> 8 for i0, i1, w0, w1 in tbl])
            for row in rows
        ]

    area_tbl = _build_1d_area_table(src_w, dst_w)
    out_rows = []
    for row in rows:
        buf = bytearray(dst_w)
        for dx, entries in enumerate(area_tbl):
            acc = 0.0
            for idx, wt in entries:
                acc += row[idx] * wt
            iv = int(round(acc))
            buf[dx] = 0 if iv < 0 else (255 if iv > 255 else iv)
        out_rows.append(bytes(buf))
    return out_rows


def _resample_plane_1d_v_stdlib(
    rows: list[bytes],
    width: int,
    src_h: int,
    dst_h: int,
) -> list[bytes]:
    if src_h == dst_h:
        return rows
    if dst_h > src_h:
        tbl = _build_1d_bilinear_table(src_h, dst_h)
        out_rows: list[bytes] = []
        for i0, i1, w0, w1 in tbl:
            if w1 == 0:
                out_rows.append(rows[i0])
            elif w0 == 0:
                out_rows.append(rows[i1])
            else:
                r0 = rows[i0]
                r1 = rows[i1]
                if r0 == r1:
                    out_rows.append(r0)
                else:
                    out_rows.append(
                        bytes((a * w0 + b * w1 + 128) >> 8 for a, b in zip(r0, r1))
                    )
        return out_rows

    area_tbl = _build_1d_area_table(src_h, dst_h)
    out_rows = []
    for entries in area_tbl:
        if len(entries) == 1:
            out_rows.append(rows[entries[0][0]])
            continue
        acc = [0.0] * width
        for idx, wt in entries:
            row = rows[idx]
            for x in range(width):
                acc[x] += row[x] * wt
        buf = bytearray(width)
        for x in range(width):
            iv = int(round(acc[x]))
            buf[x] = 0 if iv < 0 else (255 if iv > 255 else iv)
        out_rows.append(bytes(buf))
    return out_rows


def _resample_plane_stdlib(
    plane: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return _as_bytes(plane)
    # Fast constant-plane check
    first = plane[0]
    if plane == bytes((first,)) * (src_w * src_h):
        return bytes((first,)) * (dst_w * dst_h)

    rows = [plane[y * src_w : (y + 1) * src_w] for y in range(src_h)]
    # Order passes to minimize intermediate pixel count:
    # horizontal first iff dst_w * src_h <= src_w * dst_h
    if dst_w * src_h <= src_w * dst_h:
        rows = _resample_plane_1d_h_stdlib(rows, src_w, dst_w)
        rows = _resample_plane_1d_v_stdlib(rows, dst_w, src_h, dst_h)
    else:
        rows = _resample_plane_1d_v_stdlib(rows, src_w, src_h, dst_h)
        rows = _resample_plane_1d_h_stdlib(rows, src_w, dst_w)
    return b"".join(rows)


def _resample_array_1d_numpy(
    arr: Any,  # shape (H, W, C) uint8 or float32
    axis: int,
    dst_len: int,
) -> Any:
    assert _NP is not None
    src_len = arr.shape[axis]
    if src_len == dst_len:
        return arr

    if dst_len > src_len:
        tbl = _build_1d_bilinear_table(src_len, dst_len)
        i0 = _NP.array([t[0] for t in tbl], dtype=_NP.intp)
        i1 = _NP.array([t[1] for t in tbl], dtype=_NP.intp)
        w0 = _NP.array([t[2] for t in tbl], dtype=_NP.int32)
        w1 = _NP.array([t[3] for t in tbl], dtype=_NP.int32)
        if axis == 1:
            a = arr[:, i0, :].astype(_NP.int32)
            b = arr[:, i1, :].astype(_NP.int32)
            out = (a * w0[None, :, None] + b * w1[None, :, None] + 128) >> 8
        else:
            a = arr[i0, :, :].astype(_NP.int32)
            b = arr[i1, :, :].astype(_NP.int32)
            out = (a * w0[:, None, None] + b * w1[:, None, None] + 128) >> 8
        return _NP.clip(out, 0, 255).astype(_NP.uint8)

    # Anti-aliased exact area-box downscale via 1D weight matrix
    area_tbl = _build_1d_area_table(src_len, dst_len)
    mat = _NP.zeros((dst_len, src_len), dtype=_NP.float64)
    for d, entries in enumerate(area_tbl):
        for s_idx, wt in entries:
            mat[d, s_idx] = wt
    if axis == 1:
        # (H, W_src, C) -> (H, W_dst, C)
        out_f = _NP.einsum("ds,hsc->hdc", mat, arr.astype(_NP.float64))
    else:
        # (H_src, W, C) -> (H_dst, W, C)
        out_f = _NP.einsum("ds,swc->dwc", mat, arr.astype(_NP.float64))
    return _NP.clip(_NP.rint(out_f), 0, 255).astype(_NP.uint8)


def _resample_channels_numpy(
    raw: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    channels: int,
) -> bytes:
    assert _NP is not None
    if src_w == dst_w and src_h == dst_h:
        return _as_bytes(raw)
    arr = _NP.frombuffer(raw, dtype=_NP.uint8).reshape(src_h, src_w, channels)
    if dst_w * src_h <= src_w * dst_h:
        arr = _resample_array_1d_numpy(arr, axis=1, dst_len=dst_w)
        arr = _resample_array_1d_numpy(arr, axis=0, dst_len=dst_h)
    else:
        arr = _resample_array_1d_numpy(arr, axis=0, dst_len=dst_h)
        arr = _resample_array_1d_numpy(arr, axis=1, dst_len=dst_w)
    return _NP.ascontiguousarray(arr).tobytes()


def _pil_resample_filter(pil_mod: Any, resample: str, *, is_downscale: bool, is_mask: bool) -> Any:
    resampling = getattr(pil_mod, "Resampling", pil_mod)
    if is_mask:
        return getattr(resampling, "BILINEAR")
    if resample == "lanczos":
        return getattr(resampling, "LANCZOS")
    if resample == "bicubic":
        return getattr(resampling, "BICUBIC")
    if resample == "bilinear":
        return getattr(resampling, "BILINEAR")
    # auto: Lanczos for crisp anti-aliased downscale, Bicubic for clean upscale
    return getattr(resampling, "LANCZOS" if is_downscale else "BICUBIC")


def _resample_mask_weights(
    mask: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return _as_bytes(mask)
    pil_mod = pil_module if pil_module is not None else (_PIL_IMAGE if resample != "stdlib" else None)
    if resample != "stdlib" and pil_mod is not None:
        pil_img = pil_mod.frombytes("L", (src_w, src_h), _as_bytes(mask))
        filt = _pil_resample_filter(
            pil_mod, resample, is_downscale=(dst_w < src_w or dst_h < src_h), is_mask=True
        )
        return pil_img.resize((dst_w, dst_h), resample=filt).tobytes()
    if resample != "stdlib" and use_numpy and _NP is not None:
        return _resample_channels_numpy(mask, src_w, src_h, dst_w, dst_h, channels=1)
    return _resample_plane_stdlib(mask, src_w, src_h, dst_w, dst_h)


def _resample_rgb_bytes(
    rgb: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    *,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return _as_bytes(rgb)
    pil_mod = pil_module if pil_module is not None else (_PIL_IMAGE if resample != "stdlib" else None)
    if resample != "stdlib" and pil_mod is not None:
        pil_img = pil_mod.frombytes("RGB", (src_w, src_h), _as_bytes(rgb))
        filt = _pil_resample_filter(
            pil_mod, resample, is_downscale=(dst_w < src_w or dst_h < src_h), is_mask=False
        )
        return pil_img.resize((dst_w, dst_h), resample=filt).tobytes()
    if resample != "stdlib" and use_numpy and _NP is not None:
        return _resample_channels_numpy(rgb, src_w, src_h, dst_w, dst_h, channels=3)

    src_bytes = _as_bytes(rgb)
    r = _resample_plane_stdlib(src_bytes[0::3], src_w, src_h, dst_w, dst_h)
    g = _resample_plane_stdlib(src_bytes[1::3], src_w, src_h, dst_w, dst_h)
    b = _resample_plane_stdlib(src_bytes[2::3], src_w, src_h, dst_w, dst_h)
    out = bytearray(dst_w * dst_h * 3)
    out[0::3] = r
    out[1::3] = g
    out[2::3] = b
    return bytes(out)


def _resample_float_plane_1d_h_stdlib(
    rows: list[list[float]],
    src_w: int,
    dst_w: int,
) -> list[list[float]]:
    if src_w == dst_w:
        return rows
    if dst_w > src_w:
        tbl = _build_1d_bilinear_table(src_w, dst_w)
        inv256 = 1.0 / 256.0
        ftbl = [(i0, i1, w0 * inv256, w1 * inv256) for i0, i1, w0, w1 in tbl]
        return [
            [row[i0] * w0 + row[i1] * w1 for i0, i1, w0, w1 in ftbl]
            for row in rows
        ]

    area_tbl = _build_1d_area_table(src_w, dst_w)
    spec: list[tuple[Any, ...]] = []
    for entries in area_tbl:
        n_ent = len(entries)
        if n_ent <= 6:
            flat: list[Any] = [n_ent]
            for idx, wt in entries:
                flat.append(idx)
                flat.append(wt)
            spec.append(tuple(flat))
        else:
            spec.append((0, entries))

    out_rows: list[list[float]] = []
    for row in rows:
        out_r: list[float] = []
        app = out_r.append
        for item in spec:
            k = item[0]
            if k == 5:
                app(
                    row[item[1]] * item[2]
                    + row[item[3]] * item[4]
                    + row[item[5]] * item[6]
                    + row[item[7]] * item[8]
                    + row[item[9]] * item[10]
                )
            elif k == 6:
                app(
                    row[item[1]] * item[2]
                    + row[item[3]] * item[4]
                    + row[item[5]] * item[6]
                    + row[item[7]] * item[8]
                    + row[item[9]] * item[10]
                    + row[item[11]] * item[12]
                )
            elif k == 4:
                app(
                    row[item[1]] * item[2]
                    + row[item[3]] * item[4]
                    + row[item[5]] * item[6]
                    + row[item[7]] * item[8]
                )
            elif k == 3:
                app(row[item[1]] * item[2] + row[item[3]] * item[4] + row[item[5]] * item[6])
            elif k == 2:
                app(row[item[1]] * item[2] + row[item[3]] * item[4])
            elif k == 1:
                app(row[item[1]] * item[2])
            else:
                acc = 0.0
                for idx, wt in item[1]:
                    acc += row[idx] * wt
                app(acc)
        out_rows.append(out_r)
    return out_rows


def _resample_float_plane_1d_v_stdlib(
    rows: list[list[float]],
    width: int,
    src_h: int,
    dst_h: int,
) -> list[list[float]]:
    if src_h == dst_h:
        return rows
    if dst_h > src_h:
        tbl = _build_1d_bilinear_table(src_h, dst_h)
        inv256 = 1.0 / 256.0
        out_rows: list[list[float]] = []
        for i0, i1, w0_i, w1_i in tbl:
            if w1_i == 0:
                out_rows.append(rows[i0])
            elif w0_i == 0:
                out_rows.append(rows[i1])
            else:
                w0 = w0_i * inv256
                w1 = w1_i * inv256
                r0 = rows[i0]
                r1 = rows[i1]
                out_rows.append([a * w0 + b * w1 for a, b in zip(r0, r1)])
        return out_rows

    area_tbl = _build_1d_area_table(src_h, dst_h)
    out_rows = []
    for entries in area_tbl:
        if len(entries) == 1:
            out_rows.append(rows[entries[0][0]])
            continue
        acc = [0.0] * width
        for idx, wt in entries:
            row = rows[idx]
            for x in range(width):
                acc[x] += row[x] * wt
        out_rows.append(acc)
    return out_rows


def _resample_float_plane_stdlib(
    plane: list[float],
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> list[float]:
    if src_w == dst_w and src_h == dst_h:
        return plane
    rows = [plane[y * src_w : (y + 1) * src_w] for y in range(src_h)]
    if dst_w * src_h <= src_w * dst_h:
        rows = _resample_float_plane_1d_h_stdlib(rows, src_w, dst_w)
        rows = _resample_float_plane_1d_v_stdlib(rows, dst_w, src_h, dst_h)
    else:
        rows = _resample_float_plane_1d_v_stdlib(rows, src_w, src_h, dst_h)
        rows = _resample_float_plane_1d_h_stdlib(rows, src_w, dst_w)
    flat: list[float] = []
    for row in rows:
        flat.extend(row)
    return flat


def _resample_float_array_1d_numpy(
    arr: Any,  # shape (H, W, C) float64
    axis: int,
    dst_len: int,
) -> Any:
    assert _NP is not None
    src_len = arr.shape[axis]
    if src_len == dst_len:
        return arr

    if dst_len > src_len:
        tbl = _build_1d_bilinear_table(src_len, dst_len)
        inv256 = 1.0 / 256.0
        i0 = _NP.array([t[0] for t in tbl], dtype=_NP.intp)
        i1 = _NP.array([t[1] for t in tbl], dtype=_NP.intp)
        w0 = _NP.array([t[2] * inv256 for t in tbl], dtype=_NP.float64)
        w1 = _NP.array([t[3] * inv256 for t in tbl], dtype=_NP.float64)
        if axis == 1:
            return arr[:, i0, :] * w0[None, :, None] + arr[:, i1, :] * w1[None, :, None]
        return arr[i0, :, :] * w0[:, None, None] + arr[i1, :, :] * w1[:, None, None]

    area_tbl = _build_1d_area_table(src_len, dst_len)
    mat = _NP.zeros((dst_len, src_len), dtype=_NP.float64)
    for d, entries in enumerate(area_tbl):
        for s_idx, wt in entries:
            mat[d, s_idx] = wt
    if axis == 1:
        return _NP.einsum("ds,hsc->hdc", mat, arr)
    return _NP.einsum("ds,swc->dwc", mat, arr)


def _pil_premul_alpha_filter(pil_mod: Any, resample: str, *, is_downscale: bool) -> Any:
    """Select a strictly non-negative Pillow filter for float32 premultiplied RGBA.

    Filters with negative lobes (Bicubic / Lanczos) can produce negative or
    overshooting premultiplied RGB relative to tiny interpolated alpha near
    transparent silhouettes, causing dark halos or ghost alpha pixels when
    unpremultiplying. Strictly non-negative filters guarantee every
    unpremultiplied straight-alpha RGB lies inside the convex hull of its
    visible source neighbors while preserving exact pixel-center alignment.
    """
    resampling = getattr(pil_mod, "Resampling", pil_mod)
    bilinear = getattr(resampling, "BILINEAR")
    if is_downscale and resample != "bilinear":
        return getattr(resampling, "HAMMING", bilinear)
    return bilinear


def _to_u8_bytes_from_ints(vals: list[int]) -> bytes:
    if not vals:
        return b""
    if min(vals) >= 0 and max(vals) <= 255:
        return bytes(vals)
    return bytes([0 if v < 0 else (255 if v > 255 else v) for v in vals])


def _unpremultiply_rgba_planes_stdlib(
    r_res: Sequence[float],
    g_res: Sequence[float],
    b_res: Sequence[float],
    a_res_f: Sequence[float],
    n_dst: int,
    *,
    min_alpha_f: float = -1.0,
) -> bytes:
    """Convert premultiplied float planes + alpha back to straight-alpha RGBA bytes."""
    if n_dst == 0:
        return b""
    rnd = round
    mul = operator.mul
    a_ints = list(map(rnd, a_res_f))
    if min_alpha_f > 0.0:
        inv_a = [
            0.0
            if (af < min_alpha_f or ai <= 0)
            else (1.0 if af == 255.0 else 255.0 / af)
            for ai, af in zip(a_ints, a_res_f)
        ]
        a_ints = [
            0 if (af < min_alpha_f or ai <= 0) else (255 if ai > 255 else ai)
            for ai, af in zip(a_ints, a_res_f)
        ]
    else:
        inv_a = [
            0.0
            if ai <= 0
            else (1.0 if af == 255.0 else (255.0 / af if af > 1e-12 else 0.0))
            for ai, af in zip(a_ints, a_res_f)
        ]
        if min(a_ints) < 0 or max(a_ints) > 255:
            a_ints = [0 if v < 0 else (255 if v > 255 else v) for v in a_ints]

    r_ints = list(map(rnd, map(mul, r_res, inv_a)))
    g_ints = list(map(rnd, map(mul, g_res, inv_a)))
    b_ints = list(map(rnd, map(mul, b_res, inv_a)))

    out = bytearray(n_dst * 4)
    out[0::4] = _to_u8_bytes_from_ints(r_ints)
    out[1::4] = _to_u8_bytes_from_ints(g_ints)
    out[2::4] = _to_u8_bytes_from_ints(b_ints)
    out[3::4] = _to_u8_bytes_from_ints(a_ints)
    return bytes(out)


def _resample_rgba_pillow(
    image: RgbaImage,
    dst_w: int,
    dst_h: int,
    *,
    resample: str,
    pil_mod: Any,
    use_numpy: bool,
) -> RgbaImage:
    """Resample straight-alpha `RgbaImage` via Pillow without 8-bit premul darkening.

    Pillow's built-in `Image("RGBA").resize(...)` converts to 8-bit premultiplied
    `RGBa` before resizing and unpremultiplies from quantized 8-bit intermediates,
    which darkens low-alpha transparent-border pixels (e.g. bright ivory dropping
    below R=230 at alpha=14..20, or severe darkening at alpha=1..32).
    - All-opaque inputs resize `"RGB"` directly with the requested Pillow filter.
    - Inputs with transparency resize 32-bit float (`"F"`) premultiplied RGB +
      alpha planes using a strictly non-negative Pillow filter and unpremultiply
      in floating point before rounding to uint8.
    """
    src_w, src_h = image.width, image.height
    n_src = src_w * src_h
    n_dst = dst_w * dst_h
    src_a = image.pixels[3::4]

    if src_a == b"\xff" * n_src:
        px = image.pixels
        rgb_in = bytearray(n_src * 3)
        rgb_in[0::3] = px[0::4]
        rgb_in[1::3] = px[1::4]
        rgb_in[2::3] = px[2::4]
        filt = _pil_resample_filter(
            pil_mod, resample, is_downscale=(dst_w < src_w or dst_h < src_h), is_mask=False
        )
        rgb_out = (
            pil_mod.frombytes("RGB", (src_w, src_h), bytes(rgb_in))
            .resize((dst_w, dst_h), resample=filt)
            .tobytes()
        )
        out = bytearray(n_dst * 4)
        out[0::4] = rgb_out[0::3]
        out[1::4] = rgb_out[1::3]
        out[2::4] = rgb_out[2::3]
        out[3::4] = b"\xff" * n_dst
        return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))

    is_pure_downscale = dst_w <= src_w and dst_h <= src_h
    filt = _pil_premul_alpha_filter(pil_mod, resample, is_downscale=is_pure_downscale)

    def _resize_f32_bytes(plane_bytes: bytes) -> bytes:
        return (
            pil_mod.frombytes("F", (src_w, src_h), plane_bytes)
            .resize((dst_w, dst_h), resample=filt)
            .tobytes()
        )

    if use_numpy and _NP is not None:
        arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(src_h, src_w, 4)
        arr_f = arr.astype(_NP.float32)
        a_norm = arr_f[:, :, 3] * _NP.float32(1.0 / 255.0)
        r_b = _resize_f32_bytes(_NP.ascontiguousarray(arr_f[:, :, 0] * a_norm).tobytes())
        g_b = _resize_f32_bytes(_NP.ascontiguousarray(arr_f[:, :, 1] * a_norm).tobytes())
        b_b = _resize_f32_bytes(_NP.ascontiguousarray(arr_f[:, :, 2] * a_norm).tobytes())
        a_b = _resize_f32_bytes(_NP.ascontiguousarray(arr_f[:, :, 3]).tobytes())

        r_res = _NP.frombuffer(r_b, dtype=_NP.float32).reshape(dst_h, dst_w)
        g_res = _NP.frombuffer(g_b, dtype=_NP.float32).reshape(dst_h, dst_w)
        b_res = _NP.frombuffer(b_b, dtype=_NP.float32).reshape(dst_h, dst_w)
        a_res = _NP.frombuffer(a_b, dtype=_NP.float32).reshape(dst_h, dst_w)

        out_a = _NP.clip(_NP.rint(a_res), 0, 255).astype(_NP.uint8)
        out_arr = _NP.zeros((dst_h, dst_w, 4), dtype=_NP.uint8)
        out_arr[:, :, 3] = out_a
        nz = out_a > 0
        if _NP.any(nz):
            inv_a = 255.0 / a_res[nz].astype(_NP.float64)
            out_arr[nz, 0] = _NP.clip(_NP.rint(r_res[nz] * inv_a), 0, 255).astype(_NP.uint8)
            out_arr[nz, 1] = _NP.clip(_NP.rint(g_res[nz] * inv_a), 0, 255).astype(_NP.uint8)
            out_arr[nz, 2] = _NP.clip(_NP.rint(b_res[nz] * inv_a), 0, 255).astype(_NP.uint8)
        return RgbaImage(width=dst_w, height=dst_h, pixels=out_arr.tobytes())

    px = image.pixels
    src_r = px[0::4]
    src_g = px[1::4]
    src_b = px[2::4]
    inv255 = 1.0 / 255.0

    pm_r = array.array("f", (r * a * inv255 for r, a in zip(src_r, src_a)))
    pm_g = array.array("f", (g * a * inv255 for g, a in zip(src_g, src_a)))
    pm_b = array.array("f", (b * a * inv255 for b, a in zip(src_b, src_a)))
    af = array.array("f", (float(v) for v in src_a))

    r_res = array.array("f")
    r_res.frombytes(_resize_f32_bytes(pm_r.tobytes()))
    g_res = array.array("f")
    g_res.frombytes(_resize_f32_bytes(pm_g.tobytes()))
    b_res = array.array("f")
    b_res.frombytes(_resize_f32_bytes(pm_b.tobytes()))
    a_res = array.array("f")
    a_res.frombytes(_resize_f32_bytes(af.tobytes()))

    out = _unpremultiply_rgba_planes_stdlib(
        r_res, g_res, b_res, a_res, n_dst, min_alpha_f=0.5
    )
    return RgbaImage(width=dst_w, height=dst_h, pixels=out)


def _resample_rgba_image(
    image: RgbaImage,
    dst_w: int,
    dst_h: int,
    *,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> RgbaImage:
    """Resample straight-alpha `RgbaImage` without transparent-edge dark halos."""
    src_w, src_h = image.width, image.height
    if src_w == dst_w and src_h == dst_h:
        return image

    n_src = src_w * src_h
    n_dst = dst_w * dst_h
    src_a = image.pixels[3::4]
    if src_a == b"\x00" * n_src:
        return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(n_dst * 4))

    pil_mod = pil_module if pil_module is not None else (_PIL_IMAGE if resample != "stdlib" else None)
    if resample != "stdlib" and pil_mod is not None:
        return _resample_rgba_pillow(
            image,
            dst_w,
            dst_h,
            resample=resample,
            pil_mod=pil_mod,
            use_numpy=use_numpy,
        )

    all_opaque = src_a == b"\xff" * n_src

    if resample != "stdlib" and use_numpy and _NP is not None:
        arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(src_h, src_w, 4)
        if all_opaque:
            rgb_res = _NP.frombuffer(
                _resample_channels_numpy(
                    _NP.ascontiguousarray(arr[:, :, :3]).tobytes(),
                    src_w,
                    src_h,
                    dst_w,
                    dst_h,
                    channels=3,
                ),
                dtype=_NP.uint8,
            ).reshape(dst_h, dst_w, 3)
            out_arr = _NP.empty((dst_h, dst_w, 4), dtype=_NP.uint8)
            out_arr[:, :, :3] = rgb_res
            out_arr[:, :, 3] = 255
            return RgbaImage(width=dst_w, height=dst_h, pixels=out_arr.tobytes())

        # High-precision premultiplied resampling -> exact halo-free unpremultiply
        arr_f = arr.astype(_NP.float64)
        a_norm = arr_f[:, :, 3:4] * (1.0 / 255.0)
        premul = _NP.empty_like(arr_f)
        premul[:, :, :3] = arr_f[:, :, :3] * a_norm
        premul[:, :, 3] = arr_f[:, :, 3]
        if dst_w * src_h <= src_w * dst_h:
            res_pm = _resample_float_array_1d_numpy(premul, axis=1, dst_len=dst_w)
            res_pm = _resample_float_array_1d_numpy(res_pm, axis=0, dst_len=dst_h)
        else:
            res_pm = _resample_float_array_1d_numpy(premul, axis=0, dst_len=dst_h)
            res_pm = _resample_float_array_1d_numpy(res_pm, axis=1, dst_len=dst_w)

        out_a_f = res_pm[:, :, 3]
        out_a = _NP.clip(_NP.rint(out_a_f), 0, 255).astype(_NP.uint8)
        out_arr = _NP.zeros((dst_h, dst_w, 4), dtype=_NP.uint8)
        out_arr[:, :, 3] = out_a
        nz = out_a > 0
        if _NP.any(nz):
            safe_a = _NP.where(nz, out_a_f * (1.0 / 255.0), 1.0)[:, :, None]
            unp = _NP.clip(_NP.rint(res_pm[:, :, :3] / safe_a), 0, 255).astype(_NP.uint8)
            out_arr[nz, :3] = unp[nz]
        return RgbaImage(width=dst_w, height=dst_h, pixels=out_arr.tobytes())

    # Pure-stdlib path (exact premultiplied straight-alpha resampling)
    src_r = image.pixels[0::4]
    src_g = image.pixels[1::4]
    src_b = image.pixels[2::4]

    if all_opaque:
        r = _resample_plane_stdlib(src_r, src_w, src_h, dst_w, dst_h)
        g = _resample_plane_stdlib(src_g, src_w, src_h, dst_w, dst_h)
        b = _resample_plane_stdlib(src_b, src_w, src_h, dst_w, dst_h)
        out = bytearray(n_dst * 4)
        out[0::4] = r
        out[1::4] = g
        out[2::4] = b
        out[3::4] = b"\xff" * n_dst
        return RgbaImage(width=dst_w, height=dst_h, pixels=bytes(out))

    mul = operator.mul
    inv255_tbl = _INV255_TABLE
    a_norm = [inv255_tbl[v] for v in src_a]
    pm_r = list(map(mul, src_r, a_norm))
    pm_g = list(map(mul, src_g, a_norm))
    pm_b = list(map(mul, src_b, a_norm))
    a_f_in = list(map(float, src_a))

    r_res = _resample_float_plane_stdlib(pm_r, src_w, src_h, dst_w, dst_h)
    g_res = _resample_float_plane_stdlib(pm_g, src_w, src_h, dst_w, dst_h)
    b_res = _resample_float_plane_stdlib(pm_b, src_w, src_h, dst_w, dst_h)
    a_res_f = _resample_float_plane_stdlib(a_f_in, src_w, src_h, dst_w, dst_h)

    out = _unpremultiply_rgba_planes_stdlib(r_res, g_res, b_res, a_res_f, n_dst)
    return RgbaImage(width=dst_w, height=dst_h, pixels=out)


# ---------------------------------------------------------------------------
# Crop extraction
# ---------------------------------------------------------------------------


def _slice_rgba_crop(image: RgbaImage, roi: CropRoiPlan) -> RgbaImage:
    return _slice_rgba_crop_from_pixels(image.pixels, image.width, image.height, roi)


def _slice_rgba_crop_from_pixels(
    pixels: bytes | bytearray | memoryview,
    canvas_width: int,
    canvas_height: int,
    roi: CropRoiPlan,
) -> RgbaImage:
    crop_w = roi.crop_w
    crop_h = roi.crop_h
    if roi.crop_x0 == 0 and roi.crop_y0 == 0 and crop_w == canvas_width and crop_h == canvas_height:
        return RgbaImage(width=crop_w, height=crop_h, pixels=_as_bytes(pixels))
    src = memoryview(pixels)
    src_row_bytes = canvas_width * 4
    dst_row_bytes = crop_w * 4
    x0_bytes = roi.crop_x0 * 4
    out = bytearray(crop_h * dst_row_bytes)
    for dy in range(crop_h):
        sy = roi.crop_y0 + dy
        s_off = sy * src_row_bytes + x0_bytes
        d_off = dy * dst_row_bytes
        out[d_off : d_off + dst_row_bytes] = src[s_off : s_off + dst_row_bytes]
    return RgbaImage(width=crop_w, height=crop_h, pixels=bytes(out))


def _slice_mask_crop(mask: bytes, width: int, roi: CropRoiPlan) -> bytes:
    crop_w = roi.crop_w
    crop_h = roi.crop_h
    if roi.crop_x0 == 0 and roi.crop_y0 == 0 and crop_w == width and crop_h == roi.canvas_height:
        return _as_bytes(mask)
    mv = memoryview(mask)
    out = bytearray(crop_w * crop_h)
    for dy in range(crop_h):
        s_off = (roi.crop_y0 + dy) * width + roi.crop_x0
        d_off = dy * crop_w
        out[d_off : d_off + crop_w] = mv[s_off : s_off + crop_w]
    return bytes(out)


def _validate_roi_for_image(image: RgbaImage, roi: CropRoiPlan) -> None:
    if image.width != roi.canvas_width or image.height != roi.canvas_height:
        raise ValueError(
            f"Image dimensions {image.width}x{image.height} do not match ROI canvas "
            f"{roi.canvas_width}x{roi.canvas_height}"
        )
    if (
        roi.crop_x0 < 0
        or roi.crop_y0 < 0
        or roi.crop_x1 > image.width
        or roi.crop_y1 > image.height
        or roi.crop_w <= 0
        or roi.crop_h <= 0
    ):
        raise ValueError(
            f"Invalid ROI crop box {roi.crop_bbox} for {image.width}x{image.height} canvas"
        )
    if roi.upscaled_w <= 0 or roi.upscaled_h <= 0:
        raise ValueError(f"Invalid ROI upscaled size {roi.upscaled_w}x{roi.upscaled_h}")


def extract_upscaled_crop(
    image: RgbaImage,
    mask_weights: bytes,
    roi: CropRoiPlan,
    *,
    region_mask_weights: bytes | None = None,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> tuple[RgbaImage, bytes]:
    """Extract and upscale the ROI crop `RgbaImage` and aligned mask weights.

    Guarantees:
    - Exact crop coordinates `[roi.crop_x0:roi.crop_x1, roi.crop_y0:roi.crop_y1]`.
    - Returned mask intersects `mask_weights`, `roi.crop_mask_weights` (if set),
      optional `region_mask_weights`, and foreground alpha (`A > 0`).
    - Upscaled crop and mask share exact pixel-center coordinate mapping to
      `(roi.upscaled_w, roi.upscaled_h)`.
    """
    if resample not in VALID_RESAMPLE_MODES:
        raise ValueError(f"Unsupported resample mode '{resample}', expected one of {VALID_RESAMPLE_MODES}")
    _validate_roi_for_image(image, roi)
    total = image.width * image.height
    if len(mask_weights) != total:
        raise ValueError(
            f"mask_weights length {len(mask_weights)} does not match {image.width}x{image.height} ({total})"
        )
    if region_mask_weights is not None and len(region_mask_weights) != total:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match "
            f"{image.width}x{image.height} ({total})"
        )

    crop_rgba = _slice_rgba_crop(image, roi)
    local_mask = _slice_mask_crop(mask_weights, image.width, roi)
    if roi.crop_mask_weights is not None:
        if len(roi.crop_mask_weights) != roi.crop_w * roi.crop_h:
            raise ValueError("roi.crop_mask_weights length does not match roi.crop_w * roi.crop_h")
        local_mask = _intersect_mask_bytes(local_mask, roi.crop_mask_weights, use_numpy=use_numpy)
    if region_mask_weights is not None:
        local_region = _slice_mask_crop(region_mask_weights, image.width, roi)
        local_mask = _intersect_mask_bytes(local_mask, local_region, use_numpy=use_numpy)
    local_mask = _zero_where_alpha_zero(local_mask, crop_rgba.pixels, use_numpy=use_numpy)

    upscaled_rgba = _resample_rgba_image(
        crop_rgba,
        roi.upscaled_w,
        roi.upscaled_h,
        resample=resample,
        pil_module=pil_module,
        use_numpy=use_numpy,
    )
    upscaled_mask = _resample_mask_weights(
        local_mask,
        roi.crop_w,
        roi.crop_h,
        roi.upscaled_w,
        roi.upscaled_h,
        resample=resample,
        pil_module=pil_module,
        use_numpy=use_numpy,
    )
    return upscaled_rgba, upscaled_mask


# ---------------------------------------------------------------------------
# Inward-only seam feathering & crop-back compositing
# ---------------------------------------------------------------------------


def _compute_inward_feather_weights_numpy(
    eff_mask: bytes,
    base_crop_alpha: bytes,
    crop_w: int,
    crop_h: int,
    feather_px: int,
    *,
    border_outside_seeds: tuple[bytes | None, bytes | None, bytes | None, bytes | None] = (
        None,
        None,
        None,
        None,
    ),
) -> bytes:
    """Vectorized NumPy inward-only Chebyshev distance feathering (0 outside mask)."""
    assert _NP is not None
    eff = _NP.frombuffer(eff_mask, dtype=_NP.uint8).reshape(crop_h, crop_w)
    if feather_px <= 0:
        return eff.tobytes()

    alpha = _NP.frombuffer(base_crop_alpha, dtype=_NP.uint8).reshape(crop_h, crop_w)
    # Seed distance 0 at opaque outside-material pixels (seam against adjacent material/lasso)
    # Transparent background (alpha == 0) and canvas edges are NOT seeded so silhouettes &
    # canvas-edge bands retain full generated detail right up to the edge.
    front = (eff == 0) & (alpha > 0)

    # Optional 1-pixel exterior seed along interior crop borders (for min_pad_px == 0 edge case)
    top_s, bot_s, left_s, right_s = border_outside_seeds
    # Pad by 1 pixel so exterior border seeds dilate identically into the crop boundary
    pfront = _NP.zeros((crop_h + 2, crop_w + 2), dtype=_NP.bool_)
    pfront[1 : crop_h + 1, 1 : crop_w + 1] = front
    if top_s is not None:
        pfront[0, 1 : crop_w + 1] = _NP.frombuffer(top_s, dtype=_NP.uint8) > 0
    if bot_s is not None:
        pfront[crop_h + 1, 1 : crop_w + 1] = _NP.frombuffer(bot_s, dtype=_NP.uint8) > 0
    if left_s is not None:
        pfront[1 : crop_h + 1, 0] = _NP.frombuffer(left_s, dtype=_NP.uint8) > 0
    if right_s is not None:
        pfront[1 : crop_h + 1, crop_w + 1] = _NP.frombuffer(right_s, dtype=_NP.uint8) > 0

    if not _NP.any(pfront):
        # No adjacent opaque outside material (e.g. isolated object on transparent background)
        return eff.tobytes()

    ramp = _NP.full((crop_h, crop_w), 255, dtype=_NP.uint16)
    denom = feather_px + 1
    seen = pfront.copy()

    for step in range(1, feather_px + 1):
        # 8-connected (Chebyshev) 1-step dilation: horizontal then vertical
        h_dil = seen.copy()
        h_dil[:, 1:] |= seen[:, :-1]
        h_dil[:, :-1] |= seen[:, 1:]
        v_dil = h_dil.copy()
        v_dil[1:, :] |= h_dil[:-1, :]
        v_dil[:-1, :] |= h_dil[1:, :]

        ring = v_dil[1 : crop_h + 1, 1 : crop_w + 1] & (~seen[1 : crop_h + 1, 1 : crop_w + 1])
        wt = (step * 255 + (denom >> 1)) // denom
        ramp[ring] = wt
        seen = v_dil

    out = ((eff.astype(_NP.uint16) * ramp + 127) // 255).astype(_NP.uint8)
    out[eff == 0] = 0
    return out.tobytes()


def _compute_inward_feather_weights_stdlib(
    eff_mask: bytes,
    base_crop_alpha: bytes,
    crop_w: int,
    crop_h: int,
    feather_px: int,
    *,
    border_outside_seeds: tuple[bytes | None, bytes | None, bytes | None, bytes | None] = (
        None,
        None,
        None,
        None,
    ),
) -> bytes:
    """Bit-identical pure-stdlib inward-only Chebyshev feathering via C-level big-int shifts."""
    eff_bytes = _as_bytes(eff_mask)
    if feather_px <= 0:
        return eff_bytes

    n = crop_w * crop_h
    if n == 0:
        return b""

    pw = crop_w + 2
    ph = crop_h + 2
    pn = pw * ph

    # Build padded boolean byte grid (0x00 / 0xff) for exact 1-step 8-connected dilation
    pgrid = bytearray(pn)
    eff_nz = eff_bytes.translate(_NONZERO_TO_FF)
    alpha_nz = base_crop_alpha.translate(_NONZERO_TO_FF)

    # Seed inside: eff == 0 and alpha > 0
    all_ones_n = int.from_bytes(b"\xff" * n, "little")
    inside_seed = (
        (all_ones_n ^ int.from_bytes(eff_nz, "little")) & int.from_bytes(alpha_nz, "little")
    ).to_bytes(n, "little")

    for y in range(crop_h):
        src_off = y * crop_w
        dst_off = (y + 1) * pw + 1
        pgrid[dst_off : dst_off + crop_w] = inside_seed[src_off : src_off + crop_w]

    top_s, bot_s, left_s, right_s = border_outside_seeds
    if top_s is not None:
        pgrid[1 : 1 + crop_w] = top_s.translate(_NONZERO_TO_FF)
    if bot_s is not None:
        b_off = (crop_h + 1) * pw + 1
        pgrid[b_off : b_off + crop_w] = bot_s.translate(_NONZERO_TO_FF)
    if left_s is not None:
        l_nz = left_s.translate(_NONZERO_TO_FF)
        for y in range(crop_h):
            pgrid[(y + 1) * pw] = l_nz[y]
    if right_s is not None:
        r_nz = right_s.translate(_NONZERO_TO_FF)
        for y in range(crop_h):
            pgrid[(y + 1) * pw + crop_w + 1] = r_nz[y]

    seen_i = int.from_bytes(pgrid, "little")
    if seen_i == 0:
        return eff_bytes

    # Precompute column wrap-prevention masks for 1-byte-per-pixel big-int horizontal shifts
    # In little-endian byte order:
    # - pixel (x + 1) sits at bit offset +8 relative to pixel x, so moving x -> x+1 is `<< 8`
    #   and must zero out column x = 0 after shift (mask_not_col0).
    # - moving x -> x-1 is `>> 8` and must zero out column x = pw-1 after shift (mask_not_lastcol).
    row_not_col0 = b"\x00" + b"\xff" * (pw - 1)
    row_not_lastcol = b"\xff" * (pw - 1) + b"\x00"
    mask_not_col0 = int.from_bytes(row_not_col0 * ph, "little")
    mask_not_lastcol = int.from_bytes(row_not_lastcol * ph, "little")
    all_ones_pn = int.from_bytes(b"\xff" * pn, "little")
    row_bits = pw * 8

    ramp = bytearray([255] * n)
    denom = feather_px + 1

    for step in range(1, feather_px + 1):
        h_dil = seen_i | ((seen_i << 8) & mask_not_col0) | ((seen_i >> 8) & mask_not_lastcol)
        v_dil = h_dil | ((h_dil << row_bits) & all_ones_pn) | (h_dil >> row_bits)
        ring_i = v_dil & (all_ones_pn ^ seen_i)
        seen_i = v_dil

        if ring_i == 0:
            break
        ring_bytes = ring_i.to_bytes(pn, "little")
        wt = (step * 255 + (denom >> 1)) // denom
        for y in range(crop_h):
            p_row_start = (y + 1) * pw + 1
            r_row = ring_bytes[p_row_start : p_row_start + crop_w]
            if b"\xff" not in r_row:
                continue
            dst_row = y * crop_w
            pos = r_row.find(255, 0)
            while pos != -1:
                ramp[dst_row + pos] = wt
                pos = r_row.find(255, pos + 1)

    out = bytearray(n)
    pos = eff_nz.find(255, 0)
    while pos != -1:
        ev = eff_bytes[pos]
        rv = ramp[pos]
        out[pos] = ev if rv == 255 else (ev * rv + 127) // 255
        pos = eff_nz.find(255, pos + 1)
    return bytes(out)


def _extract_border_outside_seeds_from_pixels(
    px: bytes | bytearray | memoryview,
    w: int,
    h: int,
    roi: CropRoiPlan,
) -> tuple[bytes | None, bytes | None, bytes | None, bytes | None]:
    """Check 1-pixel exterior ring along interior crop edges (handles `min_pad_px == 0`).

    Any pixel strictly outside `roi.crop_bbox` lies outside this component's active ROI,
    so if it is opaque (`A > 0`), it forms a seam border against adjacent canvas pixels.
    Canvas borders (`crop_x0 == 0`, etc.) return `None` so canvas-edge bands retain full
    generated detail right up to the canvas edge.
    """
    mv = memoryview(px)
    top_s: bytes | None = None
    bot_s: bytes | None = None
    left_s: bytes | None = None
    right_s: bytes | None = None

    if roi.crop_y0 > 0:
        y = roi.crop_y0 - 1
        top_s = bytes(mv[(y * w + roi.crop_x0) * 4 + 3 : (y * w + roi.crop_x1) * 4 + 3 : 4]).translate(
            _NONZERO_TO_FF
        )
    if roi.crop_y1 < h:
        y = roi.crop_y1
        bot_s = bytes(mv[(y * w + roi.crop_x0) * 4 + 3 : (y * w + roi.crop_x1) * 4 + 3 : 4]).translate(
            _NONZERO_TO_FF
        )
    if roi.crop_x0 > 0:
        x = roi.crop_x0 - 1
        left_s = bytes(
            mv[(roi.crop_y0 * w + x) * 4 + 3 : (roi.crop_y1 * w + x) * 4 + 3 : w * 4]
        ).translate(_NONZERO_TO_FF)
    if roi.crop_x1 < w:
        x = roi.crop_x1
        right_s = bytes(
            mv[(roi.crop_y0 * w + x) * 4 + 3 : (roi.crop_y1 * w + x) * 4 + 3 : w * 4]
        ).translate(_NONZERO_TO_FF)

    return (top_s, bot_s, left_s, right_s)


def _extract_border_outside_seeds(
    base_image: RgbaImage,
    roi: CropRoiPlan,
) -> tuple[bytes | None, bytes | None, bytes | None, bytes | None]:
    return _extract_border_outside_seeds_from_pixels(
        base_image.pixels, base_image.width, base_image.height, roi
    )


def _compute_inward_feather_weights(
    eff_mask: bytes,
    base_crop_alpha: bytes,
    crop_w: int,
    crop_h: int,
    feather_px: int,
    *,
    border_outside_seeds: tuple[bytes | None, bytes | None, bytes | None, bytes | None] = (
        None,
        None,
        None,
        None,
    ),
    use_numpy: bool = True,
) -> bytes:
    if feather_px < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px}")
    if use_numpy and _NP is not None:
        return _compute_inward_feather_weights_numpy(
            eff_mask,
            base_crop_alpha,
            crop_w,
            crop_h,
            feather_px,
            border_outside_seeds=border_outside_seeds,
        )
    return _compute_inward_feather_weights_stdlib(
        eff_mask,
        base_crop_alpha,
        crop_w,
        crop_h,
        feather_px,
        border_outside_seeds=border_outside_seeds,
    )


def _composite_crop_into_buffer(
    src_pixels: bytes | bytearray | memoryview,
    out_canvas: bytearray,
    canvas_width: int,
    canvas_height: int,
    generated_crop_rgb: bytes | RgbaImage,
    roi: CropRoiPlan,
    *,
    feather_px: int = 3,
    region_mask_weights: bytes | None = None,
    mask_weights: bytes | None = None,
    generated_size: tuple[int, int] | None = None,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> None:
    """Downscale generated crop and composite strictly into `out_canvas` in-place."""
    # Step 1: Extract and downscale generated RGB back to exact (roi.crop_w, roi.crop_h)
    if isinstance(generated_crop_rgb, RgbaImage):
        src_w, src_h = generated_crop_rgb.width, generated_crop_rgb.height
        px = generated_crop_rgb.pixels
        if px[3::4] != b"\xff" * (src_w * src_h):
            # Preserve exact straight-alpha RGB along transparent borders without dark halo
            downscaled_rgba = _resample_rgba_image(
                generated_crop_rgb,
                roi.crop_w,
                roi.crop_h,
                resample=resample,
                pil_module=pil_module,
                use_numpy=use_numpy,
            )
            dpx = downscaled_rgba.pixels
            rgb_buf = bytearray(roi.crop_w * roi.crop_h * 3)
            rgb_buf[0::3] = dpx[0::4]
            rgb_buf[1::3] = dpx[1::4]
            rgb_buf[2::3] = dpx[2::4]
            downscaled_rgb = bytes(rgb_buf)
        else:
            rgb_buf = bytearray(src_w * src_h * 3)
            rgb_buf[0::3] = px[0::4]
            rgb_buf[1::3] = px[1::4]
            rgb_buf[2::3] = px[2::4]
            downscaled_rgb = _resample_rgb_bytes(
                bytes(rgb_buf),
                src_w,
                src_h,
                roi.crop_w,
                roi.crop_h,
                resample=resample,
                pil_module=pil_module,
                use_numpy=use_numpy,
            )
    else:
        gen_rgb_bytes = _as_bytes(generated_crop_rgb)
        if generated_size is not None:
            src_w, src_h = generated_size
            expected = src_w * src_h * 3
            if len(gen_rgb_bytes) != expected:
                raise ValueError(
                    f"generated_crop_rgb length {len(gen_rgb_bytes)} does not match "
                    f"generated_size {src_w}x{src_h} RGB ({expected})"
                )
        elif len(gen_rgb_bytes) == roi.upscaled_w * roi.upscaled_h * 3:
            src_w, src_h = roi.upscaled_w, roi.upscaled_h
        elif len(gen_rgb_bytes) == roi.crop_w * roi.crop_h * 3:
            src_w, src_h = roi.crop_w, roi.crop_h
        else:
            raise ValueError(
                f"generated_crop_rgb length {len(gen_rgb_bytes)} does not match ROI upscaled "
                f"{roi.upscaled_w}x{roi.upscaled_h} ({roi.upscaled_w * roi.upscaled_h * 3}) "
                f"or crop {roi.crop_w}x{roi.crop_h} ({roi.crop_w * roi.crop_h * 3})"
            )
        downscaled_rgb = _resample_rgb_bytes(
            gen_rgb_bytes,
            src_w,
            src_h,
            roi.crop_w,
            roi.crop_h,
            resample=resample,
            pil_module=pil_module,
            use_numpy=use_numpy,
        )

    # Step 2: Build strict local effective mask inside crop
    crop_w, crop_h = roi.crop_w, roi.crop_h
    crop_n = crop_w * crop_h
    base_crop = _slice_rgba_crop_from_pixels(src_pixels, canvas_width, canvas_height, roi)
    base_crop_alpha = base_crop.pixels[3::4]

    eff_mask: bytes | None = None
    if roi.crop_mask_weights is not None:
        if len(roi.crop_mask_weights) != crop_n:
            raise ValueError("roi.crop_mask_weights length does not match roi.crop_w * roi.crop_h")
        eff_mask = _as_bytes(roi.crop_mask_weights)
    if mask_weights is not None:
        sliced_m = _slice_mask_crop(mask_weights, canvas_width, roi)
        eff_mask = (
            sliced_m
            if eff_mask is None
            else _intersect_mask_bytes(eff_mask, sliced_m, use_numpy=use_numpy)
        )
    if eff_mask is None:
        eff_mask = b"\xff" * crop_n

    if region_mask_weights is not None:
        sliced_r = _slice_mask_crop(region_mask_weights, canvas_width, roi)
        eff_mask = _intersect_mask_bytes(eff_mask, sliced_r, use_numpy=use_numpy)

    # Strict zero on transparent background pixels (A == 0)
    eff_mask = _zero_where_alpha_zero(eff_mask, base_crop.pixels, use_numpy=use_numpy)

    if b"\x00" * crop_n == eff_mask:
        return

    # Step 3: Compute inward-only seam feather weights (strictly 0 where eff_mask == 0)
    border_seeds = _extract_border_outside_seeds_from_pixels(
        src_pixels, canvas_width, canvas_height, roi
    )
    blend_w = _compute_inward_feather_weights(
        eff_mask,
        base_crop_alpha,
        crop_w,
        crop_h,
        feather_px,
        border_outside_seeds=border_seeds,
        use_numpy=use_numpy,
    )

    # Step 4: Composite blended crop strictly inside [crop_x0:crop_x1, crop_y0:crop_y1]
    if use_numpy and _NP is not None:
        base_arr = _NP.frombuffer(base_crop.pixels, dtype=_NP.uint8).reshape(crop_h, crop_w, 4)
        gen_arr = _NP.frombuffer(downscaled_rgb, dtype=_NP.uint8).reshape(crop_h, crop_w, 3)
        bw = _NP.frombuffer(blend_w, dtype=_NP.uint8).reshape(crop_h, crop_w, 1).astype(_NP.uint16)
        inv = _NP.uint16(255) - bw
        blended_rgb = (
            (base_arr[:, :, :3].astype(_NP.uint16) * inv + gen_arr.astype(_NP.uint16) * bw + 127)
            // 255
        ).astype(_NP.uint8)
        comp_crop = base_arr.copy()
        active_m = (bw[:, :, 0] > 0) & (base_arr[:, :, 3] > 0)
        comp_crop[active_m, :3] = blended_rgb[active_m]
        # Straight alpha & transparent pixels remain byte-for-byte identical to base_arr
        crop_out_bytes = comp_crop.tobytes()
    else:
        crop_buf = bytearray(base_crop.pixels)
        bw_nz = blend_w.translate(_NONZERO_TO_FF)
        pos = bw_nz.find(255, 0)
        while pos != -1:
            rgba_off = pos * 4
            if crop_buf[rgba_off + 3] > 0:
                w = blend_w[pos]
                rgb_off = pos * 3
                if w == 255:
                    crop_buf[rgba_off] = downscaled_rgb[rgb_off]
                    crop_buf[rgba_off + 1] = downscaled_rgb[rgb_off + 1]
                    crop_buf[rgba_off + 2] = downscaled_rgb[rgb_off + 2]
                else:
                    inv = 255 - w
                    crop_buf[rgba_off] = (
                        crop_buf[rgba_off] * inv + downscaled_rgb[rgb_off] * w + 127
                    ) // 255
                    crop_buf[rgba_off + 1] = (
                        crop_buf[rgba_off + 1] * inv + downscaled_rgb[rgb_off + 1] * w + 127
                    ) // 255
                    crop_buf[rgba_off + 2] = (
                        crop_buf[rgba_off + 2] * inv + downscaled_rgb[rgb_off + 2] * w + 127
                    ) // 255
            pos = bw_nz.find(255, pos + 1)
        crop_out_bytes = bytes(crop_buf)

    # Paste crop back into out_canvas
    canvas_row_bytes = canvas_width * 4
    crop_row_bytes = crop_w * 4
    x0_bytes = roi.crop_x0 * 4
    crop_mv = memoryview(crop_out_bytes)
    for dy in range(crop_h):
        d_off = (roi.crop_y0 + dy) * canvas_row_bytes + x0_bytes
        s_off = dy * crop_row_bytes
        out_canvas[d_off : d_off + crop_row_bytes] = crop_mv[s_off : s_off + crop_row_bytes]


def composite_crop_back(
    base_image: RgbaImage,
    generated_crop_rgb: bytes | RgbaImage,
    roi: CropRoiPlan,
    *,
    feather_px: int = 3,
    region_mask_weights: bytes | None = None,
    mask_weights: bytes | None = None,
    generated_size: tuple[int, int] | None = None,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
) -> RgbaImage:
    """Downscale generated crop to exact `(roi.crop_w, roi.crop_h)` and composite onto `base_image`.

    Guarantees:
    - Never mutates `base_image` in place (returns a new `RgbaImage`).
    - Exact `(base_image.width, base_image.height)` output dimensions & zero coordinate shift.
    - 0 changed pixels outside the material mask (`roi.crop_mask_weights` / `mask_weights`).
    - 0 changed pixels outside `region_mask_weights` (when provided).
    - 0 changed transparent background pixels (`A == 0`).
    - Exact straight-alpha preservation across every pixel (opaque and semi-transparent).
    """
    if resample not in VALID_RESAMPLE_MODES:
        raise ValueError(f"Unsupported resample mode '{resample}', expected one of {VALID_RESAMPLE_MODES}")
    if feather_px < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px}")
    _validate_roi_for_image(base_image, roi)

    total_canvas = base_image.width * base_image.height
    if region_mask_weights is not None and len(region_mask_weights) != total_canvas:
        raise ValueError(
            f"region_mask_weights length {len(region_mask_weights)} does not match "
            f"{base_image.width}x{base_image.height} ({total_canvas})"
        )
    if mask_weights is not None and len(mask_weights) != total_canvas:
        raise ValueError(
            f"mask_weights length {len(mask_weights)} does not match "
            f"{base_image.width}x{base_image.height} ({total_canvas})"
        )

    out_canvas = bytearray(base_image.pixels)
    _composite_crop_into_buffer(
        base_image.pixels,
        out_canvas,
        base_image.width,
        base_image.height,
        generated_crop_rgb,
        roi,
        feather_px=feather_px,
        region_mask_weights=region_mask_weights,
        mask_weights=mask_weights,
        generated_size=generated_size,
        resample=resample,
        pil_module=pil_module,
        use_numpy=use_numpy,
    )
    return RgbaImage(
        width=base_image.width,
        height=base_image.height,
        pixels=bytes(out_canvas),
    )


# ---------------------------------------------------------------------------
# Reusable small-region detail refinement orchestrator
# ---------------------------------------------------------------------------


def _normalize_material(mat: Any, index: int) -> CropDetailMaterial:
    if isinstance(mat, CropDetailMaterial):
        return mat
    if isinstance(mat, dict):
        mat_id = str(mat.get("material_id") or mat.get("id") or f"mat_{index}")
        mask = mat["mask_weights"]
        return CropDetailMaterial(
            material_id=mat_id,
            mask_weights=_as_bytes(mask),
            prompt=str(mat.get("prompt") or mat.get("combined_prompt") or ""),
            name=str(mat.get("name") or mat_id),
            color=mat.get("color"),
            opacity=float(mat.get("opacity", 1.0)),
        )
    # Supports server.protocol.MaterialSpec & server.inference.regional.MaterialRegionPlan
    mat_id = str(getattr(mat, "material_id", None) or getattr(mat, "id", f"mat_{index}"))
    mask = getattr(mat, "mask_weights")
    prompt = str(
        getattr(mat, "combined_prompt", None)
        or getattr(mat, "material_prompt", None)
        or getattr(mat, "prompt", "")
    )
    name = str(getattr(mat, "material_name", None) or getattr(mat, "name", mat_id))
    color = getattr(mat, "color", None)
    opacity = float(getattr(mat, "opacity", 1.0))
    return CropDetailMaterial(
        material_id=mat_id,
        mask_weights=_as_bytes(mask),
        prompt=prompt,
        name=name,
        color=color,
        opacity=opacity,
    )


def _invoke_generate_crop_fn(
    generate_crop_fn: Callable[..., bytes | RgbaImage],
    crop_image: RgbaImage,
    crop_mask_weights: bytes,
    roi: CropRoiPlan,
    material: CropDetailMaterial,
) -> bytes | RgbaImage:
    """Invoke `generate_crop_fn` supporting both 3-arg and 4-arg callback signatures."""
    try:
        sig = inspect.signature(generate_crop_fn)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if has_varargs or len(positional) >= 4:
            return generate_crop_fn(crop_image, crop_mask_weights, roi, material)
        if len(positional) == 3:
            return generate_crop_fn(crop_image, crop_mask_weights, roi)
    except (TypeError, ValueError):
        pass
    return generate_crop_fn(crop_image, crop_mask_weights, roi, material)


def run_crop_detail_refinement(
    base_image: RgbaImage,
    materials: Sequence[Any],
    generate_crop_fn: Callable[..., bytes | RgbaImage],
    *,
    region_mask_weights: bytes | None = None,
    min_area_ratio: float = 0.0,
    max_area_ratio: float = 0.20,
    context_pad_ratio: float = 0.35,
    min_pad_px: int = 24,
    target_crop_size: int = 512,
    max_components: int = 4,
    feather_px: int = 3,
    max_short_side_px: int | None = None,
    min_upscale_factor: float = 1.10,
    resample: str = "auto",
    pil_module: Any | None = None,
    use_numpy: bool = True,
    cancel_event: threading.Event | None = None,
) -> CropDetailResult:
    """Run selective small-region crop-upscale-detail passes and composite onto `base_image`.

    Design guarantees:
    - Extracts every ROI crop from the immutable `base_image` so disjoint ROIs are
      order-independent and stroke additions outside an ROI's context pad cause 0 drift.
    - Composites each ROI strictly inside its component mask intersected with
      `region_mask_weights` and `base_image` alpha (`A > 0`).
    - Returns a brand-new `RgbaImage` + structured `CropDetailTelemetry`.
    """
    t_total_0 = time.perf_counter()
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before crop-detail refinement start")

    norm_materials = [_normalize_material(m, idx) for idx, m in enumerate(materials)]
    skipped_reasons: dict[str, str] = {}
    planned_work: list[tuple[CropDetailMaterial, CropRoiPlan]] = []

    if resample not in VALID_RESAMPLE_MODES:
        raise ValueError(f"Unsupported resample mode '{resample}', expected one of {VALID_RESAMPLE_MODES}")
    if feather_px < 0:
        raise ValueError(f"feather_px must be >= 0, got {feather_px}")

    t_plan_0 = time.perf_counter()
    alpha_nz_cache: bytes | None = None
    if norm_materials and not (use_numpy and _NP is not None):
        alpha_nz_cache = base_image.pixels[3::4].translate(_NONZERO_TO_FF)

    for mat in norm_materials:
        all_rois = plan_material_crop_rois(
            base_image.width,
            base_image.height,
            mat.mask_weights,
            region_mask_weights=region_mask_weights,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            context_pad_ratio=context_pad_ratio,
            min_pad_px=min_pad_px,
            target_crop_size=target_crop_size,
            max_components=max_components,
            material_id=mat.material_id,
            alpha_pixels=base_image.pixels,
            max_short_side_px=max_short_side_px,
            min_upscale_factor=min_upscale_factor,
            include_skipped=True,
            use_numpy=use_numpy,
            _alpha_nz_cache=alpha_nz_cache,
        )
        if not all_rois:
            skipped_reasons[mat.material_id] = "empty_mask"
            continue
        for roi in all_rois:
            if roi.qualifies:
                planned_work.append((mat, roi))
            else:
                key = f"{mat.material_id}#c{roi.component_index}"
                skipped_reasons[key] = roi.skip_reason or "skipped"
    plan_ms = (time.perf_counter() - t_plan_0) * 1000.0

    out_canvas = bytearray(base_image.pixels)

    extract_ms_total = 0.0
    generate_ms_total = 0.0
    composite_ms_total = 0.0
    scale_factors: list[float] = []
    processed_rois: list[CropRoiPlan] = []
    roi_records: list[dict[str, Any]] = []

    for mat, roi in planned_work:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(
                f"Cancelled during crop-detail refinement before {mat.material_id}#c{roi.component_index}"
            )

        t_ext_0 = time.perf_counter()
        crop_img, crop_mask = extract_upscaled_crop(
            base_image,
            mat.mask_weights,
            roi,
            region_mask_weights=region_mask_weights,
            resample=resample,
            pil_module=pil_module,
            use_numpy=use_numpy,
        )
        ext_ms = (time.perf_counter() - t_ext_0) * 1000.0
        extract_ms_total += ext_ms

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError(
                f"Cancelled during crop-detail refinement before generate {mat.material_id}#c{roi.component_index}"
            )

        t_gen_0 = time.perf_counter()
        gen_crop = _invoke_generate_crop_fn(generate_crop_fn, crop_img, crop_mask, roi, mat)
        gen_ms = (time.perf_counter() - t_gen_0) * 1000.0
        generate_ms_total += gen_ms

        t_comp_0 = time.perf_counter()
        _validate_roi_for_image(base_image, roi)
        _composite_crop_into_buffer(
            out_canvas,
            out_canvas,
            base_image.width,
            base_image.height,
            gen_crop,
            roi,
            feather_px=feather_px,
            region_mask_weights=region_mask_weights,
            mask_weights=mat.mask_weights,
            resample=resample,
            pil_module=pil_module,
            use_numpy=use_numpy,
        )
        comp_ms = (time.perf_counter() - t_comp_0) * 1000.0
        composite_ms_total += comp_ms

        scale_factors.append(roi.upscale_factor)
        processed_rois.append(roi)
        rec = roi.to_summary_dict()
        rec["extract_ms"] = round(ext_ms, 3)
        rec["generate_ms"] = round(gen_ms, 3)
        rec["composite_ms"] = round(comp_ms, 3)
        roi_records.append(rec)

    current_image = RgbaImage(
        width=base_image.width,
        height=base_image.height,
        pixels=bytes(out_canvas),
    )

    total_ms = (time.perf_counter() - t_total_0) * 1000.0
    telemetry = CropDetailTelemetry(
        rois_processed=len(processed_rois),
        rois_skipped=len(skipped_reasons),
        scale_factors=tuple(scale_factors),
        skipped_reasons=skipped_reasons,
        timing_ms=round(total_ms, 3),
        stage_timings_ms={
            "plan_ms": round(plan_ms, 3),
            "extract_ms": round(extract_ms_total, 3),
            "generate_ms": round(generate_ms_total, 3),
            "composite_ms": round(composite_ms_total, 3),
            "total_ms": round(total_ms, 3),
        },
        roi_records=tuple(roi_records),
    )
    return CropDetailResult(
        image=current_image,
        telemetry=telemetry,
        rois=tuple(processed_rois),
    )
