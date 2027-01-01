"""Per-material reference image validation, regional priority resolution, and IP-Adapter isolation.

Core modular foundation for Issue #79 (parent #72):
- Validates optional per-material reference image payloads (`{ image_png_base64, mode, weight }`)
  as strict raw Base64 8-bit RGBA PNGs with `mode in ("style", "texture", "pattern")` and
  `0.0 <= weight <= 1.0`.
- Resolves per-region reference conditioning strictly by `material.id`:
  - Per-material reference takes priority inside its masked region over the global style reference.
  - Clearing a material's reference falls back cleanly to the global style reference or none.
  - Unassigned pixels only ever receive the global style reference (never a per-material image).
  - When `server_supports_reference=False`, returns `source="none"` with structured warnings and
    NEVER leaks or promotes any per-material reference image globally.
- Produces clean `applied_settings` audit dicts containing only `{ source, weight, mode }` with
  zero raw Base64 image data in telemetry or error details.
- Enforces `try/finally` IP-Adapter state isolation across per-material passes via
  `prepare_material_reference_isolation_guard(...)` so reference images never bleed into
  adjacent materials or subsequent requests (even after exceptions, cancellation, or CUDA OOM).
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import hashlib
import inspect
from itertools import compress
import math
import sys
import threading
import time
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence
import weakref

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.base import composite_rgba_over_rgb
from server.png_codec import Base64DecodeError, PngDecodeError, RgbaImage
from server.protocol import ApiError, ReferenceImageSpec

VALID_MATERIAL_REFERENCE_MODES: tuple[str, ...] = ("style", "texture", "pattern")
_VALID_MODES_SET = frozenset(VALID_MATERIAL_REFERENCE_MODES)
DEFAULT_MATERIAL_REFERENCE_MODE = "texture"
DEFAULT_MATERIAL_REFERENCE_WEIGHT = 0.6
ALLOWED_MATERIAL_REFERENCE_KEYS = frozenset({"image_png_base64", "mode", "weight"})

DEFAULT_IP_ADAPTER_REPO = "h94/IP-Adapter"
DEFAULT_IP_ADAPTER_SUBFOLDER = "sdxl_models"
DEFAULT_IP_ADAPTER_WEIGHT = "ip-adapter_sdxl.bin"

DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES = 16
DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES = 64 * 1024 * 1024  # 64 MiB strict cap

IpAdapterEmbedCacheKey = tuple[str, str, bool, int, str, str]

ReferenceSource = Literal["material", "global", "none"]
_VALID_SOURCES = frozenset({"material", "global", "none"})


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _compute_average_opaque_rgb_numpy(image: RgbaImage) -> tuple[int, int, int]:
    assert _NP is not None
    arr = _NP.frombuffer(image.pixels, dtype=_NP.uint8).reshape(-1, 4)
    opaque = arr[:, 3] > 0
    count = int(_NP.count_nonzero(opaque))
    if count == 0:
        return (128, 128, 128)
    if count == arr.shape[0]:
        sums = arr[:, :3].sum(axis=0, dtype=_NP.int64)
    else:
        sums = arr[opaque, :3].sum(axis=0, dtype=_NP.int64)
    return (int(sums[0]) // count, int(sums[1]) // count, int(sums[2]) // count)


def _compute_average_opaque_rgb_stdlib(image: RgbaImage) -> tuple[int, int, int]:
    pixels = image.pixels
    alpha = pixels[3::4]
    total_pixels = len(alpha)
    zero_count = alpha.count(0)
    count = total_pixels - zero_count
    if count == 0:
        return (128, 128, 128)
    if zero_count == 0:
        return (
            sum(pixels[0::4]) // count,
            sum(pixels[1::4]) // count,
            sum(pixels[2::4]) // count,
        )
    r_sum = sum(compress(pixels[0::4], alpha))
    g_sum = sum(compress(pixels[1::4], alpha))
    b_sum = sum(compress(pixels[2::4], alpha))
    return (r_sum // count, g_sum // count, b_sum // count)


def compute_average_opaque_rgb(image: RgbaImage) -> tuple[int, int, int]:
    """Compute exact mean RGB over pixels with alpha > 0 (bit-for-bit NumPy/stdlib parity)."""
    if _NP is not None:
        return _compute_average_opaque_rgb_numpy(image)
    return _compute_average_opaque_rgb_stdlib(image)


@dataclass(frozen=True)
class MaterialReferenceSpec:
    """Validated per-material (or global) reference image conditioning specification."""

    image: RgbaImage
    mode: str = DEFAULT_MATERIAL_REFERENCE_MODE
    weight: float = DEFAULT_MATERIAL_REFERENCE_WEIGHT

    def __post_init__(self) -> None:
        if not isinstance(self.image, RgbaImage):
            raise TypeError(
                f"MaterialReferenceSpec.image must be an RgbaImage, got {type(self.image).__name__}"
            )
        if not isinstance(self.mode, str) or self.mode not in _VALID_MODES_SET:
            raise ValueError(
                f"Unsupported material reference mode {self.mode!r}; "
                f"expected one of {VALID_MATERIAL_REFERENCE_MODES}"
            )
        if not _is_finite_number(self.weight):
            raise ValueError(f"MaterialReferenceSpec.weight must be a finite number, got {self.weight!r}")
        weight_f = float(self.weight)
        if not (0.0 <= weight_f <= 1.0):
            raise ValueError(f"MaterialReferenceSpec.weight must be within [0.0, 1.0], got {weight_f}")
        object.__setattr__(self, "weight", weight_f)

    @classmethod
    def from_reference_image_spec(
        cls,
        ref: "MaterialReferenceSpec | ReferenceImageSpec",
    ) -> "MaterialReferenceSpec":
        if isinstance(ref, cls):
            return ref
        if isinstance(ref, ReferenceImageSpec):
            return cls(image=ref.image, mode=ref.mode, weight=float(ref.weight))
        raise TypeError(
            f"Expected MaterialReferenceSpec or ReferenceImageSpec, got {type(ref).__name__}"
        )

    def image_digest(self) -> str:
        """Return a short deterministic SHA-256 digest of decoded image dimensions + pixels."""
        return _get_cached_image_digest(self.image, None)[:16]

    def to_audit_dict(self) -> dict[str, Any]:
        """Return a telemetry-safe summary with strictly zero Base64 image data."""
        return {
            "mode": self.mode,
            "weight": self.weight,
            "width": self.image.width,
            "height": self.image.height,
            "digest": self.image_digest(),
        }


def validate_material_reference_payload(
    raw_ref: Any,
    material_id: str,
    max_width: int = 2048,
    max_height: int = 2048,
    *,
    min_width: int = 1,
    min_height: int = 1,
    require_rgba_8bit: bool = True,
    allowed_modes: Sequence[str] | frozenset[str] = VALID_MATERIAL_REFERENCE_MODES,
    default_mode: str = DEFAULT_MATERIAL_REFERENCE_MODE,
    default_weight: float = DEFAULT_MATERIAL_REFERENCE_WEIGHT,
    request_id: str | None = None,
) -> MaterialReferenceSpec | None:
    """Strictly validate an optional per-material reference image JSON payload.

    Returns `None` when `raw_ref is None` (cleared / unset).
    Raises `ApiError` on invalid types, unknown fields, non-raw Base64 (e.g. `data:` URI),
    malformed or non-8-bit-RGBA PNGs, out-of-bounds dimensions, unsupported modes, or
    weights outside `[0.0, 1.0]`. Never echoes raw Base64 strings in error details.
    """
    if not isinstance(material_id, str) or not material_id.strip():
        raise ApiError(
            400,
            "INVALID_FIELD_VALUE",
            "material_id must be a non-empty string",
            details={"field": "material_id"},
            request_id=request_id,
        )
    if max_width < min_width or max_height < min_height or min_width <= 0 or min_height <= 0:
        raise ValueError(
            f"Invalid reference dimension bounds: min=({min_width}x{min_height}), "
            f"max=({max_width}x{max_height})"
        )

    if raw_ref is None:
        return None

    field_prefix = f"materials[{material_id}].reference_image"
    if not isinstance(raw_ref, dict):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            f"Field '{field_prefix}' must be an object or null",
            details={"field": field_prefix, "material_id": material_id},
            request_id=request_id,
        )

    unknown_keys = sorted(set(raw_ref.keys()) - ALLOWED_MATERIAL_REFERENCE_KEYS)
    if unknown_keys:
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Unknown field(s) in '{field_prefix}': {', '.join(unknown_keys)}",
            details={
                "field": field_prefix,
                "material_id": material_id,
                "unknown_fields": unknown_keys,
            },
            request_id=request_id,
        )

    if "image_png_base64" not in raw_ref or raw_ref["image_png_base64"] is None:
        raise ApiError(
            400,
            "MISSING_FIELD",
            f"Missing required field '{field_prefix}.image_png_base64'",
            details={"field": f"{field_prefix}.image_png_base64", "material_id": material_id},
            request_id=request_id,
        )

    raw_b64 = raw_ref["image_png_base64"]
    if not isinstance(raw_b64, str):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            f"Field '{field_prefix}.image_png_base64' must be a raw Base64 PNG string",
            details={
                "field": f"{field_prefix}.image_png_base64",
                "material_id": material_id,
                "expected": "string",
            },
            request_id=request_id,
        )

    # Decode slightly above max bounds so oversized images raise 422 UNSUPPORTED_RESOLUTION.
    decode_pixel_cap = max(max_width * max_height * 4, 4096 * 4096)
    try:
        ref_img = RgbaImage.from_base64(raw_b64, max_pixels=decode_pixel_cap)
    except Base64DecodeError as exc:
        raise ApiError(
            400,
            "INVALID_BASE64",
            f"Field '{field_prefix}.image_png_base64' is not valid raw Base64 PNG data: {exc}",
            details={"field": f"{field_prefix}.image_png_base64", "material_id": material_id},
            request_id=request_id,
        ) from exc
    except PngDecodeError as exc:
        raise ApiError(
            400,
            "INVALID_PNG",
            f"Field '{field_prefix}.image_png_base64' is not a valid PNG image: {exc}",
            details={"field": f"{field_prefix}.image_png_base64", "material_id": material_id},
            request_id=request_id,
        ) from exc

    if require_rgba_8bit and (ref_img.source_color_type != 6 or ref_img.source_bit_depth != 8):
        raise ApiError(
            400,
            "INVALID_PNG",
            (
                f"Field '{field_prefix}.image_png_base64' must be an 8-bit RGBA PNG "
                f"(got color_type={ref_img.source_color_type}, bit_depth={ref_img.source_bit_depth})"
            ),
            details={
                "field": f"{field_prefix}.image_png_base64",
                "material_id": material_id,
                "color_type": ref_img.source_color_type,
                "bit_depth": ref_img.source_bit_depth,
                "expected_color_type": 6,
                "expected_bit_depth": 8,
            },
            request_id=request_id,
        )

    if not (min_width <= ref_img.width <= max_width and min_height <= ref_img.height <= max_height):
        raise ApiError(
            422,
            "UNSUPPORTED_RESOLUTION",
            (
                f"Field '{field_prefix}.image_png_base64' dimensions "
                f"({ref_img.width}x{ref_img.height}) are outside supported bounds "
                f"({min_width}x{min_height}..{max_width}x{max_height})"
            ),
            details={
                "field": f"{field_prefix}.image_png_base64",
                "material_id": material_id,
                "width": ref_img.width,
                "height": ref_img.height,
                "min_width": min_width,
                "min_height": min_height,
                "max_width": max_width,
                "max_height": max_height,
            },
            request_id=request_id,
        )

    mode_allow_set = frozenset(allowed_modes) & _VALID_MODES_SET
    if not mode_allow_set:
        mode_allow_set = _VALID_MODES_SET

    raw_mode = raw_ref["mode"] if "mode" in raw_ref else default_mode
    if not isinstance(raw_mode, str) or raw_mode not in mode_allow_set:
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Unsupported '{field_prefix}.mode' value {raw_mode!r}",
            details={
                "field": f"{field_prefix}.mode",
                "material_id": material_id,
                "value": raw_mode if isinstance(raw_mode, str) else type(raw_mode).__name__,
                "supported_modes": sorted(mode_allow_set),
            },
            request_id=request_id,
        )

    raw_weight = raw_ref["weight"] if "weight" in raw_ref else default_weight
    if not _is_finite_number(raw_weight) or not (0.0 <= float(raw_weight) <= 1.0):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Field '{field_prefix}.weight' must be a finite number between 0.0 and 1.0",
            details={
                "field": f"{field_prefix}.weight",
                "material_id": material_id,
                "min": 0.0,
                "max": 1.0,
            },
            request_id=request_id,
        )

    return MaterialReferenceSpec(
        image=ref_img.normalize_transparent(),
        mode=raw_mode,
        weight=float(raw_weight),
    )


@dataclass(frozen=True)
class ResolvedRegionReference:
    """Resolved reference conditioning decision for one spatial region."""

    region_id: str
    source: ReferenceSource
    reference: MaterialReferenceSpec | None
    warning: str | None = None

    def __post_init__(self) -> None:
        if self.source not in _VALID_SOURCES:
            raise ValueError(f"Invalid reference source {self.source!r}")
        if self.source == "none" and self.reference is not None:
            raise ValueError("ResolvedRegionReference with source='none' must have reference=None")
        if self.source != "none" and self.reference is None:
            raise ValueError(
                f"ResolvedRegionReference with source={self.source!r} must include a reference"
            )

    def to_audit_entry(self) -> dict[str, Any]:
        """Telemetry-safe `{ source, weight, mode }` audit entry (zero Base64)."""
        return {
            "source": self.source,
            "weight": self.reference.weight if self.reference is not None else None,
            "mode": self.reference.mode if self.reference is not None else None,
        }


@dataclass(frozen=True)
class RegionalReferenceResolution:
    """Full per-region reference resolution plan, unassigned policy, and sanitized telemetry."""

    regions: dict[str, ResolvedRegionReference]
    unassigned: ResolvedRegionReference
    applied_settings: dict[str, dict[str, Any]]
    warnings: tuple[str, ...]
    server_supports_reference: bool
    global_reference: MaterialReferenceSpec | None

    @property
    def any_reference_applied(self) -> bool:
        return (
            self.unassigned.reference is not None
            or any(entry.reference is not None for entry in self.regions.values())
        )

    @property
    def has_per_material_overrides(self) -> bool:
        return any(entry.source == "material" for entry in self.regions.values())

    def get(self, region_id: str) -> ResolvedRegionReference:
        if region_id in self.regions:
            return self.regions[region_id]
        if region_id == "unassigned":
            return self.unassigned
        raise KeyError(f"Region '{region_id}' was not included in RegionalReferenceResolution")

    def to_applied_settings_summary(self) -> dict[str, Any]:
        """Return a complete telemetry-safe audit block for `applied_settings` (zero Base64)."""
        per_material_count = sum(1 for r in self.regions.values() if r.source == "material")
        return {
            "reference_image_supported": self.server_supports_reference,
            "reference_image_applied": self.any_reference_applied,
            "global_reference_applied": self.global_reference is not None,
            "per_material_reference_count": per_material_count,
            "material_references_applied": {
                rid: dict(entry) for rid, entry in self.applied_settings.items()
            },
            "unassigned_reference": self.unassigned.to_audit_entry(),
        }


def resolve_regional_references(
    material_refs_by_id: Mapping[str, MaterialReferenceSpec | ReferenceImageSpec | None] | None,
    global_ref: MaterialReferenceSpec | ReferenceImageSpec | None,
    region_ids: Sequence[str],
    *,
    server_supports_reference: bool = True,
) -> RegionalReferenceResolution:
    """Resolve effective reference conditioning for each material region ID and unassigned area.

    Guarantees:
    - Strictly keyed by `material.id` (never by color or material name).
    - Priority: per-material reference overrides global style reference inside its region;
      clearing a material's reference (`None` / absent) reverts cleanly to `global_ref` or `none`.
    - Unassigned regions receive ONLY `global_ref` (never a per-material reference).
    - Unsupported-server guard: when `server_supports_reference=False`, every region and
      unassigned area resolves to `source="none"` with structured warnings, and NO per-material
      reference is ever promoted to `global_reference`.
    - `applied_settings` maps `material_id -> { source, weight, mode }` with zero Base64 data.
    """
    mat_map = material_refs_by_id or {}
    norm_global: MaterialReferenceSpec | None = (
        MaterialReferenceSpec.from_reference_image_spec(global_ref)
        if global_ref is not None
        else None
    )

    ordered_ids: list[str] = []
    seen_ids: set[str] = set()
    for rid in region_ids:
        if rid not in seen_ids:
            seen_ids.add(rid)
            ordered_ids.append(rid)

    resolved_regions: dict[str, ResolvedRegionReference] = {}
    applied_settings: dict[str, dict[str, Any]] = {}
    warnings_list: list[str] = []

    def _add_warning(msg: str | None) -> None:
        if msg and msg not in warnings_list:
            warnings_list.append(msg)

    for rid in ordered_ids:
        raw_mat_ref = None if rid == "unassigned" else mat_map.get(rid)
        norm_mat_ref = (
            MaterialReferenceSpec.from_reference_image_spec(raw_mat_ref)
            if raw_mat_ref is not None
            else None
        )

        if not server_supports_reference:
            warning: str | None = None
            if norm_mat_ref is not None:
                warning = (
                    f"Per-material reference image for '{rid}' cannot be applied because the "
                    "connected server does not support reference images; omitted without global fallback."
                )
            elif norm_global is not None:
                warning = (
                    f"Global reference image cannot be applied to region '{rid}' because the "
                    "connected server does not support reference images."
                )
            entry = ResolvedRegionReference(
                region_id=rid,
                source="none",
                reference=None,
                warning=warning,
            )
            _add_warning(warning)
        elif norm_mat_ref is not None:
            entry = ResolvedRegionReference(
                region_id=rid,
                source="material",
                reference=norm_mat_ref,
                warning=None,
            )
        elif norm_global is not None:
            entry = ResolvedRegionReference(
                region_id=rid,
                source="global",
                reference=norm_global,
                warning=None,
            )
        else:
            entry = ResolvedRegionReference(
                region_id=rid,
                source="none",
                reference=None,
                warning=None,
            )

        resolved_regions[rid] = entry
        applied_settings[rid] = entry.to_audit_entry()

    # If the server does not support reference images and additional material refs exist
    # outside `region_ids`, still surface a warning without leaking them globally.
    if not server_supports_reference:
        extra_mat_ids = sorted(
            mid for mid, mref in mat_map.items() if mref is not None and mid not in seen_ids
        )
        for mid in extra_mat_ids:
            _add_warning(
                f"Per-material reference image for '{mid}' cannot be applied because the "
                "connected server does not support reference images; omitted without global fallback."
            )

    # Unassigned pixels may ONLY inherit the global style reference (never any material ref).
    if not server_supports_reference:
        unassigned_warning: str | None = None
        if norm_global is not None:
            unassigned_warning = (
                "Global reference image cannot be applied because the connected server "
                "does not support reference images."
            )
            _add_warning(unassigned_warning)
        unassigned = ResolvedRegionReference(
            region_id="unassigned",
            source="none",
            reference=None,
            warning=unassigned_warning,
        )
        effective_global = None
    elif norm_global is not None:
        unassigned = ResolvedRegionReference(
            region_id="unassigned",
            source="global",
            reference=norm_global,
            warning=None,
        )
        effective_global = norm_global
    else:
        unassigned = ResolvedRegionReference(
            region_id="unassigned",
            source="none",
            reference=None,
            warning=None,
        )
        effective_global = None

    return RegionalReferenceResolution(
        regions=resolved_regions,
        unassigned=unassigned,
        applied_settings=applied_settings,
        warnings=tuple(warnings_list),
        server_supports_reference=bool(server_supports_reference),
        global_reference=effective_global,
    )


def build_ip_adapter_scale(
    reference: MaterialReferenceSpec,
    *,
    method: str = "instantstyle",
) -> float | dict[str, Any]:
    """Compute the Diffusers IP-Adapter scale structure for a material or global reference.

    - `instantstyle` + `style`: style-only block (`up.block_0[1]`) to avoid subject leakage.
    - `instantstyle` + `texture`: style block + light local texture block (`down.block_2[1]`).
    - `instantstyle` + `pattern`, or plain `ip_adapter`: scalar weight across cross-attention
      blocks so repeating motifs (e.g. floral lace embroidery) transfer cleanly inside the mask.
    """
    w = float(reference.weight)
    if method == "instantstyle":
        if reference.mode == "style":
            return {"up": {"block_0": [0.0, w, 0.0]}}
        if reference.mode == "texture":
            return {
                "down": {"block_2": [0.0, round(w * 0.35, 6)]},
                "up": {"block_0": [0.0, w, 0.0]},
            }
        # "pattern" uses full scalar scale so motif structure transfers within the masked region
        return w
    return w


def _canonical_dtype_key(dtype: Any) -> str:
    """Normalize string or torch.dtype representations to a canonical cache key token."""
    if dtype is None:
        return "default"
    raw = str(dtype).strip().lower()
    if raw in ("bf16", "bfloat16", "torch.bfloat16"):
        return "bf16"
    if raw in ("fp16", "float16", "half", "torch.float16"):
        return "fp16"
    if raw in ("fp32", "float32", "float", "torch.float32"):
        return "fp32"
    return raw


def _canonical_device_key(device: Any) -> str:
    if device is None:
        return "cpu"
    return str(device).strip().lower()


_IMAGE_DIGEST_CACHE_LOCK = threading.Lock()
_IMAGE_DIGEST_CACHE: dict[
    int,
    tuple[weakref.ref[RgbaImage], bytes, dict[tuple[int, int, int] | None, str]],
] = {}


def _evict_digest_cache_entry(obj_id: int, dead_ref: weakref.ref[RgbaImage]) -> None:
    with _IMAGE_DIGEST_CACHE_LOCK:
        entry = _IMAGE_DIGEST_CACHE.get(obj_id)
        if entry is not None and entry[0] is dead_ref:
            _IMAGE_DIGEST_CACHE.pop(obj_id, None)


def _get_cached_image_digest(
    image: RgbaImage,
    background_rgb: tuple[int, int, int] | None,
) -> str:
    obj_id = id(image)
    pixels = image.pixels
    with _IMAGE_DIGEST_CACHE_LOCK:
        entry = _IMAGE_DIGEST_CACHE.get(obj_id)
        if entry is not None and entry[0]() is image and entry[1] is pixels:
            cached = entry[2].get(background_rgb)
            if cached is not None:
                return cached

    hasher = hashlib.sha256()
    if background_rgb is None:
        hasher.update(f"{image.width}x{image.height}:".encode("ascii"))
    else:
        hasher.update(
            f"{image.width}x{image.height}:{background_rgb[0]},{background_rgb[1]},{background_rgb[2]}:".encode(
                "ascii"
            )
        )
    hasher.update(pixels)
    digest = hasher.hexdigest()

    with _IMAGE_DIGEST_CACHE_LOCK:
        entry = _IMAGE_DIGEST_CACHE.get(obj_id)
        if entry is not None and entry[0]() is image and entry[1] is pixels:
            entry[2][background_rgb] = digest
        else:
            ref = weakref.ref(image, lambda dead, oid=obj_id: _evict_digest_cache_entry(oid, dead))
            _IMAGE_DIGEST_CACHE[obj_id] = (ref, pixels, {background_rgb: digest})
    return digest


def _compute_reference_image_sha256(
    image: RgbaImage,
    background_rgb: tuple[int, int, int],
) -> str:
    """Return full 64-char SHA-256 hex digest of reference image dimensions, backdrop, and pixels."""
    return _get_cached_image_digest(image, background_rgb)


def _estimate_embeds_bytes(obj: Any, *, _seen: set[int] | None = None) -> int:
    """Estimate memory footprint in bytes for cached `ip_adapter_image_embeds` tensors/containers."""
    if obj is None:
        return 0
    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        return 0
    _seen.add(obj_id)

    elem_size_fn = getattr(obj, "element_size", None)
    nelement_fn = getattr(obj, "nelement", None)
    if callable(elem_size_fn) and callable(nelement_fn):
        try:
            return max(0, int(elem_size_fn()) * int(nelement_fn()))
        except Exception:
            pass

    nbytes = getattr(obj, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
        return nbytes

    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)

    if isinstance(obj, (list, tuple, set, frozenset)):
        return sum(_estimate_embeds_bytes(item, _seen=_seen) for item in obj)

    if isinstance(obj, Mapping):
        return sum(_estimate_embeds_bytes(val, _seen=_seen) for val in obj.values())

    return max(1, int(sys.getsizeof(obj)))


def _shallow_copy_embeds(embeds: Any) -> Any:
    """Return a shallow list copy so Diffusers pipelines cannot mutate cached container lists."""
    if isinstance(embeds, list):
        return list(embeds)
    return embeds


def _callable_accepts_explicit_param(fn: Any, param_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return param_name in sig.parameters


def _pipe_accepts_kwarg(pipe: Any, kwarg_name: str) -> bool:
    call_fn = getattr(pipe, "__call__", None)
    if not callable(call_fn):
        return False
    try:
        sig = inspect.signature(call_fn)
    except (TypeError, ValueError):
        return True
    return kwarg_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _pipe_supports_resident_unet_swap(pipe: Any) -> bool:
    """Return True when `pipe` exposes UNet attention processor swap hooks for O(1) attach/detach."""
    if pipe is None:
        return False
    if not (hasattr(pipe, "load_ip_adapter") and callable(pipe.load_ip_adapter)):
        return False
    unet = getattr(pipe, "unet", None)
    if unet is None or not hasattr(unet, "attn_processors"):
        return False
    if not (hasattr(unet, "set_attn_processor") and callable(unet.set_attn_processor)):
        return False
    try:
        procs = unet.attn_processors
    except Exception:
        return False
    return isinstance(procs, Mapping) and len(procs) > 0


def _pipe_supports_embed_cache(pipe: Any) -> bool:
    """Return True when `pipe` supports pre-encoding and accepting `ip_adapter_image_embeds`."""
    if pipe is None:
        return False
    prep_fn = getattr(pipe, "prepare_ip_adapter_image_embeds", None)
    if not callable(prep_fn):
        return False
    return _pipe_accepts_kwarg(pipe, "ip_adapter_image_embeds")


def _get_instance_dict(obj: Any) -> Mapping[str, Any] | None:
    try:
        raw_dict = object.__getattribute__(obj, "__dict__")
    except Exception:
        return None
    return raw_dict if isinstance(raw_dict, Mapping) else None


def _get_unet_internal_dict(
    unet: Any, raw_unet_dict: Mapping[str, Any] | None = None
) -> Any:
    if raw_unet_dict is not None:
        if "_internal_dict" in raw_unet_dict:
            return raw_unet_dict["_internal_dict"]
        if hasattr(type(unet), "_internal_dict"):
            return getattr(unet, "_internal_dict", None)
        return None
    return getattr(unet, "_internal_dict", None)


def _get_encoder_hid_dim_type(unet: Any) -> Any:
    cfg = getattr(unet, "config", None)
    if cfg is not None:
        attr_val = getattr(cfg, "encoder_hid_dim_type", None)
        if attr_val is not None:
            return attr_val
        cfg_dict = _get_instance_dict(cfg)
        if cfg_dict is not None:
            dict_attr_val = cfg_dict.get("encoder_hid_dim_type")
            if dict_attr_val is not None:
                return dict_attr_val
        if isinstance(cfg, Mapping):
            map_val = cfg.get("encoder_hid_dim_type")
            if map_val is not None:
                return map_val
    raw_unet_dict = _get_instance_dict(unet)
    internal_dict = _get_unet_internal_dict(unet, raw_unet_dict)
    if internal_dict is not None and internal_dict is not cfg:
        attr_val = getattr(internal_dict, "encoder_hid_dim_type", None)
        if attr_val is not None:
            return attr_val
        raw_internal_dict = _get_instance_dict(internal_dict)
        if raw_internal_dict is not None:
            dict_attr_val = raw_internal_dict.get("encoder_hid_dim_type")
            if dict_attr_val is not None:
                return dict_attr_val
        if isinstance(internal_dict, Mapping):
            map_val = internal_dict.get("encoder_hid_dim_type")
            if map_val is not None:
                return map_val
    # Only read a direct UNet attribute when it is actually stored in `unet.__dict__`
    # or when `unet` has no config object at all; never invoke Diffusers
    # `ConfigMixin.__getattr__` (which emits a FutureWarning on direct config access).
    if raw_unet_dict is not None and "encoder_hid_dim_type" in raw_unet_dict:
        return raw_unet_dict["encoder_hid_dim_type"]
    if cfg is None and internal_dict is None:
        return getattr(unet, "encoder_hid_dim_type", None)
    return None


def _sync_config_obj_encoder_hid_dim_type(obj: Any, value: Any) -> None:
    if obj is None:
        return
    if isinstance(obj, dict):
        if "encoder_hid_dim_type" not in obj or obj.get("encoder_hid_dim_type") != value:
            try:
                obj["encoder_hid_dim_type"] = value
            except Exception:
                try:
                    dict.__setitem__(obj, "encoder_hid_dim_type", value)
                except Exception:
                    pass
    try:
        setattr(obj, "encoder_hid_dim_type", value)
    except Exception:
        try:
            if hasattr(obj, "__dict__"):
                object.__setattr__(obj, "encoder_hid_dim_type", value)
        except Exception:
            pass


def _set_encoder_hid_dim_type(unet: Any, value: Any) -> None:
    register_fn = getattr(unet, "register_to_config", None)
    if callable(register_fn):
        register_fn(encoder_hid_dim_type=value)

    # Re-fetch config after register_to_config because Diffusers replaces
    # unet._internal_dict / unet.config with a fresh FrozenDict instance.
    cfg = getattr(unet, "config", None)
    _sync_config_obj_encoder_hid_dim_type(cfg, value)

    raw_unet_dict = _get_instance_dict(unet)
    internal_dict = _get_unet_internal_dict(unet, raw_unet_dict)
    if internal_dict is not None and internal_dict is not cfg:
        _sync_config_obj_encoder_hid_dim_type(internal_dict, value)

    # Never call `hasattr(unet, "encoder_hid_dim_type")` when `unet.config` is present:
    # Diffusers `ConfigMixin.__getattr__` intercepts it and emits a FutureWarning.
    has_direct_attr = (
        raw_unet_dict is not None and "encoder_hid_dim_type" in raw_unet_dict
    )
    if has_direct_attr or (
        cfg is None
        and internal_dict is None
        and hasattr(unet, "encoder_hid_dim_type")
    ):
        try:
            setattr(unet, "encoder_hid_dim_type", value)
        except Exception:
            pass

    cfg_after = getattr(unet, "config", None)
    if cfg_after is not None:
        supports_attr = (
            hasattr(cfg_after, "__dict__")
            or hasattr(cfg_after, "encoder_hid_dim_type")
            or not isinstance(cfg_after, Mapping)
        )
        if supports_attr and getattr(cfg_after, "encoder_hid_dim_type", None) != value:
            raise RuntimeError(
                "Failed to update unet.config.encoder_hid_dim_type: "
                f"expected {value!r}, got {getattr(cfg_after, 'encoder_hid_dim_type', None)!r}"
            )
        if isinstance(cfg_after, Mapping) and _get_encoder_hid_dim_type(unet) != value:
            raise RuntimeError(
                "Failed to update unet.config['encoder_hid_dim_type']: "
                f"expected {value!r}, got {_get_encoder_hid_dim_type(unet)!r}"
            )


def _zero_detached_ip_processor_scales(
    base_procs: Mapping[str, Any] | None,
    ip_procs: Mapping[str, Any] | None,
) -> None:
    """Zero `.scale` on detached IP-Adapter processors in O(N) without Diffusers' recursive walk.

    Preserves `list[float]` length on Diffusers `IPAdapterAttnProcessor2_0` so subsequent
    `pipe.set_ip_adapter_scale(scale)` calls always see the expected adapter count.
    """
    if not ip_procs:
        return
    base_ids = {id(proc) for proc in base_procs.values()} if base_procs else set()
    seen_ids: set[int] = set()
    for proc in ip_procs.values():
        pid = id(proc)
        if pid in base_ids or pid in seen_ids:
            continue
        seen_ids.add(pid)
        raw_dict = _get_instance_dict(proc)
        if raw_dict is not None and "scale" in raw_dict:
            cur = raw_dict["scale"]
        elif hasattr(type(proc), "scale") or (
            raw_dict is None and hasattr(proc, "scale")
        ):
            cur = getattr(proc, "scale", None)
        else:
            continue
        try:
            if isinstance(cur, list):
                if all(
                    isinstance(item, (int, float)) and not isinstance(item, bool)
                    for item in cur
                ):
                    proc.scale = [0.0] * len(cur)
            elif isinstance(cur, tuple):
                if all(
                    isinstance(item, (int, float)) and not isinstance(item, bool)
                    for item in cur
                ):
                    proc.scale = tuple(0.0 for _ in cur)
            elif isinstance(cur, (int, float)) and not isinstance(cur, bool):
                proc.scale = 0.0
        except Exception:
            pass


def _devices_match(actual: Any, target: Any) -> bool:
    if target is None:
        return True
    if actual is None:
        return False
    a_str = _canonical_device_key(actual)
    t_str = _canonical_device_key(target)
    if a_str == t_str:
        return True
    if t_str == "cuda" and a_str == "cuda:0":
        return True
    if a_str == "cuda" and t_str == "cuda:0":
        return True
    return False


def _dtypes_match(actual: Any, target: Any) -> bool:
    if target is None:
        return True
    if actual is None:
        return False
    return _canonical_dtype_key(actual) == _canonical_dtype_key(target)


def _inspect_module_device_dtype(mod: Any) -> tuple[Any, Any]:
    actual_dev = getattr(mod, "device", None)
    actual_dt = getattr(mod, "dtype", None)
    if actual_dev is not None and actual_dt is not None:
        return actual_dev, actual_dt
    params_fn = getattr(mod, "parameters", None)
    if callable(params_fn):
        try:
            first_param = next(iter(params_fn()), None)
            if first_param is not None:
                if actual_dev is None:
                    actual_dev = getattr(first_param, "device", None)
                if actual_dt is None:
                    actual_dt = getattr(first_param, "dtype", None)
        except Exception:
            pass
    return actual_dev, actual_dt


def _ensure_module_on_device_dtype(
    mod: Any,
    *,
    device: Any | None,
    torch_dtype: Any | None,
) -> Any:
    """Move/cast a module to `(device, torch_dtype)` ONLY when it does not already match."""
    if mod is None or (device is None and torch_dtype is None):
        return mod
    to_fn = getattr(mod, "to", None)
    if not callable(to_fn):
        return mod
    actual_dev, actual_dt = _inspect_module_device_dtype(mod)
    if _devices_match(actual_dev, device) and _dtypes_match(actual_dt, torch_dtype):
        return mod

    to_kwargs: dict[str, Any] = {}
    if device is not None:
        to_kwargs["device"] = device
    if torch_dtype is not None:
        to_kwargs["dtype"] = torch_dtype
    try:
        moved = to_fn(**to_kwargs)
    except TypeError:
        if device is not None and torch_dtype is not None:
            try:
                moved = to_fn(device, torch_dtype)
            except TypeError:
                moved = to_fn(device)
        elif device is not None:
            moved = to_fn(device)
        else:
            moved = to_fn(torch_dtype)
    return moved if moved is not None else mod


def _maybe_cast_embeds(
    embeds: Any,
    *,
    device: Any | None,
    torch_dtype: Any | None,
) -> Any:
    if embeds is None or (device is None and torch_dtype is None):
        return embeds
    if isinstance(embeds, list):
        return [
            _ensure_module_on_device_dtype(item, device=device, torch_dtype=torch_dtype)
            for item in embeds
        ]
    if isinstance(embeds, tuple):
        return tuple(
            _ensure_module_on_device_dtype(item, device=device, torch_dtype=torch_dtype)
            for item in embeds
        )
    return _ensure_module_on_device_dtype(embeds, device=device, torch_dtype=torch_dtype)


@dataclass(frozen=True)
class _EmbedCacheEntry:
    embeds: Any
    size_bytes: int


@dataclass(frozen=True)
class _EmbedCacheStatsSnapshot:
    """Immutable counter snapshot for lock-free / microsecond-locked status reads."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    oversized_skips: int = 0
    clears: int = 0
    entries: int = 0
    bytes: int = 0
    max_entries: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES
    max_bytes: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES


class IpAdapterEmbedCache:
    """Thread-safe bounded-memory LRU cache for pre-encoded `ip_adapter_image_embeds`.

    Cache key:
        `(image_sha256, adapter_key, do_cfg, num_images_per_prompt, device, dtype)`
    Enforces BOTH `max_entries` and `max_bytes` caps strictly via LRU eviction.
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES,
        max_bytes: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES,
        torch_module: Any | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"IpAdapterEmbedCache max_entries must be >= 1, got {max_entries}")
        if max_bytes < 1:
            raise ValueError(f"IpAdapterEmbedCache max_bytes must be >= 1, got {max_bytes}")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._torch = torch_module
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._entries: OrderedDict[IpAdapterEmbedCacheKey, _EmbedCacheEntry] = OrderedDict()
        self._total_bytes: int = 0
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0
        self._oversized_skips: int = 0
        self._clears: int = 0
        self._stats_snapshot = _EmbedCacheStatsSnapshot(
            max_entries=self._max_entries,
            max_bytes=self._max_bytes,
        )

    def _publish_stats_snapshot_locked(self) -> None:
        snap = _EmbedCacheStatsSnapshot(
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            oversized_skips=self._oversized_skips,
            clears=self._clears,
            entries=len(self._entries),
            bytes=self._total_bytes,
            max_entries=self._max_entries,
            max_bytes=self._max_bytes,
        )
        with self._state_lock:
            self._stats_snapshot = snap

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def entry_count(self) -> int:
        with self._state_lock:
            return self._stats_snapshot.entries

    @property
    def total_bytes(self) -> int:
        with self._state_lock:
            return self._stats_snapshot.bytes

    def set_torch_module(self, torch_module: Any | None) -> None:
        with self._lock:
            if torch_module is not None:
                self._torch = torch_module

    def make_key(
        self,
        *,
        image_sha256: str,
        adapter_key: str,
        do_cfg: bool,
        num_images_per_prompt: int = 1,
        device: Any = "cuda",
        dtype: Any = "bf16",
    ) -> IpAdapterEmbedCacheKey:
        return (
            str(image_sha256),
            str(adapter_key),
            bool(do_cfg),
            int(num_images_per_prompt),
            _canonical_device_key(device),
            _canonical_dtype_key(dtype),
        )

    def _resolve_no_grad_context(self) -> Any:
        torch_mod = self._torch
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                return nullcontext()
        no_grad = getattr(torch_mod, "no_grad", None)
        if callable(no_grad):
            return no_grad()
        inf_mode = getattr(torch_mod, "inference_mode", None)
        if callable(inf_mode):
            return inf_mode()
        return nullcontext()

    def _resolve_device_arg(self, device: Any) -> Any:
        if not isinstance(device, str):
            return device
        torch_mod = self._torch
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                return device
        device_ctor = getattr(torch_mod, "device", None)
        if callable(device_ctor):
            try:
                return device_ctor(device)
            except Exception:
                return device
        return device

    @staticmethod
    def _invoke_prepare_embeds(
        prep_fn: Any,
        *,
        ip_adapter_image: Any,
        device_arg: Any,
        num_images_per_prompt: int,
        do_cfg: bool,
    ) -> Any:
        desired: dict[str, Any] = {
            "ip_adapter_image": ip_adapter_image,
            "ip_adapter_image_embeds": None,
            "device": device_arg,
            "num_images_per_prompt": num_images_per_prompt,
            "do_classifier_free_guidance": do_cfg,
        }
        try:
            sig = inspect.signature(prep_fn)
        except (TypeError, ValueError):
            return prep_fn(**desired)
        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw:
            return prep_fn(**desired)
        filtered = {k: v for k, v in desired.items() if k in sig.parameters}
        return prep_fn(**filtered)

    def get(self, key: IpAdapterEmbedCacheKey) -> Any | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            self._publish_stats_snapshot_locked()
            return _shallow_copy_embeds(entry.embeds)

    def put(self, key: IpAdapterEmbedCacheKey, embeds: Any) -> tuple[bool, int]:
        size_bytes = _estimate_embeds_bytes(embeds)
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes = max(0, self._total_bytes - existing.size_bytes)

            if size_bytes > self._max_bytes:
                self._oversized_skips += 1
                self._publish_stats_snapshot_locked()
                return False, size_bytes

            while self._entries and (
                len(self._entries) >= self._max_entries
                or (self._total_bytes + size_bytes) > self._max_bytes
            ):
                _, evicted = self._entries.popitem(last=False)
                self._total_bytes = max(0, self._total_bytes - evicted.size_bytes)
                self._evictions += 1

            self._entries[key] = _EmbedCacheEntry(embeds=embeds, size_bytes=size_bytes)
            self._entries.move_to_end(key)
            self._total_bytes += size_bytes
            self._publish_stats_snapshot_locked()
            return True, size_bytes

    def get_or_encode(
        self,
        pipe: Any,
        *,
        image_sha256: str,
        adapter_key: str,
        build_pil_image: Callable[[], Any],
        do_cfg: bool,
        num_images_per_prompt: int = 1,
        device: Any = "cuda",
        dtype: Any = "bf16",
        torch_dtype: Any | None = None,
    ) -> tuple[Any, bool, float]:
        """Look up pre-encoded embeds or compute & cache via `pipe.prepare_ip_adapter_image_embeds`."""
        key = self.make_key(
            image_sha256=image_sha256,
            adapter_key=adapter_key,
            do_cfg=do_cfg,
            num_images_per_prompt=num_images_per_prompt,
            device=device,
            dtype=dtype,
        )
        t0 = time.perf_counter()
        cached = self.get(key)
        if cached is not None:
            return cached, True, (time.perf_counter() - t0) * 1000.0

        prep_fn = getattr(pipe, "prepare_ip_adapter_image_embeds", None)
        if not callable(prep_fn):
            raise RuntimeError("Pipeline does not expose prepare_ip_adapter_image_embeds")

        pil_img = build_pil_image()
        device_arg = self._resolve_device_arg(device)
        with self._resolve_no_grad_context():
            embeds = self._invoke_prepare_embeds(
                prep_fn,
                ip_adapter_image=pil_img,
                device_arg=device_arg,
                num_images_per_prompt=num_images_per_prompt,
                do_cfg=bool(do_cfg),
            )
        if torch_dtype is not None:
            embeds = _maybe_cast_embeds(embeds, device=device_arg, torch_dtype=torch_dtype)

        with self._lock:
            self._misses += 1
            self._publish_stats_snapshot_locked()
        self.put(key, embeds)
        encode_ms = (time.perf_counter() - t0) * 1000.0
        return _shallow_copy_embeds(embeds), False, encode_ms

    def clear(self, *, reset_stats: bool = False) -> int:
        """Evict all cached image embeddings immediately and return count cleared."""
        with self._lock:
            removed = len(self._entries)
            self._entries.clear()
            self._total_bytes = 0
            self._clears += 1
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._evictions = 0
                self._oversized_skips = 0
            self._publish_stats_snapshot_locked()
            return removed

    def stats(self) -> dict[str, int]:
        with self._state_lock:
            snap = self._stats_snapshot
        return {
            "hits": snap.hits,
            "misses": snap.misses,
            "evictions": snap.evictions,
            "oversized_skips": snap.oversized_skips,
            "clears": snap.clears,
            "entries": snap.entries,
            "bytes": snap.bytes,
            "max_entries": snap.max_entries,
            "max_bytes": snap.max_bytes,
        }


@dataclass(frozen=True)
class _ResidentIpAdapterStatusSnapshot:
    """Immutable status snapshot so /health and telemetry never block on weight-loading."""

    load_count: int = 0
    unload_count: int = 0
    loaded: bool = False
    attached: bool = False
    resident_swap_supported: bool = False


class ResidentIpAdapterManager:
    """Resident IP-Adapter weight manager with O(1) UNet processor swap and bounded embed cache.

    Loads IP-Adapter weights + image encoder ONCE per pipeline (`load_count <= 1`), snapshots
    both base and IP-Adapter UNet attention processors / `encoder_hid_proj` /
    `encoder_hid_dim_type`, and swaps between them in O(1) on attach/detach.

    When detached (including after `preload()`, on reference-free passes, or in `finally:`
    after exceptions/cancellation/OOM), the pipeline executes the exact original base UNet
    processor path with 0.000 leak and 0.000 overhead.
    """

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES,
        max_bytes: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES,
        torch_module: Any | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._pipe: Any | None = None
        self._torch = torch_module
        self._embed_cache = IpAdapterEmbedCache(
            max_entries=max_entries,
            max_bytes=max_bytes,
            torch_module=torch_module,
        )
        self._loaded_adapter_key: tuple[str, str, str] | None = None
        self._load_count: int = 0
        self._unload_count: int = 0
        self._attached: bool = False
        self._supports_resident_swap: bool | None = None

        self._base_attn_processors: dict[str, Any] | None = None
        self._base_encoder_hid_proj: Any = None
        self._base_encoder_hid_dim_type: Any = None

        self._ip_attn_processors: dict[str, Any] | None = None
        self._ip_encoder_hid_proj: Any = None
        self._ip_encoder_hid_dim_type: Any = None
        self._status_snapshot = _ResidentIpAdapterStatusSnapshot()

    def _publish_status_snapshot_locked(self) -> None:
        snap = _ResidentIpAdapterStatusSnapshot(
            load_count=self._load_count,
            unload_count=self._unload_count,
            loaded=self._loaded_adapter_key is not None,
            attached=self._attached,
            resident_swap_supported=bool(self._supports_resident_swap),
        )
        with self._state_lock:
            self._status_snapshot = snap

    @property
    def load_count(self) -> int:
        with self._state_lock:
            return self._status_snapshot.load_count

    @property
    def unload_count(self) -> int:
        with self._state_lock:
            return self._status_snapshot.unload_count

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self._status_snapshot.loaded

    @property
    def is_attached(self) -> bool:
        with self._state_lock:
            return self._status_snapshot.attached

    @property
    def supports_resident_swap(self) -> bool:
        with self._state_lock:
            return self._status_snapshot.resident_swap_supported

    @property
    def embed_cache(self) -> IpAdapterEmbedCache:
        return self._embed_cache

    def bind_pipeline(self, pipe: Any, *, torch_module: Any | None = None) -> None:
        with self._lock:
            if torch_module is not None:
                self._torch = torch_module
                self._embed_cache.set_torch_module(torch_module)
            if self._pipe is not pipe:
                self._reset_snapshots_locked()
                self._pipe = pipe
                self._supports_resident_swap = _pipe_supports_resident_unet_swap(pipe)
                self._embed_cache.clear()
                self._publish_status_snapshot_locked()

    def _reset_snapshots_locked(self) -> None:
        self._loaded_adapter_key = None
        self._attached = False
        self._base_attn_processors = None
        self._base_encoder_hid_proj = None
        self._base_encoder_hid_dim_type = None
        self._ip_attn_processors = None
        self._ip_encoder_hid_proj = None
        self._ip_encoder_hid_dim_type = None

    def record_fallback_load(self) -> None:
        """Track load count when running on a mock/custom pipeline using legacy load/unload."""
        with self._lock:
            self._load_count += 1
            self._publish_status_snapshot_locked()

    def record_fallback_unload(self) -> None:
        with self._lock:
            self._unload_count += 1
            self._publish_status_snapshot_locked()

    def _move_new_ip_components(
        self,
        pipe: Any,
        *,
        base_procs: dict[str, Any],
        ip_procs: dict[str, Any],
        device: Any | None,
        torch_dtype: Any | None,
    ) -> None:
        if device is None and torch_dtype is None:
            return
        img_enc = getattr(pipe, "image_encoder", None)
        if img_enc is not None:
            moved_enc = _ensure_module_on_device_dtype(
                img_enc, device=device, torch_dtype=torch_dtype
            )
            if moved_enc is not img_enc:
                pipe.image_encoder = moved_enc

        unet = pipe.unet
        ip_proj = getattr(unet, "encoder_hid_proj", None)
        if ip_proj is not None:
            moved_proj = _ensure_module_on_device_dtype(
                ip_proj, device=device, torch_dtype=torch_dtype
            )
            if moved_proj is not ip_proj:
                unet.encoder_hid_proj = moved_proj

        base_proc_ids = {id(v) for v in base_procs.values()}
        moved_ids: set[int] = set()
        for proc in ip_procs.values():
            pid = id(proc)
            if pid in base_proc_ids or pid in moved_ids:
                continue
            moved_ids.add(pid)
            _ensure_module_on_device_dtype(proc, device=device, torch_dtype=torch_dtype)

    def ensure_loaded(
        self,
        pipe: Any,
        *,
        ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO,
        ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
        ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
        device: Any | None = "cuda",
        torch_dtype: Any | None = None,
        local_files_only: bool = False,
    ) -> tuple[bool, float]:
        """Ensure IP-Adapter weights are loaded once on `pipe`; returns `(resident_supported, load_ms)`."""
        with self._lock:
            if not _pipe_supports_resident_unet_swap(pipe):
                self._supports_resident_swap = False
                self._publish_status_snapshot_locked()
                return False, 0.0

            if self._pipe is not pipe:
                self._reset_snapshots_locked()
                self._pipe = pipe
                self._embed_cache.clear()
            self._supports_resident_swap = True
            self._publish_status_snapshot_locked()

            adapter_key = (ip_adapter_repo, ip_adapter_subfolder, ip_adapter_weight)
            if self._loaded_adapter_key == adapter_key and self._ip_attn_processors is not None:
                return True, 0.0

            # If a different adapter weight set was previously loaded, cleanly unload it first.
            if self._loaded_adapter_key is not None and self._loaded_adapter_key != adapter_key:
                if not self._attached and self._ip_attn_processors is not None:
                    pipe.unet.set_attn_processor(dict(self._ip_attn_processors))
                    pipe.unet.encoder_hid_proj = self._ip_encoder_hid_proj
                    _set_encoder_hid_dim_type(pipe.unet, self._ip_encoder_hid_dim_type)
                    self._attached = True
                if hasattr(pipe, "unload_ip_adapter") and callable(pipe.unload_ip_adapter):
                    pipe.unload_ip_adapter()
                    self._unload_count += 1
                if self._base_attn_processors is not None:
                    pipe.unet.set_attn_processor(dict(self._base_attn_processors))
                    pipe.unet.encoder_hid_proj = self._base_encoder_hid_proj
                    _set_encoder_hid_dim_type(pipe.unet, self._base_encoder_hid_dim_type)
                self._reset_snapshots_locked()
                self._embed_cache.clear()
                self._publish_status_snapshot_locked()

            t0 = time.perf_counter()
            unet = pipe.unet
            base_procs = dict(unet.attn_processors)
            base_proj = getattr(unet, "encoder_hid_proj", None)
            base_dim_type = _get_encoder_hid_dim_type(unet)

            load_kwargs: dict[str, Any] = {
                "subfolder": ip_adapter_subfolder,
                "weight_name": ip_adapter_weight,
                "local_files_only": local_files_only,
            }
            if _callable_accepts_explicit_param(pipe.load_ip_adapter, "low_cpu_mem_usage"):
                load_kwargs["low_cpu_mem_usage"] = True

            try:
                pipe.load_ip_adapter(ip_adapter_repo, **load_kwargs)
                ip_procs = dict(unet.attn_processors)
                self._move_new_ip_components(
                    pipe,
                    base_procs=base_procs,
                    ip_procs=ip_procs,
                    device=device,
                    torch_dtype=torch_dtype,
                )
                ip_procs = dict(unet.attn_processors)
                ip_proj = getattr(unet, "encoder_hid_proj", None)
                ip_dim_type = _get_encoder_hid_dim_type(unet)
                if ip_proj is not None and ip_dim_type is None:
                    # Defensive inspection of raw instance __dict__ on config / _internal_dict
                    # (Diffusers FrozenDict stores load_ip_adapter() mutations as instance attrs),
                    # falling back to "ip_image_proj" if load_ip_adapter installed a new
                    # encoder_hid_proj without exposing encoder_hid_dim_type.
                    for candidate in (
                        getattr(unet, "config", None),
                        _get_unet_internal_dict(unet, _get_instance_dict(unet)),
                        unet,
                    ):
                        if candidate is None:
                            continue
                        raw_dict = _get_instance_dict(candidate)
                        if raw_dict is not None:
                            found = raw_dict.get("encoder_hid_dim_type")
                            if found is not None:
                                ip_dim_type = found
                                break
                    if ip_dim_type is None and ip_proj is not base_proj:
                        ip_dim_type = "ip_image_proj"
                if ip_dim_type is not None:
                    _set_encoder_hid_dim_type(unet, ip_dim_type)
            except BaseException:
                # Best-effort restore base UNet state so failed load leaves 0 corruption.
                try:
                    unet.set_attn_processor(dict(base_procs))
                    unet.encoder_hid_proj = base_proj
                    _set_encoder_hid_dim_type(unet, base_dim_type)
                except Exception:
                    pass
                self._reset_snapshots_locked()
                self._publish_status_snapshot_locked()
                raise

            self._base_attn_processors = base_procs
            self._base_encoder_hid_proj = base_proj
            self._base_encoder_hid_dim_type = base_dim_type
            self._ip_attn_processors = ip_procs
            self._ip_encoder_hid_proj = ip_proj
            self._ip_encoder_hid_dim_type = ip_dim_type
            self._loaded_adapter_key = adapter_key
            self._load_count += 1
            self._attached = True
            self._publish_status_snapshot_locked()
            load_ms = (time.perf_counter() - t0) * 1000.0
            return True, load_ms

    def attach(self, pipe: Any, scale: float | dict[str, Any]) -> float:
        """O(1) attach cached IP-Adapter processors & projections and set per-pass scale."""
        with self._lock:
            if self._ip_attn_processors is None:
                raise RuntimeError("ResidentIpAdapterManager.attach() called before ensure_loaded()")
            t0 = time.perf_counter()
            if not self._attached:
                unet = pipe.unet
                unet.set_attn_processor(dict(self._ip_attn_processors))
                unet.encoder_hid_proj = self._ip_encoder_hid_proj
                _set_encoder_hid_dim_type(unet, self._ip_encoder_hid_dim_type)
                self._attached = True
                self._publish_status_snapshot_locked()
            elif _get_encoder_hid_dim_type(pipe.unet) != self._ip_encoder_hid_dim_type:
                _set_encoder_hid_dim_type(pipe.unet, self._ip_encoder_hid_dim_type)
            if hasattr(pipe, "set_ip_adapter_scale") and callable(pipe.set_ip_adapter_scale):
                pipe.set_ip_adapter_scale(scale)
            return (time.perf_counter() - t0) * 1000.0

    def detach(self, pipe: Any) -> float:
        """O(1) detach back to exact original base UNet processors & projections (0 leak)."""
        with self._lock:
            if self._base_attn_processors is None:
                self._attached = False
                self._publish_status_snapshot_locked()
                return 0.0
            t0 = time.perf_counter()
            unet = pipe.unet
            try:
                # Swap directly back to untouched base UNet processors (zero IP-Adapter
                # weights) without running Diffusers' ~50ms recursive
                # `pipe.set_ip_adapter_scale(0.0)` module walk, then zero `.scale` on
                # the detached IP processors directly in O(N) (<0.1ms). `attach()`
                # always sets the per-pass scale explicitly before every IP pass.
                unet.set_attn_processor(dict(self._base_attn_processors))
                unet.encoder_hid_proj = self._base_encoder_hid_proj
                _set_encoder_hid_dim_type(unet, self._base_encoder_hid_dim_type)
                _zero_detached_ip_processor_scales(
                    self._base_attn_processors, self._ip_attn_processors
                )
                self._attached = False
                self._publish_status_snapshot_locked()
            except BaseException:
                # Defensive fallback: if restoring base UNet processors fails while
                # attached, zero scale via the pipeline API before propagating.
                if (
                    self._attached
                    and hasattr(pipe, "set_ip_adapter_scale")
                    and callable(pipe.set_ip_adapter_scale)
                ):
                    try:
                        pipe.set_ip_adapter_scale(0.0)
                    except Exception:
                        pass
                raise
            return (time.perf_counter() - t0) * 1000.0

    def preload(
        self,
        pipe: Any,
        *,
        ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO,
        ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
        ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
        device: Any | None = "cuda",
        torch_dtype: Any | None = None,
        local_files_only: bool = False,
    ) -> float:
        """Opt-in startup preload: loads weights once and immediately detaches back to base UNet."""
        with self._lock:
            supported, load_ms = self.ensure_loaded(
                pipe,
                ip_adapter_repo=ip_adapter_repo,
                ip_adapter_subfolder=ip_adapter_subfolder,
                ip_adapter_weight=ip_adapter_weight,
                device=device,
                torch_dtype=torch_dtype,
                local_files_only=local_files_only,
            )
            if supported:
                self.detach(pipe)
            return load_ms

    def clear_reference_cache(self, *, reset_stats: bool = False) -> int:
        return self._embed_cache.clear(reset_stats=reset_stats)

    def telemetry_snapshot(self) -> dict[str, int]:
        with self._state_lock:
            snap = self._status_snapshot
        cache_stats = self._embed_cache.stats()
        return {
            "ip_adapter_load_count": snap.load_count,
            "ip_adapter_embed_cache_entries": cache_stats["entries"],
            "ip_adapter_embed_cache_bytes": cache_stats["bytes"],
        }

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            snap = self._status_snapshot
        return {
            "load_count": snap.load_count,
            "unload_count": snap.unload_count,
            "loaded": snap.loaded,
            "attached": snap.attached,
            "resident_swap_supported": snap.resident_swap_supported,
            "embed_cache": self._embed_cache.stats(),
        }


@dataclass
class ActiveMaterialReferenceContext:
    """Live per-pass conditioning state yielded by `MaterialReferenceIsolationGuard`."""

    region_id: str
    source: ReferenceSource
    mode: str | None
    weight: float | None
    active: bool
    ip_adapter_loaded: bool = False
    ip_adapter_image: Any | None = None
    ip_adapter_image_embeds: Any | None = None
    scale: float | dict[str, Any] | None = None
    fallback_rgb: tuple[int, int, int] | None = None
    warning: str | None = None
    cleaned_up: bool = False
    used_resident_swap: bool = False
    cache_hit: bool = False
    load_ms: float = 0.0
    attach_ms: float = 0.0
    encode_ms: float = 0.0
    detach_ms: float = 0.0

    def call_kwargs(self) -> dict[str, Any]:
        """Return Diffusers pipeline kwargs for this pass (`{}` when inactive)."""
        if self.active and self.ip_adapter_loaded:
            if self.ip_adapter_image_embeds is not None:
                return {"ip_adapter_image_embeds": _shallow_copy_embeds(self.ip_adapter_image_embeds)}
            if self.ip_adapter_image is not None:
                return {"ip_adapter_image": self.ip_adapter_image}
        return {}

    def to_audit_dict(self) -> dict[str, Any]:
        """Telemetry-safe per-pass audit record (zero Base64 or raw pixel buffers)."""
        return {
            "region_id": self.region_id,
            "source": self.source,
            "mode": self.mode,
            "weight": self.weight,
            "active": self.active,
            "ip_adapter_loaded": self.ip_adapter_loaded,
            "has_ip_adapter_image_embeds": self.ip_adapter_image_embeds is not None,
            "has_fallback_rgb": self.fallback_rgb is not None,
            "used_resident_swap": self.used_resident_swap,
            "cache_hit": self.cache_hit,
            "load_ms": round(self.load_ms, 3),
            "attach_ms": round(self.attach_ms, 3),
            "encode_ms": round(self.encode_ms, 3),
            "detach_ms": round(self.detach_ms, 3),
            "cleaned_up": self.cleaned_up,
        }


class MaterialReferenceIsolationGuard:
    """Strict `try/finally` IP-Adapter isolation contract for per-material conditioning passes.

    Supports both single-pass usage:
        with prepare_material_reference_isolation_guard(pipe, resolved_ref, ...) as ctx:
            ...
    and multi-region loops reusing one guard:
        guard = prepare_material_reference_isolation_guard(pipe, ...)
        for rid in region_ids:
            with guard.isolate(resolution.regions[rid]) as ctx:
                ...

    On real Diffusers pipelines exposing `unet.attn_processors` / `unet.set_attn_processor`,
    uses `ResidentIpAdapterManager` to load IP-Adapter weights ONCE (`load_count <= 1`),
    cache pre-encoded `ip_adapter_image_embeds` in a bounded LRU cache, and perform O(1)
    UNet processor attach/detach in `try/finally` (restoring exact base processors with
    0.000 leak on exit, exception, cancellation, or OOM).

    On minimal mock/custom pipelines without UNet processor hooks, gracefully falls back
    to `load_ip_adapter` / `set_ip_adapter_scale(0.0)` / `unload_ip_adapter`.
    """

    def __init__(
        self,
        pipe: Any,
        resolved_ref: ResolvedRegionReference | None = None,
        *,
        ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO,
        ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
        ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
        method: str = "instantstyle",
        pil_image_module: Any | None = None,
        background_rgb: tuple[int, int, int] = (255, 255, 255),
        device: str | None = "cuda",
        torch_dtype: Any | None = None,
        local_files_only: bool = False,
        resident_manager: ResidentIpAdapterManager | None = None,
        do_cfg: bool = True,
        num_images_per_prompt: int = 1,
        dtype_key: str | None = None,
        torch_module: Any | None = None,
        embed_cache_max_entries: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES,
        embed_cache_max_bytes: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES,
    ) -> None:
        self._pipe = pipe
        self._default_resolved = resolved_ref
        self._ip_adapter_repo = ip_adapter_repo
        self._ip_adapter_subfolder = ip_adapter_subfolder
        self._ip_adapter_weight = ip_adapter_weight
        self._method = method
        self._pil_image_module = pil_image_module
        self._background_rgb = background_rgb
        self._device = device
        self._torch_dtype = torch_dtype
        self._local_files_only = local_files_only
        self._do_cfg = bool(do_cfg)
        self._num_images_per_prompt = max(1, int(num_images_per_prompt))
        self._dtype_key = dtype_key or _canonical_dtype_key(torch_dtype)
        self._torch = torch_module
        self._resident_mgr = resident_manager or ResidentIpAdapterManager(
            max_entries=embed_cache_max_entries,
            max_bytes=embed_cache_max_bytes,
            torch_module=torch_module,
        )
        if pipe is not None and resident_manager is None:
            self._resident_mgr.bind_pipeline(pipe, torch_module=torch_module)
        elif torch_module is not None:
            self._resident_mgr.embed_cache.set_torch_module(torch_module)

        self._active_ctx: ActiveMaterialReferenceContext | None = None
        self._active_cm: Any | None = None
        self.cleanup_count: int = 0
        self.pass_audit: list[dict[str, Any]] = []
        self.total_load_ms: float = 0.0
        self.total_attach_ms: float = 0.0
        self.total_encode_ms: float = 0.0
        self.total_detach_ms: float = 0.0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @property
    def resident_manager(self) -> ResidentIpAdapterManager:
        return self._resident_mgr

    def telemetry(self) -> dict[str, Any]:
        """Return JSON-safe granular IP-Adapter timing & cache telemetry for this guard."""
        snap = self._resident_mgr.telemetry_snapshot()
        return {
            "ip_adapter_load_ms": round(self.total_load_ms, 3),
            "ip_adapter_attach_ms": round(self.total_attach_ms, 3),
            "ip_adapter_encode_ms": round(self.total_encode_ms, 3),
            "ip_adapter_detach_ms": round(self.total_detach_ms, 3),
            "ip_adapter_cache_hit": 1 if (self.cache_hits > 0 and self.cache_misses == 0) else 0,
            "ip_adapter_load_count": snap["ip_adapter_load_count"],
            "ip_adapter_embed_cache_entries": snap["ip_adapter_embed_cache_entries"],
            "ip_adapter_embed_cache_bytes": snap["ip_adapter_embed_cache_bytes"],
        }

    def _build_pil_or_rgb_image(self, ref: MaterialReferenceSpec) -> Any:
        ref_rgb_bytes = composite_rgba_over_rgb(ref.image, self._background_rgb)
        if self._pil_image_module is not None:
            return self._pil_image_module.frombytes(
                "RGB",
                (ref.image.width, ref.image.height),
                ref_rgb_bytes,
            )
        return {
            "format": "RGB",
            "width": ref.image.width,
            "height": ref.image.height,
            "rgb_bytes": ref_rgb_bytes,
        }

    def _reset_pipe_ip_adapter(self) -> None:
        pipe = self._pipe
        if pipe is None:
            return
        unloaded = False
        if hasattr(pipe, "unload_ip_adapter") and callable(pipe.unload_ip_adapter):
            try:
                pipe.unload_ip_adapter()
                unloaded = True
                self._resident_mgr.record_fallback_unload()
            except Exception:
                # Fall back to zeroing scale if unload fails, then re-raise.
                if hasattr(pipe, "set_ip_adapter_scale") and callable(pipe.set_ip_adapter_scale):
                    try:
                        pipe.set_ip_adapter_scale(0.0)
                    except Exception:
                        pass
                raise
        if not unloaded and hasattr(pipe, "set_ip_adapter_scale") and callable(pipe.set_ip_adapter_scale):
            pipe.set_ip_adapter_scale(0.0)

    @contextmanager
    def isolate(
        self,
        resolved_ref: ResolvedRegionReference,
    ) -> Iterator[ActiveMaterialReferenceContext]:
        """Activate conditioning for one resolved region and strictly reset it in `finally`."""
        if not isinstance(resolved_ref, ResolvedRegionReference):
            raise TypeError(
                f"Expected ResolvedRegionReference, got {type(resolved_ref).__name__}"
            )
        if self._active_ctx is not None:
            raise RuntimeError(
                f"Nested material reference pass detected: region '{self._active_ctx.region_id}' "
                f"is still active while entering '{resolved_ref.region_id}'"
            )

        ref = resolved_ref.reference
        if ref is None or resolved_ref.source == "none" or self._method == "disabled":
            if self._pipe is not None and self._resident_mgr.is_attached:
                self._resident_mgr.detach(self._pipe)
            ctx = ActiveMaterialReferenceContext(
                region_id=resolved_ref.region_id,
                source="none",
                mode=None,
                weight=None,
                active=False,
                warning=resolved_ref.warning,
            )
            self._active_ctx = ctx
            try:
                yield ctx
            finally:
                ctx.active = False
                ctx.ip_adapter_image = None
                ctx.ip_adapter_image_embeds = None
                ctx.fallback_rgb = None
                ctx.cleaned_up = True
                self._active_ctx = None
                self.pass_audit.append(ctx.to_audit_dict())
            return

        pipe = self._pipe
        ctx = ActiveMaterialReferenceContext(
            region_id=resolved_ref.region_id,
            source=resolved_ref.source,
            mode=ref.mode,
            weight=ref.weight,
            active=False,
            warning=resolved_ref.warning,
        )
        used_resident = False
        loaded_legacy = False
        self._active_ctx = ctx
        try:
            if pipe is not None and hasattr(pipe, "load_ip_adapter") and callable(pipe.load_ip_adapter):
                adapter_key = (
                    f"{self._ip_adapter_repo}|{self._ip_adapter_subfolder}|{self._ip_adapter_weight}"
                )
                scale = build_ip_adapter_scale(ref, method=self._method)

                if _pipe_supports_resident_unet_swap(pipe):
                    # Fast O(1) resident IP-Adapter path: load ONCE, swap UNet processors, LRU-cache embeds
                    _, load_ms = self._resident_mgr.ensure_loaded(
                        pipe,
                        ip_adapter_repo=self._ip_adapter_repo,
                        ip_adapter_subfolder=self._ip_adapter_subfolder,
                        ip_adapter_weight=self._ip_adapter_weight,
                        device=self._device,
                        torch_dtype=self._torch_dtype,
                        local_files_only=self._local_files_only,
                    )
                    used_resident = True
                    ctx.used_resident_swap = True
                    ctx.ip_adapter_loaded = True
                    ctx.load_ms = load_ms
                    self.total_load_ms += load_ms

                    attach_ms = self._resident_mgr.attach(pipe, scale)
                    ctx.attach_ms = attach_ms
                    self.total_attach_ms += attach_ms
                    ctx.scale = scale

                    if _pipe_supports_embed_cache(pipe):
                        img_sha = _compute_reference_image_sha256(ref.image, self._background_rgb)
                        embeds, hit, encode_ms = self._resident_mgr.embed_cache.get_or_encode(
                            pipe,
                            image_sha256=img_sha,
                            adapter_key=adapter_key,
                            build_pil_image=lambda: self._build_pil_or_rgb_image(ref),
                            do_cfg=self._do_cfg,
                            num_images_per_prompt=self._num_images_per_prompt,
                            device=self._device or "cuda",
                            dtype=self._dtype_key,
                            torch_dtype=self._torch_dtype,
                        )
                        ctx.ip_adapter_image_embeds = embeds
                        ctx.cache_hit = hit
                        ctx.encode_ms = encode_ms
                        self.total_encode_ms += encode_ms
                        if hit:
                            self.cache_hits += 1
                        else:
                            self.cache_misses += 1
                    else:
                        t_enc = time.perf_counter()
                        ctx.ip_adapter_image = self._build_pil_or_rgb_image(ref)
                        encode_ms = (time.perf_counter() - t_enc) * 1000.0
                        ctx.encode_ms = encode_ms
                        self.total_encode_ms += encode_ms
                        self.cache_misses += 1
                    ctx.active = True
                else:
                    # Graceful legacy fallback for mock/custom pipelines without UNet processor hooks
                    t_load = time.perf_counter()
                    pipe.load_ip_adapter(
                        self._ip_adapter_repo,
                        subfolder=self._ip_adapter_subfolder,
                        weight_name=self._ip_adapter_weight,
                        local_files_only=self._local_files_only,
                    )
                    loaded_legacy = True
                    ctx.ip_adapter_loaded = True
                    self._resident_mgr.record_fallback_load()
                    if self._device and hasattr(pipe, "to") and callable(pipe.to):
                        to_kwargs: dict[str, Any] = {"device": self._device}
                        if self._torch_dtype is not None:
                            to_kwargs["dtype"] = self._torch_dtype
                        maybe_pipe = pipe.to(**to_kwargs)
                        if maybe_pipe is not None:
                            self._pipe = maybe_pipe
                            pipe = maybe_pipe
                    load_ms = (time.perf_counter() - t_load) * 1000.0
                    ctx.load_ms = load_ms
                    self.total_load_ms += load_ms

                    t_att = time.perf_counter()
                    if hasattr(pipe, "set_ip_adapter_scale") and callable(pipe.set_ip_adapter_scale):
                        pipe.set_ip_adapter_scale(scale)
                    attach_ms = (time.perf_counter() - t_att) * 1000.0
                    ctx.attach_ms = attach_ms
                    self.total_attach_ms += attach_ms
                    ctx.scale = scale

                    t_enc = time.perf_counter()
                    ctx.ip_adapter_image = self._build_pil_or_rgb_image(ref)
                    encode_ms = (time.perf_counter() - t_enc) * 1000.0
                    ctx.encode_ms = encode_ms
                    self.total_encode_ms += encode_ms
                    self.cache_misses += 1
                    ctx.active = True
            else:
                ctx.fallback_rgb = compute_average_opaque_rgb(ref.image)
                ctx.active = True
                if ctx.warning is None:
                    ctx.warning = (
                        "Pipeline does not expose load_ip_adapter; applied stateless "
                        "per-material reference color-tone fallback"
                    )

            yield ctx
        finally:
            try:
                if used_resident and pipe is not None:
                    detach_ms = self._resident_mgr.detach(pipe)
                    ctx.detach_ms = detach_ms
                    self.total_detach_ms += detach_ms
                    self.cleanup_count += 1
                elif loaded_legacy:
                    t_det = time.perf_counter()
                    try:
                        self._reset_pipe_ip_adapter()
                    finally:
                        detach_ms = (time.perf_counter() - t_det) * 1000.0
                        ctx.detach_ms = detach_ms
                        self.total_detach_ms += detach_ms
                    self.cleanup_count += 1
            finally:
                ctx.active = False
                ctx.ip_adapter_loaded = False
                ctx.ip_adapter_image = None
                ctx.ip_adapter_image_embeds = None
                ctx.scale = None
                ctx.fallback_rgb = None
                ctx.cleaned_up = True
                self._active_ctx = None
                self.pass_audit.append(ctx.to_audit_dict())

    def __enter__(self) -> ActiveMaterialReferenceContext:
        if self._default_resolved is None:
            raise RuntimeError(
                "MaterialReferenceIsolationGuard entered directly without a resolved_ref; "
                "pass resolved_ref to prepare_material_reference_isolation_guard(...) or use "
                "'with guard.isolate(resolved_ref) as ctx:'"
            )
        cm = self.isolate(self._default_resolved)
        self._active_cm = cm
        return cm.__enter__()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        cm = self._active_cm
        self._active_cm = None
        if cm is not None:
            return bool(cm.__exit__(exc_type, exc_val, exc_tb))
        return False


def prepare_material_reference_isolation_guard(
    pipe: Any,
    resolved_ref: ResolvedRegionReference | None = None,
    *,
    ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO,
    ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER,
    ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT,
    method: str = "instantstyle",
    pil_image_module: Any | None = None,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
    device: str | None = "cuda",
    torch_dtype: Any | None = None,
    local_files_only: bool = False,
    resident_manager: ResidentIpAdapterManager | None = None,
    do_cfg: bool = True,
    num_images_per_prompt: int = 1,
    dtype_key: str | None = None,
    torch_module: Any | None = None,
    embed_cache_max_entries: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES,
    embed_cache_max_bytes: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES,
) -> MaterialReferenceIsolationGuard:
    """Create a `try/finally` IP-Adapter isolation guard for per-material reference passes."""
    return MaterialReferenceIsolationGuard(
        pipe,
        resolved_ref,
        ip_adapter_repo=ip_adapter_repo,
        ip_adapter_subfolder=ip_adapter_subfolder,
        ip_adapter_weight=ip_adapter_weight,
        method=method,
        pil_image_module=pil_image_module,
        background_rgb=background_rgb,
        device=device,
        torch_dtype=torch_dtype,
        local_files_only=local_files_only,
        resident_manager=resident_manager,
        do_cfg=do_cfg,
        num_images_per_prompt=num_images_per_prompt,
        dtype_key=dtype_key,
        torch_module=torch_module,
        embed_cache_max_entries=embed_cache_max_entries,
        embed_cache_max_bytes=embed_cache_max_bytes,
    )
