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

import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Mapping, Sequence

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
    rgb = arr[opaque, :3].astype(_NP.int64)
    sums = rgb.sum(axis=0)
    return (int(sums[0]) // count, int(sums[1]) // count, int(sums[2]) // count)


def _compute_average_opaque_rgb_stdlib(image: RgbaImage) -> tuple[int, int, int]:
    pixels = image.pixels
    r_sum = 0
    g_sum = 0
    b_sum = 0
    count = 0
    for idx in range(0, len(pixels), 4):
        if pixels[idx + 3] > 0:
            r_sum += pixels[idx]
            g_sum += pixels[idx + 1]
            b_sum += pixels[idx + 2]
            count += 1
    if count == 0:
        return (128, 128, 128)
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
        hasher = hashlib.sha256()
        hasher.update(f"{self.image.width}x{self.image.height}:".encode("ascii"))
        hasher.update(self.image.pixels)
        return hasher.hexdigest()[:16]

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
    scale: float | dict[str, Any] | None = None
    fallback_rgb: tuple[int, int, int] | None = None
    warning: str | None = None
    cleaned_up: bool = False

    def call_kwargs(self) -> dict[str, Any]:
        """Return Diffusers pipeline kwargs for this pass (`{}` when inactive)."""
        if self.active and self.ip_adapter_loaded and self.ip_adapter_image is not None:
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
            "has_fallback_rgb": self.fallback_rgb is not None,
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

    Guarantees that after every pass (normal return, cancellation, OOM, or any exception),
    `pipe.unload_ip_adapter()` (or `pipe.set_ip_adapter_scale(0.0)` fallback) runs and the
    active image reference is cleared so no material's reference can ever bleed into another
    region or a later request.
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
        self._active_ctx: ActiveMaterialReferenceContext | None = None
        self._active_cm: Any | None = None
        self.cleanup_count: int = 0
        self.pass_audit: list[dict[str, Any]] = []

    def _reset_pipe_ip_adapter(self) -> None:
        pipe = self._pipe
        if pipe is None:
            return
        unloaded = False
        if hasattr(pipe, "unload_ip_adapter") and callable(pipe.unload_ip_adapter):
            try:
                pipe.unload_ip_adapter()
                unloaded = True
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
        loaded_here = False
        self._active_ctx = ctx
        try:
            ref_rgb_bytes = composite_rgba_over_rgb(ref.image, self._background_rgb)
            if pipe is not None and hasattr(pipe, "load_ip_adapter") and callable(pipe.load_ip_adapter):
                pipe.load_ip_adapter(
                    self._ip_adapter_repo,
                    subfolder=self._ip_adapter_subfolder,
                    weight_name=self._ip_adapter_weight,
                    local_files_only=self._local_files_only,
                )
                loaded_here = True
                ctx.ip_adapter_loaded = True
                if self._device and hasattr(pipe, "to") and callable(pipe.to):
                    to_kwargs: dict[str, Any] = {"device": self._device}
                    if self._torch_dtype is not None:
                        to_kwargs["dtype"] = self._torch_dtype
                    maybe_pipe = pipe.to(**to_kwargs)
                    if maybe_pipe is not None:
                        self._pipe = maybe_pipe
                        pipe = maybe_pipe
                scale = build_ip_adapter_scale(ref, method=self._method)
                if hasattr(pipe, "set_ip_adapter_scale") and callable(pipe.set_ip_adapter_scale):
                    pipe.set_ip_adapter_scale(scale)
                ctx.scale = scale
                if self._pil_image_module is not None:
                    ctx.ip_adapter_image = self._pil_image_module.frombytes(
                        "RGB",
                        (ref.image.width, ref.image.height),
                        ref_rgb_bytes,
                    )
                else:
                    ctx.ip_adapter_image = {
                        "format": "RGB",
                        "width": ref.image.width,
                        "height": ref.image.height,
                        "rgb_bytes": ref_rgb_bytes,
                    }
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
                if loaded_here:
                    self._reset_pipe_ip_adapter()
                    self.cleanup_count += 1
            finally:
                ctx.active = False
                ctx.ip_adapter_loaded = False
                ctx.ip_adapter_image = None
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
    )
