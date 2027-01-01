"""Shared AssetInk image-generation API protocol, validation, and CORS helpers.

Designed with Python 3.12 standard library only so both the CPU mock server (#4)
and the real A100/H100 inference server (#9/#11) share identical validation,
error codes, capability negotiation, and PNG/mask round-trip decoding.
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

if TYPE_CHECKING:
    from server.inference.material_reference import MaterialReferenceSpec

from server import API_VERSION
from server.png_codec import (
    Base64DecodeError,
    PngDecodeError,
    RgbaImage,
    extract_mask_weights,
)

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
HEX_COLOR_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")
VALID_HEALTH_STATES = frozenset({"starting", "ready", "busy", "error"})
VALID_MOCK_FAULTS = frozenset(
    {
        "server_error",
        "service_unavailable",
        "oom",
        "drop_connection",
        "drop_after_delay",
    }
)
ALLOWED_GENERATE_TOP_KEYS = frozenset(
    {
        "request_id",
        "layer_id",
        "edit_revision",
        "mode",
        "phase",
        "stream_mode",
        "image_png_base64",
        "global_prompt",
        "negative_prompt",
        "materials",
        "region_mask_png_base64",
        "reference_image",
        "settings",
        "mock",
    }
)
VALID_STREAM_PHASES: tuple[str, ...] = (
    "stroke_stream",
    "pen_up_final",
    "poll_5s",
    "settings_update",
)
VALID_STREAM_MODES: tuple[str, ...] = (
    "stream_diffusion",
    "low_latency_sdxl",
    "high_detail_preview",
)
VALID_INTERIOR_ALPHA_MODES: tuple[str, ...] = (
    "preserve",
    "lace_mesh",
    "tinted_glass",
    "auto",
)
VALID_CROP_DETAIL_MODES: tuple[str, ...] = ("off", "auto", "force")
VALID_SYNTHESIS_MODES: tuple[str, ...] = ("standard", "layout_guided")
VALID_MATERIAL_REFERENCE_MODES: tuple[str, ...] = ("style", "texture", "pattern")
VALID_PROMPT_SUGGESTION_FIELD_KINDS: tuple[str, ...] = ("material", "global")
ALLOWED_PROMPT_SUGGESTION_KEYS = frozenset(
    {
        "request_id",
        "field_kind",
        "current_text",
        "material_name",
        "global_style",
        "previous_suggestions",
        "user_language",
        "detected_language",
        "max_phrase_length",
    }
)
ALLOWED_SETTINGS_KEYS = frozenset(
    {
        "steps",
        "strength",
        "guidance_scale",
        "seed",
        "interior_alpha_mode",
        "crop_detail_mode",
        "synthesis_mode",
    }
)
ALLOWED_MATERIAL_KEYS = frozenset(
    {
        "id",
        "name",
        "prompt",
        "color",
        "palette_colors",
        "opacity",
        "mask_png_base64",
        "reference_image",
        "reference",
    }
)
ALLOWED_REFERENCE_KEYS = frozenset({"image_png_base64", "mode", "weight"})
ALLOWED_MOCK_KEYS = frozenset({"delay_ms", "queue_delay_ms", "fault"})

CORS_ALLOW_METHODS = "GET, POST, OPTIONS"
CORS_ALLOW_HEADERS = (
    "Content-Type, X-AssetInk-Client, X-Request-Id, "
    "X-AssetInk-Mock-Delay-Ms, X-AssetInk-Mock-Queue-Delay-Ms, X-AssetInk-Mock-Fault"
)


class ApiError(Exception):
    """Structured API error mapped cleanly to HTTP status and JSON body."""

    def __init__(
        self,
        http_status: int,
        error_code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.error_code = error_code
        self.message = message
        self.retryable = retryable
        self.details = details or {}
        self.request_id = request_id

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "api_version": API_VERSION,
            "error_code": self.error_code,
            "message": self.message,
            "retryable": self.retryable,
            "details": self.details,
        }
        if self.request_id is not None:
            payload["request_id"] = self.request_id
        return payload


def _capabilities_support_stream_preview(capabilities: dict[str, Any]) -> bool:
    """Return True when `/capabilities` advertises Condition C stream preview support."""
    if not isinstance(capabilities, dict):
        return False
    features = capabilities.get("features")
    if isinstance(features, dict) and features.get("stream_diffusion") is True:
        return True
    stream_cap = capabilities.get("stream_preview")
    if isinstance(stream_cap, dict) and stream_cap.get("supported") is True:
        return True
    sd_cap = capabilities.get("stream_diffusion")
    if isinstance(sd_cap, dict) and sd_cap.get("supported") is True:
        return True
    modes = capabilities.get("modes")
    if isinstance(modes, dict):
        mode_sp = modes.get("stream_preview")
        if isinstance(mode_sp, dict) and mode_sp.get("supported") is True:
            return True
    return False


def default_mock_capabilities(
    *,
    max_width: int = 2048,
    max_height: int = 2048,
    min_width: int = 64,
    min_height: int = 64,
    server_kind: str = "mock",
    mock_fault_injection: bool = True,
    preview_supports_negative_prompt: bool = True,
    interior_alpha_mode: str = "preserve",
    crop_detail_mode: str = "off",
    synthesis_mode: str = "standard",
    enable_stream_preview: bool = False,
    enable_prompt_suggestions: bool = False,
    enable_flux3: bool = False,
    enable_dual_gpu: bool = False,
) -> dict[str, Any]:
    """Build a canonical GET /capabilities document."""
    preview_defaults = {
        "steps": 4,
        "strength": 0.55,
        "guidance_scale": 1.5,
        "seed": 42,
    }
    preview_limits = {
        "steps": {"min": 1, "max": 20},
        "strength": {"min": 0.05, "max": 1.0},
        "guidance_scale": {"min": 0.0, "max": 15.0},
    }
    modes: dict[str, Any] = {
        "preview": {
            "supported": True,
            "supports_negative_prompt": preview_supports_negative_prompt,
            "supports_reference_image": True,
            "supports_per_material_reference": True,
            "supports_region_mask": True,
            "supports_material_masks": True,
            "defaults": copy.deepcopy(preview_defaults),
            "limits": copy.deepcopy(preview_limits),
        },
        "finish": {
            "supported": True,
            "supports_negative_prompt": True,
            "supports_reference_image": True,
            "supports_per_material_reference": True,
            "supports_region_mask": True,
            "supports_material_masks": True,
            "defaults": {
                "steps": 24,
                "strength": 0.65,
                "guidance_scale": 7.0,
                "seed": 42,
            },
            "limits": {
                "steps": {"min": 1, "max": 60},
                "strength": {"min": 0.05, "max": 1.0},
                "guidance_scale": {"min": 0.0, "max": 20.0},
            },
        },
    }
    if enable_stream_preview:
        modes["stream_preview"] = {
            "supported": True,
            "supports_negative_prompt": preview_supports_negative_prompt,
            "supports_multi_material": False,
            "supports_reference_image": False,
            "supports_per_material_reference": False,
            "supports_region_mask": False,
            "supports_material_masks": False,
            "supports_controlnet": False,
            "accepts_stream_tags": True,
            "similarity_skip_enabled": False,
            "fallback_mode": "preview",
            "defaults": copy.deepcopy(preview_defaults),
            "limits": copy.deepcopy(preview_limits),
        }

    caps: dict[str, Any] = {
        "api_version": API_VERSION,
        "server_kind": server_kind,
        "interior_alpha_mode": interior_alpha_mode,
        "interior_alpha_modes": list(VALID_INTERIOR_ALPHA_MODES),
        "crop_detail_mode": crop_detail_mode,
        "crop_detail_modes": list(VALID_CROP_DETAIL_MODES),
        "synthesis_mode": synthesis_mode,
        "synthesis_modes": list(VALID_SYNTHESIS_MODES),
        "coordinate_system": {
            "origin": "top_left",
            "pixel_center_offset": 0.5,
            "alpha_mode": "straight",
            "image_format": "png_rgba_8bit",
            "mask_format": "png_rgba_white_alpha_or_gray_8bit",
        },
        "resolution": {
            "min_width": min_width,
            "min_height": min_height,
            "max_width": max_width,
            "max_height": max_height,
            "recommended_multiple": 8,
        },
        "modes": modes,
        "reference_image": {
            "supported": True,
            "modes": ["style"],
            "per_material_supported": True,
            "per_material_modes": list(VALID_MATERIAL_REFERENCE_MODES),
            "weight_min": 0.0,
            "weight_max": 1.0,
            "default_weight": 0.6,
        },
        "materials": {
            "supported": True,
            "max_materials": 16,
            "supports_per_material_reference": True,
            "reference_modes": list(VALID_MATERIAL_REFERENCE_MODES),
        },
        "limits": {
            "max_layers_recommended": 10,
            "max_request_bytes": 33_554_432,
        },
        "features": {
            "cancellation": True,
            "stage_timings": True,
            "mock_fault_injection": mock_fault_injection,
            "supports_reference_image": True,
            "supports_per_material_reference": True,
            "interior_alpha_translucency": True,
            "crop_detail_refinement": True,
            "layout_guided_synthesis": True,
            "stream_diffusion": bool(enable_stream_preview),
            "prompt_suggestions": bool(enable_prompt_suggestions),
            "flux3": bool(enable_flux3),
            "dual_gpu": bool(enable_dual_gpu),
        },
    }
    if enable_prompt_suggestions:
        caps["prompt_suggestions"] = {
            "supported": True,
            "endpoint": "/suggest-prompts",
            "field_kinds": list(VALID_PROMPT_SUGGESTION_FIELD_KINDS),
            "suggestion_count": 3,
            "local_only": True,
        }
    if enable_stream_preview:
        caps["stream_preview"] = {
            "supported": True,
            "supports_reset": True,
            "similarity_skip_enabled": False,
            "supports_multi_material": False,
            "supports_reference_image": False,
            "supports_per_material_reference": False,
            "supports_region_mask": False,
            "supports_negative_prompt": preview_supports_negative_prompt,
            "accepts_stream_tags": True,
            "reset_endpoint": "/stream/reset",
            "fallback_mode": "preview",
        }
    return caps


@dataclass(frozen=True)
class MaterialSpec:
    id: str
    name: str
    prompt: str
    color: str
    palette_colors: tuple[str, ...]
    opacity: float
    mask_image: RgbaImage
    mask_weights: bytes
    reference: MaterialReferenceSpec | None = None

    @property
    def reference_image(self) -> MaterialReferenceSpec | None:
        return self.reference


@dataclass(frozen=True)
class ReferenceImageSpec:
    image: RgbaImage
    mode: str
    weight: float


@dataclass(frozen=True)
class GenerationSettings:
    steps: int
    strength: float
    guidance_scale: float
    seed: int
    interior_alpha_mode: str | None = None
    crop_detail_mode: str | None = None
    synthesis_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "steps": self.steps,
            "strength": self.strength,
            "guidance_scale": self.guidance_scale,
            "seed": self.seed,
        }
        if self.interior_alpha_mode is not None:
            out["interior_alpha_mode"] = self.interior_alpha_mode
        if self.crop_detail_mode is not None:
            out["crop_detail_mode"] = self.crop_detail_mode
        if self.synthesis_mode is not None:
            out["synthesis_mode"] = self.synthesis_mode
        return out


@dataclass(frozen=True)
class MockFaultSpec:
    delay_ms: int = 0
    queue_delay_ms: int = 0
    fault: str | None = None

    def is_active(self) -> bool:
        return self.delay_ms > 0 or self.queue_delay_ms > 0 or self.fault is not None


@dataclass(frozen=True)
class SuggestPromptsRequest:
    """Validated POST /suggest-prompts request payload (Issue #158)."""

    field_kind: str
    current_text: str = ""
    material_name: str = ""
    global_style: str = ""
    previous_suggestions: tuple[str, ...] = ()
    user_language: str = "ja"
    request_id: str | None = None
    max_phrase_length: int = 36


@dataclass(frozen=True)
class GenerateRequest:
    request_id: str
    layer_id: str
    edit_revision: int
    mode: str
    image: RgbaImage
    global_prompt: str
    negative_prompt: str
    materials: tuple[MaterialSpec, ...]
    region_mask_image: RgbaImage | None
    region_mask_weights: bytes | None
    reference_image: ReferenceImageSpec | None
    settings: GenerationSettings
    mock: MockFaultSpec = field(default_factory=MockFaultSpec)
    warnings: tuple[str, ...] = ()
    phase: str | None = None
    stream_mode: str | None = None

    @property
    def wants_stream_preview(self) -> bool:
        """True when request asks for Condition C StreamDiffusion batched denoising."""
        if self.phase == "pen_up_final":
            return False
        return self.mode == "stream_preview" or (
            self.mode == "preview" and self.stream_mode == "stream_diffusion"
        )

    @property
    def is_pen_up_final(self) -> bool:
        """True when request signals a Condition C pen-up high-detail handoff."""
        return self.phase == "pen_up_final"


@dataclass(frozen=True)
class StageTimings:
    queue_ms: float
    preprocess_ms: float
    gpu_ms: float
    encode_ms: float
    total_ms: float

    def to_dict(self) -> dict[str, float]:
        return {
            "queue_ms": round(self.queue_ms, 3),
            "preprocess_ms": round(self.preprocess_ms, 3),
            "gpu_ms": round(self.gpu_ms, 3),
            "encode_ms": round(self.encode_ms, 3),
            "total_ms": round(self.total_ms, 3),
        }


FAST_PNG_MODES = frozenset({"preview", "stream_preview"})
FAST_PNG_COMPRESS_LEVEL = 1
DEFAULT_PNG_COMPRESS_LEVEL = 6


def png_compress_level_for_mode(
    mode: str,
    compress_level: int | None = None,
) -> int:
    """Resolve lossless PNG zlib compression level for a generation mode."""
    if compress_level is not None:
        if (
            isinstance(compress_level, bool)
            or not isinstance(compress_level, int)
            or not (0 <= compress_level <= 9)
        ):
            raise ValueError(
                f"compress_level must be an integer in 0..9, got {compress_level!r}"
            )
        return compress_level
    return FAST_PNG_COMPRESS_LEVEL if mode in FAST_PNG_MODES else DEFAULT_PNG_COMPRESS_LEVEL


@dataclass(frozen=True)
class GenerateResponse:
    request_id: str
    layer_id: str
    edit_revision: int
    mode: str
    status: str
    image: RgbaImage
    applied_settings: dict[str, Any]
    timings: StageTimings
    warnings: tuple[str, ...] = ()

    def to_dict(
        self,
        *,
        image_png_base64: str | None = None,
        compress_level: int | None = None,
    ) -> dict[str, Any]:
        if image_png_base64 is not None:
            encoded = image_png_base64
        else:
            level = png_compress_level_for_mode(self.mode, compress_level=compress_level)
            encoded = self.image.to_base64(compress_level=level)
        return {
            "api_version": API_VERSION,
            "request_id": self.request_id,
            "layer_id": self.layer_id,
            "edit_revision": self.edit_revision,
            "mode": self.mode,
            "status": self.status,
            "width": self.image.width,
            "height": self.image.height,
            "image_png_base64": encoded,
            "applied_settings": copy.deepcopy(self.applied_settings),
            "timings": self.timings.to_dict(),
            "warnings": list(self.warnings),
        }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _require_non_empty_str(
    payload: dict[str, Any],
    field_name: str,
    *,
    max_len: int = 128,
    request_id: str | None = None,
) -> str:
    if field_name not in payload or payload[field_name] is None:
        raise ApiError(
            400,
            "MISSING_FIELD",
            f"Missing required field '{field_name}'",
            details={"field": field_name},
            request_id=request_id,
        )
    val = payload[field_name]
    if not isinstance(val, str):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            f"Field '{field_name}' must be a string",
            details={"field": field_name, "expected": "string"},
            request_id=request_id,
        )
    if not val.strip() or len(val) > max_len:
        raise ApiError(
            400,
            "INVALID_FIELD_VALUE",
            f"Field '{field_name}' must be a non-empty string up to {max_len} characters",
            details={"field": field_name, "max_length": max_len},
            request_id=request_id,
        )
    return val


def _optional_str(
    payload: dict[str, Any],
    field_name: str,
    *,
    max_len: int = 4000,
    request_id: str | None = None,
) -> str:
    if field_name not in payload or payload[field_name] is None:
        return ""
    val = payload[field_name]
    if not isinstance(val, str):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            f"Field '{field_name}' must be a string",
            details={"field": field_name, "expected": "string"},
            request_id=request_id,
        )
    if len(val) > max_len:
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Field '{field_name}' exceeds maximum length of {max_len} characters",
            details={"field": field_name, "max_length": max_len},
            request_id=request_id,
        )
    return val


def _decode_png_field(
    b64_value: Any,
    field_name: str,
    *,
    max_pixels: int,
    request_id: str | None = None,
) -> RgbaImage:
    if not isinstance(b64_value, str):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            f"Field '{field_name}' must be a Base64 PNG string",
            details={"field": field_name, "expected": "string"},
            request_id=request_id,
        )
    try:
        return RgbaImage.from_base64(b64_value, max_pixels=max_pixels)
    except Base64DecodeError as exc:
        raise ApiError(
            400,
            "INVALID_BASE64",
            f"Field '{field_name}' is not valid raw Base64 PNG data: {exc}",
            details={"field": field_name},
            request_id=request_id,
        ) from exc
    except PngDecodeError as exc:
        raise ApiError(
            400,
            "INVALID_PNG",
            f"Field '{field_name}' is not a valid PNG image: {exc}",
            details={"field": field_name},
            request_id=request_id,
        ) from exc


def _check_resolution(
    img: RgbaImage,
    field_name: str,
    capabilities: dict[str, Any],
    *,
    request_id: str | None = None,
) -> None:
    res = capabilities["resolution"]
    min_w, min_h = int(res["min_width"]), int(res["min_height"])
    max_w, max_h = int(res["max_width"]), int(res["max_height"])
    if not (min_w <= img.width <= max_w and min_h <= img.height <= max_h):
        raise ApiError(
            422,
            "UNSUPPORTED_RESOLUTION",
            (
                f"Field '{field_name}' dimensions ({img.width}x{img.height}) are outside "
                f"supported bounds ({min_w}x{min_h}..{max_w}x{max_h})"
            ),
            details={
                "field": field_name,
                "width": img.width,
                "height": img.height,
                "min_width": min_w,
                "min_height": min_h,
                "max_width": max_w,
                "max_height": max_h,
            },
            request_id=request_id,
        )


def _validate_hex_color(value: Any, field_name: str, *, request_id: str | None) -> str:
    if not isinstance(value, str) or not HEX_COLOR_PATTERN.match(value):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Field '{field_name}' must be a hex color like '#8B5A2B'",
            details={"field": field_name, "value": value},
            request_id=request_id,
        )
    return value.upper()


def _parse_header_int(raw: str, header_name: str, *, request_id: str | None) -> int:
    try:
        val = int(raw.strip())
    except ValueError as exc:
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Header '{header_name}' must be a non-negative integer",
            details={"header": header_name, "value": raw},
            request_id=request_id,
        ) from exc
    if val < 0 or val > 60_000:
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Header '{header_name}' must be between 0 and 60000 ms",
            details={"header": header_name, "value": val},
            request_id=request_id,
        )
    return val


def parse_suggest_prompts_request(
    payload: Any,
    capabilities: dict[str, Any],
) -> SuggestPromptsRequest:
    """Validate a POST /suggest-prompts JSON payload into a SuggestPromptsRequest."""
    early_req_id: str | None = None
    if isinstance(payload, dict):
        raw_early = payload.get("request_id")
        if isinstance(raw_early, str) and raw_early:
            early_req_id = raw_early

    features = capabilities.get("features", {}) if isinstance(capabilities, dict) else {}
    if not bool(features.get("prompt_suggestions", False)):
        raise ApiError(
            422,
            "UNSUPPORTED_FEATURE",
            "Prompt suggestions are disabled on this server (start with --enable-prompt-suggestions)",
            retryable=False,
            details={"feature": "prompt_suggestions", "endpoint": "/suggest-prompts"},
            request_id=early_req_id,
        )

    if not isinstance(payload, dict):
        raise ApiError(
            400,
            "INVALID_JSON",
            "Request body must be a JSON object",
        )

    if not ALLOWED_PROMPT_SUGGESTION_KEYS.issuperset(payload.keys()):
        unknown_keys = sorted(set(payload.keys()) - ALLOWED_PROMPT_SUGGESTION_KEYS)
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Unknown field(s) in /suggest-prompts payload: {', '.join(unknown_keys)}",
            details={"unknown_fields": unknown_keys},
            request_id=early_req_id,
        )

    request_id: str | None = None
    raw_req_id = payload.get("request_id")
    if raw_req_id is not None:
        if not isinstance(raw_req_id, str):
            raise ApiError(
                400,
                "INVALID_FIELD_TYPE",
                "Field 'request_id' must be a string",
                details={"field": "request_id", "expected": "string"},
            )
        if not raw_req_id.strip() or len(raw_req_id) > 128 or not REQUEST_ID_PATTERN.match(raw_req_id):
            raise ApiError(
                400,
                "INVALID_FIELD_VALUE",
                "Field 'request_id' may only contain ASCII letters, digits, '.', '_', ':', or '-'",
                details={"field": "request_id"},
            )
        request_id = raw_req_id

    if "field_kind" not in payload or payload["field_kind"] is None:
        raise ApiError(
            400,
            "MISSING_FIELD",
            "Missing required field 'field_kind'",
            details={"field": "field_kind"},
            request_id=request_id,
        )
    raw_field_kind = payload["field_kind"]
    if not isinstance(raw_field_kind, str):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            "Field 'field_kind' must be a string",
            details={"field": "field_kind", "expected": "string"},
            request_id=request_id,
        )
    if raw_field_kind not in VALID_PROMPT_SUGGESTION_FIELD_KINDS:
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Field 'field_kind' must be one of {list(VALID_PROMPT_SUGGESTION_FIELD_KINDS)}",
            details={
                "field": "field_kind",
                "value": raw_field_kind,
                "supported_field_kinds": list(VALID_PROMPT_SUGGESTION_FIELD_KINDS),
            },
            request_id=request_id,
        )

    current_text = _optional_str(payload, "current_text", max_len=4000, request_id=request_id)
    material_name = _optional_str(payload, "material_name", max_len=256, request_id=request_id)
    global_style = _optional_str(payload, "global_style", max_len=4000, request_id=request_id)
    user_language = _optional_str(payload, "user_language", max_len=32, request_id=request_id).strip()
    if not user_language:
        user_language = "ja"

    # Validate optional client hint field if present (server still resolves language deterministically).
    _optional_str(payload, "detected_language", max_len=32, request_id=request_id)

    raw_prev = payload.get("previous_suggestions")
    previous_suggestions: list[str] = []
    if raw_prev is not None:
        if not isinstance(raw_prev, list):
            raise ApiError(
                400,
                "INVALID_FIELD_TYPE",
                "Field 'previous_suggestions' must be an array of strings",
                details={"field": "previous_suggestions", "expected": "array"},
                request_id=request_id,
            )
        if len(raw_prev) > 64:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Field 'previous_suggestions' exceeds maximum length of 64 entries",
                details={"field": "previous_suggestions", "max_items": 64, "received": len(raw_prev)},
                request_id=request_id,
            )
        for idx, item in enumerate(raw_prev):
            if not isinstance(item, str):
                raise ApiError(
                    400,
                    "INVALID_FIELD_TYPE",
                    f"Field 'previous_suggestions[{idx}]' must be a string",
                    details={"field": f"previous_suggestions[{idx}]", "expected": "string"},
                    request_id=request_id,
                )
            if len(item) > 256:
                raise ApiError(
                    422,
                    "UNSUPPORTED_SETTING",
                    f"Field 'previous_suggestions[{idx}]' exceeds maximum length of 256 characters",
                    details={"field": f"previous_suggestions[{idx}]", "max_length": 256},
                    request_id=request_id,
                )
            cleaned = item.strip()
            if cleaned:
                previous_suggestions.append(cleaned)

    raw_max_len = payload.get("max_phrase_length", 36)
    if raw_max_len is None:
        max_phrase_length = 36
    elif not _is_int(raw_max_len):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            "Field 'max_phrase_length' must be an integer",
            details={"field": "max_phrase_length", "expected": "integer"},
            request_id=request_id,
        )
    elif not (8 <= int(raw_max_len) <= 120):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            "Field 'max_phrase_length' must be between 8 and 120",
            details={"field": "max_phrase_length", "value": raw_max_len, "min": 8, "max": 120},
            request_id=request_id,
        )
    else:
        max_phrase_length = int(raw_max_len)

    return SuggestPromptsRequest(
        field_kind=raw_field_kind,
        current_text=current_text,
        material_name=material_name,
        global_style=global_style,
        previous_suggestions=tuple(previous_suggestions),
        user_language=user_language,
        request_id=request_id,
        max_phrase_length=max_phrase_length,
    )


def parse_generate_request(
    payload: Any,
    capabilities: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> GenerateRequest:
    """Validate and decode a POST /generate JSON payload into a GenerateRequest."""
    if not isinstance(payload, dict):
        raise ApiError(
            400,
            "INVALID_JSON",
            "Request body must be a JSON object",
        )

    # Extract request_id early so downstream errors can echo it back.
    raw_req_id = payload.get("request_id")
    early_req_id = raw_req_id if isinstance(raw_req_id, str) and raw_req_id else None

    if not ALLOWED_GENERATE_TOP_KEYS.issuperset(payload.keys()):
        unknown_top = sorted(set(payload.keys()) - ALLOWED_GENERATE_TOP_KEYS)
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Unknown top-level field(s): {', '.join(unknown_top)}",
            details={"unknown_fields": unknown_top},
            request_id=early_req_id,
        )

    request_id = _require_non_empty_str(payload, "request_id", max_len=128, request_id=early_req_id)
    if not REQUEST_ID_PATTERN.match(request_id):
        raise ApiError(
            400,
            "INVALID_FIELD_VALUE",
            "Field 'request_id' may only contain ASCII letters, digits, '.', '_', ':', or '-'",
            details={"field": "request_id"},
            request_id=request_id,
        )

    layer_id = _require_non_empty_str(payload, "layer_id", max_len=128, request_id=request_id)

    if "edit_revision" not in payload or payload["edit_revision"] is None:
        raise ApiError(
            400,
            "MISSING_FIELD",
            "Missing required field 'edit_revision'",
            details={"field": "edit_revision"},
            request_id=request_id,
        )
    edit_revision = payload["edit_revision"]
    if not _is_int(edit_revision) or edit_revision < 0:
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            "Field 'edit_revision' must be a non-negative integer",
            details={"field": "edit_revision", "expected": "integer >= 0"},
            request_id=request_id,
        )

    mode = _require_non_empty_str(payload, "mode", max_len=32, request_id=request_id)
    modes_cap = capabilities.get("modes", {})
    if mode not in modes_cap or not modes_cap[mode].get("supported", False):
        raise ApiError(
            422,
            "UNSUPPORTED_MODE",
            f"Unsupported generation mode '{mode}'",
            details={"field": "mode", "mode": mode, "supported_modes": sorted(modes_cap.keys())},
            request_id=request_id,
        )
    mode_cap = modes_cap[mode]
    fallback_mode_name = mode_cap.get("fallback_mode")
    fallback_cap = (
        modes_cap.get(fallback_mode_name, {})
        if isinstance(fallback_mode_name, str) and isinstance(modes_cap.get(fallback_mode_name), dict)
        else {}
    )

    # Optional Issue #108 stream preview tags sent by StreamPreviewController (phase, stream_mode)
    stream_supported = _capabilities_support_stream_preview(capabilities)
    raw_phase = payload.get("phase")
    phase: str | None = None
    if raw_phase is not None:
        if not stream_supported:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Field 'phase' requires stream preview support (--enable-stream-preview)",
                details={"field": "phase"},
                request_id=request_id,
            )
        if not isinstance(raw_phase, str) or raw_phase not in VALID_STREAM_PHASES:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Field 'phase' must be one of {list(VALID_STREAM_PHASES)}",
                details={
                    "field": "phase",
                    "value": raw_phase if isinstance(raw_phase, str) else type(raw_phase).__name__,
                    "supported_phases": list(VALID_STREAM_PHASES),
                },
                request_id=request_id,
            )
        phase = raw_phase

    raw_stream_mode = payload.get("stream_mode")
    stream_mode: str | None = None
    if raw_stream_mode is not None:
        if not stream_supported:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Field 'stream_mode' requires stream preview support (--enable-stream-preview)",
                details={"field": "stream_mode"},
                request_id=request_id,
            )
        if not isinstance(raw_stream_mode, str) or raw_stream_mode not in VALID_STREAM_MODES:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Field 'stream_mode' must be one of {list(VALID_STREAM_MODES)}",
                details={
                    "field": "stream_mode",
                    "value": (
                        raw_stream_mode
                        if isinstance(raw_stream_mode, str)
                        else type(raw_stream_mode).__name__
                    ),
                    "supported_stream_modes": list(VALID_STREAM_MODES),
                },
                request_id=request_id,
            )
        if mode == "finish" and raw_stream_mode == "stream_diffusion":
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "stream_mode='stream_diffusion' is not supported in 'finish' mode",
                details={"field": "stream_mode", "mode": mode, "value": raw_stream_mode},
                request_id=request_id,
            )
        stream_mode = raw_stream_mode

    if "image_png_base64" not in payload or payload["image_png_base64"] is None:
        raise ApiError(
            400,
            "MISSING_FIELD",
            "Missing required field 'image_png_base64'",
            details={"field": "image_png_base64"},
            request_id=request_id,
        )

    max_pixels = int(capabilities["resolution"]["max_width"]) * int(
        capabilities["resolution"]["max_height"]
    )
    # Allow decoding slightly above max_resolution so resolution bounds report 422 instead of 400.
    decode_pixel_cap = max(max_pixels * 4, 4096 * 4096)
    image = _decode_png_field(
        payload["image_png_base64"],
        "image_png_base64",
        max_pixels=decode_pixel_cap,
        request_id=request_id,
    )
    _check_resolution(image, "image_png_base64", capabilities, request_id=request_id)
    image = image.normalize_transparent()

    global_prompt = _optional_str(payload, "global_prompt", request_id=request_id)
    negative_prompt = _optional_str(payload, "negative_prompt", request_id=request_id)

    warnings: list[str] = []
    if negative_prompt and not mode_cap.get("supports_negative_prompt", True):
        warnings.append(
            f"negative_prompt is not supported in '{mode}' mode on this server and will be ignored"
        )

    # Materials
    raw_materials = payload.get("materials")
    materials: list[MaterialSpec] = []
    if raw_materials is not None:
        if not isinstance(raw_materials, list):
            raise ApiError(
                400,
                "INVALID_FIELD_TYPE",
                "Field 'materials' must be an array",
                details={"field": "materials", "expected": "array"},
                request_id=request_id,
            )
        max_materials = int(capabilities.get("materials", {}).get("max_materials", 16))
        if len(raw_materials) > max_materials:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Too many materials ({len(raw_materials)}); maximum is {max_materials}",
                details={"field": "materials", "count": len(raw_materials), "max": max_materials},
                request_id=request_id,
            )
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_materials):
            prefix = f"materials[{idx}]"
            if not isinstance(item, dict):
                raise ApiError(
                    400,
                    "INVALID_FIELD_TYPE",
                    f"'{prefix}' must be an object",
                    details={"field": prefix},
                    request_id=request_id,
                )
            if not ALLOWED_MATERIAL_KEYS.issuperset(item.keys()):
                unknown_mat = sorted(set(item.keys()) - ALLOWED_MATERIAL_KEYS)
                raise ApiError(
                    422,
                    "UNSUPPORTED_SETTING",
                    f"Unknown field(s) in '{prefix}': {', '.join(unknown_mat)}",
                    details={"field": prefix, "unknown_fields": unknown_mat},
                    request_id=request_id,
                )
            mat_id = _require_non_empty_str(item, "id", max_len=64, request_id=request_id)
            if mat_id in seen_ids:
                raise ApiError(
                    422,
                    "UNSUPPORTED_SETTING",
                    f"Duplicate material id '{mat_id}'",
                    details={"field": f"{prefix}.id", "material_id": mat_id},
                    request_id=request_id,
                )
            seen_ids.add(mat_id)
            mat_name = _require_non_empty_str(item, "name", max_len=128, request_id=request_id)
            mat_prompt = _optional_str(item, "prompt", max_len=2000, request_id=request_id)
            if "color" not in item or item["color"] is None:
                raise ApiError(
                    400,
                    "MISSING_FIELD",
                    f"Missing required field '{prefix}.color'",
                    details={"field": f"{prefix}.color"},
                    request_id=request_id,
                )
            mat_color = _validate_hex_color(
                item["color"], f"{prefix}.color", request_id=request_id
            )
            raw_palette = item.get("palette_colors")
            if raw_palette is None:
                palette_colors = (mat_color,)
            else:
                if not isinstance(raw_palette, list) or len(raw_palette) == 0:
                    raise ApiError(
                        422,
                        "UNSUPPORTED_SETTING",
                        f"'{prefix}.palette_colors' must be a non-empty array of hex colors",
                        details={"field": f"{prefix}.palette_colors"},
                        request_id=request_id,
                    )
                palette_colors = tuple(
                    _validate_hex_color(
                        c, f"{prefix}.palette_colors[{ci}]", request_id=request_id
                    )
                    for ci, c in enumerate(raw_palette)
                )
            raw_opacity = item.get("opacity", 1.0)
            if not _is_number(raw_opacity) or not (0.0 <= float(raw_opacity) <= 1.0):
                raise ApiError(
                    422,
                    "UNSUPPORTED_SETTING",
                    f"'{prefix}.opacity' must be a number between 0.0 and 1.0",
                    details={"field": f"{prefix}.opacity", "value": raw_opacity},
                    request_id=request_id,
                )
            mat_opacity = float(raw_opacity)
            if "mask_png_base64" not in item or item["mask_png_base64"] is None:
                raise ApiError(
                    400,
                    "MISSING_FIELD",
                    f"Missing required field '{prefix}.mask_png_base64'",
                    details={"field": f"{prefix}.mask_png_base64"},
                    request_id=request_id,
                )
            mask_img = _decode_png_field(
                item["mask_png_base64"],
                f"{prefix}.mask_png_base64",
                max_pixels=decode_pixel_cap,
                request_id=request_id,
            )
            if mask_img.width != image.width or mask_img.height != image.height:
                raise ApiError(
                    422,
                    "MASK_DIMENSION_MISMATCH",
                    (
                        f"Material '{mat_id}' mask dimensions ({mask_img.width}x{mask_img.height}) "
                        f"do not match image dimensions ({image.width}x{image.height})"
                    ),
                    details={
                        "field": f"{prefix}.mask_png_base64",
                        "material_id": mat_id,
                        "expected_width": image.width,
                        "expected_height": image.height,
                        "actual_width": mask_img.width,
                        "actual_height": mask_img.height,
                    },
                    request_id=request_id,
                )
            raw_mat_ref_short = item.get("reference")
            raw_mat_ref_long = item.get("reference_image")
            if raw_mat_ref_short is not None and raw_mat_ref_long is not None:
                raise ApiError(
                    422,
                    "UNSUPPORTED_SETTING",
                    f"Specify at most one of '{prefix}.reference' or '{prefix}.reference_image'",
                    details={"field": f"{prefix}.reference_image", "material_id": mat_id},
                    request_id=request_id,
                )
            raw_mat_ref = raw_mat_ref_long if raw_mat_ref_long is not None else raw_mat_ref_short
            mat_reference: MaterialReferenceSpec | None = None
            if raw_mat_ref is not None:
                from server.inference.material_reference import (
                    validate_material_reference_payload,
                )

                res_cap = capabilities["resolution"]
                mat_reference = validate_material_reference_payload(
                    raw_mat_ref,
                    mat_id,
                    max_width=int(res_cap["max_width"]),
                    max_height=int(res_cap["max_height"]),
                    request_id=request_id,
                )
            materials.append(
                MaterialSpec(
                    id=mat_id,
                    name=mat_name,
                    prompt=mat_prompt,
                    color=mat_color,
                    palette_colors=palette_colors,
                    opacity=mat_opacity,
                    mask_image=mask_img,
                    mask_weights=extract_mask_weights(mask_img),
                    reference=mat_reference,
                )
            )

    # Optional region mask (lasso)
    region_mask_image: RgbaImage | None = None
    region_mask_weights: bytes | None = None
    raw_region = payload.get("region_mask_png_base64")
    if raw_region is not None:
        region_supported = bool(mode_cap.get("supports_region_mask", True)) or bool(
            fallback_cap.get("supports_region_mask", False)
        )
        if not region_supported:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Region mask is not supported in '{mode}' mode",
                details={"field": "region_mask_png_base64"},
                request_id=request_id,
            )
        region_mask_image = _decode_png_field(
            raw_region,
            "region_mask_png_base64",
            max_pixels=decode_pixel_cap,
            request_id=request_id,
        )
        if region_mask_image.width != image.width or region_mask_image.height != image.height:
            raise ApiError(
                422,
                "MASK_DIMENSION_MISMATCH",
                (
                    f"Region mask dimensions ({region_mask_image.width}x{region_mask_image.height}) "
                    f"do not match image dimensions ({image.width}x{image.height})"
                ),
                details={
                    "field": "region_mask_png_base64",
                    "expected_width": image.width,
                    "expected_height": image.height,
                    "actual_width": region_mask_image.width,
                    "actual_height": region_mask_image.height,
                },
                request_id=request_id,
            )
        region_mask_weights = extract_mask_weights(region_mask_image)

    # Optional reference image
    reference_spec: ReferenceImageSpec | None = None
    raw_ref = payload.get("reference_image")
    if raw_ref is not None:
        ref_cap = capabilities.get("reference_image", {})
        ref_mode_supported = bool(mode_cap.get("supports_reference_image", True)) or bool(
            fallback_cap.get("supports_reference_image", False)
        )
        if not ref_cap.get("supported", False) or not ref_mode_supported:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Reference image is not supported by this server or mode",
                details={"field": "reference_image", "mode": mode},
                request_id=request_id,
            )
        if not isinstance(raw_ref, dict):
            raise ApiError(
                400,
                "INVALID_FIELD_TYPE",
                "Field 'reference_image' must be an object or null",
                details={"field": "reference_image"},
                request_id=request_id,
            )
        if not ALLOWED_REFERENCE_KEYS.issuperset(raw_ref.keys()):
            unknown_ref = sorted(set(raw_ref.keys()) - ALLOWED_REFERENCE_KEYS)
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Unknown field(s) in 'reference_image': {', '.join(unknown_ref)}",
                details={"field": "reference_image", "unknown_fields": unknown_ref},
                request_id=request_id,
            )
        if "image_png_base64" not in raw_ref or raw_ref["image_png_base64"] is None:
            raise ApiError(
                400,
                "MISSING_FIELD",
                "Missing required field 'reference_image.image_png_base64'",
                details={"field": "reference_image.image_png_base64"},
                request_id=request_id,
            )
        ref_img = _decode_png_field(
            raw_ref["image_png_base64"],
            "reference_image.image_png_base64",
            max_pixels=decode_pixel_cap,
            request_id=request_id,
        )
        _check_resolution(ref_img, "reference_image.image_png_base64", capabilities, request_id=request_id)
        ref_mode = raw_ref.get("mode", "style")
        supported_ref_modes = ref_cap.get("modes", ["style"])
        if not isinstance(ref_mode, str) or ref_mode not in supported_ref_modes:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Unsupported reference_image.mode '{ref_mode}'",
                details={
                    "field": "reference_image.mode",
                    "value": ref_mode,
                    "supported_modes": supported_ref_modes,
                },
                request_id=request_id,
            )
        ref_weight = raw_ref.get("weight", ref_cap.get("default_weight", 0.6))
        w_min = float(ref_cap.get("weight_min", 0.0))
        w_max = float(ref_cap.get("weight_max", 1.0))
        if not _is_number(ref_weight) or not (w_min <= float(ref_weight) <= w_max):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Field 'reference_image.weight' must be between {w_min} and {w_max}",
                details={"field": "reference_image.weight", "min": w_min, "max": w_max},
                request_id=request_id,
            )
        reference_spec = ReferenceImageSpec(
            image=ref_img.normalize_transparent(),
            mode=ref_mode,
            weight=float(ref_weight),
        )

    # Generation settings
    raw_settings = payload.get("settings")
    if raw_settings is None:
        raw_settings = {}
    elif not isinstance(raw_settings, dict):
        raise ApiError(
            400,
            "INVALID_FIELD_TYPE",
            "Field 'settings' must be an object",
            details={"field": "settings"},
            request_id=request_id,
        )
    if not ALLOWED_SETTINGS_KEYS.issuperset(raw_settings.keys()):
        unknown_settings = sorted(set(raw_settings.keys()) - ALLOWED_SETTINGS_KEYS)
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Unsupported setting(s): {', '.join(unknown_settings)}",
            details={"field": "settings", "unknown_fields": unknown_settings},
            request_id=request_id,
        )

    defaults = mode_cap["defaults"]
    limits = mode_cap["limits"]

    steps = raw_settings.get("steps", defaults["steps"])
    s_min, s_max = int(limits["steps"]["min"]), int(limits["steps"]["max"])
    if not _is_int(steps) or not (s_min <= steps <= s_max):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Setting 'steps' must be an integer between {s_min} and {s_max}",
            details={"field": "settings.steps", "value": steps, "min": s_min, "max": s_max},
            request_id=request_id,
        )

    strength = raw_settings.get("strength", defaults["strength"])
    st_min, st_max = float(limits["strength"]["min"]), float(limits["strength"]["max"])
    if not _is_number(strength) or not (st_min <= float(strength) <= st_max):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Setting 'strength' must be a number between {st_min} and {st_max}",
            details={"field": "settings.strength", "value": strength, "min": st_min, "max": st_max},
            request_id=request_id,
        )

    guidance_scale = raw_settings.get("guidance_scale", defaults["guidance_scale"])
    g_min, g_max = float(limits["guidance_scale"]["min"]), float(limits["guidance_scale"]["max"])
    if not _is_number(guidance_scale) or not (g_min <= float(guidance_scale) <= g_max):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            f"Setting 'guidance_scale' must be a number between {g_min} and {g_max}",
            details={
                "field": "settings.guidance_scale",
                "value": guidance_scale,
                "min": g_min,
                "max": g_max,
            },
            request_id=request_id,
        )

    seed = raw_settings.get("seed", defaults["seed"])
    if not _is_int(seed) or not (0 <= seed <= 2**32 - 1):
        raise ApiError(
            422,
            "UNSUPPORTED_SETTING",
            "Setting 'seed' must be an integer between 0 and 4294967295",
            details={"field": "settings.seed", "value": seed, "min": 0, "max": 2**32 - 1},
            request_id=request_id,
        )

    raw_interior_alpha = raw_settings.get("interior_alpha_mode")
    interior_alpha_mode: str | None = None
    if raw_interior_alpha is not None:
        if (
            not isinstance(raw_interior_alpha, str)
            or raw_interior_alpha not in VALID_INTERIOR_ALPHA_MODES
        ):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Setting 'interior_alpha_mode' must be one of {list(VALID_INTERIOR_ALPHA_MODES)}",
                details={
                    "field": "settings.interior_alpha_mode",
                    "value": (
                        raw_interior_alpha
                        if isinstance(raw_interior_alpha, str)
                        else type(raw_interior_alpha).__name__
                    ),
                    "supported_modes": list(VALID_INTERIOR_ALPHA_MODES),
                },
                request_id=request_id,
            )
        interior_alpha_mode = raw_interior_alpha

    raw_crop_detail = raw_settings.get("crop_detail_mode")
    crop_detail_mode: str | None = None
    if raw_crop_detail is not None:
        if (
            not isinstance(raw_crop_detail, str)
            or raw_crop_detail not in VALID_CROP_DETAIL_MODES
        ):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Setting 'crop_detail_mode' must be one of {list(VALID_CROP_DETAIL_MODES)}",
                details={
                    "field": "settings.crop_detail_mode",
                    "value": (
                        raw_crop_detail
                        if isinstance(raw_crop_detail, str)
                        else type(raw_crop_detail).__name__
                    ),
                    "supported_modes": list(VALID_CROP_DETAIL_MODES),
                },
                request_id=request_id,
            )
        crop_detail_mode = raw_crop_detail

    raw_synthesis_mode = raw_settings.get("synthesis_mode")
    synthesis_mode: str | None = None
    if raw_synthesis_mode is not None:
        if (
            not isinstance(raw_synthesis_mode, str)
            or raw_synthesis_mode not in VALID_SYNTHESIS_MODES
        ):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Setting 'synthesis_mode' must be one of {list(VALID_SYNTHESIS_MODES)}",
                details={
                    "field": "settings.synthesis_mode",
                    "value": (
                        raw_synthesis_mode
                        if isinstance(raw_synthesis_mode, str)
                        else type(raw_synthesis_mode).__name__
                    ),
                    "supported_modes": list(VALID_SYNTHESIS_MODES),
                },
                request_id=request_id,
            )
        synthesis_mode = raw_synthesis_mode

    settings = GenerationSettings(
        steps=int(steps),
        strength=float(strength),
        guidance_scale=float(guidance_scale),
        seed=int(seed),
        interior_alpha_mode=interior_alpha_mode,
        crop_detail_mode=crop_detail_mode,
        synthesis_mode=synthesis_mode,
    )

    # Optional mock fault control (body + headers)
    norm_headers = {k.lower(): v for k, v in (headers or {}).items()}
    has_mock_headers = any(
        h in norm_headers
        for h in (
            "x-assetink-mock-delay-ms",
            "x-assetink-mock-queue-delay-ms",
            "x-assetink-mock-fault",
        )
    )
    raw_mock = payload.get("mock")
    mock_spec = MockFaultSpec()
    if raw_mock is not None or has_mock_headers:
        if not capabilities.get("features", {}).get("mock_fault_injection", False):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Mock fault-injection fields/headers are not supported on this server",
                details={"field": "mock"},
                request_id=request_id,
            )
        if raw_mock is not None and not isinstance(raw_mock, dict):
            raise ApiError(
                400,
                "INVALID_FIELD_TYPE",
                "Field 'mock' must be an object or null",
                details={"field": "mock"},
                request_id=request_id,
            )
        raw_mock_dict = raw_mock or {}
        if not ALLOWED_MOCK_KEYS.issuperset(raw_mock_dict.keys()):
            unknown_mock = sorted(set(raw_mock_dict.keys()) - ALLOWED_MOCK_KEYS)
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Unknown field(s) in 'mock': {', '.join(unknown_mock)}",
                details={"field": "mock", "unknown_fields": unknown_mock},
                request_id=request_id,
            )

        delay_ms = raw_mock_dict.get("delay_ms", 0)
        if "x-assetink-mock-delay-ms" in norm_headers:
            delay_ms = _parse_header_int(
                norm_headers["x-assetink-mock-delay-ms"],
                "X-AssetInk-Mock-Delay-Ms",
                request_id=request_id,
            )
        elif not _is_int(delay_ms) or not (0 <= delay_ms <= 60_000):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Field 'mock.delay_ms' must be an integer between 0 and 60000",
                details={"field": "mock.delay_ms", "value": delay_ms},
                request_id=request_id,
            )

        queue_delay_ms = raw_mock_dict.get("queue_delay_ms", 0)
        if "x-assetink-mock-queue-delay-ms" in norm_headers:
            queue_delay_ms = _parse_header_int(
                norm_headers["x-assetink-mock-queue-delay-ms"],
                "X-AssetInk-Mock-Queue-Delay-Ms",
                request_id=request_id,
            )
        elif not _is_int(queue_delay_ms) or not (0 <= queue_delay_ms <= 60_000):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                "Field 'mock.queue_delay_ms' must be an integer between 0 and 60000",
                details={"field": "mock.queue_delay_ms", "value": queue_delay_ms},
                request_id=request_id,
            )

        fault = raw_mock_dict.get("fault")
        if "x-assetink-mock-fault" in norm_headers and norm_headers["x-assetink-mock-fault"].strip():
            fault = norm_headers["x-assetink-mock-fault"].strip()
        if fault is not None and (not isinstance(fault, str) or fault not in VALID_MOCK_FAULTS):
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                f"Unsupported mock fault '{fault}'",
                details={"field": "mock.fault", "supported_faults": sorted(VALID_MOCK_FAULTS)},
                request_id=request_id,
            )
        mock_spec = MockFaultSpec(
            delay_ms=int(delay_ms),
            queue_delay_ms=int(queue_delay_ms),
            fault=fault,
        )

    return GenerateRequest(
        request_id=request_id,
        layer_id=layer_id,
        edit_revision=int(edit_revision),
        mode=mode,
        image=image,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        materials=tuple(materials),
        region_mask_image=region_mask_image,
        region_mask_weights=region_mask_weights,
        reference_image=reference_spec,
        settings=settings,
        mock=mock_spec,
        warnings=tuple(warnings),
        phase=phase,
        stream_mode=stream_mode,
    )


def serialize_generate_request(
    req: GenerateRequest,
    *,
    include_mock: bool = False,
    compress_level: int | None = None,
) -> dict[str, Any]:
    """Serialize a GenerateRequest back into a canonical JSON-compatible dict."""
    level = png_compress_level_for_mode(req.mode, compress_level=compress_level)
    payload: dict[str, Any] = {
        "request_id": req.request_id,
        "layer_id": req.layer_id,
        "edit_revision": req.edit_revision,
        "mode": req.mode,
        "image_png_base64": req.image.to_base64(compress_level=level),
        "global_prompt": req.global_prompt,
        "negative_prompt": req.negative_prompt,
        "materials": [
            {
                "id": m.id,
                "name": m.name,
                "prompt": m.prompt,
                "color": m.color,
                "palette_colors": list(m.palette_colors),
                "opacity": m.opacity,
                "mask_png_base64": m.mask_image.to_base64(compress_level=level),
                **(
                    {
                        "reference": {
                            "image_png_base64": m.reference.image.to_base64(compress_level=level),
                            "mode": m.reference.mode,
                            "weight": m.reference.weight,
                        }
                    }
                    if m.reference is not None
                    else {}
                ),
            }
            for m in req.materials
        ],
        "region_mask_png_base64": (
            req.region_mask_image.to_base64(compress_level=level)
            if req.region_mask_image is not None
            else None
        ),
        "reference_image": (
            {
                "image_png_base64": req.reference_image.image.to_base64(compress_level=level),
                "mode": req.reference_image.mode,
                "weight": req.reference_image.weight,
            }
            if req.reference_image is not None
            else None
        ),
        "settings": req.settings.to_dict(),
    }
    if req.phase is not None:
        payload["phase"] = req.phase
    if req.stream_mode is not None:
        payload["stream_mode"] = req.stream_mode
    if include_mock and req.mock.is_active():
        payload["mock"] = {
            "delay_ms": req.mock.delay_ms,
            "queue_delay_ms": req.mock.queue_delay_ms,
            "fault": req.mock.fault,
        }
    return payload


def parse_generate_response(payload: Any) -> GenerateResponse:
    """Validate and decode a POST /generate 200 JSON response (for tests/clients)."""
    if not isinstance(payload, dict):
        raise ValueError("Response payload must be a JSON object")
    required = (
        "api_version",
        "request_id",
        "layer_id",
        "edit_revision",
        "mode",
        "status",
        "width",
        "height",
        "image_png_base64",
        "applied_settings",
        "timings",
    )
    for key in required:
        if key not in payload:
            raise ValueError(f"Missing response field '{key}'")

    img = RgbaImage.from_base64(payload["image_png_base64"])
    if img.width != payload["width"] or img.height != payload["height"]:
        raise ValueError(
            f"Response width/height ({payload['width']}x{payload['height']}) "
            f"does not match decoded PNG ({img.width}x{img.height})"
        )
    timings_raw = payload["timings"]
    for tkey in ("queue_ms", "preprocess_ms", "gpu_ms", "encode_ms", "total_ms"):
        if tkey not in timings_raw or not _is_number(timings_raw[tkey]) or float(timings_raw[tkey]) < 0:
            raise ValueError(f"Invalid timing field 'timings.{tkey}'")
    timings = StageTimings(
        queue_ms=float(timings_raw["queue_ms"]),
        preprocess_ms=float(timings_raw["preprocess_ms"]),
        gpu_ms=float(timings_raw["gpu_ms"]),
        encode_ms=float(timings_raw["encode_ms"]),
        total_ms=float(timings_raw["total_ms"]),
    )
    return GenerateResponse(
        request_id=str(payload["request_id"]),
        layer_id=str(payload["layer_id"]),
        edit_revision=int(payload["edit_revision"]),
        mode=str(payload["mode"]),
        status=str(payload["status"]),
        image=img,
        applied_settings=dict(payload["applied_settings"]),
        timings=timings,
        warnings=tuple(payload.get("warnings", [])),
    )


class CorsPolicy:
    """Explicit origin allowlist with built-in loopback support for Mac Chrome/Safari."""

    def __init__(
        self,
        *,
        allowed_origins: list[str] | tuple[str, ...] = (),
        allow_loopback: bool = True,
    ) -> None:
        self.allowed_origins = frozenset(o.rstrip("/") for o in allowed_origins if o.strip())
        self.allow_loopback = allow_loopback

    def is_origin_allowed(self, origin: str | None) -> bool:
        if not origin:
            return False
        normalized = origin.rstrip("/")
        if normalized in self.allowed_origins:
            return True
        if not self.allow_loopback:
            return False
        parsed = urlparse(normalized)
        if parsed.scheme not in ("http", "https"):
            return False
        if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
            return False
        return parsed.hostname in ("127.0.0.1", "localhost", "::1")

    def response_headers(self, origin: str | None) -> dict[str, str]:
        headers = {"Vary": "Origin"}
        if origin and self.is_origin_allowed(origin):
            headers["Access-Control-Allow-Origin"] = origin.rstrip("/")
            headers["Access-Control-Allow-Methods"] = CORS_ALLOW_METHODS
            headers["Access-Control-Allow-Headers"] = CORS_ALLOW_HEADERS
            headers["Access-Control-Max-Age"] = "600"
            headers["Access-Control-Allow-Private-Network"] = "true"
        return headers
