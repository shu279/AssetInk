"""Resident FLUX 3 Image Klein inference engine adapter for AssetInk (Issue #159).

Implements the `InferenceEngine` protocol targeting `black-forest-labs/flux-3-image-klein`
(distilled) and its companion Prompt Upsampler (`black-forest-labs/flux-3-image-klein-pup`)
via Diffusers `ModularPipeline` (`from_pretrained()` -> `load_components()`) with clean
dependency/runtime gating so importing this module NEVER crashes on CPU-only or SDXL-only
servers.

Key Issue #159 / #155 / #156 / #149 / #346 guarantees:
- **Official Diffusers `ModularPipeline` support**:
  - Lazy structural init via `ModularPipeline.from_pretrained(...)` followed by explicit
    `pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})`.
  - Companion Prompt Upsampler (`flux-3-image-klein-pup`) support: separates and caches
    upsampled scene captions across live preview strokes (0 ms VLM overhead on repeated
    strokes when prompt/materials/reference are unchanged) while refreshing full VLM
    upsampling for `high_detail_preview` and `finish`.
  - Automatic GPU memory management via `ComponentsManager.enable_auto_cpu_offload(...)`
    when GPU VRAM is below 48 GiB (e.g., A100 40 GB), staying fully resident on 80 GB
    GPUs (e.g., H100 80 GB) to avoid unnecessary host transfers.
  - Native FLUX 3 single-pass multi-object conditioning using `<ref_image_0>` (sketch),
    optional `<ref_image_1>` (global Style Reference), and `0-1000` normalized
    `[y_min, x_min, y_max, x_max]` spatial bounding boxes so latency stays flat across
    material counts (`O(1)` passes instead of SDXL's `O(N)` regional passes).
  - Step-level cancellation via injected `CallbackOnStepEnd` modular block + inter-stage
    `cancel_event` guards and CUDA OOM cleanup.
  - Zero dependency on `material_texture_prior.py` (scheduled for removal in Issue #346).
- **Actionable runtime gating**: verifies `ModularPipeline` (or legacy FLUX 3 pipeline
  classes), PyTorch/Pillow presence, CUDA availability, and NVIDIA A100/H100 policy
  (`AGENTS.md`) at `load()` time, raising `Flux3DependencyError` with setup guidance for
  an isolated `.venv-flux3` environment (leaving the SDXL `.venv-gpu` untouched).
- **Unified conditioning contract (#155 / #156)**:
  - Hand-drawn layout, size, and base colors from `req.image` + `materials[].mask_weights`.
  - Object Palette shape & material prompts (`materials[].name`, `materials[].prompt`,
    translated offline from Japanese via `prompt_i18n`).
  - Shared scene style & lighting extracted from `req.global_prompt` (`#156`).
  - Optional **global** Style Reference ONLY (`req.reference_image`, `#155`).
  - Explicitly does **NOT** add or apply per-material reference image inputs; legacy
    saved `material.reference` payloads are safely ignored with a non-fatal warning.
- **Pixel-exact safety invariants**:
  - `0 px` uncommitted base image mutation (`req.image` is never modified).
  - `0 px` outside-lasso modification (`region_mask_weights == 0` stays byte-identical).
  - Straight-alpha RGBA compositing preserving canonical `(0, 0, 0, 0)` transparent
    pixels, fine transparent contours, lace openwork holes (`lace_mesh`), and glass
    translucency (`tinted_glass`) via `apply_interior_material_translucency`.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass, field
import gc
import hashlib
import inspect
import math
import re
import threading
import time
from typing import Any, Mapping, Sequence

from experiments.hf_revision import resolve_hf_commit_hash
from server.inference.base import (
    VALID_DTYPES,
    VALID_INTERIOR_ALPHA_MODES,
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
    check_allowed_gpu_name,
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.interior_alpha import (
    apply_interior_material_translucency,
    infer_material_translucency_mode,
)
from server.inference.prompt_i18n import (
    DEFAULT_FALLBACK_STYLE_PROMPT,
    translate_prompt_to_english,
)
from server.inference.regional import (
    RegionalConditioningPlan,
    build_regional_conditioning_plan,
    composite_regional_rgb,
)
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, MaterialSpec, ReferenceImageSpec

DEFAULT_FLUX3_MODEL_ID = "black-forest-labs/flux-3-image-klein"
DEFAULT_FLUX3_PUP_MODEL_ID = "black-forest-labs/flux-3-image-klein-pup"
VALID_FLUX3_BACKENDS: tuple[str, ...] = ("flux3_diffusers", "flux3_stub")
VALID_FLUX3_CPU_OFFLOAD_MODES: tuple[str, ...] = ("auto", "always", "never")
VALID_FLUX3_EXECUTION_STRATEGIES: tuple[str, ...] = (
    "auto",
    "single_pass_native",
    "regional_multidiffusion",
)
AUTO_CPU_OFFLOAD_VRAM_THRESHOLD_MB: float = 48.0 * 1024.0
FLUX3_PIPELINE_CANDIDATES: tuple[str, ...] = (
    "ModularPipeline",
    "Flux3Img2ImgPipeline",
    "Flux3KleinImg2ImgPipeline",
    "Flux3KleinPipeline",
    "Flux3ImagePipeline",
    "Flux3Pipeline",
)


class Flux3DependencyError(EngineLoadError):
    """Actionable RuntimeError raised when FLUX 3 pipeline / dedicated venv is unavailable."""


@dataclass(frozen=True)
class Flux3RuntimeAvailability:
    """Offline-safe runtime probe result for FLUX 3 execution readiness."""

    ready: bool
    torch_available: bool
    diffusers_available: bool
    pillow_available: bool
    flux3_pipeline_class: str | None
    cuda_available: bool
    cuda_device_count: int
    gpu_device_name: str | None
    gpu_policy_matched: str | None
    missing_reason: str | None
    remediation: str | None
    modular_pipeline_available: bool = False
    components_manager_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "torch_available": self.torch_available,
            "diffusers_available": self.diffusers_available,
            "pillow_available": self.pillow_available,
            "flux3_pipeline_class": self.flux3_pipeline_class,
            "modular_pipeline_available": self.modular_pipeline_available,
            "components_manager_available": self.components_manager_available,
            "cuda_available": self.cuda_available,
            "cuda_device_count": self.cuda_device_count,
            "gpu_device_name": self.gpu_device_name,
            "gpu_policy_matched": self.gpu_policy_matched,
            "missing_reason": self.missing_reason,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class Flux3EngineConfig:
    """Configuration for a resident FLUX 3 Image Klein engine bound to a single GPU."""

    backend: str = "flux3_diffusers"  # "flux3_diffusers" | "flux3_stub"
    model_id: str = DEFAULT_FLUX3_MODEL_ID
    model_revision: str | None = None
    device: str = "cuda:0"
    dtype: str = "bf16"
    local_files_only: bool = False
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    preview_steps: int = 4
    high_detail_preview_steps: int = 8
    finish_steps: int = 16
    preview_guidance_scale: float = 1.0
    high_detail_preview_guidance_scale: float = 2.0
    finish_guidance_scale: float = 3.5
    prompt_cache_maxsize: int = 32
    reference_cache_maxsize: int = 8
    max_cache_memory_mb: float = 512.0
    interior_alpha_mode: str = "auto"  # "preserve" | "lace_mesh" | "tinted_glass" | "auto"
    regional_feather_radius_px: int = 1
    stub_step_delay_ms: int = 0
    dedicated_venv_hint: str = ".venv-flux3"
    pipeline_class_override: str | None = None
    gpu_slot_id: str = "gpu0"
    prompt_upsampler_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID
    enable_prompt_upsampler: bool = True
    reuse_upsampled_prompt_in_preview: bool = True
    force_pup_on_finish: bool = True
    vae_fp32: bool = True
    cpu_offload: str = "auto"  # "auto" | "always" | "never"
    trust_remote_code: bool = True
    execution_strategy: str = "auto"  # "auto" | "single_pass_native" | "regional_multidiffusion"


@dataclass(frozen=True)
class SceneLightingDirective:
    """Shared scene lighting & atmosphere parsed from Global Prompt (#156)."""

    direction: str  # "left" | "right" | "top" | "bottom" | "back" | "front" | "ambient"
    temperature: str  # "warm" | "cool" | "neutral"
    hardness: str  # "soft" | "crisp" | "balanced"
    atmosphere_english: str
    signature: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "temperature": self.temperature,
            "hardness": self.hardness,
            "atmosphere_english": self.atmosphere_english,
            "signature": self.signature,
        }


@dataclass(frozen=True)
class Flux3ObjectLayoutHint:
    """Hand-drawn object spatial layout & base-color summary extracted from canvas."""

    material_id: str
    material_name: str
    material_prompt_en: str
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    centroid_norm: tuple[float, float]
    size_norm: tuple[float, float]
    pixel_count: int
    dominant_rgb: tuple[int, int, int]
    palette_colors: tuple[str, ...]
    opacity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "material_name": self.material_name,
            "material_prompt_en": self.material_prompt_en,
            "bbox": list(self.bbox),
            "centroid_norm": [round(self.centroid_norm[0], 4), round(self.centroid_norm[1], 4)],
            "size_norm": [round(self.size_norm[0], 4), round(self.size_norm[1], 4)],
            "pixel_count": self.pixel_count,
            "dominant_rgb": list(self.dominant_rgb),
            "palette_colors": list(self.palette_colors),
            "opacity": self.opacity,
        }


@dataclass(frozen=True)
class _CacheEntry:
    value: Any
    estimated_bytes: int
    lighting_signature: str | None = None
    reference_digest: str | None = None
    reference_bound: bool = False


def parse_cuda_device_index(device: str) -> int:
    """Extract numeric CUDA device index from strings like `'cuda'`, `'cuda:0'`, `'cuda:1'`."""
    cleaned = (device or "cuda:0").strip().lower()
    if cleaned == "cuda":
        return 0
    if cleaned.startswith("cuda:"):
        idx_str = cleaned.split(":", 1)[1].strip()
        try:
            idx = int(idx_str)
        except ValueError as exc:
            raise EngineLoadError(f"Invalid CUDA device specification '{device}'") from exc
        if idx < 0:
            raise EngineLoadError(f"CUDA device index must be >= 0, got '{device}'")
        return idx
    return 0


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024.0 * 1024.0), 2)


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = (hex_color or "").strip()
    if len(cleaned) == 7 and cleaned.startswith("#"):
        try:
            return (
                int(cleaned[1:3], 16),
                int(cleaned[3:5], 16),
                int(cleaned[5:7], 16),
            )
        except ValueError:
            pass
    return (160, 160, 160)


def _compute_image_digest(image: RgbaImage) -> str:
    h = hashlib.sha256()
    h.update(f"{image.width}x{image.height}:".encode("ascii"))
    h.update(image.pixels)
    return h.hexdigest()


def _compute_average_opaque_rgb(image: RgbaImage) -> tuple[int, int, int]:
    px = image.pixels
    n = image.width * image.height
    sr = sg = sb = count = 0
    for i in range(n):
        o = i * 4
        if px[o + 3] > 0:
            sr += px[o]
            sg += px[o + 1]
            sb += px[o + 2]
            count += 1
    if count == 0:
        return (128, 128, 128)
    return (sr // count, sg // count, sb // count)


# ---------------------------------------------------------------------------
# Scene lighting parser (#156 Global Prompt shared lighting cues)
# ---------------------------------------------------------------------------

_DIR_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("left", re.compile(r"(?:左から|左の窓|左側|\bfrom\s+the\s+left\b|\bleft\s+(?:window|light|side)\b)", re.I)),
    ("right", re.compile(r"(?:右から|右の窓|右側|\bfrom\s+the\s+right\b|\bright\s+(?:window|light|side)\b)", re.I)),
    ("top", re.compile(r"(?:上から|真上|天窓|\boverhead\b|\btop\s+light\b|\bfrom\s+above\b)", re.I)),
    ("back", re.compile(r"(?:逆光|後ろから|背面|\bbacklit\b|\bback\s+light\b|\brim\s+light\b)", re.I)),
    ("bottom", re.compile(r"(?:下から|\buplit\b|\bfrom\s+below\b)", re.I)),
)

_WARM_RE = re.compile(
    r"(?:夕方|夕暮れ|夕日|暖かい|温かい|暖色|黄金|キャンドル|ろうそく|日差し|午後|"
    r"\b(?:warm|sunset|golden|dusk|amber|candle|afternoon|sunlight|evening)\b)",
    re.I,
)
_COOL_RE = re.compile(
    r"(?:冷たい|寒色|青白い|月光|月明かり|夜|青み|雪明かり|"
    r"\b(?:cool|cold|moonlight|blue\s+light|icy|cyan|winter|night)\b)",
    re.I,
)
_SOFT_RE = re.compile(
    r"(?:柔らかい|やわらかい|穏やか|ふんわり|曇り|拡散|\b(?:soft|diffused|gentle|overcast)\b)",
    re.I,
)
_CRISP_RE = re.compile(
    r"(?:強い光|鋭い|くっきり|ドラマチック|直射|\b(?:hard|crisp|dramatic|sharp|direct)\b)",
    re.I,
)


def extract_scene_lighting_directive(global_prompt: str) -> SceneLightingDirective:
    """Parse shared scene lighting direction, temperature, and hardness from Global Prompt."""
    raw = (global_prompt or "").strip()
    translated = translate_prompt_to_english(raw) if raw else None
    en_text = translated.english if translated is not None else ""
    combined_search = f"{raw} {en_text}".strip()

    direction = "ambient"
    for dir_name, pattern in _DIR_PATTERNS:
        if pattern.search(combined_search):
            direction = dir_name
            break

    is_warm = bool(_WARM_RE.search(combined_search))
    is_cool = bool(_COOL_RE.search(combined_search))
    if is_cool and not is_warm:
        temperature = "cool"
    elif is_warm and not is_cool:
        temperature = "warm"
    else:
        temperature = "neutral"

    if _CRISP_RE.search(combined_search):
        hardness = "crisp"
    elif _SOFT_RE.search(combined_search):
        hardness = "soft"
    else:
        hardness = "balanced"

    clauses: list[str] = []
    if temperature != "neutral":
        clauses.append(f"{temperature} key lighting")
    if direction != "ambient":
        clauses.append(f"light entering from the {direction}")
    if hardness != "balanced":
        clauses.append(f"{hardness} cohesive shadows")
    if en_text:
        clauses.append(en_text)
    atmosphere = ", ".join(clauses) if clauses else DEFAULT_FALLBACK_STYLE_PROMPT

    sig_payload = f"{direction}|{temperature}|{hardness}|{raw}"
    sig = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
    return SceneLightingDirective(
        direction=direction,
        temperature=temperature,
        hardness=hardness,
        atmosphere_english=atmosphere,
        signature=sig,
    )


def extract_flux3_object_layouts(
    image: RgbaImage,
    materials: Sequence[MaterialSpec],
    *,
    region_mask_weights: bytes | None = None,
) -> tuple[Flux3ObjectLayoutHint, ...]:
    """Extract hand-drawn position, scale, and painted base color per Object Palette material."""
    w, h = image.width, image.height
    px = image.pixels
    hints: list[Flux3ObjectLayoutHint] = []

    for mat in materials:
        mw = mat.mask_weights
        x0, y0, x1, y1 = w, h, 0, 0
        sum_x = sum_y = 0.0
        sr = sg = sb = 0
        count = 0
        for y in range(h):
            row = y * w
            for x in range(w):
                idx = row + x
                if mw[idx] == 0:
                    continue
                if region_mask_weights is not None and region_mask_weights[idx] == 0:
                    continue
                o4 = idx * 4
                if px[o4 + 3] == 0:
                    continue
                if x < x0:
                    x0 = x
                if y < y0:
                    y0 = y
                if x + 1 > x1:
                    x1 = x + 1
                if y + 1 > y1:
                    y1 = y + 1
                sum_x += x + 0.5
                sum_y += y + 0.5
                sr += px[o4]
                sg += px[o4 + 1]
                sb += px[o4 + 2]
                count += 1

        if count == 0:
            continue

        raw_desc = mat.prompt.strip() or mat.name.strip()
        en_desc = translate_prompt_to_english(raw_desc).english if raw_desc else mat.id
        dom_rgb = (sr // count, sg // count, sb // count)
        hints.append(
            Flux3ObjectLayoutHint(
                material_id=mat.id,
                material_name=mat.name,
                material_prompt_en=en_desc,
                bbox=(x0, y0, x1, y1),
                centroid_norm=((sum_x / count) / float(w), (sum_y / count) / float(h)),
                size_norm=((x1 - x0) / float(w), (y1 - y0) / float(h)),
                pixel_count=count,
                dominant_rgb=dom_rgb,
                palette_colors=tuple(mat.palette_colors) if mat.palette_colors else (mat.color,),
                opacity=mat.opacity,
            )
        )
    return tuple(hints)


def to_flux3_bbox_1000(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """Convert pixel `(x0, y0, x1, y1)` bbox to FLUX 3's normalized `0-1000` `[y_min, x_min, y_max, x_max]`."""
    x0, y0, x1, y1 = bbox
    inv_w = 1000.0 / float(max(1, width))
    inv_h = 1000.0 / float(max(1, height))
    y_min = max(0, min(1000, int(round(y0 * inv_h))))
    x_min = max(0, min(1000, int(round(x0 * inv_w))))
    y_max = max(y_min, min(1000, int(round(y1 * inv_h))))
    x_max = max(x_min, min(1000, int(round(x1 * inv_w))))
    return (y_min, x_min, y_max, x_max)


def compose_flux3_native_prompt(
    *,
    lighting: SceneLightingDirective,
    object_layouts: Sequence[Flux3ObjectLayoutHint],
    canvas_width: int,
    canvas_height: int,
    material_interior_modes: Mapping[str, str],
    global_ref: ReferenceImageSpec | None,
    fallback_prompt: str = "",
) -> str:
    """Build a native FLUX 3 Klein multi-image & `0-1000` layout editing prompt.

    Uses `<ref_image_0>` for the user's rough sketch (positions, proportions, and painted
    base colors), optional `<ref_image_1>` for the global Style Reference ONLY, and
    normalized `tgt_bbox [y_min, x_min, y_max, x_max]` spatial hints per Object Palette
    material so all objects render coherently in a single forward pass.
    """
    clauses: list[str] = [
        (
            "Transform the rough hand-drawn sketch in <ref_image_0> into a polished, "
            "game-ready 2D asset with convincing 3D volume, tactile material detail, and "
            "clean silhouettes. Follow <ref_image_0> for overall layout, scale, object "
            "placement, and painted base colors while naturally refining rough strokes "
            "into crisp, well-formed shapes."
        )
    ]

    scene_desc = lighting.atmosphere_english.strip() or fallback_prompt.strip()
    if scene_desc:
        clauses.append(f"Shared scene style and lighting: {scene_desc}.")

    if object_layouts:
        obj_parts: list[str] = []
        for hint in object_layouts:
            y_min, x_min, y_max, x_max = to_flux3_bbox_1000(
                hint.bbox, canvas_width, canvas_height
            )
            hex_color = hint.palette_colors[0] if hint.palette_colors else (
                f"#{hint.dominant_rgb[0]:02X}{hint.dominant_rgb[1]:02X}{hint.dominant_rgb[2]:02X}"
            )
            imode = material_interior_modes.get(hint.material_id, "preserve")
            if imode == "lace_mesh":
                mat_cue = "delicate embroidered lace with crisp open transparent mesh holes showing the plain white background through openings"
            elif imode == "tinted_glass":
                mat_cue = "translucent thick glass with crisp specular highlights, window reflections, and realistic interior depth"
            else:
                mat_cue = "solid opaque material with crisp edges and believable surface texture"
            obj_parts.append(
                f"{hint.material_prompt_en} at tgt_bbox [{y_min}, {x_min}, {y_max}, {x_max}] "
                f"(base color {hex_color}; {mat_cue})"
            )
        clauses.append("Objects to render coherently together: " + "; ".join(obj_parts) + ".")
    elif fallback_prompt.strip():
        clauses.append(f"Subject details: {fallback_prompt.strip()}.")

    if global_ref is not None:
        w = float(global_ref.weight)
        strength_word = "strong" if w >= 0.7 else ("moderate" if w >= 0.35 else "subtle")
        clauses.append(
            f"Adopt the artistic rendering style, brushwork, surface finish, and color mood "
            f"from <ref_image_1> with {strength_word} stylistic fidelity, without copying "
            "unrelated subjects or layout from <ref_image_1>."
        )

    clauses.append(
        "Keep the empty studio backdrop outside the drawn objects completely clean, flat, "
        "and uniform pure white with zero stray background clutter or tinted halos around edges."
    )
    return " ".join(clauses)


# ---------------------------------------------------------------------------
# Bounded prompt & global Style Reference conditioning cache (#149 pattern)
# ---------------------------------------------------------------------------


def _estimate_object_bytes(obj: Any) -> int:
    """Estimate memory footprint in bytes for bounded cache accounting."""
    if obj is None:
        return 64
    if isinstance(obj, (bytes, bytearray)):
        return max(64, len(obj))
    if isinstance(obj, str):
        return max(64, len(obj.encode("utf-8")))
    nbytes = getattr(obj, "nbytes", None)
    if isinstance(nbytes, int) and nbytes >= 0:
        return max(64, nbytes)
    element_size = getattr(obj, "element_size", None)
    nelement = getattr(obj, "nelement", None)
    if callable(element_size) and callable(nelement):
        try:
            return max(64, int(element_size()) * int(nelement()))
        except Exception:
            pass
    if isinstance(obj, Mapping):
        return 128 + sum(_estimate_object_bytes(k) + _estimate_object_bytes(v) for k, v in obj.items())
    if isinstance(obj, (tuple, list)):
        return 64 + sum(_estimate_object_bytes(item) for item in obj)
    return 1024


class Flux3ConditioningCache:
    """Thread-safe bounded LRU cache for FLUX 3 prompt and global Style Reference conditioning.

    Follows Issue #149's bounded-memory reuse discipline and Issue #156/#159's strict
    invalidation rules:
    - Reuses encoded prompt conditioning and global Style Reference features across
      repeated incremental strokes when global prompt/lighting and global reference
      are unchanged.
    - Immediately invalidates scene-bound prompt entries when global lighting changes.
    - Immediately invalidates reference conditioning entries when the global Style
      Reference is replaced or cleared so stale references can NEVER leak.
    - Enforces strict upper bounds on both entry count and estimated memory bytes.
    """

    def __init__(
        self,
        *,
        max_prompt_entries: int = 32,
        max_ref_entries: int = 8,
        max_memory_mb: float = 512.0,
    ) -> None:
        if max_prompt_entries < 1 or max_ref_entries < 1:
            raise ValueError("Cache max entry limits must be >= 1")
        if max_memory_mb <= 0:
            raise ValueError("max_memory_mb must be > 0")
        self._max_prompt_entries = int(max_prompt_entries)
        self._max_ref_entries = int(max_ref_entries)
        self._max_memory_bytes = max(1024, int(max_memory_mb * 1024.0 * 1024.0))
        self._lock = threading.RLock()

        self._prompt_entries: OrderedDict[tuple[Any, ...], _CacheEntry] = OrderedDict()
        self._ref_entries: OrderedDict[tuple[Any, ...], _CacheEntry] = OrderedDict()
        self._total_bytes = 0

        self._active_lighting_signature: str | None = None
        self._active_reference_digest: str | None = None
        self._initialized = False

        self._prompt_hits = 0
        self._prompt_misses = 0
        self._ref_hits = 0
        self._ref_misses = 0
        self._lighting_invalidations = 0
        self._reference_invalidations = 0
        self._evictions = 0

    def sync_global_state(
        self,
        *,
        lighting_signature: str,
        reference_digest: str | None,
    ) -> dict[str, bool]:
        """Detect global lighting or global reference changes and invalidate stale entries."""
        with self._lock:
            if not self._initialized:
                self._active_lighting_signature = lighting_signature
                self._active_reference_digest = reference_digest
                self._initialized = True
                return {
                    "lighting_changed": False,
                    "reference_changed": False,
                    "dirty_all_objects": False,
                }

            lighting_changed = self._active_lighting_signature != lighting_signature
            reference_changed = self._active_reference_digest != reference_digest

            if lighting_changed:
                self._evict_all_prompt_locked()
                self._lighting_invalidations += 1

            if reference_changed:
                self._evict_all_ref_locked()
                self._reference_invalidations += 1

            self._active_lighting_signature = lighting_signature
            self._active_reference_digest = reference_digest
            return {
                "lighting_changed": lighting_changed,
                "reference_changed": reference_changed,
                "dirty_all_objects": lighting_changed or reference_changed,
            }

    def get_or_compute_prompt(
        self,
        key: tuple[Any, ...],
        compute_fn: Any,
        *,
        lighting_signature: str,
        reference_bound: bool = False,
    ) -> tuple[Any, bool]:
        """Return `(conditioning, cache_hit)` for prompt conditioning."""
        with self._lock:
            existing = self._prompt_entries.get(key)
            if existing is not None:
                self._prompt_entries.move_to_end(key)
                self._prompt_hits += 1
                return existing.value, True

        value = compute_fn()
        est = _estimate_object_bytes(value)
        with self._lock:
            self._prompt_misses += 1
            if key in self._prompt_entries:
                old = self._prompt_entries.pop(key)
                self._total_bytes = max(0, self._total_bytes - old.estimated_bytes)
            if est <= self._max_memory_bytes:
                self._prompt_entries[key] = _CacheEntry(
                    value=value,
                    estimated_bytes=est,
                    lighting_signature=lighting_signature,
                    reference_bound=reference_bound,
                )
                self._total_bytes += est
                self._enforce_bounds_locked()
        return value, False

    def get_or_compute_reference(
        self,
        key: tuple[Any, ...],
        compute_fn: Any,
        *,
        reference_digest: str,
    ) -> tuple[Any, bool]:
        """Return `(ref_conditioning, cache_hit)` for global Style Reference conditioning."""
        with self._lock:
            existing = self._ref_entries.get(key)
            if existing is not None:
                self._ref_entries.move_to_end(key)
                self._ref_hits += 1
                return existing.value, True

        value = compute_fn()
        est = _estimate_object_bytes(value)
        with self._lock:
            self._ref_misses += 1
            if key in self._ref_entries:
                old = self._ref_entries.pop(key)
                self._total_bytes = max(0, self._total_bytes - old.estimated_bytes)
            if est <= self._max_memory_bytes:
                self._ref_entries[key] = _CacheEntry(
                    value=value,
                    estimated_bytes=est,
                    reference_digest=reference_digest,
                )
                self._total_bytes += est
                self._enforce_bounds_locked()
        return value, False

    def invalidate_all(self, *, reason: str = "manual") -> int:
        """Clear all prompt & reference entries and reset active signatures."""
        _ = reason
        with self._lock:
            removed = len(self._prompt_entries) + len(self._ref_entries)
            self._prompt_entries.clear()
            self._ref_entries.clear()
            self._total_bytes = 0
            self._active_lighting_signature = None
            self._active_reference_digest = None
            self._initialized = False
            return removed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "prompt_hits": self._prompt_hits,
                "prompt_misses": self._prompt_misses,
                "ref_hits": self._ref_hits,
                "ref_misses": self._ref_misses,
                "lighting_invalidations": self._lighting_invalidations,
                "reference_invalidations": self._reference_invalidations,
                "evictions": self._evictions,
                "prompt_entries": len(self._prompt_entries),
                "ref_entries": len(self._ref_entries),
                "max_prompt_entries": self._max_prompt_entries,
                "max_ref_entries": self._max_ref_entries,
                "estimated_memory_bytes": self._total_bytes,
                "max_memory_bytes": self._max_memory_bytes,
                "active_lighting_signature": self._active_lighting_signature,
                "active_reference_digest": self._active_reference_digest,
            }

    def _evict_all_prompt_locked(self) -> None:
        for entry in self._prompt_entries.values():
            self._total_bytes = max(0, self._total_bytes - entry.estimated_bytes)
        self._prompt_entries.clear()

    def _evict_all_ref_locked(self) -> None:
        for entry in self._ref_entries.values():
            self._total_bytes = max(0, self._total_bytes - entry.estimated_bytes)
        self._ref_entries.clear()
        stale_prompt_keys = [
            k for k, entry in self._prompt_entries.items() if entry.reference_bound
        ]
        for k in stale_prompt_keys:
            evicted = self._prompt_entries.pop(k)
            self._total_bytes = max(0, self._total_bytes - evicted.estimated_bytes)

    def _enforce_bounds_locked(self) -> None:
        while len(self._prompt_entries) > self._max_prompt_entries:
            _, evicted = self._prompt_entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - evicted.estimated_bytes)
            self._evictions += 1
        while len(self._ref_entries) > self._max_ref_entries:
            _, evicted = self._ref_entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - evicted.estimated_bytes)
            self._evictions += 1
        while self._total_bytes > self._max_memory_bytes and (
            self._prompt_entries or self._ref_entries
        ):
            if self._prompt_entries:
                _, evicted = self._prompt_entries.popitem(last=False)
            else:
                _, evicted = self._ref_entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - evicted.estimated_bytes)
            self._evictions += 1


# ---------------------------------------------------------------------------
# Offline-safe runtime availability probe (zero eager GPU/diffusers imports)
# ---------------------------------------------------------------------------


def _resolve_flux3_pipeline_class(
    diffusers_mod: Any,
    override_name: str | None = None,
) -> tuple[str | None, Any | None]:
    names = (override_name,) if override_name else FLUX3_PIPELINE_CANDIDATES
    for cls_name in names:
        if not cls_name:
            continue
        cls = getattr(diffusers_mod, cls_name, None)
        if cls is not None:
            return cls_name, cls
    return None, None


def _filter_callable_kwargs(fn: Any, candidate_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by `fn`, preserving all when `**kwargs` exists."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(candidate_kwargs)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


def _walk_modular_denoise_loops(block: Any) -> list[Any]:
    """Locate denoising loop blocks inside a Diffusers ModularPipeline block tree."""
    found: list[Any] = []
    seen: set[int] = set()

    def _visit(node: Any) -> None:
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        sub_blocks = getattr(node, "sub_blocks", None)
        if isinstance(sub_blocks, Mapping):
            cls_name = type(node).__name__.lower()
            is_loop_cls = "loop" in cls_name or bool(getattr(node, "is_denoise_loop", False))
            has_denoiser = any(
                k in sub_blocks for k in ("denoiser", "denoise", "step")
            )
            if is_loop_cls and has_denoiser:
                found.append(node)
            for child in sub_blocks.values():
                _visit(child)

    _visit(block)
    return found


def _inject_modular_step_callback(blocks: Any, diffusers_mod: Any) -> bool:
    """Inject a `CallbackOnStepEnd` block into ModularPipeline denoising loops for cancellation."""
    loops = _walk_modular_denoise_loops(blocks)
    if not loops:
        return False

    cb_block: Any | None = None
    # Prefer official diffusers.modular_pipelines.ModularPipelineBlocks subclass when installed
    try:
        mp_mod = getattr(diffusers_mod, "modular_pipelines", None)
        if mp_mod is None and getattr(diffusers_mod, "__file__", None):
            import diffusers.modular_pipelines as mp_mod  # type: ignore[import-not-found]
        base_cls = getattr(mp_mod, "ModularPipelineBlocks", None) if mp_mod is not None else None
        input_param_cls = getattr(mp_mod, "InputParam", None) if mp_mod is not None else None
        if base_cls is not None and input_param_cls is not None:
            class _AssetInkModularStepCallback(base_cls):  # type: ignore[misc,valid-type]
                @property
                def inputs(self) -> list[Any]:
                    return [
                        input_param_cls(
                            "callback_on_step_end",
                            description="AssetInk step-end cancellation & progress callback",
                        ),
                        input_param_cls("latents", required=True),
                    ]

                def __call__(
                    self, components: Any, block_state: Any, i: int = 0, t: Any = None
                ) -> tuple[Any, Any]:
                    cb = getattr(block_state, "callback_on_step_end", None)
                    if cb is None and isinstance(block_state, Mapping):
                        cb = block_state.get("callback_on_step_end")
                    if callable(cb):
                        step_t = t if t is not None else getattr(block_state, "t", getattr(block_state, "timestep", None))
                        latents = (
                            block_state.get("latents")
                            if isinstance(block_state, Mapping)
                            else getattr(block_state, "latents", None)
                        )
                        outputs = cb(components, i, step_t, {"latents": latents})
                        if isinstance(outputs, Mapping) and "latents" in outputs:
                            if isinstance(block_state, Mapping) and hasattr(block_state, "__setitem__"):
                                block_state["latents"] = outputs["latents"]
                            else:
                                block_state.latents = outputs["latents"]
                    return components, block_state

            cb_block = _AssetInkModularStepCallback()
    except Exception:
        cb_block = None

    if cb_block is None:
        class _LightweightStepCallbackBlock:
            def __call__(
                self, components: Any, block_state: Any, i: int = 0, t: Any = None
            ) -> tuple[Any, Any]:
                cb = getattr(block_state, "callback_on_step_end", None)
                if cb is None and isinstance(block_state, Mapping):
                    cb = block_state.get("callback_on_step_end")
                if callable(cb):
                    step_t = t if t is not None else getattr(block_state, "t", getattr(block_state, "timestep", None))
                    latents = (
                        block_state.get("latents")
                        if isinstance(block_state, Mapping)
                        else getattr(block_state, "latents", None)
                    )
                    outputs = cb(components, i, step_t, {"latents": latents})
                    if isinstance(outputs, Mapping) and "latents" in outputs:
                        if isinstance(block_state, Mapping) and hasattr(block_state, "__setitem__"):
                            block_state["latents"] = outputs["latents"]
                        else:
                            block_state.latents = outputs["latents"]
                return components, block_state

        cb_block = _LightweightStepCallbackBlock()

    injected = False
    for loop in loops:
        sub_blocks = getattr(loop, "sub_blocks", None)
        if hasattr(sub_blocks, "__setitem__"):
            sub_blocks["assetink_cancel_callback"] = cb_block
            injected = True
    return injected


def _extract_first_pil_image(result: Any) -> Any:
    """Extract the first output PIL image from ModularPipeline or DiffusionPipeline return values."""
    if isinstance(result, (list, tuple)):
        if result:
            return result[0]
        raise EngineRuntimeError("FLUX 3 pipeline returned empty images list")
    if isinstance(result, Mapping):
        images = result.get("images")
        if images:
            return images[0]
        raise EngineRuntimeError("FLUX 3 ModularPipeline dict output contained no images")
    images = getattr(result, "images", None)
    if images:
        return images[0]
    raise EngineRuntimeError("FLUX 3 pipeline returned empty images list")


def _extract_upsampled_prompt(result: Any, fallback: str) -> str:
    """Extract expanded scene caption string from `flux-3-image-klein-pup` ModularPipeline output."""
    if isinstance(result, str) and result.strip():
        return result.strip()
    if isinstance(result, (list, tuple)) and result and isinstance(result[0], str) and result[0].strip():
        return result[0].strip()
    if isinstance(result, Mapping):
        val = result.get("prompt")
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], str) and val[0].strip():
            return val[0].strip()
    val = getattr(result, "prompt", None)
    if isinstance(val, str) and val.strip():
        return val.strip()
    return fallback


def probe_flux3_runtime(
    *,
    device: str = "cuda:0",
    dedicated_venv_hint: str = ".venv-flux3",
    pipeline_class_override: str | None = None,
    torch_module: Any | None = None,
    diffusers_module: Any | None = None,
    pil_image_module: Any | None = None,
) -> Flux3RuntimeAvailability:
    """Safely check whether the dedicated FLUX 3 runtime and allowed GPU are available."""
    remediation = (
        f"Create a dedicated FLUX 3 virtual environment (e.g. `{dedicated_venv_hint}`) "
        "with PyTorch (CUDA), Pillow, and Diffusers main (`pip install git+https://github.com/huggingface/diffusers.git`) "
        f"exporting `ModularPipeline` (or one of {', '.join(FLUX3_PIPELINE_CANDIDATES)}), "
        "without modifying the SDXL `.venv-gpu`."
    )

    torch_mod = torch_module
    if torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore[import-not-found]
        except ImportError:
            torch_mod = None

    diffusers_mod = diffusers_module
    if diffusers_mod is None:
        try:
            import diffusers as diffusers_mod  # type: ignore[import-not-found]
        except ImportError:
            diffusers_mod = None

    pil_mod = pil_image_module
    if pil_mod is None:
        try:
            from PIL import Image as pil_mod  # type: ignore[import-not-found]
        except ImportError:
            pil_mod = None

    torch_ok = torch_mod is not None
    diffusers_ok = diffusers_mod is not None
    pillow_ok = pil_mod is not None

    pipe_name: str | None = None
    modular_ok = False
    components_mgr_ok = False
    if diffusers_ok:
        pipe_name, _ = _resolve_flux3_pipeline_class(
            diffusers_mod, override_name=pipeline_class_override
        )
        modular_ok = getattr(diffusers_mod, "ModularPipeline", None) is not None
        components_mgr_ok = getattr(diffusers_mod, "ComponentsManager", None) is not None

    cuda_ok = False
    cuda_count = 0
    gpu_name: str | None = None
    policy_matched: str | None = None
    missing_reason: str | None = None

    if not torch_ok:
        missing_reason = "PyTorch is not installed in the active environment."
    elif not diffusers_ok:
        missing_reason = "Diffusers is not installed in the active environment."
    elif not pillow_ok:
        missing_reason = "Pillow (PIL) is not installed in the active environment."
    elif pipe_name is None:
        target = pipeline_class_override or ", ".join(FLUX3_PIPELINE_CANDIDATES)
        missing_reason = (
            f"Installed `diffusers` does not provide a FLUX 3 pipeline class ({target}); "
            "an SDXL-only environment cannot execute FLUX 3 Klein directly."
        )
    else:
        cuda_ns = getattr(torch_mod, "cuda", None)
        cuda_ok = bool(cuda_ns is not None and callable(getattr(cuda_ns, "is_available", None)) and cuda_ns.is_available())
        if not cuda_ok:
            missing_reason = "CUDA is not available; FLUX 3 real inference requires NVIDIA A100 or H100."
        else:
            count_fn = getattr(cuda_ns, "device_count", None)
            cuda_count = int(count_fn()) if callable(count_fn) else 1
            dev_idx = parse_cuda_device_index(device)
            if dev_idx >= cuda_count:
                missing_reason = (
                    f"Requested device '{device}' (index {dev_idx}) exceeds detected CUDA "
                    f"device count ({cuda_count})."
                )
            else:
                gpu_name = str(cuda_ns.get_device_name(dev_idx))
                try:
                    policy_matched = check_allowed_gpu_name(gpu_name)
                except GpuPolicyError as exc:
                    missing_reason = str(exc)

    ready = missing_reason is None
    return Flux3RuntimeAvailability(
        ready=ready,
        torch_available=torch_ok,
        diffusers_available=diffusers_ok,
        pillow_available=pillow_ok,
        flux3_pipeline_class=pipe_name,
        cuda_available=cuda_ok,
        cuda_device_count=cuda_count,
        gpu_device_name=gpu_name,
        gpu_policy_matched=policy_matched,
        missing_reason=missing_reason,
        remediation=None if ready else remediation,
        modular_pipeline_available=modular_ok,
        components_manager_available=components_mgr_ok,
    )


# ---------------------------------------------------------------------------
# Deterministic FLUX 3 stub renderer (for CPU dry-run & invariant verification)
# ---------------------------------------------------------------------------


def _stylize_flux3_stub_rgb(
    rgb_bytes: bytes,
    *,
    width: int,
    height: int,
    prompt: str,
    lighting: SceneLightingDirective,
    mode_tier: str,
    seed: int,
    steps: int,
    strength: float,
    material_color: str | None = None,
    ref_rgb: tuple[int, int, int] | None = None,
    ref_weight: float = 0.0,
    ref_digest: str | None = None,
) -> bytes:
    """Deterministic directional-lighting & material-aware stub RGB stylizer for CPU dry-run."""
    digest = hashlib.sha256(
        f"flux3|{prompt}|{lighting.signature}|{mode_tier}|{seed}|{steps}|{strength:.3f}|"
        f"{material_color or ''}|{ref_digest or ''}|{ref_weight:.3f}".encode("utf-8")
    ).digest()

    # Subtle deterministic material tint + lighting temperature shift
    temp_shift = (
        (10, 4, -8)
        if lighting.temperature == "warm"
        else ((-8, 2, 12) if lighting.temperature == "cool" else (0, 0, 0))
    )
    mat_rgb = _hex_to_rgb(material_color) if material_color else None
    tier_gain = 1.0 if mode_tier == "finish" else (0.85 if mode_tier == "high_detail_preview" else 0.68)
    eff_s = max(0.05, min(0.85, float(strength) * tier_gain))

    ref_blend = max(0.0, min(0.28, float(ref_weight) * 0.25)) if ref_rgb is not None else 0.0
    pat_phase = digest[0] % 7
    detail_amp = 6 + (digest[1] % 7) if mode_tier != "live_preview" else 4 + (digest[1] % 5)

    out = bytearray(len(rgb_bytes))
    inv_w = 1.0 / float(max(1, width - 1))
    inv_h = 1.0 / float(max(1, height - 1))

    for y in range(height):
        ny = y * inv_h
        row_off = y * width * 3
        for x in range(width):
            nx = x * inv_w
            if lighting.direction == "left":
                grad = 1.0 - 2.0 * nx  # brighter on left
            elif lighting.direction == "right":
                grad = 2.0 * nx - 1.0  # brighter on right
            elif lighting.direction == "top":
                grad = 1.0 - 2.0 * ny
            elif lighting.direction == "bottom":
                grad = 2.0 * ny - 1.0
            else:
                grad = 0.0

            light_delta = grad * 14.0 * eff_s
            micro = (((x * 3 + y * 5 + pat_phase) % 11) - 5) * (detail_amp * 0.22 * eff_s)

            off = row_off + x * 3
            r0 = float(rgb_bytes[off])
            g0 = float(rgb_bytes[off + 1])
            b0 = float(rgb_bytes[off + 2])

            if mat_rgb is not None:
                r0 = r0 * (1.0 - 0.12 * eff_s) + mat_rgb[0] * (0.12 * eff_s)
                g0 = g0 * (1.0 - 0.12 * eff_s) + mat_rgb[1] * (0.12 * eff_s)
                b0 = b0 * (1.0 - 0.12 * eff_s) + mat_rgb[2] * (0.12 * eff_s)

            if ref_rgb is not None and ref_blend > 0.0:
                r0 = r0 * (1.0 - ref_blend) + ref_rgb[0] * ref_blend
                g0 = g0 * (1.0 - ref_blend) + ref_rgb[1] * ref_blend
                b0 = b0 * (1.0 - ref_blend) + ref_rgb[2] * ref_blend

            out[off] = _clamp8(r0 + light_delta + temp_shift[0] * eff_s + micro)
            out[off + 1] = _clamp8(g0 + light_delta + temp_shift[1] * eff_s + micro * 0.8)
            out[off + 2] = _clamp8(b0 + light_delta + temp_shift[2] * eff_s - micro * 0.5)

    return bytes(out)


def _prepare_stub_lace_openings_rgb(
    original: RgbaImage,
    stylized_rgb: bytes,
    materials: Sequence[MaterialSpec],
    material_modes: Mapping[str, str],
    backdrop_rgb: tuple[int, int, int],
) -> bytes:
    """Keep explicit backdrop openings & deterministic openwork cells inside lace masks."""
    lace_materials = [m for m in materials if material_modes.get(m.id) == "lace_mesh"]
    if not lace_materials:
        return stylized_rgb

    width, height = original.width, original.height
    total = width * height
    src = original.pixels
    br, bg, bb = backdrop_rgb

    opaque_block = bytearray(total)
    for m in materials:
        if material_modes.get(m.id) == "preserve":
            mw = m.mask_weights
            for i in range(total):
                if mw[i] > opaque_block[i]:
                    opaque_block[i] = mw[i]

    out = bytearray(stylized_rgb)
    for mat in lace_materials:
        mw = mat.mask_weights
        backdrop_hits = 0
        for i in range(total):
            w_val = mw[i]
            if w_val == 0 or opaque_block[i] >= w_val:
                continue
            o4 = i * 4
            if src[o4 + 3] == 0:
                continue
            if (
                abs(src[o4] - br) <= 4
                and abs(src[o4 + 1] - bg) <= 4
                and abs(src[o4 + 2] - bb) <= 4
            ):
                o3 = i * 3
                out[o3] = br
                out[o3 + 1] = bg
                out[o3 + 2] = bb
                backdrop_hits += 1

        if backdrop_hits == 0:
            for y in range(2, height - 2):
                ly = y % 12
                if not (4 <= ly <= 7):
                    continue
                row = y * width
                for x in range(2, width - 2):
                    lx = x % 12
                    if not (4 <= lx <= 7):
                        continue
                    idx = row + x
                    if (
                        mw[idx] == 255
                        and opaque_block[idx] == 0
                        and src[idx * 4 + 3] == 255
                        and mw[idx - 1] == 255
                        and mw[idx + 1] == 255
                        and mw[idx - width] == 255
                        and mw[idx + width] == 255
                    ):
                        o3 = idx * 3
                        out[o3] = br
                        out[o3 + 1] = bg
                        out[o3 + 2] = bb
    return bytes(out)


# ---------------------------------------------------------------------------
# Flux3InferenceEngine (implements InferenceEngine protocol)
# ---------------------------------------------------------------------------


class Flux3InferenceEngine:
    """Resident FLUX 3 Image Klein inference engine supporting dual-GPU worker binding.

    Implements the `InferenceEngine` protocol cleanly so it can be run standalone on
    a single H100/A100 or hosted in pairs inside `DualGpuInferenceScheduler`.
    """

    def __init__(
        self,
        config: Flux3EngineConfig | None = None,
        *,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        self._config = config or Flux3EngineConfig()
        if self._config.backend not in VALID_FLUX3_BACKENDS:
            raise EngineLoadError(
                f"Unsupported FLUX 3 backend '{self._config.backend}' "
                f"(expected one of {VALID_FLUX3_BACKENDS})"
            )
        if self._config.dtype not in VALID_DTYPES:
            raise EngineLoadError(
                f"Unsupported dtype '{self._config.dtype}' (expected one of {VALID_DTYPES})"
            )
        if self._config.interior_alpha_mode not in VALID_INTERIOR_ALPHA_MODES:
            raise EngineLoadError(
                f"Unsupported interior_alpha_mode '{self._config.interior_alpha_mode}'"
            )
        if self._config.cpu_offload not in VALID_FLUX3_CPU_OFFLOAD_MODES:
            raise EngineLoadError(
                f"Unsupported cpu_offload '{self._config.cpu_offload}' "
                f"(expected one of {VALID_FLUX3_CPU_OFFLOAD_MODES})"
            )
        if self._config.execution_strategy not in VALID_FLUX3_EXECUTION_STRATEGIES:
            raise EngineLoadError(
                f"Unsupported execution_strategy '{self._config.execution_strategy}' "
                f"(expected one of {VALID_FLUX3_EXECUTION_STRATEGIES})"
            )

        self._torch_override = torch_module
        self._diffusers_override = diffusers_module
        self._pil_override = pil_image_module

        self._device_index = parse_cuda_device_index(self._config.device)
        self._torch: Any | None = None
        self._diffusers: Any | None = None
        self._pil: Any | None = None
        self._pipe: Any | None = None
        self._pup_pipe: Any | None = None
        self._components_manager: Any | None = None
        self._is_modular_pipeline: bool = False
        self._cpu_offload_enabled: bool = False
        self._pup_mode: str = "not_applicable"
        self._modular_step_callback_injected: bool = False
        self._torch_dtype: Any | None = None

        self._lock = threading.RLock()
        self._load_count = 0
        self._metadata: ModelMetadata | None = None
        self._stream_epoch = 0

        self._cache = Flux3ConditioningCache(
            max_prompt_entries=self._config.prompt_cache_maxsize,
            max_ref_entries=self._config.reference_cache_maxsize,
            max_memory_mb=self._config.max_cache_memory_mb,
        )

    @property
    def config(self) -> Flux3EngineConfig:
        return self._config

    @property
    def device_index(self) -> int:
        return self._device_index

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    @property
    def conditioning_cache(self) -> Flux3ConditioningCache:
        return self._cache

    def capabilities(self) -> dict[str, Any]:
        """Return FLUX 3 capability descriptor (explicitly NO per-material references, NO texture prior)."""
        return {
            "backend": self._config.backend,
            "model_id": self._config.model_id,
            "prompt_upsampler_model_id": (
                self._config.prompt_upsampler_model_id
                if self._config.enable_prompt_upsampler
                else None
            ),
            "prompt_upsampler_enabled": bool(self._config.enable_prompt_upsampler),
            "prompt_upsampler_mode": self._pup_mode,
            "pipeline_architecture": "modular" if self._is_modular_pipeline else "legacy",
            "cpu_offload_policy": self._config.cpu_offload,
            "cpu_offload_enabled": self._cpu_offload_enabled,
            "execution_strategy": self._effective_execution_strategy(),
            "device": self._config.device,
            "gpu_slot_id": self._config.gpu_slot_id,
            "supports_global_reference_image": True,
            "supports_per_material_reference": False,
            "supports_region_mask": True,
            "supports_interior_alpha": True,
            "supports_step_cancellation": True,
            "depends_on_texture_prior": False,
            "auto_commit": False,
        }

    def _effective_execution_strategy(self) -> str:
        if self._config.execution_strategy != "auto":
            return self._config.execution_strategy
        return "single_pass_native" if self._is_modular_pipeline else "regional_multidiffusion"

    def load(self) -> ModelMetadata:
        """Load the resident FLUX 3 Klein pipeline once onto the configured device."""
        with self._lock:
            if self._metadata is not None:
                return self._metadata

            t0 = time.perf_counter()
            if self._config.backend == "flux3_stub":
                load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                self._load_count += 1
                self._metadata = ModelMetadata(
                    backend="flux3_stub",
                    model_id=self._config.model_id,
                    model_revision=None,
                    scheduler="flow_match_euler",
                    dtype=self._config.dtype,
                    pipeline_class="Flux3StubPipeline",
                    gpu_available=False,
                    gpu_device_name=f"CPU (flux3 stub - {self._config.gpu_slot_id})",
                    gpu_policy_matched=None,
                    vram_total_mb=None,
                    load_wall_ms=load_ms,
                    model_load_count=self._load_count,
                    real_gpu_verified=False,
                    supports_preview_negative_prompt=False,
                    extra={
                        "gpu_slot_id": self._config.gpu_slot_id,
                        "device": "cpu",
                        "supports_per_material_reference": False,
                    },
                )
                return self._metadata

            # Real Diffusers FLUX 3 runtime gating
            avail = probe_flux3_runtime(
                device=self._config.device,
                dedicated_venv_hint=self._config.dedicated_venv_hint,
                pipeline_class_override=self._config.pipeline_class_override,
                torch_module=self._torch_override,
                diffusers_module=self._diffusers_override,
                pil_image_module=self._pil_override,
            )
            if not avail.ready:
                # Raise GpuPolicyError specifically when CUDA device exists but violates A100/H100 policy
                if (
                    avail.torch_available
                    and avail.diffusers_available
                    and avail.pillow_available
                    and avail.flux3_pipeline_class is not None
                    and avail.cuda_available
                    and avail.gpu_device_name is not None
                    and avail.gpu_policy_matched is None
                ):
                    raise GpuPolicyError(avail.missing_reason or "Disallowed GPU for FLUX 3")
                raise Flux3DependencyError(
                    f"FLUX 3 runtime unavailable: {avail.missing_reason} {avail.remediation or ''}".strip()
                )

            torch_mod = self._torch_override
            if torch_mod is None:
                import torch as torch_mod  # type: ignore[import-not-found]
            diffusers_mod = self._diffusers_override
            if diffusers_mod is None:
                import diffusers as diffusers_mod  # type: ignore[import-not-found]
            pil_mod = self._pil_override
            if pil_mod is None:
                from PIL import Image as pil_mod  # type: ignore[import-not-found]

            pipe_name, pipe_cls = _resolve_flux3_pipeline_class(
                diffusers_mod,
                override_name=self._config.pipeline_class_override,
            )
            if pipe_cls is None or pipe_name is None:
                raise Flux3DependencyError(
                    f"FLUX 3 pipeline class not found in diffusers (expected one of {FLUX3_PIPELINE_CANDIDATES})."
                )

            dtype_map = {
                "bf16": getattr(torch_mod, "bfloat16", "bf16"),
                "fp16": getattr(torch_mod, "float16", "fp16"),
                "fp32": getattr(torch_mod, "float32", "fp32"),
            }
            torch_dtype = dtype_map[self._config.dtype]
            vae_dtype = getattr(torch_mod, "float32", "fp32") if self._config.vae_fp32 else torch_dtype

            vram_total_mb: float | None = None
            get_props = getattr(torch_mod.cuda, "get_device_properties", None)
            if callable(get_props):
                try:
                    props = get_props(self._device_index)
                    total_bytes = getattr(props, "total_memory", None)
                    if isinstance(total_bytes, (int, float)) and total_bytes > 0:
                        vram_total_mb = _bytes_to_mb(int(total_bytes))
                except Exception:
                    vram_total_mb = None

            is_modular = pipe_name == "ModularPipeline" or callable(
                getattr(pipe_cls, "load_components", None)
            )
            components_manager: Any | None = None
            pup_pipe: Any | None = None
            pup_mode = "not_applicable"
            step_cb_injected = False
            cpu_offload_enabled = False

            try:
                if is_modular:
                    if self._config.cpu_offload == "always":
                        should_offload = True
                    elif self._config.cpu_offload == "never":
                        should_offload = False
                    else:
                        should_offload = (
                            vram_total_mb is None
                            or vram_total_mb < AUTO_CPU_OFFLOAD_VRAM_THRESHOLD_MB
                        )

                    cm_cls = getattr(diffusers_mod, "ComponentsManager", None)
                    if should_offload and cm_cls is not None:
                        components_manager = cm_cls()
                        offload_fn = getattr(components_manager, "enable_auto_cpu_offload", None)
                        if callable(offload_fn):
                            offload_kwargs = _filter_callable_kwargs(
                                offload_fn, {"device": self._config.device}
                            )
                            offload_fn(**offload_kwargs)
                        cpu_offload_enabled = True

                    fp_candidates: dict[str, Any] = {
                        "local_files_only": self._config.local_files_only,
                        "trust_remote_code": self._config.trust_remote_code,
                    }
                    if self._config.model_revision:
                        fp_candidates["revision"] = self._config.model_revision
                    if components_manager is not None:
                        fp_candidates["components_manager"] = components_manager
                    fp_kwargs = _filter_callable_kwargs(pipe_cls.from_pretrained, fp_candidates)
                    pipe = pipe_cls.from_pretrained(self._config.model_id, **fp_kwargs)

                    # Inspect modular blocks: handle Prompt Upsampler + step-end cancellation block
                    blocks = getattr(pipe, "blocks", None)
                    sub_blocks = getattr(blocks, "sub_blocks", None) if blocks is not None else None
                    blocks_modified = False
                    init_pipe_fn = getattr(blocks, "init_pipeline", None) if blocks is not None else None

                    if isinstance(sub_blocks, Mapping) and "prompt_upsampler" in sub_blocks:
                        if not self._config.enable_prompt_upsampler:
                            if hasattr(sub_blocks, "pop"):
                                sub_blocks.pop("prompt_upsampler", None)
                                blocks_modified = True
                            pup_mode = "disabled"
                        else:
                            pup_candidate = sub_blocks.get("prompt_upsampler")
                            pup_init_fn = getattr(pup_candidate, "init_pipeline", None)
                            if (
                                self._config.reuse_upsampled_prompt_in_preview
                                and hasattr(sub_blocks, "pop")
                                and callable(init_pipe_fn)
                                and callable(pup_init_fn)
                            ):
                                sub_blocks.pop("prompt_upsampler")
                                blocks_modified = True
                                pup_init_kwargs = _filter_callable_kwargs(
                                    pup_init_fn, fp_candidates
                                )
                                pup_pipe = pup_init_fn(self._config.model_id, **pup_init_kwargs)
                                pup_mode = "separated_cached"
                            else:
                                pup_mode = "integrated"
                    elif self._config.enable_prompt_upsampler:
                        pup_mode = "integrated"
                    else:
                        pup_mode = "disabled"

                    if blocks is not None and _inject_modular_step_callback(blocks, diffusers_mod):
                        step_cb_injected = True
                        blocks_modified = True

                    if blocks_modified and callable(init_pipe_fn):
                        reinit_kwargs = _filter_callable_kwargs(init_pipe_fn, fp_candidates)
                        pipe = init_pipe_fn(self._config.model_id, **reinit_kwargs)

                    # Official lazy weight loading: pipe.load_components(dtype=...)
                    component_dtype: Any = (
                        {"vae": vae_dtype, "default": torch_dtype}
                        if self._config.vae_fp32
                        else torch_dtype
                    )
                    load_comp_fn = getattr(pipe, "load_components", None)
                    if callable(load_comp_fn):
                        lc_candidates: dict[str, Any] = {
                            "dtype": component_dtype,
                            "local_files_only": self._config.local_files_only,
                        }
                        lc_kwargs = _filter_callable_kwargs(load_comp_fn, lc_candidates)
                        load_comp_fn(**lc_kwargs)

                    if pup_pipe is not None:
                        pup_lc_fn = getattr(pup_pipe, "load_components", None)
                        if callable(pup_lc_fn):
                            pup_lc_kwargs = _filter_callable_kwargs(
                                pup_lc_fn,
                                {
                                    "dtype": torch_dtype,
                                    "local_files_only": self._config.local_files_only,
                                },
                            )
                            pup_lc_fn(**pup_lc_kwargs)

                    # Only move directly to GPU when ComponentsManager auto-offload is inactive
                    if not cpu_offload_enabled:
                        to_fn = getattr(pipe, "to", None)
                        if callable(to_fn):
                            pipe = to_fn(self._config.device) or pipe
                        if pup_pipe is not None and callable(getattr(pup_pipe, "to", None)):
                            pup_pipe = pup_pipe.to(self._config.device) or pup_pipe

                    pb_fn = getattr(pipe, "set_progress_bar_config", None)
                    if callable(pb_fn):
                        try:
                            pb_fn(disable=True)
                        except Exception:
                            pass
                else:
                    load_kwargs: dict[str, Any] = {
                        "torch_dtype": torch_dtype,
                        "local_files_only": self._config.local_files_only,
                    }
                    if self._config.model_revision:
                        load_kwargs["revision"] = self._config.model_revision
                    pipe = pipe_cls.from_pretrained(self._config.model_id, **load_kwargs)
                    pipe = pipe.to(self._config.device)
            except Exception as exc:
                if self._is_oom(torch_mod, exc):
                    self._cleanup_cuda(torch_mod)
                    raise GpuOutOfMemoryError(
                        f"CUDA OOM while loading FLUX 3 '{self._config.model_id}' on {self._config.device}: {exc}",
                        details=self._snapshot_cuda_mb(torch_mod),
                    ) from exc
                raise EngineLoadError(
                    f"Failed to load FLUX 3 pipeline '{pipe_name}' ({self._config.model_id}) "
                    f"on {self._config.device}: {exc}"
                ) from exc

            resolved_rev = resolve_hf_commit_hash(
                self._config.model_id,
                requested_revision=self._config.model_revision,
                pipe=pipe,
            )

            self._torch = torch_mod
            self._diffusers = diffusers_mod
            self._pil = pil_mod
            self._pipe = pipe
            self._pup_pipe = pup_pipe
            self._components_manager = components_manager
            self._is_modular_pipeline = is_modular
            self._cpu_offload_enabled = cpu_offload_enabled
            self._pup_mode = pup_mode
            self._modular_step_callback_injected = step_cb_injected
            self._torch_dtype = torch_dtype
            self._load_count += 1
            load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            self._metadata = ModelMetadata(
                backend="flux3_diffusers",
                model_id=self._config.model_id,
                model_revision=resolved_rev,
                scheduler="flow_match_euler",
                dtype=self._config.dtype,
                pipeline_class=pipe_name,
                gpu_available=True,
                gpu_device_name=avail.gpu_device_name or self._config.device,
                gpu_policy_matched=avail.gpu_policy_matched,
                vram_total_mb=vram_total_mb,
                load_wall_ms=load_ms,
                model_load_count=self._load_count,
                real_gpu_verified=True,
                supports_preview_negative_prompt=False,
                extra={
                    "gpu_slot_id": self._config.gpu_slot_id,
                    "device": self._config.device,
                    "device_index": self._device_index,
                    "pipeline_architecture": "modular" if is_modular else "legacy",
                    "cpu_offload_policy": self._config.cpu_offload,
                    "cpu_offload_enabled": cpu_offload_enabled,
                    "vae_fp32": self._config.vae_fp32,
                    "prompt_upsampler_enabled": bool(self._config.enable_prompt_upsampler),
                    "prompt_upsampler_mode": pup_mode,
                    "prompt_upsampler_model_id": (
                        self._config.prompt_upsampler_model_id
                        if self._config.enable_prompt_upsampler
                        else None
                    ),
                    "step_callback_injected": step_cb_injected,
                    "execution_strategy": self._effective_execution_strategy(),
                    "depends_on_texture_prior": False,
                    "supports_per_material_reference": False,
                },
            )
            return self._metadata

    def current_vram_used_mb(self) -> float | None:
        if self._torch is None or self._config.backend != "flux3_diffusers":
            return None
        try:
            return _bytes_to_mb(int(self._torch.cuda.memory_allocated(self._device_index)))
        except Exception:
            return None

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self._stream_epoch += 1
            evicted = 0
            if clear_prompt_cache:
                evicted = self._cache.invalidate_all(reason=reason)
            return {
                "engine": "flux3",
                "gpu_slot_id": self._config.gpu_slot_id,
                "reason": reason,
                "stream_epoch": self._stream_epoch,
                "cache_entries_cleared": evicted,
            }

    def _classify_mode_tier(self, req: GenerateRequest) -> tuple[str, int, float]:
        if req.mode == "finish":
            steps = req.settings.steps if req.settings.steps > 0 else self._config.finish_steps
            gs = req.settings.guidance_scale if req.settings.guidance_scale > 0 else self._config.finish_guidance_scale
            return "finish", max(1, int(steps)), float(gs)
        if req.phase == "pen_up_final" or req.stream_mode == "high_detail_preview":
            steps = (
                req.settings.steps
                if req.settings.steps > self._config.preview_steps
                else self._config.high_detail_preview_steps
            )
            gs = (
                req.settings.guidance_scale
                if req.settings.guidance_scale > 0
                else self._config.high_detail_preview_guidance_scale
            )
            return "high_detail_preview", max(1, int(steps)), float(gs)
        steps = req.settings.steps if req.settings.steps > 0 else self._config.preview_steps
        gs = (
            req.settings.guidance_scale
            if req.settings.guidance_scale >= 0
            else self._config.preview_guidance_scale
        )
        return "live_preview", max(1, int(steps)), float(gs)

    def _resolve_material_interior_modes(
        self,
        materials: Sequence[MaterialSpec],
        effective_mode: str,
    ) -> dict[str, str]:
        if effective_mode == "preserve":
            return {m.id: "preserve" for m in materials}
        if effective_mode == "auto":
            return {
                m.id: infer_material_translucency_mode(
                    prompt=m.prompt, name=m.name, opacity=m.opacity
                )
                for m in materials
            }
        return {m.id: effective_mode for m in materials}

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput:
        """Run FLUX 3 Klein inference on the bound device with exact mask/alpha protection."""
        if cancel_event.is_set():
            raise JobCancelledError("Job cancelled before FLUX 3 generation started")

        with self._lock:
            if self._metadata is None:
                self.load()
            assert self._metadata is not None

            warnings: list[str] = list(req.warnings)

            # Enforce #156/#159: explicitly ignore per-material references (global reference ONLY!)
            ignored_mat_refs: list[str] = []
            for mat in req.materials:
                if mat.reference is not None:
                    ignored_mat_refs.append(mat.id)
                    warn_msg = (
                        f"Per-material reference image on '{mat.id}' ignored by FLUX 3 "
                        "(#156/#159: global Style Reference only)."
                    )
                    if warn_msg not in warnings:
                        warnings.append(warn_msg)

            mode_tier, effective_steps, effective_guidance = self._classify_mode_tier(req)
            lighting = extract_scene_lighting_directive(req.global_prompt)
            object_layouts = extract_flux3_object_layouts(
                req.image,
                req.materials,
                region_mask_weights=req.region_mask_weights,
            )
            plan: RegionalConditioningPlan = build_regional_conditioning_plan(req)

            # Global Style Reference ONLY
            global_ref: ReferenceImageSpec | None = req.reference_image
            ref_digest: str | None = (
                _compute_image_digest(global_ref.image) if global_ref is not None else None
            )

            # Sync cache state and invalidate cleanly when lighting or global reference changes
            sync_info = self._cache.sync_global_state(
                lighting_signature=lighting.signature,
                reference_digest=ref_digest,
            )

            # Compute or reuse global reference conditioning
            ref_cache_hit = False
            ref_conditioning: dict[str, Any] | None = None
            if global_ref is not None and ref_digest is not None:
                ref_key = (
                    ref_digest,
                    global_ref.mode,
                    round(float(global_ref.weight), 4),
                    global_ref.image.width,
                    global_ref.image.height,
                    self._config.model_id,
                    self._config.device,
                    self._config.dtype,
                )
                ref_conditioning, ref_cache_hit = self._cache.get_or_compute_reference(
                    ref_key,
                    lambda: self._encode_global_reference(global_ref, ref_digest),
                    reference_digest=ref_digest,
                )

            effective_interior_mode = (
                req.settings.interior_alpha_mode or self._config.interior_alpha_mode
            )
            material_interior_modes = self._resolve_material_interior_modes(
                req.materials, effective_interior_mode
            )

            # Composite straight-alpha RGBA onto opaque studio backdrop without mutating req.image
            rgb_in = composite_rgba_over_rgb(req.image, self._config.background_rgb)
            padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(
                rgb_in, req.image.width, req.image.height, 16
            )

            prompt_cache_hits = 0
            prompt_cache_misses = 0

            def _get_prompt_cond(prompt_text: str, mat_sig: str) -> Any:
                nonlocal prompt_cache_hits, prompt_cache_misses
                p_key = (
                    lighting.signature,
                    prompt_text,
                    mat_sig,
                    round(effective_guidance, 4),
                    self._config.model_id,
                    self._config.device,
                    self._config.dtype,
                )
                val, hit = self._cache.get_or_compute_prompt(
                    p_key,
                    lambda: self._encode_prompt_conditioning(prompt_text, effective_guidance),
                    lighting_signature=lighting.signature,
                )
                if hit:
                    prompt_cache_hits += 1
                else:
                    prompt_cache_misses += 1
                return val

            # Build per-region or single-pass FLUX 3 execution
            steps_executed = 0
            peak_alloc_mb: float | None = None
            peak_reserved_mb: float | None = None
            timing_method = "perf_counter_stub"
            diffusers_extra_meta: dict[str, Any] = {}

            if self._config.backend == "flux3_stub":
                t_start = time.perf_counter()
                step_delay_s = self._config.stub_step_delay_ms / 1000.0
                for step_idx in range(effective_steps):
                    if cancel_event.is_set():
                        raise JobCancelledError(
                            f"FLUX 3 stub job '{req.request_id}' cancelled at step {step_idx}"
                        )
                    if step_delay_s > 0.0:
                        if cancel_event.wait(timeout=step_delay_s):
                            raise JobCancelledError(
                                f"FLUX 3 stub job '{req.request_id}' cancelled during step {step_idx}"
                            )
                    steps_executed += 1

                if cancel_event.is_set():
                    raise JobCancelledError(
                        f"FLUX 3 stub job '{req.request_id}' cancelled after denoising"
                    )

                ref_rgb = ref_conditioning["avg_rgb"] if ref_conditioning is not None else None
                ref_w = float(global_ref.weight) if global_ref is not None else 0.0
                stub_strategy = self._effective_execution_strategy()

                if stub_strategy == "single_pass_native":
                    native_prompt = compose_flux3_native_prompt(
                        lighting=lighting,
                        object_layouts=object_layouts,
                        canvas_width=pad_w,
                        canvas_height=pad_h,
                        material_interior_modes=material_interior_modes,
                        global_ref=global_ref,
                        fallback_prompt=plan.single_pass_prompt or plan.global_prompt,
                    )
                    _get_prompt_cond(native_prompt, "single_native")
                    styled_pad = _stylize_flux3_stub_rgb(
                        padded_rgb,
                        width=pad_w,
                        height=pad_h,
                        prompt=native_prompt,
                        lighting=lighting,
                        mode_tier=mode_tier,
                        seed=req.settings.seed,
                        steps=effective_steps,
                        strength=req.settings.strength,
                        material_color=plan.regions[0].color if len(plan.regions) == 1 else None,
                        ref_rgb=ref_rgb,
                        ref_weight=ref_w,
                        ref_digest=ref_digest,
                    )
                    generated_rgb = crop_rgb(
                        styled_pad, pad_w, pad_h, req.image.width, req.image.height
                    )
                    pass_count = 1
                elif plan.strategy == "regional_multidiffusion" and len(plan.regions) > 0:
                    regional_passes: list[tuple[bytes, bytes]] = []
                    for region in plan.regions:
                        if cancel_event.is_set():
                            raise JobCancelledError("Cancelled during FLUX 3 regional pass")
                        full_prompt = self._compose_flux3_region_prompt(
                            lighting, region.combined_prompt, region.color
                        )
                        _get_prompt_cond(full_prompt, region.material_id)
                        styled_pad = _stylize_flux3_stub_rgb(
                            padded_rgb,
                            width=pad_w,
                            height=pad_h,
                            prompt=full_prompt,
                            lighting=lighting,
                            mode_tier=mode_tier,
                            seed=req.settings.seed,
                            steps=effective_steps,
                            strength=req.settings.strength,
                            material_color=region.color,
                            ref_rgb=ref_rgb,
                            ref_weight=ref_w,
                            ref_digest=ref_digest,
                        )
                        cropped = crop_rgb(
                            styled_pad, pad_w, pad_h, req.image.width, req.image.height
                        )
                        regional_passes.append((region.mask_weights, cropped))

                    fallback_rgb = rgb_in
                    if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
                        base_prompt = self._compose_flux3_region_prompt(
                            lighting, plan.global_prompt, None
                        )
                        _get_prompt_cond(base_prompt, "unassigned")
                        styled_base = _stylize_flux3_stub_rgb(
                            padded_rgb,
                            width=pad_w,
                            height=pad_h,
                            prompt=base_prompt,
                            lighting=lighting,
                            mode_tier=mode_tier,
                            seed=req.settings.seed,
                            steps=effective_steps,
                            strength=req.settings.strength,
                            ref_rgb=ref_rgb,
                            ref_weight=ref_w,
                            ref_digest=ref_digest,
                        )
                        fallback_rgb = crop_rgb(
                            styled_base, pad_w, pad_h, req.image.width, req.image.height
                        )
                    generated_rgb = composite_regional_rgb(
                        req.image.width,
                        req.image.height,
                        regional_passes,
                        fallback_rgb=fallback_rgb,
                        feather_radius=self._config.regional_feather_radius_px,
                    )
                    pass_count = len(regional_passes) + (
                        1 if plan.unassigned_pixel_count > 0 else 0
                    )
                else:
                    single_prompt = self._compose_flux3_region_prompt(
                        lighting, plan.single_pass_prompt, None
                    )
                    _get_prompt_cond(single_prompt, "single")
                    styled_pad = _stylize_flux3_stub_rgb(
                        padded_rgb,
                        width=pad_w,
                        height=pad_h,
                        prompt=single_prompt,
                        lighting=lighting,
                        mode_tier=mode_tier,
                        seed=req.settings.seed,
                        steps=effective_steps,
                        strength=req.settings.strength,
                        material_color=plan.regions[0].color if len(plan.regions) == 1 else None,
                        ref_rgb=ref_rgb,
                        ref_weight=ref_w,
                        ref_digest=ref_digest,
                    )
                    generated_rgb = crop_rgb(
                        styled_pad, pad_w, pad_h, req.image.width, req.image.height
                    )
                    pass_count = 1

                generated_rgb = _prepare_stub_lace_openings_rgb(
                    req.image,
                    generated_rgb,
                    req.materials,
                    material_interior_modes,
                    self._config.background_rgb,
                )
                gpu_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            else:
                (
                    generated_rgb,
                    gpu_ms,
                    steps_executed,
                    peak_alloc_mb,
                    peak_reserved_mb,
                    pass_count,
                    diffusers_extra_meta,
                ) = self._run_diffusers_flux3(
                    req=req,
                    plan=plan,
                    lighting=lighting,
                    object_layouts=object_layouts,
                    material_interior_modes=material_interior_modes,
                    mode_tier=mode_tier,
                    padded_rgb=padded_rgb,
                    pad_w=pad_w,
                    pad_h=pad_h,
                    rgb_in=rgb_in,
                    effective_steps=effective_steps,
                    effective_guidance=effective_guidance,
                    global_ref=global_ref,
                    ref_digest=ref_digest,
                    ref_conditioning=ref_conditioning,
                    get_prompt_cond=_get_prompt_cond,
                    cancel_event=cancel_event,
                )
                timing_method = "cuda_event"

            # Pixel-exact straight-alpha & lasso mask composition (0 px drift outside lasso!)
            output_image = compose_output_rgba(
                req.image,
                generated_rgb,
                req.region_mask_weights,
            )

            # Interior alpha translucency (lace openwork holes & tinted glass) strictly inside lasso
            interior_alpha_applied = False
            if effective_interior_mode != "preserve" and req.materials:
                output_image = apply_interior_material_translucency(
                    req.image,
                    output_image,
                    req.materials,
                    backdrop_rgb=self._config.background_rgb,
                    region_mask_weights=req.region_mask_weights,
                    mode_overrides=effective_interior_mode,
                    exterior_refined=False,
                )
                interior_alpha_applied = any(
                    m != "preserve" for m in material_interior_modes.values()
                )

            plan_applied = plan.to_applied_settings(negative_prompt_allowed=False)
            applied_settings: dict[str, Any] = {
                "mode": req.mode,
                "preview_tier": mode_tier,
                "auto_commit": False,  # Issue #159: NEVER auto-commit previews or finish!
                "steps": req.settings.steps,
                "effective_steps": effective_steps,
                "strength": req.settings.strength,
                "guidance_scale": effective_guidance,
                "seed": req.settings.seed,
                "scheduler": self._metadata.scheduler,
                "dtype": self._metadata.dtype,
                "model_id": self._metadata.model_id,
                "model_revision": self._metadata.model_revision,
                "backend": self._config.backend,
                "device": self._config.device if self._config.backend == "flux3_diffusers" else "cpu",
                "gpu_slot_id": self._config.gpu_slot_id,
                "timing_method": timing_method,
                "model_load_count": self._load_count,
                "real_gpu_verified": self._metadata.real_gpu_verified,
                "scene_lighting": lighting.to_dict(),
                "object_layouts": [h.to_dict() for h in object_layouts],
                "region_mask_applied": req.region_mask_weights is not None,
                "interior_alpha_mode": effective_interior_mode,
                "interior_alpha_applied": interior_alpha_applied,
                "material_interior_alpha_modes": material_interior_modes,
                "alpha_preserved": not interior_alpha_applied,
                "reference_image_applied": global_ref is not None,
                "reference_image_scope": "global_only" if global_ref is not None else "none",
                "reference_image_digest": ref_digest,
                "reference_cache_hit": ref_cache_hit,
                "per_material_reference_supported": False,
                "per_material_reference_applied": False,
                "per_material_references_ignored": ignored_mat_refs,
                "cache_sync": sync_info,
                "prompt_cache_hits": prompt_cache_hits,
                "prompt_cache_misses": prompt_cache_misses,
                "conditioning_cache_stats": self._cache.stats(),
                "regional_pass_count": pass_count,
                "model_call_count": pass_count,
                "active_material_count": len(object_layouts),
                "pipeline_architecture": "modular" if self._is_modular_pipeline else "legacy",
                "execution_strategy": self._effective_execution_strategy(),
                "cpu_offload_policy": self._config.cpu_offload,
                "cpu_offload_enabled": self._cpu_offload_enabled,
                "prompt_upsampler_enabled": bool(self._config.enable_prompt_upsampler),
                "prompt_upsampler_mode": self._pup_mode,
                "depends_on_texture_prior": False,
                "peak_vram_allocated_mb": peak_alloc_mb,
                "peak_vram_reserved_mb": peak_reserved_mb,
                **diffusers_extra_meta,
                **plan_applied,
            }

            return InferenceOutput(
                image=output_image,
                gpu_ms=gpu_ms,
                timing_method=timing_method,
                peak_vram_allocated_mb=peak_alloc_mb,
                peak_vram_reserved_mb=peak_reserved_mb,
                steps_executed=steps_executed,
                applied_settings=applied_settings,
                warnings=tuple(warnings),
                switch_ms=0.0,
                mode_switched=False,
                weights_reloaded=False,
            )

    def _compose_flux3_region_prompt(
        self,
        lighting: SceneLightingDirective,
        region_prompt: str,
        material_hex: str | None,
    ) -> str:
        parts: list[str] = []
        if region_prompt.strip():
            parts.append(region_prompt.strip())
        if lighting.atmosphere_english and lighting.atmosphere_english not in region_prompt:
            parts.append(lighting.atmosphere_english)
        if material_hex:
            parts.append(f"preserve painted base color {material_hex}")
        return ", ".join(parts) if parts else DEFAULT_FALLBACK_STYLE_PROMPT

    def _encode_global_reference(
        self,
        ref: ReferenceImageSpec,
        ref_digest: str,
    ) -> dict[str, Any]:
        avg_rgb = _compute_average_opaque_rgb(ref.image)
        pil_ref: Any = None
        if self._pil is not None:
            ref_rgb_bytes = composite_rgba_over_rgb(ref.image, self._config.background_rgb)
            pil_ref = self._pil.frombytes(
                "RGB", (ref.image.width, ref.image.height), ref_rgb_bytes
            )
        encoded_features: Any = None
        if self._pipe is not None:
            enc_fn = getattr(self._pipe, "encode_reference_image", None)
            if callable(enc_fn) and pil_ref is not None:
                encoded_features = enc_fn(pil_ref, weight=ref.weight)
        return {
            "digest": ref_digest,
            "mode": ref.mode,
            "weight": float(ref.weight),
            "avg_rgb": avg_rgb,
            "pil_image": pil_ref,
            "encoded_features": encoded_features,
        }

    def _encode_prompt_conditioning(
        self,
        prompt_text: str,
        guidance_scale: float,
    ) -> dict[str, Any]:
        if self._pipe is not None:
            enc_fn = getattr(self._pipe, "encode_prompt", None)
            if callable(enc_fn):
                try:
                    sig = inspect.signature(enc_fn)
                    kwargs: dict[str, Any] = {"prompt": prompt_text}
                    if "device" in sig.parameters:
                        kwargs["device"] = self._config.device
                    if "guidance_scale" in sig.parameters:
                        kwargs["guidance_scale"] = guidance_scale
                    return {"prompt": prompt_text, "encoded": enc_fn(**kwargs)}
                except Exception:
                    pass
        return {"prompt": prompt_text, "encoded": None}

    def _run_diffusers_flux3(
        self,
        *,
        req: GenerateRequest,
        plan: RegionalConditioningPlan,
        lighting: SceneLightingDirective,
        object_layouts: Sequence[Flux3ObjectLayoutHint],
        material_interior_modes: Mapping[str, str],
        mode_tier: str,
        padded_rgb: bytes,
        pad_w: int,
        pad_h: int,
        rgb_in: bytes,
        effective_steps: int,
        effective_guidance: float,
        global_ref: ReferenceImageSpec | None,
        ref_digest: str | None,
        ref_conditioning: dict[str, Any] | None,
        get_prompt_cond: Any,
        cancel_event: threading.Event,
    ) -> tuple[bytes, float, int, float | None, float | None, int, dict[str, Any]]:
        assert self._torch is not None and self._pipe is not None and self._pil is not None
        torch_mod = self._torch
        pipe = self._pipe
        pil_mod = self._pil
        dev_idx = self._device_index

        reset_stats = getattr(torch_mod.cuda, "reset_peak_memory_stats", None)
        if callable(reset_stats):
            try:
                reset_stats(dev_idx)
            except Exception:
                pass

        start_event = torch_mod.cuda.Event(enable_timing=True)
        end_event = torch_mod.cuda.Event(enable_timing=True)
        steps_executed = 0
        extra_meta: dict[str, Any] = {}

        def _make_step_cb() -> Any:
            def _on_step_end(p: Any, step: int, timestep: Any, callback_kwargs: dict[str, Any]) -> dict[str, Any]:
                nonlocal steps_executed
                steps_executed += 1
                if cancel_event.is_set():
                    try:
                        setattr(p, "_interrupt", True)
                    except Exception:
                        pass
                    raise JobCancelledError(
                        f"Cancelled FLUX 3 job '{req.request_id}' at step {step}"
                    )
                return callback_kwargs

            return _on_step_end

        def _make_generator() -> Any:
            gen_ctor = getattr(torch_mod, "Generator", None)
            if not callable(gen_ctor):
                return None
            gen_device = "cpu" if self._cpu_offload_enabled else self._config.device
            try:
                return gen_ctor(device=gen_device).manual_seed(req.settings.seed)
            except Exception:
                try:
                    return gen_ctor(gen_device).manual_seed(req.settings.seed)
                except Exception:
                    return gen_ctor().manual_seed(req.settings.seed)

        def _accepted_modular_input_names(target_pipe: Any) -> tuple[set[str] | None, bool]:
            """Return `(explicit_names, accepts_var_kwargs)` for a ModularPipeline or callable."""
            raw_inputs = getattr(target_pipe, "input_names", None)
            if isinstance(raw_inputs, (list, tuple, set, frozenset)) and len(raw_inputs) > 0:
                names = {str(x) for x in raw_inputs}
                return names, False
            try:
                sig = inspect.signature(target_pipe.__call__)
                params = sig.parameters
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
                return set(params.keys()), has_var_kw
            except (TypeError, ValueError):
                return None, True

        pup_ran_any = False
        pup_cache_hits = 0
        modular_pass_calls = 0

        def _invoke_modular_pass(
            *,
            target_layouts: Sequence[Flux3ObjectLayoutHint],
            fallback_prompt: str,
            pass_key: str,
        ) -> bytes:
            nonlocal pup_ran_any, pup_cache_hits, modular_pass_calls
            if cancel_event.is_set():
                raise JobCancelledError(
                    f"Cancelled before FLUX 3 ModularPipeline pass '{req.request_id}:{pass_key}'"
                )

            input_pil = pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb)
            ref_pil = ref_conditioning.get("pil_image") if ref_conditioning is not None else None
            image_arg: Any = [input_pil, ref_pil] if (global_ref is not None and ref_pil is not None) else input_pil

            native_prompt = compose_flux3_native_prompt(
                lighting=lighting,
                object_layouts=target_layouts,
                canvas_width=pad_w,
                canvas_height=pad_h,
                material_interior_modes=material_interior_modes,
                global_ref=global_ref,
                fallback_prompt=fallback_prompt,
            )

            # Prompt Upsampler (flux-3-image-klein-pup):
            # - Separated mode: cache upsampled scene caption across live_preview strokes
            #   when prompt/objects/global_ref are unchanged; always refresh on finish/high-detail!
            # - Integrated mode: ModularPipeline runs its internal prompt_upsampler block automatically.
            effective_prompt = native_prompt
            pup_ran = False
            pup_cache_hit = False

            if self._pup_pipe is not None:
                if cancel_event.is_set():
                    raise JobCancelledError(f"Cancelled before FLUX 3 Prompt Upsampler '{req.request_id}'")

                def _run_pup() -> str:
                    nonlocal pup_ran
                    pup_ran = True
                    pup_names, pup_var_kw = _accepted_modular_input_names(self._pup_pipe)
                    pup_cand: dict[str, Any] = {
                        "prompt": native_prompt,
                        "image": image_arg,
                        "output": "prompt",
                    }
                    if pup_names is not None and not pup_var_kw:
                        pup_kwargs = {k: v for k, v in pup_cand.items() if k in pup_names or k == "output"}
                    else:
                        pup_kwargs = pup_cand
                    pup_res = self._pup_pipe(**pup_kwargs)
                    return _extract_upsampled_prompt(pup_res, native_prompt)

                use_cached_pup = (
                    mode_tier == "live_preview"
                    and self._config.reuse_upsampled_prompt_in_preview
                )
                force_fresh = mode_tier == "finish" and self._config.force_pup_on_finish
                if use_cached_pup and not force_fresh:
                    pup_key = (
                        "flux3_pup_caption",
                        lighting.signature,
                        native_prompt,
                        ref_digest,
                        self._config.model_id,
                    )
                    effective_prompt, pup_cache_hit = self._cache.get_or_compute_prompt(
                        pup_key,
                        _run_pup,
                        lighting_signature=lighting.signature,
                        reference_bound=True,
                    )
                else:
                    effective_prompt = _run_pup()

                if cancel_event.is_set():
                    raise JobCancelledError(f"Cancelled after FLUX 3 Prompt Upsampler '{req.request_id}'")

            modular_pass_calls += 1
            if pup_ran:
                pup_ran_any = True
            if pup_cache_hit:
                pup_cache_hits += 1
            extra_meta["prompt_upsampler_ran"] = pup_ran_any or (self._pup_mode == "integrated")
            extra_meta["prompt_upsampler_cache_hit"] = (
                modular_pass_calls > 0 and pup_cache_hits == modular_pass_calls
            )
            extra_meta["reference_image_count"] = 2 if isinstance(image_arg, list) else 1

            accepted_names, has_var_kw = _accepted_modular_input_names(pipe)

            def _supports(param_name: str) -> bool:
                return has_var_kw or accepted_names is None or param_name in accepted_names

            pipe_kwargs: dict[str, Any] = {
                "prompt": effective_prompt,
                "image": image_arg,
                "output": "images",
            }
            if _supports("height"):
                pipe_kwargs["height"] = pad_h
            if _supports("width"):
                pipe_kwargs["width"] = pad_w
            if _supports("num_inference_steps"):
                pipe_kwargs["num_inference_steps"] = effective_steps
            # Distilled flux-3-image-klein is guidance-free by default; pass guidance_scale
            # ONLY when explicitly accepted (e.g. flux-3-image-klein-base or CFG-enabled blocks).
            if accepted_names is not None and "guidance_scale" in accepted_names:
                pipe_kwargs["guidance_scale"] = effective_guidance
            generator = _make_generator()
            if generator is not None and _supports("generator"):
                pipe_kwargs["generator"] = generator
            if self._modular_step_callback_injected or (
                accepted_names is not None and "callback_on_step_end" in accepted_names
            ):
                pipe_kwargs["callback_on_step_end"] = _make_step_cb()

            result = pipe(**pipe_kwargs)
            out_img = _extract_first_pil_image(result)
            if hasattr(out_img, "convert"):
                out_img = out_img.convert("RGB")
            if getattr(out_img, "size", (pad_w, pad_h)) != (pad_w, pad_h) and callable(
                getattr(out_img, "resize", None)
            ):
                out_img = out_img.resize((pad_w, pad_h))
            raw_rgb = out_img.tobytes()
            return crop_rgb(raw_rgb, pad_w, pad_h, req.image.width, req.image.height)

        def _invoke_modular_single_pass() -> bytes:
            return _invoke_modular_pass(
                target_layouts=object_layouts,
                fallback_prompt=plan.single_pass_prompt or plan.global_prompt,
                pass_key="single_native",
            )

        def _invoke_legacy_pipe(prompt_text: str, mat_sig: str) -> bytes:
            if cancel_event.is_set():
                raise JobCancelledError(f"Cancelled before FLUX 3 pass '{mat_sig}'")
            p_cond = get_prompt_cond(prompt_text, mat_sig)
            input_pil = pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb)
            generator = _make_generator()

            try:
                sig = inspect.signature(pipe.__call__)
                params = sig.parameters
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                params = {}
                has_var_kw = True

            pipe_kwargs: dict[str, Any] = {
                "image": input_pil,
                "num_inference_steps": effective_steps,
                "strength": req.settings.strength,
                "guidance_scale": effective_guidance,
            }
            if has_var_kw or "callback_on_step_end" in params:
                pipe_kwargs["callback_on_step_end"] = _make_step_cb()
            if generator is not None:
                pipe_kwargs["generator"] = generator

            encoded_prompt = p_cond.get("encoded") if isinstance(p_cond, dict) else None
            if isinstance(encoded_prompt, Mapping) and "prompt_embeds" in encoded_prompt:
                pipe_kwargs.update(encoded_prompt)
            else:
                pipe_kwargs["prompt"] = prompt_text

            # Pass optional GLOBAL Style Reference only (never per-material!)
            if global_ref is not None and ref_conditioning is not None:
                if ref_conditioning.get("encoded_features") is not None and (
                    has_var_kw or "style_reference_embeds" in params
                ):
                    pipe_kwargs["style_reference_embeds"] = ref_conditioning["encoded_features"]
                elif ref_conditioning.get("pil_image") is not None and (
                    has_var_kw or "style_reference_image" in params
                ):
                    pipe_kwargs["style_reference_image"] = ref_conditioning["pil_image"]
                if has_var_kw or "style_reference_weight" in params:
                    pipe_kwargs["style_reference_weight"] = float(global_ref.weight)

            result = pipe(**pipe_kwargs)
            out_img = _extract_first_pil_image(result)
            if hasattr(out_img, "convert"):
                out_img = out_img.convert("RGB")
            raw_rgb = out_img.tobytes()
            return crop_rgb(raw_rgb, pad_w, pad_h, req.image.width, req.image.height)

        infer_ctx_fn = getattr(torch_mod, "inference_mode", None)
        infer_ctx = infer_ctx_fn() if callable(infer_ctx_fn) else contextlib.nullcontext()
        strategy = self._effective_execution_strategy()

        try:
            with infer_ctx:
                start_event.record()
                if strategy == "single_pass_native":
                    if self._is_modular_pipeline:
                        generated_rgb = _invoke_modular_single_pass()
                    else:
                        native_prompt = compose_flux3_native_prompt(
                            lighting=lighting,
                            object_layouts=object_layouts,
                            canvas_width=pad_w,
                            canvas_height=pad_h,
                            material_interior_modes=material_interior_modes,
                            global_ref=global_ref,
                            fallback_prompt=plan.single_pass_prompt or plan.global_prompt,
                        )
                        generated_rgb = _invoke_legacy_pipe(native_prompt, "single_native")
                    pass_count = 1
                elif plan.strategy == "regional_multidiffusion" and len(plan.regions) > 0:
                    layout_by_id = {h.material_id: h for h in object_layouts}
                    regional_passes: list[tuple[bytes, bytes]] = []
                    for region in plan.regions:
                        if self._is_modular_pipeline:
                            region_layouts = (
                                (layout_by_id[region.material_id],)
                                if region.material_id in layout_by_id
                                else ()
                            )
                            reg_rgb = _invoke_modular_pass(
                                target_layouts=region_layouts,
                                fallback_prompt=region.combined_prompt,
                                pass_key=region.material_id,
                            )
                        else:
                            full_prompt = self._compose_flux3_region_prompt(
                                lighting, region.combined_prompt, region.color
                            )
                            reg_rgb = _invoke_legacy_pipe(full_prompt, region.material_id)
                        regional_passes.append((region.mask_weights, reg_rgb))

                    fallback_rgb = rgb_in
                    if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
                        if self._is_modular_pipeline:
                            fallback_rgb = _invoke_modular_pass(
                                target_layouts=(),
                                fallback_prompt=plan.global_prompt,
                                pass_key="unassigned",
                            )
                        else:
                            base_prompt = self._compose_flux3_region_prompt(
                                lighting, plan.global_prompt, None
                            )
                            fallback_rgb = _invoke_legacy_pipe(base_prompt, "unassigned")
                    generated_rgb = composite_regional_rgb(
                        req.image.width,
                        req.image.height,
                        regional_passes,
                        fallback_rgb=fallback_rgb,
                        feather_radius=self._config.regional_feather_radius_px,
                    )
                    pass_count = len(regional_passes) + (1 if plan.unassigned_pixel_count > 0 else 0)
                else:
                    if self._is_modular_pipeline:
                        generated_rgb = _invoke_modular_pass(
                            target_layouts=object_layouts,
                            fallback_prompt=plan.single_pass_prompt or plan.global_prompt,
                            pass_key="single",
                        )
                    else:
                        single_prompt = self._compose_flux3_region_prompt(
                            lighting, plan.single_pass_prompt, None
                        )
                        generated_rgb = _invoke_legacy_pipe(single_prompt, "single")
                    pass_count = 1

                end_event.record()
                torch_mod.cuda.synchronize(dev_idx)
                gpu_ms = round(float(start_event.elapsed_time(end_event)), 3)
                peak_alloc_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_allocated(dev_idx)))
                peak_reserved_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_reserved(dev_idx)))
        except JobCancelledError:
            try:
                torch_mod.cuda.synchronize(dev_idx)
            except Exception:
                pass
            self._cleanup_cuda(torch_mod)
            raise
        except GpuOutOfMemoryError:
            self._cleanup_cuda(torch_mod)
            raise
        except BaseException as exc:
            if cancel_event.is_set() or isinstance(exc.__cause__, JobCancelledError):
                self._cleanup_cuda(torch_mod)
                raise JobCancelledError(f"FLUX 3 job '{req.request_id}' cancelled") from exc
            if self._is_oom(torch_mod, exc):
                details = self._snapshot_cuda_mb(torch_mod)
                self._cleanup_cuda(torch_mod)
                raise GpuOutOfMemoryError(
                    f"CUDA OOM on {self._config.device} during FLUX 3 inference: {exc}",
                    details=details,
                ) from exc
            raise EngineRuntimeError(
                f"FLUX 3 inference failed on {self._config.device}: {exc}"
            ) from exc

        if cancel_event.is_set():
            raise JobCancelledError(f"FLUX 3 job '{req.request_id}' cancelled post-sync")

        return generated_rgb, gpu_ms, max(1, steps_executed), peak_alloc_mb, peak_reserved_mb, pass_count, extra_meta

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        cuda_ns = getattr(torch_mod, "cuda", None)
        oom_cls = getattr(cuda_ns, "OutOfMemoryError", None) if cuda_ns is not None else None
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        msg = str(exc).lower()
        return "out of memory" in msg or "cudaerrormemoryallocation" in msg

    def _snapshot_cuda_mb(self, torch_mod: Any) -> dict[str, Any]:
        dev_idx = self._device_index
        snap: dict[str, Any] = {"device": self._config.device, "device_index": dev_idx}
        try:
            snap["allocated_mb"] = _bytes_to_mb(int(torch_mod.cuda.memory_allocated(dev_idx)))
            snap["reserved_mb"] = _bytes_to_mb(int(torch_mod.cuda.memory_reserved(dev_idx)))
        except Exception:
            pass
        return snap

    def _cleanup_cuda(self, torch_mod: Any) -> None:
        gc.collect()
        empty_fn = getattr(getattr(torch_mod, "cuda", None), "empty_cache", None)
        if callable(empty_fn):
            try:
                empty_fn()
            except Exception:
                pass
