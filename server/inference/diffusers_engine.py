"""Resident Diffusers SDXL img2img inference engine for NVIDIA A100/H100 (Issues #9 & #11).

Key guarantees:
- Strict NVIDIA A100 / H100 GPU enforcement (AGENTS.md) — refuses other GPUs.
- Loads SDXL once at startup and loads LCM-LoRA once onto the same resident UNet
  so `preview` <-> `finish` switches toggle `enable_lora()`/`disable_lora()` and
  swap `LCMScheduler` <-> `EulerDiscreteScheduler` with zero weight reload.
- Applies multi-material regional conditioning (MultiDiffusion / soft-feathered
  masked regional compositing) under the shared `global_prompt` while strictly
  preserving pixels outside `region_mask` and straight transparent/semi-transparent alpha.
- Isolates optional `reference_image` conditioning (InstantStyle / IP-Adapter)
  inside `try/finally` with `unload_ip_adapter()` so previous reference images
  never leak into subsequent requests.
- Measures GPU execution via `torch.cuda.Event` + `torch.cuda.synchronize(0)` and
  peak VRAM via `torch.cuda.max_memory_allocated(0)`.
- Supports mid-flight cancellation between denoising steps via Diffusers
  `callback_on_step_end` (`pipe._interrupt = True` + `JobCancelledError`).
- Catches CUDA OOM, clears cache via `gc.collect()` + `torch.cuda.empty_cache()`,
  and surfaces structured `GpuOutOfMemoryError` (never returning HTTP 200).
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
import copy
import gc
import hashlib
import inspect
import math
import threading
import time
from types import MappingProxyType
from typing import Any, Callable, Mapping, NamedTuple

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from experiments.hf_revision import resolve_hf_commit_hash
from server.inference.base import (
    VALID_CROP_DETAIL_MODES,
    VALID_DTYPES,
    VALID_INTERIOR_ALPHA_MODES,
    VALID_SCHEDULERS,
    VALID_SILHOUETTE_MODES,
    VALID_SYNTHESIS_MODES,
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceEngineConfig,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
    check_allowed_gpu_name,
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.crop_detail import (
    CropDetailMaterial,
    CropRoiPlan,
    run_crop_detail_refinement,
)
from server.inference.interior_alpha import (
    apply_interior_material_translucency,
    infer_material_translucency_mode,
)
from server.inference.latent_multidiffusion import (
    LatentRegionSpec,
    run_latent_multidiffusion_img2img,
)
from server.inference.layout_synthesis import (
    ObjectSynthesisResult,
    blend_latent_coarse_guidance,
    build_object_synthesis_plan,
    compose_object_synthesis_results,
    compute_coarse_guidance_weight,
    extract_object_layouts,
)
from server.inference.material_reference import (
    DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES,
    DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES,
    MaterialReferenceSpec,
    ResidentIpAdapterManager,
    ResolvedRegionReference,
    prepare_material_reference_isolation_guard,
    resolve_regional_references,
)
from server.inference.material_texture_prior import (
    apply_material_texture_prior_with_report,
)
from server.inference.presets import LoadedPresets, load_inference_presets
from server.inference.preview_accel import TinyVaePreviewManager
from server.inference.prompt_i18n import (
    DEFAULT_FALLBACK_STYLE_PROMPT,
    contains_japanese,
    merge_negative_prompts,
    translate_prompt_to_english,
)
from server.inference.regional import (
    MaterialRegionPlan,
    RegionalConditioningPlan,
    build_regional_conditioning_plan,
    composite_regional_rgb,
)
from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    SceneCohesionPlan,
    SceneObjectInput,
    build_scene_cohesion_plan,
    fit_prompt_to_clip_budget,
    suppress_translucent_glass_interior_stain,
)
from server.inference.silhouette import (
    analyze_silhouette_context,
    build_silhouette_refinement_prompts,
    extract_refined_foreground_alpha,
    prepare_shape_guide_rgb,
    select_studio_backdrop_rgb,
)
from server.inference.stream_preview import (
    SdxlStreamBatchConfig,
    SdxlStreamBatchEngine,
    StreamConditioningRequest,
    StreamFrameInput,
    check_stream_conditioning_support,
)
from server.png_codec import RgbaImage
from server.protocol import ApiError, GenerateRequest, ReferenceImageSpec


def _compute_stream_settings_version(req: GenerateRequest) -> int:
    """Compute a deterministic 32-bit version integer for stream deduplication."""
    s = req.settings
    raw = (
        f"{s.steps}|{s.strength:.4f}|{s.guidance_scale:.4f}|{s.seed}|"
        f"{s.interior_alpha_mode}|{s.crop_detail_mode}|{s.synthesis_mode}"
    )
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:4], "big")


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024.0 * 1024.0), 2)


def build_latent_region_specs(
    plan: RegionalConditioningPlan,
    *,
    negative_prompt_allowed: bool = True,
) -> list[LatentRegionSpec]:
    """Build Latent-Space MultiDiffusion region specs from a RegionalConditioningPlan.

    Ensures every material region carries its effective translated English prompt
    (falling back cleanly to `material_name` when `material_prompt` is blank),
    matching `combined_prompt` / `applied_settings`, and per-region negative prompt
    guidance for Japanese negation clauses.
    """
    latent_regions: list[LatentRegionSpec] = []
    for region in plan.regions:
        reg_neg = (
            plan.negative_prompt_for_region(region)
            if negative_prompt_allowed
            else ""
        )
        latent_regions.append(
            LatentRegionSpec(
                region_id=region.material_id,
                prompt=region.effective_material_prompt,
                mask_weights=region.mask_weights,
                is_fallback=False,
                negative_prompt=reg_neg,
                full_prompt=region.combined_prompt,
            )
        )
    if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
        latent_regions.append(
            LatentRegionSpec(
                region_id="unassigned",
                prompt="",
                mask_weights=plan.unassigned_mask_weights,
                is_fallback=True,
                negative_prompt=plan.negative_prompt if negative_prompt_allowed else "",
                full_prompt=plan.global_prompt,
            )
        )
    return latent_regions


def _prepare_layout_crop_pil(
    pil_mod: Any,
    guide_rgb: bytes,
    gw: int,
    gh: int,
    canvas_w: int,
    canvas_h: int,
) -> tuple[Any, int, int, bool]:
    """Prepare a multiple-of-8 PIL RGB guide crop for resident SDXL layout synthesis.

    On full-scale canvases (`>= 512px`), rescales small or oversized object boxes into
    the SDXL-friendly `[64..1024]` range when `pil_mod` supports `.resize(...)`.
    On smaller canvases (or minimal unit-test PIL mocks without `.resize`), pads to the
    next multiple of 8 with zero overhead.
    """
    long_side = max(gw, gh)
    needs_scale = max(canvas_w, canvas_h) >= 512 and (long_side < 512 or long_side > 1024)
    if needs_scale:
        scale = 512.0 / float(long_side) if long_side < 512 else 1024.0 / float(long_side)
        work_w = max(64, min(1024, ((int(round(gw * scale)) + 7) // 8) * 8))
        work_h = max(64, min(1024, ((int(round(gh * scale)) + 7) // 8) * 8))
        base_pil = pil_mod.frombytes("RGB", (gw, gh), guide_rgb)
        if hasattr(base_pil, "resize"):
            resampling = getattr(pil_mod, "Resampling", pil_mod)
            bilinear = getattr(resampling, "BILINEAR", 2)
            return base_pil.resize((work_w, work_h), bilinear), work_w, work_h, True

    padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(guide_rgb, gw, gh, 8)
    return pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb), pad_w, pad_h, False


def _apply_reference_color_tone_blend(
    rgb_bytes: bytes,
    ref_rgb: tuple[int, int, int],
    weight: float,
) -> bytes:
    """Stateless fallback reference color-tone blend when pipeline lacks IP-Adapter API."""
    blend = max(0.0, min(0.35, weight * 0.25))
    if blend <= 0.0:
        return rgb_bytes
    inv = 1.0 - blend
    luts: list[bytes] = []
    for ch_val in ref_rgb:
        table = bytearray(256)
        for v in range(256):
            blended = int(round(v * inv + ch_val * blend))
            table[v] = 0 if blended < 0 else (255 if blended > 255 else blended)
        luts.append(bytes(table))
    out = bytearray(len(rgb_bytes))
    out[0::3] = rgb_bytes[0::3].translate(luts[0])
    out[1::3] = rgb_bytes[1::3].translate(luts[1])
    out[2::3] = rgb_bytes[2::3].translate(luts[2])
    return bytes(out)


def _split_clauses_lower(text: str) -> set[str]:
    return {
        " ".join(part.split()).strip(" \t\r\n.,;:").lower()
        for part in (text or "").split(",")
        if part.strip(" \t\r\n.,;:")
    }


def _should_enrich_with_scene_cohesion(
    req: GenerateRequest,
    cohesion_plan: SceneCohesionPlan,
) -> bool:
    """Return True when scene-level lighting/style or cross-layer category cohesion should enrich prompts.

    Preserves 100% lossless passthrough for blank `global_prompt` (#73 material-only workflows),
    zero-material requests, and generic English style prompts with no scene lighting/style/setting
    cues, no shared same-category objects, and no frosted-glass finish override.
    """
    if not req.global_prompt.strip() or not req.materials:
        return False
    lighting = cohesion_plan.lighting
    has_lighting_or_setting = bool(
        lighting.direction_explicit
        or lighting.temperature_explicit
        or lighting.hardness_explicit
        or lighting.shadow_explicit
        or lighting.scene_setting
    )
    has_explicit_scene_style = bool(
        lighting.art_style_explicit
        and (
            lighting.art_style != "stylized game background illustration"
            or any(t in ("ゲーム背景", "game background") for t in lighting.matched_terms)
        )
    )
    has_shared_category = bool(cohesion_plan.category_cohesion)
    has_frosted_override = any(
        "frosted" in obj.overrides_applied for obj in cohesion_plan.objects.values()
    )
    return (
        has_lighting_or_setting
        or has_explicit_scene_style
        or has_shared_category
        or has_frosted_override
    )


def _build_scene_cohesion_context(
    req: GenerateRequest,
    *,
    ref_supported: bool,
) -> tuple[SceneCohesionPlan, bool, dict[str, Any]]:
    cohesion_objects = [
        SceneObjectInput(
            object_id=m.id,
            name=m.name,
            prompt=m.prompt,
            color=m.color,
            layer_id=req.layer_id,
            palette_colors=m.palette_colors,
            opacity=m.opacity,
        )
        for m in req.materials
    ]
    cohesion_plan = build_scene_cohesion_plan(
        req.global_prompt,
        cohesion_objects,
        negative_prompt=req.negative_prompt,
        global_reference=(req.reference_image if ref_supported else None),
    )
    enrichment_active = _should_enrich_with_scene_cohesion(req, cohesion_plan)
    summary = cohesion_plan.to_applied_settings()
    summary["enrichment_applied"] = enrichment_active
    return cohesion_plan, enrichment_active, summary


def _enrich_regional_plan_with_scene_cohesion(
    plan: RegionalConditioningPlan,
    cohesion_plan: SceneCohesionPlan,
    *,
    raw_global_prompt: str,
    silhouette_positive_cue: str = "",
    silhouette_negative_cue: str = "",
) -> RegionalConditioningPlan:
    """Enrich a `RegionalConditioningPlan` with scene lighting & cross-layer cohesion within 77 CLIP tokens."""
    global_pos_clauses: list[tuple[int, str]] = [(1, cohesion_plan.global_compiled_prompt)]
    if silhouette_positive_cue:
        global_pos_clauses.append((7, silhouette_positive_cue))
    enriched_global_pos, _, _ = fit_prompt_to_clip_budget(
        global_pos_clauses,
        max_tokens=CLIP_MAX_TOKENS,
    )

    global_neg_clauses: list[tuple[int, str]] = []
    if cohesion_plan.global_negative_prompt:
        global_neg_clauses.append((1, cohesion_plan.global_negative_prompt))
    if plan.negative_prompt:
        global_neg_clauses.append((2, plan.negative_prompt))
    if silhouette_negative_cue:
        global_neg_clauses.append((3, silhouette_negative_cue))
    enriched_global_neg = (
        fit_prompt_to_clip_budget(global_neg_clauses, max_tokens=CLIP_MAX_TOKENS)[0]
        if global_neg_clauses
        else ""
    )
    global_neg_seen = _split_clauses_lower(enriched_global_neg)

    enriched_regions: list[MaterialRegionPlan] = []
    for region in plan.regions:
        obj = cohesion_plan.objects.get(region.material_id)
        if obj is None:
            enriched_regions.append(region)
            continue

        pos_clauses: list[tuple[int, str]] = [(1, obj.compiled_prompt)]
        if silhouette_positive_cue:
            pos_clauses.append((7, silhouette_positive_cue))
        enriched_combined, _, _ = fit_prompt_to_clip_budget(
            pos_clauses,
            max_tokens=CLIP_MAX_TOKENS,
        )

        obj_neg_clauses: list[tuple[int, str]] = []
        if enriched_global_neg:
            obj_neg_clauses.append((1, enriched_global_neg))
        if obj.compiled_negative_prompt:
            obj_neg_clauses.append((2, obj.compiled_negative_prompt))
        if region.negative_prompt_hints:
            obj_neg_clauses.append((2, ", ".join(region.negative_prompt_hints)))

        if obj_neg_clauses:
            fitted_full_neg, _, _ = fit_prompt_to_clip_budget(
                obj_neg_clauses,
                max_tokens=CLIP_MAX_TOKENS,
            )
            region_only_hints: list[str] = []
            seen_reg = set(global_neg_seen)
            for raw_sub in fitted_full_neg.split(","):
                sub = " ".join(raw_sub.split()).strip(" \t\r\n.,;:")
                if not sub:
                    continue
                key = sub.lower()
                if key not in seen_reg:
                    seen_reg.add(key)
                    region_only_hints.append(sub)
            new_neg_hints = tuple(region_only_hints)
        else:
            new_neg_hints = ()

        eff_mat_en = obj.profile.english_description or region.effective_material_prompt
        if contains_japanese(eff_mat_en):
            eff_mat_en = obj.category.replace("_", " ")
        mat_was_jp = contains_japanese(region.original_material_prompt)

        enriched_regions.append(
            replace(
                region,
                combined_prompt=enriched_combined,
                translated_prompt=(
                    eff_mat_en
                    if (region.translated_prompt is not None or mat_was_jp)
                    else region.translated_prompt
                ),
                prompt_translated=bool(region.prompt_translated or mat_was_jp),
                negative_prompt_hints=new_neg_hints,
            )
        )

    raw_g = raw_global_prompt.strip()
    global_was_jp = contains_japanese(raw_g)
    return replace(
        plan,
        global_prompt=enriched_global_pos,
        negative_prompt=enriched_global_neg,
        regions=tuple(enriched_regions),
        original_global_prompt=(
            raw_g if (global_was_jp and not plan.original_global_prompt) else plan.original_global_prompt
        ),
        global_prompt_translated=bool(plan.global_prompt_translated or global_was_jp),
    )


def _apply_scene_cohesion_glass_stain_guard(
    image: RgbaImage,
    materials: Sequence[Any],
    cohesion_plan: SceneCohesionPlan,
    *,
    region_mask_weights: bytes | None = None,
) -> RgbaImage:
    """Suppress isolated anomalous dark interior stains inside slender/frosted glass masks."""
    if not materials or not cohesion_plan.objects:
        return image
    cohesion_masks: dict[str, bytes] = {}
    for entry in materials:
        mid = str(getattr(entry, "material_id", None) or getattr(entry, "id", ""))
        mw = getattr(entry, "mask_weights", None)
        if mid and mw:
            cohesion_masks[mid] = mw
    if not cohesion_masks:
        return image
    return suppress_translucent_glass_interior_stain(
        image,
        cohesion_masks,
        {},
        cohesion_plan,
        region_mask_weights=region_mask_weights,
    )


def _enrich_layout_plan_with_scene_cohesion(
    obj_plan: Any,
    cohesion_plan: SceneCohesionPlan,
    *,
    neg_allowed: bool,
) -> Any:
    """Enrich `layout_guided` per-object prompts with scene lighting & cohesion within 77 CLIP tokens."""
    updated_items = []
    for item in obj_plan.items:
        obj = cohesion_plan.objects.get(item.material_id)
        if obj is None:
            updated_items.append(item)
            continue

        pos_clauses: list[tuple[int, str]] = []
        missing_shapes = [
            sc for sc in obj.profile.shape_cues if sc.lower() not in obj.compiled_prompt.lower()
        ]
        if missing_shapes:
            pos_clauses.append((1, ", ".join(missing_shapes)))
        pos_clauses.append((1, obj.compiled_prompt))
        if item.positive_prompt:
            pos_clauses.append((7, item.positive_prompt))
        new_pos, _, _ = fit_prompt_to_clip_budget(pos_clauses, max_tokens=CLIP_MAX_TOKENS)

        if neg_allowed:
            neg_clauses: list[tuple[int, str]] = []
            if obj.compiled_negative_prompt:
                neg_clauses.append((1, obj.compiled_negative_prompt))
            if item.negative_prompt:
                neg_clauses.append((2, item.negative_prompt))
            new_neg = (
                fit_prompt_to_clip_budget(neg_clauses, max_tokens=CLIP_MAX_TOKENS)[0]
                if neg_clauses
                else ""
            )
        else:
            new_neg = ""

        updated_items.append(
            replace(item, positive_prompt=new_pos, negative_prompt=new_neg)
        )
    return replace(obj_plan, items=tuple(updated_items))


@dataclass(frozen=True)
class PreviewPresetSpec:
    """Declarative preview inference preset for `DiffusersInferenceEngine` (Issues #72 / #75).

    Wave 4 / 4.5 A100 sweeps (`issue75-nonlcm-karras` & `issue75-nonlcm-prior`)
    demonstrated that disabling LCM-LoRA and running `DPMSolverMultistepScheduler`
    with Karras sigmas + Full SDXL VAE at `CFG=5.0` outperforms LCM-LoRA (`CFG=1.5`)
    on both speed (`1.78 s` vs `2.02 s` at 8 steps) and fine material detail
    (`+182.9%` composite detail at 10 steps).
    """

    name: str
    label: str
    scheduler: str
    use_lcm_lora: bool
    steps: int
    guidance_scale: float
    strength: float
    use_full_vae: bool = False
    supports_negative_prompt: bool = True
    override_request_settings: bool = False
    description: str = ""

    @property
    def effective_steps(self) -> int:
        return max(1, int(self.steps * self.strength))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "scheduler": self.scheduler,
            "use_lcm_lora": self.use_lcm_lora,
            "steps": self.steps,
            "effective_steps": self.effective_steps,
            "guidance_scale": self.guidance_scale,
            "strength": self.strength,
            "use_full_vae": self.use_full_vae,
            "supports_negative_prompt": self.supports_negative_prompt,
            "override_request_settings": self.override_request_settings,
            "description": self.description,
        }


DEFAULT_PREVIEW_PRESET: str = "lcm_default"

_PREVIEW_PRESETS_DICT: dict[str, PreviewPresetSpec] = {
    "lcm_default": PreviewPresetSpec(
        name="lcm_default",
        label="SDXL + LCM-LoRA default preview",
        scheduler="lcm",
        use_lcm_lora=True,
        steps=8,
        guidance_scale=1.5,
        strength=0.72,
        use_full_vae=False,
        supports_negative_prompt=True,
        override_request_settings=False,
        description=(
            "Default SDXL + LCM-LoRA preview preset preserving 100% backward "
            "compatibility with LoadedPresets and incoming request settings."
        ),
    ),
    "nonlcm_karras_fast": PreviewPresetSpec(
        name="nonlcm_karras_fast",
        label="Non-LCM DPM++ 2M Karras fast preview (8-step CFG 5.0)",
        scheduler="dpmpp_2m_karras",
        use_lcm_lora=False,
        steps=8,
        guidance_scale=5.0,
        strength=0.65,
        use_full_vae=True,
        supports_negative_prompt=True,
        override_request_settings=True,
        description=(
            "Wave 4/4.5 A100-verified fast non-LCM preview: DPM++ 2M Karras, "
            "8 steps (eff 5), CFG 5.0, strength 0.65, LCM-LoRA disabled, Full SDXL VAE "
            "(1.78 s on A100 — faster than LCM 2.02 s with sharp wood/metal/lace)."
        ),
    ),
    "nonlcm_karras_detail": PreviewPresetSpec(
        name="nonlcm_karras_detail",
        label="Non-LCM DPM++ 2M Karras detail preview (10-step CFG 5.0)",
        scheduler="dpmpp_2m_karras",
        use_lcm_lora=False,
        steps=10,
        guidance_scale=5.0,
        strength=0.70,
        use_full_vae=True,
        supports_negative_prompt=True,
        override_request_settings=True,
        description=(
            "Wave 4/4.5 A100-verified high-detail non-LCM preview: DPM++ 2M Karras, "
            "10 steps (eff 7), CFG 5.0, strength 0.70, LCM-LoRA disabled, Full SDXL VAE "
            "(2.36 s on A100, +182.9% composite detail, zero LCM mushiness)."
        ),
    ),
}

PREVIEW_PRESETS: Mapping[str, PreviewPresetSpec] = MappingProxyType(_PREVIEW_PRESETS_DICT)
VALID_PREVIEW_PRESETS: tuple[str, ...] = tuple(_PREVIEW_PRESETS_DICT.keys())


def resolve_preview_preset(
    preview_preset: str | PreviewPresetSpec | None = None,
) -> PreviewPresetSpec:
    """Validate and resolve a preview preset name or spec into a `PreviewPresetSpec`."""
    if preview_preset is None:
        return PREVIEW_PRESETS[DEFAULT_PREVIEW_PRESET]
    if isinstance(preview_preset, PreviewPresetSpec):
        if preview_preset.scheduler not in VALID_SCHEDULERS:
            raise ValueError(
                f"Unsupported preview preset scheduler '{preview_preset.scheduler}' "
                f"(expected one of {VALID_SCHEDULERS})"
            )
        if not isinstance(preview_preset.steps, int) or isinstance(preview_preset.steps, bool) or preview_preset.steps < 1:
            raise ValueError(f"Preview preset steps must be an int >= 1, got {preview_preset.steps!r}")
        strength_f = float(preview_preset.strength)
        if not math.isfinite(strength_f) or not (0.0 < strength_f <= 1.0):
            raise ValueError(
                f"Preview preset strength must be a finite float in (0.0, 1.0], got {preview_preset.strength!r}"
            )
        guidance_f = float(preview_preset.guidance_scale)
        if not math.isfinite(guidance_f) or guidance_f < 0.0:
            raise ValueError(
                f"Preview preset guidance_scale must be a finite float >= 0.0, got {preview_preset.guidance_scale!r}"
            )
        if int(preview_preset.steps * strength_f) < 1:
            raise ValueError(
                f"Preview preset effective steps int({preview_preset.steps} * "
                f"{preview_preset.strength}) must be >= 1"
            )
        return preview_preset
    if not isinstance(preview_preset, str):
        raise ValueError(
            f"preview_preset must be a str or PreviewPresetSpec, got {type(preview_preset).__name__}"
        )
    key = preview_preset.strip()
    if key not in PREVIEW_PRESETS:
        raise ValueError(
            f"Unsupported preview_preset '{preview_preset}' "
            f"(expected one of {VALID_PREVIEW_PRESETS})"
        )
    return PREVIEW_PRESETS[key]


DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE: int = 32

PromptEmbedsCacheKey = tuple[
    str,        # prompt
    str,        # negative_prompt
    bool,       # do_classifier_free_guidance
    int | None, # clip_skip
    Any,        # lora_signature (hashable canonical adapter/LoRA state)
    str,        # device_str
    str,        # dtype_str
    int,        # pipe_identity
]


class _CachedPromptEmbeds(NamedTuple):
    """Cached SDXL Dual-CLIP text embeddings `(CLIP-L + OpenCLIP-bigG)`."""

    prompt_embeds: Any
    negative_prompt_embeds: Any
    pooled_prompt_embeds: Any
    negative_pooled_prompt_embeds: Any


@dataclass(frozen=True)
class _PromptEmbedsCacheStatsSnapshot:
    hits: int = 0
    misses: int = 0
    entries: int = 0
    maxsize: int = DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE
    fallbacks: int = 0
    evictions: int = 0


def _canonical_prompt_dtype_str(dtype: Any) -> str:
    """Normalize string or `torch.dtype` values to a canonical cache key token."""
    raw = str(dtype).strip().lower()
    if raw in ("bf16", "bfloat16", "torch.bfloat16"):
        return "bf16"
    if raw in ("fp16", "float16", "half", "torch.float16"):
        return "fp16"
    if raw in ("fp32", "float32", "float", "torch.float32"):
        return "fp32"
    return raw


def _canonical_prompt_device_str(device: Any) -> str:
    return str(device).strip().lower()


def _canonicalize_lora_signature(sig: Any) -> Any:
    """Convert any LoRA/adapter state descriptor into a deterministic hashable token."""
    if sig is None:
        return ()
    if isinstance(sig, (str, bytes, int, float, bool)):
        return sig
    if isinstance(sig, tuple):
        return tuple(_canonicalize_lora_signature(item) for item in sig)
    if isinstance(sig, list):
        return tuple(_canonicalize_lora_signature(item) for item in sig)
    if isinstance(sig, Mapping):
        return tuple(
            sorted((str(k), _canonicalize_lora_signature(v)) for k, v in sig.items())
        )
    if isinstance(sig, (set, frozenset)):
        return tuple(sorted(str(item) for item in sig))
    return str(sig)


def _cast_prompt_tensor(
    tensor: Any,
    *,
    device: Any | None,
    torch_dtype: Any | None,
) -> Any:
    if tensor is None or not hasattr(tensor, "to"):
        return tensor
    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    if not kwargs:
        return tensor
    try:
        return tensor.to(**kwargs)
    except TypeError:
        if device is not None and torch_dtype is not None:
            try:
                return tensor.to(device, torch_dtype)
            except TypeError:
                return tensor.to(device)
        if device is not None:
            return tensor.to(device)
        return tensor.to(torch_dtype)


def _prompt_embed_kwargs_for_pipe(
    embeds: _CachedPromptEmbeds,
    *,
    do_cfg: bool,
) -> dict[str, Any]:
    """Build Diffusers SDXL `pipe(...)` embedding kwargs without raw prompt strings."""
    kwargs: dict[str, Any] = {
        "prompt_embeds": embeds.prompt_embeds,
        "pooled_prompt_embeds": embeds.pooled_prompt_embeds,
    }
    if do_cfg:
        if embeds.negative_prompt_embeds is not None:
            kwargs["negative_prompt_embeds"] = embeds.negative_prompt_embeds
        if embeds.negative_pooled_prompt_embeds is not None:
            kwargs["negative_pooled_prompt_embeds"] = embeds.negative_pooled_prompt_embeds
    return kwargs


class _PromptEmbedsCache:
    """Thread-safe bounded LRU cache for SDXL Dual-CLIP prompt embeddings (Issues #149 / #75 / #108).

    Keys strictly on:
        `(prompt, negative_prompt, do_classifier_free_guidance, clip_skip,
          lora_signature, device_str, dtype_str, pipe_identity)`

    `lora_signature` captures active LoRA/adapter state so toggling between LCM-LoRA
    and non-LCM Karras presets (`#75`) never serves stale text embeddings.
    """

    def __init__(
        self,
        maxsize: int = DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE,
        *,
        torch_module: Any | None = None,
    ) -> None:
        if not isinstance(maxsize, int) or isinstance(maxsize, bool) or maxsize < 1:
            raise ValueError(f"_PromptEmbedsCache maxsize must be an int >= 1, got {maxsize!r}")
        self._maxsize = int(maxsize)
        self._torch = torch_module
        self._lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._entries: OrderedDict[PromptEmbedsCacheKey, _CachedPromptEmbeds] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._fallbacks = 0
        self._evictions = 0
        self._stats_snapshot = _PromptEmbedsCacheStatsSnapshot(maxsize=self._maxsize)

    def _publish_stats_locked(self) -> None:
        snap = _PromptEmbedsCacheStatsSnapshot(
            hits=self._hits,
            misses=self._misses,
            entries=len(self._entries),
            maxsize=self._maxsize,
            fallbacks=self._fallbacks,
            evictions=self._evictions,
        )
        with self._state_lock:
            self._stats_snapshot = snap

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def make_key(
        self,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        do_classifier_free_guidance: bool = True,
        clip_skip: int | None = None,
        lora_signature: Any = (),
        device: Any = "cuda",
        dtype: Any = "bf16",
        pipe: Any | None = None,
        pipe_identity: int | None = None,
    ) -> PromptEmbedsCacheKey:
        neg_str = "" if negative_prompt is None else str(negative_prompt)
        resolved_clip_skip = None if clip_skip is None else int(clip_skip)
        resolved_pipe_id = (
            int(pipe_identity)
            if pipe_identity is not None
            else (id(pipe) if pipe is not None else 0)
        )
        return (
            str(prompt),
            neg_str,
            bool(do_classifier_free_guidance),
            resolved_clip_skip,
            _canonicalize_lora_signature(lora_signature),
            _canonical_prompt_device_str(device),
            _canonical_prompt_dtype_str(dtype),
            resolved_pipe_id,
        )

    def _resolve_inference_context(self) -> Any:
        torch_mod = self._torch
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                return nullcontext()
        inf_mode = getattr(torch_mod, "inference_mode", None)
        if callable(inf_mode):
            return inf_mode()
        no_grad = getattr(torch_mod, "no_grad", None)
        if callable(no_grad):
            return no_grad()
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
    def _build_encode_kwargs(
        encode_fn: Any,
        *,
        prompt: str,
        negative_prompt: str | None,
        do_classifier_free_guidance: bool,
        clip_skip: int | None,
        device_arg: Any,
        num_images_per_prompt: int,
    ) -> dict[str, Any]:
        desired: dict[str, Any] = {
            "prompt": prompt,
            "prompt_2": None,
            "device": device_arg,
            "num_images_per_prompt": num_images_per_prompt,
            "do_classifier_free_guidance": do_classifier_free_guidance,
            "negative_prompt": negative_prompt if do_classifier_free_guidance else None,
            "negative_prompt_2": None,
        }
        if clip_skip is not None:
            desired["clip_skip"] = clip_skip
        try:
            sig = inspect.signature(encode_fn)
        except (TypeError, ValueError):
            return desired

        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw:
            return desired
        return {k: v for k, v in desired.items() if k in sig.parameters}

    def get_or_encode(
        self,
        pipe: Any,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        do_classifier_free_guidance: bool = True,
        clip_skip: int | None = None,
        lora_signature: Any = (),
        device: Any = "cuda",
        dtype: Any = "bf16",
        torch_dtype: Any | None = None,
        num_images_per_prompt: int = 1,
        pipe_identity: int | None = None,
    ) -> _CachedPromptEmbeds | None:
        """Return cached 4-tuple SDXL prompt embeds or encode under `torch.inference_mode()`.

        Returns `None` transparently when `pipe` lacks a compatible `encode_prompt`.
        """
        encode_fn = getattr(pipe, "encode_prompt", None)
        if not callable(encode_fn):
            self.record_fallback()
            return None

        do_cfg = bool(do_classifier_free_guidance)
        key = self.make_key(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=do_cfg,
            clip_skip=clip_skip,
            lora_signature=lora_signature,
            device=device,
            dtype=dtype,
            pipe=pipe,
            pipe_identity=pipe_identity,
        )

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                self._publish_stats_locked()
                return cached

            device_arg = self._resolve_device_arg(device)
            encode_kwargs = self._build_encode_kwargs(
                encode_fn,
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_classifier_free_guidance=do_cfg,
                clip_skip=clip_skip,
                device_arg=device_arg,
                num_images_per_prompt=num_images_per_prompt,
            )

            try:
                with self._resolve_inference_context():
                    encoded = encode_fn(**encode_kwargs)
            except TypeError:
                self._fallbacks += 1
                self._publish_stats_locked()
                return None

            if not isinstance(encoded, tuple) or len(encoded) != 4:
                self._fallbacks += 1
                self._publish_stats_locked()
                return None

            pe, npe, ppe, nppe = encoded
            if pe is None or ppe is None or (do_cfg and (npe is None or nppe is None)):
                self._fallbacks += 1
                self._publish_stats_locked()
                return None

            if torch_dtype is not None:
                pe = _cast_prompt_tensor(pe, device=device_arg, torch_dtype=torch_dtype)
                npe = _cast_prompt_tensor(npe, device=device_arg, torch_dtype=torch_dtype)
                ppe = _cast_prompt_tensor(ppe, device=device_arg, torch_dtype=torch_dtype)
                nppe = _cast_prompt_tensor(nppe, device=device_arg, torch_dtype=torch_dtype)

            result = _CachedPromptEmbeds(
                prompt_embeds=pe,
                negative_prompt_embeds=npe,
                pooled_prompt_embeds=ppe,
                negative_pooled_prompt_embeds=nppe,
            )
            self._misses += 1
            self._entries[key] = result
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
                self._evictions += 1
            self._publish_stats_locked()
            return result

    def record_fallback(self) -> None:
        with self._lock:
            self._fallbacks += 1
            self._publish_stats_locked()

    def clear(self, *, reset_stats: bool = False) -> int:
        """Clear all cached embeddings (optionally resetting counters) and return evicted count."""
        with self._lock:
            cleared = len(self._entries)
            self._entries.clear()
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._fallbacks = 0
                self._evictions = 0
            self._publish_stats_locked()
            return cleared

    def stats(self) -> dict[str, int]:
        """Return a non-blocking snapshot of cache metrics (`hits`, `misses`, `entries`, ...)."""
        with self._state_lock:
            snap = self._stats_snapshot
        return {
            "hits": snap.hits,
            "misses": snap.misses,
            "entries": snap.entries,
            "maxsize": snap.maxsize,
            "fallbacks": snap.fallbacks,
            "evictions": snap.evictions,
        }


class _PromptCachedPipeProxy:
    """Transparent proxy routing `pipe.encode_prompt(...)` through `_PromptEmbedsCache`
    during Latent MultiDiffusion so repeated multi-material strokes share cached embeddings.
    """

    def __init__(
        self,
        pipe: Any,
        cache: _PromptEmbedsCache,
        *,
        lora_signature: tuple[Any, ...],
        dtype_key: str,
        torch_dtype: Any | None,
    ) -> None:
        self._pipe = pipe
        self._cache = cache
        self._lora_signature = lora_signature
        self._dtype_key = dtype_key
        self._torch_dtype = torch_dtype

    def encode_prompt(self, *args: Any, **kwargs: Any) -> Any:
        if (
            not args
            and "prompt" in kwargs
            and kwargs.get("prompt_2") is None
            and kwargs.get("negative_prompt_2") is None
            and int(kwargs.get("num_images_per_prompt", 1)) == 1
            and kwargs.get("prompt_embeds") is None
        ):
            do_cfg = bool(kwargs.get("do_classifier_free_guidance", True))
            device = kwargs.get("device", "cuda")
            raw_clip_skip = kwargs.get("clip_skip")
            clip_skip = (
                int(raw_clip_skip)
                if isinstance(raw_clip_skip, int) and not isinstance(raw_clip_skip, bool)
                else None
            )
            embeds = self._cache.get_or_encode(
                self._pipe,
                prompt=str(kwargs["prompt"]),
                negative_prompt=kwargs.get("negative_prompt"),
                do_classifier_free_guidance=do_cfg,
                clip_skip=clip_skip,
                lora_signature=self._lora_signature,
                device=device,
                dtype=self._dtype_key,
                torch_dtype=self._torch_dtype,
                num_images_per_prompt=1,
            )
            if embeds is not None:
                return (
                    embeds.prompt_embeds,
                    embeds.negative_prompt_embeds,
                    embeds.pooled_prompt_embeds,
                    embeds.negative_pooled_prompt_embeds,
                )
        return self._pipe.encode_prompt(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._pipe, name)


@dataclass(frozen=True)
class _PipelineStateSnapshot:
    """Snapshot of mutable resident pipeline state for `try/finally` restoration."""

    scheduler: Any
    scheduler_name: str | None
    lora_enabled: bool
    active_vae: str
    active_mode: str | None
    active_preview_preset: str | None


@dataclass(frozen=True)
class DiffusersInferenceOutput(InferenceOutput):
    """`InferenceOutput` carrying granular per-request stage & IP-Adapter timings."""

    timings: dict[str, Any] = field(default_factory=dict)


def _has_genuinely_unassigned_pixels(
    req: GenerateRequest,
    plan: RegionalConditioningPlan,
) -> bool:
    """Return True iff active painted pixels exist that are not covered by active material masks.

    Anti-aliased or semi-transparent brush strokes painted with a material have `0 < mask == alpha < 255`,
    which `build_regional_conditioning_plan` counts as `unassigned_pixel_count > 0` because `covered < 255`.
    Comparing combined material coverage against pixel alpha distinguishes genuine unassigned pixels from
    anti-aliased stroke edges so 1-material strokes avoid running a redundant 2nd diffusion pass.
    """
    if plan.unassigned_mask_weights is None or plan.unassigned_pixel_count <= 0:
        return False
    if not plan.regions:
        return True

    active_ids = {r.material_id for r in plan.regions}
    active_mats = [m for m in req.materials if m.id in active_ids]
    if not active_mats:
        return True

    if _NP is not None:
        alpha = _NP.frombuffer(req.image.pixels, dtype=_NP.uint8).reshape(-1, 4)[:, 3]
        active = alpha > 0
        if req.region_mask_weights is not None:
            active = active & (_NP.frombuffer(req.region_mask_weights, dtype=_NP.uint8) > 0)
        if not bool(_NP.any(active)):
            return False
        total_cov = _NP.zeros(alpha.shape[0], dtype=_NP.uint16)
        for mat in active_mats:
            total_cov += _NP.frombuffer(mat.mask_weights, dtype=_NP.uint8).astype(_NP.uint16)
        return bool(_NP.any(total_cov[active] < alpha[active].astype(_NP.uint16)))

    alpha_bytes = req.image.pixels[3::4]
    region_mask = req.region_mask_weights
    mat_masks = [m.mask_weights for m in active_mats]
    for idx, a_val in enumerate(alpha_bytes):
        if a_val == 0:
            continue
        if region_mask is not None and region_mask[idx] == 0:
            continue
        cov = 0
        for mw in mat_masks:
            cov += mw[idx]
            if cov >= a_val:
                break
        if cov < a_val:
            return True
    return False


class DiffusersInferenceEngine:
    """Resident SDXL img2img backend supporting #8 presets, #11 regional materials & IP-Adapter."""

    def __init__(
        self,
        config: InferenceEngineConfig | None = None,
        *,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
        preload_ip_adapter: bool = False,
        ip_adapter_embed_cache_max_entries: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_ENTRIES,
        ip_adapter_embed_cache_max_bytes: int = DEFAULT_IP_ADAPTER_EMBED_CACHE_MAX_BYTES,
        enable_texture_prior: bool = True,
        preview_preset: str | PreviewPresetSpec | None = None,
        prompt_embed_cache_maxsize: int = DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE,
    ) -> None:
        self._config = config or InferenceEngineConfig(backend="diffusers", device="cuda")
        if self._config.scheduler is not None and self._config.scheduler not in VALID_SCHEDULERS:
            raise EngineLoadError(f"Unsupported scheduler '{self._config.scheduler}'")
        if self._config.dtype not in VALID_DTYPES:
            raise EngineLoadError(f"Unsupported dtype '{self._config.dtype}'")
        if self._config.silhouette_mode not in VALID_SILHOUETTE_MODES:
            raise EngineLoadError(
                f"Unsupported silhouette_mode '{self._config.silhouette_mode}' "
                f"(expected one of {VALID_SILHOUETTE_MODES})"
            )
        if self._config.interior_alpha_mode not in VALID_INTERIOR_ALPHA_MODES:
            raise EngineLoadError(
                f"Unsupported interior_alpha_mode '{self._config.interior_alpha_mode}' "
                f"(expected one of {VALID_INTERIOR_ALPHA_MODES})"
            )
        if self._config.crop_detail_mode not in VALID_CROP_DETAIL_MODES:
            raise EngineLoadError(
                f"Unsupported crop_detail_mode '{self._config.crop_detail_mode}' "
                f"(expected one of {VALID_CROP_DETAIL_MODES})"
            )
        if self._config.synthesis_mode not in VALID_SYNTHESIS_MODES:
            raise EngineLoadError(
                f"Unsupported synthesis_mode '{self._config.synthesis_mode}' "
                f"(expected one of {VALID_SYNTHESIS_MODES})"
            )
        if self._config.device != "cuda":
            raise GpuPolicyError(
                f"DiffusersInferenceEngine requires device='cuda' on NVIDIA A100/H100, got '{self._config.device}'. "
                "Use --backend stub for GPU-free CPU verification."
            )

        raw_preview_preset = (
            preview_preset
            if preview_preset is not None
            else getattr(self._config, "preview_preset", DEFAULT_PREVIEW_PRESET)
        )
        self._preview_preset: PreviewPresetSpec = resolve_preview_preset(raw_preview_preset)

        self._presets: LoadedPresets = load_inference_presets(
            self._config.presets_path,
            preview_no_cfg=self._config.preview_no_cfg,
            reference_image_mode=self._config.reference_image_mode,
        )
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe: Any | None = None
        self._base_scheduler_config: Any | None = None
        self._scheduler_cache: dict[str, Any] = {}
        self._schedulers: dict[str, Any] = {}
        self._lcm_lora_loaded = False
        self._lora_enabled = False
        self._lora_load_count = 0
        self._active_mode: str | None = None
        self._active_scheduler_name: str | None = None
        self._active_preview_preset_name: str | None = None
        self._load_count = 0
        self._metadata: ModelMetadata | None = None
        if (
            not isinstance(prompt_embed_cache_maxsize, int)
            or isinstance(prompt_embed_cache_maxsize, bool)
            or prompt_embed_cache_maxsize < 1
        ):
            raise ValueError(
                "prompt_embed_cache_maxsize must be an int >= 1, "
                f"got {prompt_embed_cache_maxsize!r}"
            )
        self._prompt_cache_maxsize = int(prompt_embed_cache_maxsize)
        self._prompt_cache: _PromptEmbedsCache | None = (
            _PromptEmbedsCache(
                maxsize=self._prompt_cache_maxsize,
                torch_module=torch_module,
            )
            if self._config.use_prompt_cache
            else None
        )
        self._rejected_prompt_embeds_pipe_id: int | None = None
        self._tiny_vae_mgr: TinyVaePreviewManager | None = None
        self._tiny_vae_loaded = False
        self._active_vae: str = "full"
        self._pipe_kwarg_cache_ref: Any | None = None
        self._pipe_kwarg_names: frozenset[str] | None = None
        self._pipe_has_var_kw: bool = True
        self._stream_lock = threading.RLock()
        self._stream_engine: SdxlStreamBatchEngine | None = None
        self._stream_epoch = 0
        self._preload_ip_adapter = bool(
            preload_ip_adapter or getattr(self._config, "preload_ip_adapter", False)
        )
        self._enable_texture_prior = bool(
            enable_texture_prior and getattr(self._config, "enable_texture_prior", True)
        )
        self._ip_adapter_mgr = ResidentIpAdapterManager(
            max_entries=ip_adapter_embed_cache_max_entries,
            max_bytes=ip_adapter_embed_cache_max_bytes,
            torch_module=torch_module,
        )

    @property
    def presets(self) -> LoadedPresets:
        return self._presets

    @property
    def preview_preset(self) -> str:
        return self._preview_preset.name

    @property
    def preview_preset_spec(self) -> PreviewPresetSpec:
        return self._preview_preset

    def set_preview_preset(
        self,
        preview_preset: str | PreviewPresetSpec,
    ) -> PreviewPresetSpec:
        """Select active runtime preview preset (`lcm_default`, `nonlcm_karras_fast`, `nonlcm_karras_detail`)."""
        resolved = resolve_preview_preset(preview_preset)
        self._preview_preset = resolved
        return resolved

    @property
    def lora_enabled(self) -> bool:
        return self._lora_enabled

    @property
    def active_scheduler_name(self) -> str | None:
        return self._active_scheduler_name

    @property
    def cached_schedulers(self) -> tuple[str, ...]:
        return tuple(sorted(self._scheduler_cache.keys()))

    @property
    def preload_ip_adapter(self) -> bool:
        return self._preload_ip_adapter

    @property
    def enable_texture_prior(self) -> bool:
        return self._enable_texture_prior

    @property
    def ip_adapter_load_count(self) -> int:
        return self._ip_adapter_mgr.load_count

    @property
    def ip_adapter_manager(self) -> ResidentIpAdapterManager:
        return self._ip_adapter_mgr

    def clear_reference_cache(self, *, reset_stats: bool = False) -> int:
        """Clear cached pre-encoded IP-Adapter image embeddings cleanly (Issue #149)."""
        return self._ip_adapter_mgr.clear_reference_cache(reset_stats=reset_stats)

    @property
    def prompt_embed_cache(self) -> _PromptEmbedsCache | None:
        return self._prompt_cache

    def prompt_embed_cache_stats(self) -> dict[str, Any]:
        """Return a non-blocking summary of the SDXL Dual-CLIP prompt embedding cache."""
        if self._prompt_cache is None:
            return {
                "enabled": False,
                "hits": 0,
                "misses": 0,
                "entries": 0,
                "maxsize": 0,
                "fallbacks": 0,
                "evictions": 0,
            }
        return {"enabled": True, **self._prompt_cache.stats()}

    def clear_prompt_cache(self, *, reset_stats: bool = False) -> int:
        """Clear cached SDXL Dual-CLIP prompt embeddings cleanly."""
        if self._prompt_cache is None:
            return 0
        return self._prompt_cache.clear(reset_stats=reset_stats)

    def diagnostics(self) -> dict[str, Any]:
        """Return a non-blocking engine diagnostics/health snapshot including prompt cache stats."""
        return {
            "backend": "diffusers",
            "loaded": self._pipe is not None,
            "model_id": self._config.model_id,
            "dtype": self._config.dtype,
            "device": self._config.device,
            "load_count": self._load_count,
            "lora_load_count": self._lora_load_count,
            "lora_enabled": self._lora_enabled,
            "active_mode": self._active_mode,
            "active_scheduler": self._active_scheduler_name,
            "active_vae": self._active_vae,
            "preview_preset": self._preview_preset.name,
            "prompt_embed_cache": self.prompt_embed_cache_stats(),
            "ip_adapter_load_count": self._ip_adapter_mgr.load_count,
        }

    def health_snapshot(self) -> dict[str, Any]:
        """Return engine-level health diagnostics including `prompt_embed_cache` stats."""
        return self.diagnostics()

    def _current_lora_signature(self, pipe: Any) -> tuple[Any, ...]:
        """Build a deterministic hashable signature of active LoRA/adapter state on `pipe`."""
        active_adapters: tuple[str, ...] = ()
        get_active = getattr(pipe, "get_active_adapters", None)
        if callable(get_active):
            try:
                raw_active = get_active()
                if isinstance(raw_active, (list, tuple, set, frozenset)):
                    active_adapters = tuple(str(a) for a in raw_active)
                elif raw_active:
                    active_adapters = (str(raw_active),)
            except Exception:
                active_adapters = ()
        else:
            raw_attr = getattr(pipe, "active_adapters", None)
            if isinstance(raw_attr, (list, tuple, set, frozenset)):
                active_adapters = tuple(str(a) for a in raw_attr)
            elif isinstance(raw_attr, str) and raw_attr:
                active_adapters = (raw_attr,)

        lora_scale = getattr(pipe, "_lora_scale", None)
        if lora_scale is None:
            lora_scale = getattr(pipe, "lora_scale", None)
        lora_scale_key = (
            round(float(lora_scale), 6)
            if isinstance(lora_scale, (int, float)) and not isinstance(lora_scale, bool)
            else None
        )
        lcm_adapter_state: tuple[Any, ...] = (
            (
                self._presets.preview.lcm_lora_adapter_name,
                round(float(self._presets.preview.lcm_lora_scale), 6),
            )
            if (self._lcm_lora_loaded and self._lora_enabled)
            else ()
        )
        return (
            bool(self._lcm_lora_loaded),
            bool(self._lora_enabled),
            int(self._lora_load_count),
            lcm_adapter_state,
            active_adapters,
            lora_scale_key,
        )

    @property
    def enable_stream_preview(self) -> bool:
        return self._config.enable_stream_preview

    @property
    def stream_epoch(self) -> int:
        with self._stream_lock:
            if self._stream_engine is not None:
                return self._stream_engine.stream_epoch
            return self._stream_epoch

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
        clear_reference_cache: bool | None = None,
    ) -> dict[str, Any]:
        """Clear resident SDXL StreamDiffusion pipeline state cleanly (Issue #108 & #149)."""
        should_clear_ref = (
            clear_reference_cache
            if clear_reference_cache is not None
            else (
                reason not in ("fallback_to_condition_b", "pen_up_final")
                and not str(reason).startswith("mode_switch:")
            )
        )
        cleared_ref_entries = self.clear_reference_cache() if should_clear_ref else 0
        cleared_prompt_entries = self.clear_prompt_cache() if clear_prompt_cache else 0
        with self._stream_lock:
            if self._stream_engine is not None:
                rec = self._stream_engine.reset_stream_state(
                    reason=reason,
                    clear_prompt_cache=clear_prompt_cache,
                )
                self._stream_epoch = rec.epoch
                return {
                    "stream_epoch": rec.epoch,
                    "cleared_slots": rec.cleared_slots,
                    "reason": rec.reason,
                    "cleared_prompt_cache": rec.cleared_prompt_cache,
                    "cleared_prompt_cache_entries": cleared_prompt_entries,
                    "cleared_reference_cache_entries": cleared_ref_entries,
                }
            self._stream_epoch += 1
            return {
                "stream_epoch": self._stream_epoch,
                "cleared_slots": 0,
                "reason": str(reason),
                "cleared_prompt_cache": bool(clear_prompt_cache),
                "cleared_prompt_cache_entries": cleared_prompt_entries,
                "cleared_reference_cache_entries": cleared_ref_entries,
            }

    @property
    def silhouette_mode(self) -> str:
        return self._config.silhouette_mode

    @property
    def interior_alpha_mode(self) -> str:
        return self._config.interior_alpha_mode

    @property
    def crop_detail_mode(self) -> str:
        return self._config.crop_detail_mode

    @property
    def synthesis_mode(self) -> str:
        return self._config.synthesis_mode

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def lora_load_count(self) -> int:
        return self._lora_load_count

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    def _import_deps(self) -> tuple[Any, Any, Any]:
        missing: list[str] = []
        torch_mod = self._torch
        diffusers_mod = self._diffusers
        pil_mod = self._pil_image

        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("torch")
        if diffusers_mod is None:
            try:
                import diffusers as diffusers_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("diffusers")
        if pil_mod is None:
            try:
                from PIL import Image as pil_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("Pillow")

        if missing:
            raise EngineLoadError(
                f"Missing required GPU inference packages: {', '.join(missing)}. "
                "Install PyTorch CUDA wheel and experiments/requirements-gpu.txt on an A100/H100 VM, "
                "or run with --backend stub on CPU."
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            return True
        return False

    @staticmethod
    def _cleanup_cuda(torch_mod: Any) -> None:
        gc.collect()
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and hasattr(cuda, "empty_cache"):
            try:
                cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _snapshot_cuda_mb(torch_mod: Any) -> dict[str, float]:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None:
            return {}
        out: dict[str, float] = {}
        try:
            out["vram_allocated_mb"] = _bytes_to_mb(int(cuda.memory_allocated(0)))
            out["vram_reserved_mb"] = _bytes_to_mb(int(cuda.memory_reserved(0)))
            out["peak_vram_allocated_mb"] = _bytes_to_mb(int(cuda.max_memory_allocated(0)))
            out["peak_vram_reserved_mb"] = _bytes_to_mb(int(cuda.max_memory_reserved(0)))
        except Exception:
            pass
        return out

    @staticmethod
    def _clone_scheduler_config(base_config: Any) -> Any:
        """Clone scheduler config defensively so `from_config(...)` never mutates cached base config."""
        try:
            return copy.deepcopy(base_config)
        except Exception:
            return base_config

    @classmethod
    def _build_scheduler(cls, diffusers_mod: Any, base_config: Any, scheduler_name: str) -> Any:
        cfg = cls._clone_scheduler_config(base_config)
        if scheduler_name == "euler":
            return diffusers_mod.EulerDiscreteScheduler.from_config(cfg)
        if scheduler_name == "euler_a":
            return diffusers_mod.EulerAncestralDiscreteScheduler.from_config(cfg)
        if scheduler_name == "dpmpp_2m":
            dpmpp_cls = getattr(diffusers_mod, "DPMSolverMultistepScheduler", None)
            if dpmpp_cls is None:
                raise EngineLoadError(
                    "Diffusers DPMSolverMultistepScheduler is unavailable for scheduler 'dpmpp_2m'"
                )
            return dpmpp_cls.from_config(cfg)
        if scheduler_name == "dpmpp_2m_karras":
            dpmpp_cls = getattr(diffusers_mod, "DPMSolverMultistepScheduler", None)
            if dpmpp_cls is None:
                raise EngineLoadError(
                    "Diffusers DPMSolverMultistepScheduler is unavailable for scheduler 'dpmpp_2m_karras'"
                )
            return dpmpp_cls.from_config(cfg, use_karras_sigmas=True)
        if scheduler_name == "ddim":
            return diffusers_mod.DDIMScheduler.from_config(cfg)
        if scheduler_name == "lcm":
            return diffusers_mod.LCMScheduler.from_config(cfg)
        raise EngineLoadError(f"Unsupported scheduler '{scheduler_name}'")

    def _get_or_build_scheduler(self, scheduler_name: str) -> Any:
        """Return cached scheduler instance for `scheduler_name`, building at most once."""
        cached = self._scheduler_cache.get(scheduler_name)
        if cached is not None:
            return cached
        if self._diffusers is None or self._base_scheduler_config is None:
            raise EngineRuntimeError(
                "Cannot instantiate scheduler before DiffusersInferenceEngine.load() completes"
            )
        sched = self._build_scheduler(self._diffusers, self._base_scheduler_config, scheduler_name)
        self._scheduler_cache[scheduler_name] = sched
        return sched

    def load(self) -> ModelMetadata:
        torch_mod, diffusers_mod, pil_mod = self._import_deps()
        self._torch = torch_mod
        self._diffusers = diffusers_mod
        self._pil_image = pil_mod

        if not torch_mod.cuda.is_available():
            raise GpuPolicyError(
                "CUDA is not available on this host. AssetInk Diffusers backend requires an "
                "NVIDIA A100 or H100 GPU (use --backend stub on CPU)."
            )

        device_name = str(torch_mod.cuda.get_device_name(0))
        policy_match = check_allowed_gpu_name(device_name)
        props = torch_mod.cuda.get_device_properties(0)
        total_mem_bytes = int(getattr(props, "total_memory", 0))
        vram_total_mb = _bytes_to_mb(total_mem_bytes) if total_mem_bytes > 0 else None

        # Enable TF32 matmul on A100/H100
        cuda_backend = getattr(getattr(torch_mod, "backends", None), "cuda", None)
        if cuda_backend is not None and hasattr(cuda_backend, "matmul"):
            cuda_backend.matmul.allow_tf32 = True

        dtype_map = {
            "bf16": torch_mod.bfloat16,
            "fp16": torch_mod.float16,
            "fp32": torch_mod.float32,
        }
        torch_dtype = dtype_map[self._config.dtype]

        torch_mod.cuda.synchronize(0)
        torch_mod.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()

        try:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "use_safetensors": True,
                "local_files_only": self._config.local_files_only,
                "add_watermarker": False,
            }
            if self._config.model_revision:
                load_kwargs["revision"] = self._config.model_revision
            if self._config.variant and self._config.variant.lower() != "none":
                load_kwargs["variant"] = self._config.variant
            if self._config.vae_id:
                load_kwargs["vae"] = diffusers_mod.AutoencoderKL.from_pretrained(
                    self._config.vae_id,
                    torch_dtype=torch_dtype,
                    local_files_only=self._config.local_files_only,
                )

            pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained(
                self._config.model_id,
                **load_kwargs,
            )

            # Pre-instantiate finish and preview schedulers on the single resident pipeline,
            # caching by scheduler name so preset/mode switches never rebuild or mutate base config.
            self._base_scheduler_config = self._clone_scheduler_config(pipe.scheduler.config)
            self._scheduler_cache = {}
            finish_sched_name = self._config.scheduler or self._presets.finish.scheduler
            preview_sched_name = self._presets.preview.scheduler
            self._schedulers = {
                "finish": self._get_or_build_scheduler(finish_sched_name),
                "preview": self._get_or_build_scheduler(preview_sched_name),
            }
            if (
                self._preview_preset.name != DEFAULT_PREVIEW_PRESET
                or self._preview_preset.override_request_settings
            ):
                self._get_or_build_scheduler(self._preview_preset.scheduler)
            pipe.scheduler = self._schedulers["finish"]
            self._active_scheduler_name = finish_sched_name
            # Explicitly cast all components (e.g. text_encoder_2 loaded from fp16 variant) to torch_dtype.
            pipe = pipe.to(device="cuda", dtype=torch_dtype)
            self._torch_dtype = torch_dtype
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)

            # Load LCM-LoRA once onto the same resident UNet (kept unfused for instant toggle)
            self._lcm_lora_loaded = False
            self._lora_enabled = False
            if (
                self._presets.preview.lcm_lora_enabled
                and self._presets.preview.lcm_lora_repo
                and hasattr(pipe, "load_lora_weights")
            ):
                lora_kwargs: dict[str, Any] = {
                    "adapter_name": self._presets.preview.lcm_lora_adapter_name,
                    "local_files_only": self._config.local_files_only,
                }
                if self._config.local_files_only:
                    lora_kwargs["weight_name"] = "pytorch_lora_weights.safetensors"
                pipe.load_lora_weights(self._presets.preview.lcm_lora_repo, **lora_kwargs)
                if hasattr(pipe, "disable_lora"):
                    pipe.disable_lora()
                self._lcm_lora_loaded = True
                self._lora_enabled = False
                self._lora_load_count = 1

            # Optional preview TAESDXL tiny VAE swapper (Issue #47): keep full VAE resident for finish
            self._tiny_vae_loaded = False
            self._tiny_vae_mgr = None
            self._active_vae = "full"
            if (
                self._config.use_preview_tiny_vae
                and hasattr(diffusers_mod, "AutoencoderTiny")
                and hasattr(pipe, "vae")
            ):
                try:
                    mgr = TinyVaePreviewManager(
                        taesdxl_repo=self._config.preview_tiny_vae_repo,
                        local_files_only=self._config.local_files_only,
                        torch_module=torch_mod,
                        diffusers_module=diffusers_mod,
                    )
                    mgr.load_tiny_vae(pipe, device="cuda", torch_dtype=torch_dtype)
                    self._tiny_vae_mgr = mgr
                    self._tiny_vae_loaded = True
                except Exception:
                    # Gracefully keep full SDXL VAE if offline cache lacks TAESDXL
                    self._tiny_vae_mgr = None
                    self._tiny_vae_loaded = False

            self._prompt_cache = (
                _PromptEmbedsCache(
                    maxsize=self._prompt_cache_maxsize,
                    torch_module=torch_mod,
                )
                if self._config.use_prompt_cache
                else None
            )
            self._rejected_prompt_embeds_pipe_id = None

            # Optional Issue #108 SDXL Stream Batch adapter sharing the single resident pipe
            self._stream_engine = None
            if self._config.enable_stream_preview:
                preview_sched = self._schedulers.get("preview")
                has_stream_components = (
                    hasattr(pipe, "unet")
                    and hasattr(pipe, "vae")
                    and callable(getattr(pipe, "encode_prompt", None))
                    and preview_sched is not None
                    and hasattr(preview_sched, "set_timesteps")
                    and hasattr(preview_sched, "alphas_cumprod")
                )
                if has_stream_components:
                    stream_guidance = float(self._presets.preview.default_guidance_scale)
                    stream_cfg_type = (
                        "none"
                        if (self._config.preview_no_cfg or stream_guidance <= 1.0)
                        else self._config.stream_cfg_type
                    )
                    stream_cfg = SdxlStreamBatchConfig(
                        backend="diffusers",
                        device="cuda",
                        dtype=self._config.dtype,
                        model_id=self._config.model_id,
                        model_revision=self._config.model_revision,
                        variant=self._config.variant,
                        use_taesdxl=False,  # Tiny VAE swap is managed centrally by self._tiny_vae_mgr
                        local_files_only=self._config.local_files_only,
                        t_index_list=self._config.stream_t_index_list,
                        strength=float(self._presets.preview.default_strength),
                        guidance_scale=stream_guidance,
                        cfg_type=stream_cfg_type,
                        seed=int(self._presets.preview.default_seed),
                        similarity_skip=False,
                    )
                    saved_scheduler = pipe.scheduler
                    try:
                        pipe.scheduler = preview_sched
                        self._stream_engine = SdxlStreamBatchEngine(
                            stream_cfg,
                            pipe=pipe,
                            torch_module=torch_mod,
                            diffusers_module=diffusers_mod,
                            pil_image_module=pil_mod,
                        )
                    finally:
                        pipe.scheduler = saved_scheduler

            # Bind resident IP-Adapter manager (O(1) UNet swap + bounded embed LRU cache)
            self._ip_adapter_mgr.bind_pipeline(pipe, torch_module=torch_mod)
            ip_preload_ms: float = 0.0
            if (
                self._preload_ip_adapter
                and self._presets.reference_style.method != "disabled"
                and hasattr(pipe, "load_ip_adapter")
                and callable(pipe.load_ip_adapter)
            ):
                ip_preload_ms = self._ip_adapter_mgr.preload(
                    pipe,
                    ip_adapter_repo=self._presets.reference_style.ip_adapter_repo,
                    ip_adapter_subfolder=self._presets.reference_style.ip_adapter_subfolder,
                    ip_adapter_weight=self._presets.reference_style.ip_adapter_weight,
                    device="cuda",
                    torch_dtype=torch_dtype,
                    local_files_only=self._config.local_files_only,
                )

            torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                details = self._snapshot_cuda_mb(torch_mod)
                self._cleanup_cuda(torch_mod)
                raise GpuOutOfMemoryError(
                    f"CUDA out of memory while loading '{self._config.model_id}': {exc}",
                    details=details,
                ) from exc
            if isinstance(exc, (GpuPolicyError, EngineLoadError)):
                raise
            raise EngineLoadError(f"Failed to load SDXL pipeline '{self._config.model_id}': {exc}") from exc

        load_wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._pipe = pipe
        self._pipe_kwarg_cache_ref = None
        self._pipe_kwarg_names = None
        self._pipe_has_var_kw = True
        self._active_mode = None
        self._active_preview_preset_name = None
        self._load_count += 1
        resolved_revision = resolve_hf_commit_hash(
            self._config.model_id,
            self._config.model_revision,
            pipe,
        )

        extra_meta = self._snapshot_cuda_mb(torch_mod)
        extra_meta["ip_adapter_preloaded"] = bool(
            self._preload_ip_adapter and self._ip_adapter_mgr.is_loaded
        )
        extra_meta["ip_adapter_preload_ms"] = round(ip_preload_ms, 3)
        extra_meta["ip_adapter_load_count"] = self._ip_adapter_mgr.load_count
        extra_meta["preview_preset"] = self._preview_preset.name
        extra_meta["available_preview_presets"] = list(VALID_PREVIEW_PRESETS)
        extra_meta["cached_schedulers"] = sorted(self._scheduler_cache.keys())
        extra_meta["prompt_embed_cache"] = self.prompt_embed_cache_stats()

        supports_preview_neg = (
            self._preview_preset.supports_negative_prompt
            if self._preview_preset.override_request_settings
            else self._presets.preview.supports_negative_prompt
        )

        self._metadata = ModelMetadata(
            backend="diffusers",
            model_id=self._config.model_id,
            model_revision=str(resolved_revision) if resolved_revision else None,
            scheduler=finish_sched_name,
            dtype=self._config.dtype,
            pipeline_class=type(pipe).__name__,
            gpu_available=True,
            gpu_device_name=device_name,
            gpu_policy_matched=policy_match,
            vram_total_mb=vram_total_mb,
            load_wall_ms=load_wall_ms,
            model_load_count=self._load_count,
            real_gpu_verified=True,
            supports_preview_negative_prompt=supports_preview_neg,
            lora_load_count=self._lora_load_count,
            lcm_lora_loaded=self._lcm_lora_loaded,
            preset_id=self._presets.preset_id,
            preset_verification_status=self._presets.verification_status,
            extra=extra_meta,
        )
        return self._metadata

    def current_vram_used_mb(self) -> float | None:
        if self._torch is None:
            return None
        cuda = getattr(self._torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            return None
        try:
            return _bytes_to_mb(int(cuda.memory_allocated(0)))
        except Exception:
            return None

    def _set_lora_enabled(self, pipe: Any, enabled: bool, *, force: bool = False) -> bool:
        """Toggle resident LCM-LoRA adapter without reloading weights, skipping redundant PEFT walks."""
        if not self._lcm_lora_loaded:
            self._lora_enabled = False
            return False
        if not force and self._lora_enabled == enabled:
            return self._lora_enabled
        if enabled:
            if hasattr(pipe, "enable_lora"):
                pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(
                    [self._presets.preview.lcm_lora_adapter_name],
                    adapter_weights=[self._presets.preview.lcm_lora_scale],
                )
            self._lora_enabled = True
        else:
            if hasattr(pipe, "disable_lora"):
                pipe.disable_lora()
            self._lora_enabled = False
        return self._lora_enabled

    def _set_active_vae(self, pipe: Any, target_vae: str) -> None:
        """Swap between tiny preview VAE and full SDXL VAE only when the active VAE differs."""
        if not self._tiny_vae_loaded or self._tiny_vae_mgr is None:
            self._active_vae = "full"
            return
        if target_vae == "tiny":
            if self._active_vae != "tiny" or getattr(pipe, "vae", None) is not self._tiny_vae_mgr.tiny_vae:
                self._tiny_vae_mgr.use_preview_vae(
                    pipe, device="cuda", torch_dtype=self._torch_dtype
                )
                self._active_vae = "tiny"
        else:
            if self._active_vae != "full" or getattr(pipe, "vae", None) is not self._tiny_vae_mgr.full_vae:
                self._tiny_vae_mgr.use_finish_vae(pipe)
                self._active_vae = "full"

    def _capture_pipeline_state(self, pipe: Any) -> _PipelineStateSnapshot:
        return _PipelineStateSnapshot(
            scheduler=getattr(pipe, "scheduler", None),
            scheduler_name=self._active_scheduler_name,
            lora_enabled=self._lora_enabled,
            active_vae=self._active_vae,
            active_mode=self._active_mode,
            active_preview_preset=self._active_preview_preset_name,
        )

    def _restore_pipeline_state(
        self,
        pipe: Any,
        snapshot: _PipelineStateSnapshot,
        *,
        force_lora_sync: bool = False,
    ) -> None:
        """Restore scheduler, LoRA adapter, VAE, and mode state cleanly inside `finally:`."""
        if snapshot.scheduler is not None and getattr(pipe, "scheduler", None) is not snapshot.scheduler:
            pipe.scheduler = snapshot.scheduler
        self._active_scheduler_name = snapshot.scheduler_name
        self._set_lora_enabled(pipe, snapshot.lora_enabled, force=force_lora_sync)
        self._set_active_vae(pipe, snapshot.active_vae)
        self._active_mode = snapshot.active_mode
        self._active_preview_preset_name = snapshot.active_preview_preset

    def _switch_mode(
        self,
        mode: str,
        *,
        use_full_vae: bool = False,
        reset_stream_on_switch: bool = True,
        preview_preset: PreviewPresetSpec | None = None,
    ) -> tuple[bool, float, str, bool]:
        """Switch resident pipeline between stream_preview, preview, and finish with zero weight reload."""
        assert self._pipe is not None
        pipe = self._pipe
        t_sw = time.perf_counter()
        prev_mode = self._active_mode
        mode_switched = prev_mode is not None and prev_mode != mode
        active_preset = preview_preset if preview_preset is not None else self._preview_preset

        if (
            reset_stream_on_switch
            and mode_switched
            and (prev_mode == "stream_preview" or mode == "stream_preview")
        ):
            self.reset_stream_state(reason=f"mode_switch:{prev_mode}->{mode}")

        if mode == "stream_preview":
            target_sched = self._schedulers["preview"]
            sched_name = self._presets.preview.scheduler
            if pipe.scheduler is not target_sched:
                pipe.scheduler = target_sched
            self._active_scheduler_name = sched_name
            lora_active = self._set_lora_enabled(pipe, True)
            self._set_active_vae(pipe, "full" if use_full_vae else "tiny")
            self._active_preview_preset_name = DEFAULT_PREVIEW_PRESET
        elif mode == "preview":
            if (
                active_preset.name == DEFAULT_PREVIEW_PRESET
                and not active_preset.override_request_settings
            ):
                sched_name = self._presets.preview.scheduler
                target_sched = self._schedulers["preview"]
                want_lora = True
                want_full_vae = bool(use_full_vae)
            else:
                sched_name = active_preset.scheduler
                target_sched = self._get_or_build_scheduler(sched_name)
                want_lora = bool(active_preset.use_lcm_lora)
                want_full_vae = bool(use_full_vae or active_preset.use_full_vae)
            if pipe.scheduler is not target_sched:
                pipe.scheduler = target_sched
            self._active_scheduler_name = sched_name
            lora_active = self._set_lora_enabled(pipe, want_lora)
            self._set_active_vae(pipe, "full" if want_full_vae else "tiny")
            self._active_preview_preset_name = active_preset.name
        else:
            lora_active = self._set_lora_enabled(pipe, False)
            target_sched = self._schedulers["finish"]
            sched_name = self._config.scheduler or self._presets.finish.scheduler
            if pipe.scheduler is not target_sched:
                pipe.scheduler = target_sched
            self._active_scheduler_name = sched_name
            self._set_active_vae(pipe, "full")

        self._active_mode = mode
        switch_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)
        return mode_switched, switch_ms, sched_name, lora_active

    def _pipe_accepts_kwarg(self, pipe: Any, kwarg_name: str) -> bool:
        if self._pipe_kwarg_cache_ref is not pipe:
            try:
                sig = inspect.signature(pipe.__call__)
                self._pipe_has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                self._pipe_kwarg_names = frozenset(sig.parameters.keys())
            except (TypeError, ValueError):
                self._pipe_has_var_kw = True
                self._pipe_kwarg_names = None
            self._pipe_kwarg_cache_ref = pipe
        if self._pipe_has_var_kw or self._pipe_kwarg_names is None:
            return True
        return kwarg_name in self._pipe_kwarg_names

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
        preview_preset: str | PreviewPresetSpec | None = None,
        enable_texture_prior: bool | None = None,
    ) -> InferenceOutput:
        if self._pipe is None or self._metadata is None or self._torch is None or self._pil_image is None:
            raise EngineRuntimeError("DiffusersInferenceEngine.load() must succeed before generate()")

        active_preview_preset = (
            resolve_preview_preset(preview_preset)
            if preview_preset is not None
            else self._preview_preset
        )
        use_preset_overrides = (
            req.mode != "finish" and active_preview_preset.override_request_settings
        )
        run_steps = active_preview_preset.steps if use_preset_overrides else req.settings.steps
        run_strength = (
            active_preview_preset.strength if use_preset_overrides else req.settings.strength
        )
        run_guidance_scale = (
            active_preview_preset.guidance_scale
            if use_preset_overrides
            else req.settings.guidance_scale
        )
        effective_steps = int(run_steps * run_strength)
        if effective_steps < 1:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                (
                    f"Effective denoising steps int(steps={run_steps} * "
                    f"strength={run_strength}) is 0; SDXL img2img requires >= 1 step"
                ),
                details={
                    "steps": run_steps,
                    "strength": run_strength,
                    "effective_steps": effective_steps,
                },
                request_id=req.request_id,
            )

        if cancel_event.is_set():
            if req.wants_stream_preview or self._active_mode == "stream_preview":
                self.reset_stream_state(reason="job_cancelled")
            raise JobCancelledError("Cancelled before Diffusers inference started")

        effective_texture_prior = (
            self._enable_texture_prior
            if enable_texture_prior is None
            else bool(enable_texture_prior)
        )
        is_transient_preset_override = (
            preview_preset is not None
            and req.mode != "finish"
            and active_preview_preset != self._preview_preset
        )
        pre_call_state = self._capture_pipeline_state(self._pipe)
        failed = False
        try:
            return self._execute_generate(
                req,
                cancel_event=cancel_event,
                active_preview_preset=active_preview_preset,
                use_preset_overrides=use_preset_overrides,
                run_steps=run_steps,
                run_strength=run_strength,
                run_guidance_scale=run_guidance_scale,
                effective_steps=effective_steps,
                effective_texture_prior=effective_texture_prior,
            )
        except BaseException:
            failed = True
            raise
        finally:
            if (failed or is_transient_preset_override) and self._pipe is not None:
                self._restore_pipeline_state(
                    self._pipe,
                    pre_call_state,
                    force_lora_sync=failed,
                )

    def _execute_generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
        active_preview_preset: PreviewPresetSpec,
        use_preset_overrides: bool,
        run_steps: int,
        run_strength: float,
        run_guidance_scale: float,
        effective_steps: int,
        effective_texture_prior: bool,
    ) -> InferenceOutput:
        assert self._pipe is not None and self._metadata is not None
        assert self._torch is not None and self._pil_image is not None

        torch_mod = self._torch
        pil_mod = self._pil_image
        pipe = self._pipe
        mode_preset = self._presets.finish if req.mode == "finish" else self._presets.preview
        is_refine = self._config.silhouette_mode == "refine"

        texture_prior_applied = False
        texture_prior_materials: dict[str, str] = {}
        sketch_for_img2img = req.image
        if effective_texture_prior and req.materials:
            tp_res = apply_material_texture_prior_with_report(
                req.image,
                req.materials,
                region_mask_weights=req.region_mask_weights,
            )
            sketch_for_img2img = tp_res.image
            texture_prior_applied = tp_res.applied
            texture_prior_materials = {
                e.material_id: e.kind for e in tp_res.entries if e.applied
            }

        sil_pos_cue = ""
        sil_neg_cue = ""
        if is_refine:
            backdrop_rgb = select_studio_backdrop_rgb(req.image)
            sil_ctx = analyze_silhouette_context(req.image, req.region_mask_weights)
            refinement_margin_px = sil_ctx.margin_px
            raw_global = req.global_prompt.strip()
            t_global = translate_prompt_to_english(raw_global) if raw_global else None
            base_global = (
                (t_global.english if t_global is not None and t_global.english else raw_global)
                or DEFAULT_FALLBACK_STYLE_PROMPT
            )
            raw_neg = req.negative_prompt.strip()
            t_neg = translate_prompt_to_english(raw_neg) if raw_neg else None
            base_neg = t_neg.english if t_neg is not None else ""
            if t_global is not None and t_global.negative_hints:
                base_neg = merge_negative_prompts(base_neg, t_global.negative_hints)
            refined_global, refined_neg = build_silhouette_refinement_prompts(
                base_global,
                base_neg,
                backdrop_rgb,
                has_region_mask=req.region_mask_weights is not None,
                is_interior_only_region=sil_ctx.is_interior_only_region,
                is_full_bleed=sil_ctx.is_full_bleed,
            )
            sil_pos_cue, sil_neg_cue = build_silhouette_refinement_prompts(
                "",
                "",
                backdrop_rgb,
                has_region_mask=req.region_mask_weights is not None,
                is_interior_only_region=sil_ctx.is_interior_only_region,
                is_full_bleed=sil_ctx.is_full_bleed,
            )
            plan = build_regional_conditioning_plan(
                req,
                silhouette_mode="refine",
                refinement_margin_px=refinement_margin_px,
                global_prompt_override=refined_global,
                negative_prompt_override=refined_neg,
                prioritize_material_prompt=not bool(raw_global),
            )
            rgb_in = prepare_shape_guide_rgb(
                sketch_for_img2img,
                backdrop_rgb,
                region_mask_weights=req.region_mask_weights,
            )
        else:
            backdrop_rgb = self._config.background_rgb
            refinement_margin_px = 0
            plan = build_regional_conditioning_plan(req, silhouette_mode="preserve")
            rgb_in = composite_rgba_over_rgb(sketch_for_img2img, backdrop_rgb)

        ref_supported = self._presets.reference_style.method != "disabled"
        scene_cohesion_plan, scene_cohesion_active, scene_cohesion_summary = (
            _build_scene_cohesion_context(req, ref_supported=ref_supported)
        )
        if scene_cohesion_active:
            plan = _enrich_regional_plan_with_scene_cohesion(
                plan,
                scene_cohesion_plan,
                raw_global_prompt=req.global_prompt,
                silhouette_positive_cue=sil_pos_cue,
                silhouette_negative_cue=sil_neg_cue,
            )

        warnings: list[str] = []
        mode_supports_neg = (
            active_preview_preset.supports_negative_prompt
            if use_preset_overrides
            else mode_preset.supports_negative_prompt
        )
        neg_allowed = mode_supports_neg and run_guidance_scale > 1.0
        effective_neg = (plan.negative_prompt or None) if neg_allowed else None
        has_user_neg_intent = bool(
            req.negative_prompt.strip()
            or plan.global_negative_prompt_hints
            or plan.has_regional_negative_hints
        )
        if has_user_neg_intent and not neg_allowed:
            warnings.append(
                "negative_prompt cannot be applied under current mode/CFG settings "
                "(guidance_scale <= 1.0 or mode disables CFG)"
            )

        effective_synthesis_mode = (
            req.settings.synthesis_mode
            if req.settings.synthesis_mode is not None
            else self._config.synthesis_mode
        )
        effective_crop_detail_mode = (
            req.settings.crop_detail_mode
            if req.settings.crop_detail_mode is not None
            else self._config.crop_detail_mode
        )
        effective_interior_alpha_mode = (
            req.settings.interior_alpha_mode
            if req.settings.interior_alpha_mode is not None
            else self._config.interior_alpha_mode
        )
        if effective_interior_alpha_mode == "preserve":
            material_interior_modes = {m.id: "preserve" for m in req.materials}
        elif effective_interior_alpha_mode == "auto":
            material_interior_modes = {
                m.id: infer_material_translucency_mode(
                    prompt=m.prompt, name=m.name, opacity=m.opacity
                )
                for m in req.materials
            }
        else:
            material_interior_modes = {m.id: effective_interior_alpha_mode for m in req.materials}

        # Issue #108: Condition C SDXL Stream Batch execution & automatic Condition B fallback
        stream_preview_applied = False
        stream_fallback_reason: str | None = None
        stream_fallback_reasons: list[str] = []
        stream_phase: str | None = None
        use_full_vae_for_preview = False

        if req.is_pen_up_final:
            self.reset_stream_state(reason="pen_up_final")
            stream_phase = "pen_up_final"
            use_full_vae_for_preview = True
        elif req.wants_stream_preview:
            has_multi_material_masks = (
                plan.strategy == "regional_multidiffusion" or len(req.materials) > 1
            )
            stream_cfg_type = (
                self._stream_engine.config.cfg_type
                if self._stream_engine is not None
                else self._config.stream_cfg_type
            )
            cond_req = StreamConditioningRequest(
                material_count=len(req.materials),
                has_material_masks=has_multi_material_masks,
                has_global_reference_image=req.reference_image is not None,
                has_per_material_reference_image=any(m.reference is not None for m in req.materials),
                has_negative_prompt=bool(effective_neg),
                guidance_scale=run_guidance_scale,
                cfg_type=stream_cfg_type,
                has_region_mask=req.region_mask_weights is not None,
                has_controlnet=False,
                interior_alpha_mode=effective_interior_alpha_mode,
                stream_engine_available=(
                    self._config.enable_stream_preview and self._stream_engine is not None
                ),
            )
            support = check_stream_conditioning_support(cond_req)
            extra_unsupported: list[str] = []
            if effective_synthesis_mode == "layout_guided" and req.materials:
                extra_unsupported.append("UNSUPPORTED_LAYOUT_GUIDED_IN_STREAM_BATCH")
            if (
                use_preset_overrides
                or not active_preview_preset.use_lcm_lora
                or active_preview_preset.scheduler != self._presets.preview.scheduler
            ):
                extra_unsupported.append("UNSUPPORTED_NONLCM_PREVIEW_PRESET_IN_STREAM_BATCH")

            all_unsupported = list(support.unsupported_reasons) + extra_unsupported
            for w in support.warnings:
                if w not in warnings:
                    warnings.append(w)

            if (
                support.supported_in_condition_c
                and not extra_unsupported
                and self._stream_engine is not None
            ):
                mode_switched, switch_ms, active_scheduler, lora_active = self._switch_mode(
                    "stream_preview"
                )
                if self._ip_adapter_mgr.is_attached:
                    self._ip_adapter_mgr.detach(pipe)
                if cancel_event.is_set():
                    self.reset_stream_state(reason="job_cancelled")
                    raise JobCancelledError("Cancelled before Diffusers stream preview step")

                single_neg = plan.single_pass_negative_prompt if neg_allowed else ""
                frame = StreamFrameInput(
                    rgb_bytes=rgb_in,
                    width=req.image.width,
                    height=req.image.height,
                    prompt=plan.single_pass_prompt,
                    negative_prompt=single_neg,
                    layer_id=req.layer_id,
                    edit_revision=req.edit_revision,
                    settings_version=_compute_stream_settings_version(req),
                    seed=req.settings.seed,
                    strength=req.settings.strength,
                    material_count=len(req.materials),
                    has_material_masks=False,
                    has_global_reference_image=False,
                    has_per_material_reference_image=False,
                    has_region_mask=False,
                    has_controlnet=False,
                )

                try:
                    with self._stream_lock:
                        stream_out = self._stream_engine.process_frame(frame)
                    peak_alloc_mb = (
                        _bytes_to_mb(stream_out.peak_vram_bytes)
                        if stream_out.peak_vram_bytes > 0
                        else _bytes_to_mb(int(torch_mod.cuda.max_memory_allocated(0)))
                    )
                    peak_reserved_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_reserved(0)))
                except JobCancelledError:
                    self.reset_stream_state(reason="job_cancelled")
                    try:
                        torch_mod.cuda.synchronize(0)
                    except Exception:
                        pass
                    self._cleanup_cuda(torch_mod)
                    raise
                except GpuOutOfMemoryError as exc:
                    self.reset_stream_state(reason="cuda_oom", clear_prompt_cache=True)
                    details = exc.details or self._snapshot_cuda_mb(torch_mod)
                    self._cleanup_cuda(torch_mod)
                    raise GpuOutOfMemoryError(str(exc), details=details) from exc
                except BaseException as exc:
                    if isinstance(exc.__cause__, JobCancelledError) or cancel_event.is_set():
                        self.reset_stream_state(reason="job_cancelled")
                        try:
                            torch_mod.cuda.synchronize(0)
                        except Exception:
                            pass
                        self._cleanup_cuda(torch_mod)
                        raise JobCancelledError(
                            "Cancelled during Diffusers stream preview"
                        ) from exc
                    if self._is_oom(torch_mod, exc):
                        self.reset_stream_state(reason="cuda_oom", clear_prompt_cache=True)
                        details = self._snapshot_cuda_mb(torch_mod)
                        self._cleanup_cuda(torch_mod)
                        raise GpuOutOfMemoryError(
                            f"CUDA out of memory during stream preview ({req.image.width}x{req.image.height}): {exc}",
                            details=details,
                        ) from exc
                    raise EngineRuntimeError(f"SDXL stream preview failed: {exc}") from exc

                if cancel_event.is_set():
                    self.reset_stream_state(reason="job_cancelled")
                    self._cleanup_cuda(torch_mod)
                    raise JobCancelledError("Cancelled immediately after Diffusers stream preview")

                assert stream_out.rgb_bytes is not None
                if is_refine:
                    output_image = extract_refined_foreground_alpha(
                        req.image,
                        stream_out.rgb_bytes,
                        backdrop_rgb,
                        region_mask_weights=None,
                        margin_px=refinement_margin_px,
                    )
                else:
                    output_image = compose_output_rgba(req.image, stream_out.rgb_bytes, None)

                interior_materials = plan.regions if is_refine else req.materials
                if scene_cohesion_active and interior_materials:
                    output_image = _apply_scene_cohesion_glass_stain_guard(
                        output_image,
                        interior_materials,
                        scene_cohesion_plan,
                        region_mask_weights=None,
                    )
                interior_alpha_applied = False
                if effective_interior_alpha_mode != "preserve" and interior_materials:
                    output_image = apply_interior_material_translucency(
                        req.image,
                        output_image,
                        interior_materials,
                        backdrop_rgb=backdrop_rgb,
                        region_mask_weights=None,
                        mode_overrides=effective_interior_alpha_mode,
                        exterior_refined=is_refine,
                    )
                    interior_alpha_applied = any(
                        m != "preserve" for m in material_interior_modes.values()
                    )

                plan_applied = plan.to_applied_settings(
                    negative_prompt_allowed=neg_allowed,
                    regional_strategy_override="stream_batch",
                )
                ref_resolution = resolve_regional_references(
                    {m.id: m.reference for m in req.materials},
                    req.reference_image,
                    [r.material_id for r in plan.regions],
                    server_supports_reference=(self._presets.reference_style.method != "disabled"),
                )
                ref_summary = ref_resolution.to_applied_settings_summary()
                any_neg_applied = bool(
                    single_neg and support.negative_prompt_effective_in_c
                )
                ip_snap_stream = self._ip_adapter_mgr.telemetry_snapshot()
                stream_timings: dict[str, Any] = {
                    "gpu_ms": round(stream_out.gpu_ms, 3),
                    "ip_adapter_load_ms": 0.0,
                    "ip_adapter_attach_ms": 0.0,
                    "ip_adapter_encode_ms": 0.0,
                    "ip_adapter_detach_ms": 0.0,
                    "ip_adapter_cache_hit": 0,
                    "ip_adapter_load_count": ip_snap_stream["ip_adapter_load_count"],
                    "ip_adapter_embed_cache_entries": ip_snap_stream["ip_adapter_embed_cache_entries"],
                    "ip_adapter_embed_cache_bytes": ip_snap_stream["ip_adapter_embed_cache_bytes"],
                    "generation_pass_count": 1,
                }
                applied_stream: dict[str, Any] = {
                    "mode": req.mode,
                    "preview_preset": active_preview_preset.name,
                    "configured_preview_preset": self._preview_preset.name,
                    "preview_preset_override_applied": False,
                    "steps": run_steps,
                    "effective_steps": effective_steps,
                    "strength": run_strength,
                    "guidance_scale": run_guidance_scale,
                    "seed": req.settings.seed,
                    "scheduler": active_scheduler,
                    "lcm_lora_active": lora_active,
                    "switch_ms": switch_ms,
                    "mode_switched": mode_switched,
                    "weights_reloaded": False,
                    "dtype": self._metadata.dtype,
                    "model_id": self._metadata.model_id,
                    "model_revision": self._metadata.model_revision,
                    "preset_id": self._presets.preset_id,
                    "backend": "diffusers",
                    "timing_method": stream_out.timing_method,
                    "model_load_count": self._load_count,
                    "lora_load_count": self._lora_load_count,
                    "ip_adapter_load_count": ip_snap_stream["ip_adapter_load_count"],
                    "ip_adapter_cache_hit": 0,
                    "ip_adapter_embed_cache_entries": ip_snap_stream["ip_adapter_embed_cache_entries"],
                    "ip_adapter_embed_cache_bytes": ip_snap_stream["ip_adapter_embed_cache_bytes"],
                    "ip_adapter_resident_swap_active": self._ip_adapter_mgr.supports_resident_swap,
                    "generation_pass_count": 1,
                    "silhouette_mode": self._config.silhouette_mode,
                    "interior_alpha_mode": effective_interior_alpha_mode,
                    "interior_alpha_applied": interior_alpha_applied,
                    "material_interior_alpha_modes": material_interior_modes,
                    "crop_detail_mode": effective_crop_detail_mode,
                    "crop_detail_applied": False,
                    "crop_detail_rois_processed": 0,
                    "texture_prior_enabled": effective_texture_prior,
                    "texture_prior_applied": texture_prior_applied,
                    "texture_prior_materials": dict(texture_prior_materials),
                    "synthesis_mode": effective_synthesis_mode,
                    "layout_guided_applied": False,
                    "layout_object_count": 0,
                    "layout_fingerprints": {},
                    "studio_backdrop_rgb": list(backdrop_rgb),
                    "silhouette_margin_px": refinement_margin_px,
                    "alpha_preserved": (not is_refine) and (not interior_alpha_applied),
                    "negative_prompt_applied": any_neg_applied,
                    **ref_summary,
                    "reference_image_applied": False,
                    "reference_image_method": None,
                    "region_mask_applied": False,
                    "material_ids_applied": [m.id for m in req.materials],
                    **plan_applied,
                    "scene_cohesion_applied": scene_cohesion_active,
                    "scene_cohesion": scene_cohesion_summary,
                    "regional_pass_count": 1,
                    "regional_feather_radius_px": self._config.regional_feather_radius_px,
                    "active_vae": self._active_vae,
                    "preview_tiny_vae_active": self._active_vae == "tiny",
                    "prompt_cache_enabled": self._prompt_cache is not None,
                    "prompt_cache_stats": (
                        self._prompt_cache.stats() if self._prompt_cache is not None else None
                    ),
                    "prompt_embed_cache": self.prompt_embed_cache_stats(),
                    "stream_preview_applied": True,
                    "stream_fallback_reason": None,
                    "stream_fallback_reasons": [],
                    "similarity_skip_enabled": False,
                    "stream_epoch": stream_out.stream_epoch,
                    "stream_phase": stream_out.phase,
                    "stream_unet_calls": stream_out.unet_calls,
                    "stream_unet_batch_size": stream_out.unet_batch_size,
                    "stream_emitted_edit_revision": stream_out.emitted_edit_revision,
                    "stream_t_index_list": list(self._config.stream_t_index_list),
                    "stream_cfg_type": self._stream_engine.config.cfg_type,
                    "stream_prompt_cache_hit": stream_out.prompt_cache_hit,
                    "stream_skipped": stream_out.skipped,
                    "stream_skipped_reason": stream_out.skipped_reason,
                    "peak_vram_allocated_mb": peak_alloc_mb,
                    "peak_vram_reserved_mb": peak_reserved_mb,
                }
                return DiffusersInferenceOutput(
                    image=output_image,
                    gpu_ms=stream_out.gpu_ms,
                    timing_method=stream_out.timing_method,
                    peak_vram_allocated_mb=peak_alloc_mb,
                    peak_vram_reserved_mb=peak_reserved_mb,
                    steps_executed=max(1, stream_out.unet_calls),
                    applied_settings=applied_stream,
                    warnings=tuple(warnings),
                    switch_ms=switch_ms,
                    mode_switched=mode_switched,
                    weights_reloaded=False,
                    timings=stream_timings,
                )

            # Condition C -> Condition B fallback
            self.reset_stream_state(reason="fallback_to_condition_b")
            stream_fallback_reasons = all_unsupported
            stream_fallback_reason = (
                stream_fallback_reasons[0] if stream_fallback_reasons else "STREAM_ENGINE_UNAVAILABLE"
            )
            stream_phase = "condition_b_fallback"
            fb_warn = (
                f"StreamDiffusion fallback to preview (Condition B): {stream_fallback_reason}"
            )
            if fb_warn not in warnings:
                warnings.append(fb_warn)

        target_std_mode = "finish" if req.mode == "finish" else "preview"
        mode_switched, switch_ms, active_scheduler, lora_active = self._switch_mode(
            target_std_mode,
            use_full_vae=use_full_vae_for_preview,
            reset_stream_on_switch=(not req.is_pen_up_final and stream_fallback_reason is None),
            preview_preset=active_preview_preset if target_std_mode == "preview" else None,
        )

        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(rgb_in, req.image.width, req.image.height, 8)
        pil_input = pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb)

        supports_step_cb = self._pipe_accepts_kwarg(pipe, "callback_on_step_end")
        supports_ip_kwarg = (
            self._pipe_accepts_kwarg(pipe, "ip_adapter_image")
            or self._pipe_accepts_kwarg(pipe, "ip_adapter_image_embeds")
        )

        # Resolve per-material & global references with strict priority and unsupported-server guard
        ref_resolution = resolve_regional_references(
            {m.id: m.reference for m in req.materials},
            req.reference_image,
            [r.material_id for r in plan.regions],
            server_supports_reference=ref_supported,
        )
        for ref_warn in ref_resolution.warnings:
            if ref_warn not in warnings:
                warnings.append(ref_warn)

        ref_method: str | None = None
        ref_applied = False
        req_do_cfg = run_guidance_scale > 1.0
        guard = (
            prepare_material_reference_isolation_guard(
                pipe if supports_ip_kwarg else None,
                ip_adapter_repo=self._presets.reference_style.ip_adapter_repo,
                ip_adapter_subfolder=self._presets.reference_style.ip_adapter_subfolder,
                ip_adapter_weight=self._presets.reference_style.ip_adapter_weight,
                method=self._presets.reference_style.method,
                pil_image_module=pil_mod,
                background_rgb=self._config.background_rgb,
                device="cuda",
                torch_dtype=self._torch_dtype,
                local_files_only=self._config.local_files_only,
                resident_manager=self._ip_adapter_mgr,
                do_cfg=req_do_cfg,
                num_images_per_prompt=1,
                dtype_key=self._config.dtype,
                torch_module=torch_mod,
            )
            if ref_resolution.any_reference_applied
            else None
        )
        if guard is None and self._ip_adapter_mgr.is_attached:
            self._ip_adapter_mgr.detach(pipe)

        def _run_single_pass(
            prompt_text: str,
            *,
            negative_prompt_text: str | None = None,
            ip_adapter_kwargs: dict[str, Any] | None = None,
            input_pil: Any | None = None,
            target_size: tuple[int, int] | None = None,
            resize_back: bool = False,
            strength_override: float | None = None,
            seed_override: int | None = None,
            step_hook: Callable[[Any, int, Any, dict[str, Any]], dict[str, Any]] | None = None,
            extra_call_kwargs: dict[str, Any] | None = None,
        ) -> tuple[bytes, float, int]:
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before Diffusers pass")

            pass_seed = req.settings.seed if seed_override is None else seed_override
            pass_strength = run_strength if strength_override is None else strength_override
            pass_pil = pil_input if input_pil is None else input_pil
            tgt_w, tgt_h = (req.image.width, req.image.height) if target_size is None else target_size
            pass_eff_steps = max(1, int(run_steps * pass_strength))

            generator = torch_mod.Generator(device="cuda").manual_seed(pass_seed)
            pass_steps = 0

            def _on_step_end(
                pipeline: Any,
                step_index: int,
                timestep: Any,
                callback_kwargs: dict[str, Any],
            ) -> dict[str, Any]:
                nonlocal pass_steps
                pass_steps += 1
                if cancel_event.is_set():
                    if hasattr(pipeline, "_interrupt"):
                        pipeline._interrupt = True
                    raise JobCancelledError(
                        f"Cancelled during SDXL denoising at step {step_index + 1}"
                    )
                if step_hook is not None:
                    return step_hook(pipeline, step_index, timestep, callback_kwargs)
                return callback_kwargs

            do_cfg = run_guidance_scale > 1.0
            pass_neg = (
                (negative_prompt_text.strip() or None)
                if (neg_allowed and negative_prompt_text is not None)
                else effective_neg
            )
            call_kwargs: dict[str, Any] = {
                "image": pass_pil,
                "strength": pass_strength,
                "num_inference_steps": run_steps,
                "guidance_scale": run_guidance_scale,
                "generator": generator,
            }
            raw_clip_skip = (
                extra_call_kwargs.get("clip_skip")
                if (extra_call_kwargs and "clip_skip" in extra_call_kwargs)
                else getattr(pipe, "clip_skip", None)
            )
            clip_skip = (
                int(raw_clip_skip)
                if isinstance(raw_clip_skip, int) and not isinstance(raw_clip_skip, bool)
                else None
            )
            can_use_prompt_embeds = (
                self._prompt_cache is not None
                and self._rejected_prompt_embeds_pipe_id != id(pipe)
                and self._pipe_accepts_kwarg(pipe, "prompt_embeds")
                and self._pipe_accepts_kwarg(pipe, "pooled_prompt_embeds")
                and callable(getattr(pipe, "encode_prompt", None))
            )
            used_prompt_embeds = False
            if can_use_prompt_embeds and self._prompt_cache is not None:
                embeds = self._prompt_cache.get_or_encode(
                    pipe,
                    prompt=prompt_text,
                    negative_prompt=pass_neg,
                    do_classifier_free_guidance=do_cfg,
                    clip_skip=clip_skip,
                    lora_signature=self._current_lora_signature(pipe),
                    device="cuda",
                    dtype=self._config.dtype,
                    torch_dtype=self._torch_dtype,
                )
                if embeds is not None:
                    call_kwargs.update(
                        _prompt_embed_kwargs_for_pipe(embeds, do_cfg=do_cfg)
                    )
                    used_prompt_embeds = True
                else:
                    call_kwargs["prompt"] = prompt_text
                    call_kwargs["negative_prompt"] = pass_neg
            else:
                if self._prompt_cache is not None:
                    self._prompt_cache.record_fallback()
                call_kwargs["prompt"] = prompt_text
                call_kwargs["negative_prompt"] = pass_neg

            if supports_step_cb:
                call_kwargs["callback_on_step_end"] = _on_step_end
            if extra_call_kwargs:
                call_kwargs.update(extra_call_kwargs)
            if ip_adapter_kwargs:
                call_kwargs.update(ip_adapter_kwargs)

            if hasattr(pipe, "_interrupt"):
                pipe._interrupt = False

            start_event = torch_mod.cuda.Event(enable_timing=True)
            end_event = torch_mod.cuda.Event(enable_timing=True)
            start_event.record()
            with torch_mod.inference_mode():
                try:
                    result = pipe(**call_kwargs)
                except TypeError:
                    if not used_prompt_embeds:
                        raise
                    # Transparent fallback when a pipeline/mock rejects precomputed embed kwargs
                    fallback_kwargs = {
                        k: v
                        for k, v in call_kwargs.items()
                        if k
                        not in (
                            "prompt_embeds",
                            "negative_prompt_embeds",
                            "pooled_prompt_embeds",
                            "negative_pooled_prompt_embeds",
                        )
                    }
                    fallback_kwargs["prompt"] = prompt_text
                    fallback_kwargs["negative_prompt"] = pass_neg
                    pass_steps = 0
                    result = pipe(**fallback_kwargs)
                    self._rejected_prompt_embeds_pipe_id = id(pipe)
                    if self._prompt_cache is not None:
                        self._prompt_cache.record_fallback()
            end_event.record()
            torch_mod.cuda.synchronize(0)

            elapsed_ms = float(start_event.elapsed_time(end_event))
            out_pil = result.images[0].convert("RGB")
            out_w, out_h = out_pil.size
            if resize_back and (out_w != tgt_w or out_h != tgt_h) and hasattr(out_pil, "resize"):
                resampling = getattr(pil_mod, "Resampling", pil_mod)
                lanczos = getattr(resampling, "LANCZOS", getattr(resampling, "BILINEAR", 1))
                cropped = out_pil.resize((tgt_w, tgt_h), lanczos).tobytes()
            else:
                cropped = crop_rgb(out_pil.tobytes(), out_w, out_h, tgt_w, tgt_h)
            return cropped, elapsed_ms, (pass_steps or pass_eff_steps)

        def _run_pass_with_resolved_ref(
            prompt_text: str,
            *,
            negative_prompt_text: str | None,
            resolved_ref: ResolvedRegionReference,
            input_pil: Any | None = None,
            target_size: tuple[int, int] | None = None,
            resize_back: bool = False,
            strength_override: float | None = None,
            seed_override: int | None = None,
            step_hook: Callable[[Any, int, Any, dict[str, Any]], dict[str, Any]] | None = None,
            extra_call_kwargs: dict[str, Any] | None = None,
        ) -> tuple[bytes, float, int]:
            nonlocal pipe, ref_applied, ref_method
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before Diffusers reference pass")
            if guard is None or resolved_ref.source == "none" or resolved_ref.reference is None:
                return _run_single_pass(
                    prompt_text,
                    negative_prompt_text=negative_prompt_text,
                    input_pil=input_pil,
                    target_size=target_size,
                    resize_back=resize_back,
                    strength_override=strength_override,
                    seed_override=seed_override,
                    step_hook=step_hook,
                    extra_call_kwargs=extra_call_kwargs,
                )
            with guard.isolate(resolved_ref) as ref_ctx:
                if guard._pipe is not None:
                    pipe = guard._pipe
                    self._pipe = pipe
                if ref_ctx.warning and ref_ctx.warning not in warnings:
                    warnings.append(ref_ctx.warning)
                pass_rgb, pass_ms, pass_steps = _run_single_pass(
                    prompt_text,
                    negative_prompt_text=negative_prompt_text,
                    ip_adapter_kwargs=ref_ctx.call_kwargs(),
                    input_pil=input_pil,
                    target_size=target_size,
                    resize_back=resize_back,
                    strength_override=strength_override,
                    seed_override=seed_override,
                    step_hook=step_hook,
                    extra_call_kwargs=extra_call_kwargs,
                )
                if ref_ctx.fallback_rgb is not None:
                    pass_rgb = _apply_reference_color_tone_blend(
                        pass_rgb,
                        ref_ctx.fallback_rgb,
                        resolved_ref.reference.weight,
                    )
                if ref_ctx.active:
                    ref_applied = True
                    if ref_ctx.ip_adapter_loaded:
                        ref_method = self._presets.reference_style.method
                    elif ref_method is None:
                        ref_method = "color_tone_baseline"
                return pass_rgb, pass_ms, pass_steps

        crop_detail_applied = False
        crop_detail_rois_processed = 0
        layout_guided_applied = False
        layout_object_count = 0
        layout_fingerprints: dict[str, str] = {}
        layout_prompts_applied: dict[str, str] | None = None
        obj_plan = None
        obj_results: dict[str, ObjectSynthesisResult] = {}

        if effective_synthesis_mode == "layout_guided" and req.materials:
            extracted_layouts = extract_object_layouts(
                req.image,
                req.materials,
                region_mask_weights=req.region_mask_weights,
            )
            if extracted_layouts:
                per_mat_refs: dict[str, ReferenceImageSpec] = {}
                if ref_supported:
                    for mat in req.materials:
                        if mat.reference is not None:
                            per_mat_refs[mat.id] = ReferenceImageSpec(
                                image=mat.reference.image,
                                mode=mat.reference.mode,
                                weight=mat.reference.weight,
                            )
                obj_plan = build_object_synthesis_plan(
                    req.image,
                    req.materials,
                    global_prompt=req.global_prompt,
                    negative_prompt=req.negative_prompt if neg_allowed else "",
                    region_mask_weights=req.region_mask_weights,
                    per_material_references=per_mat_refs or None,
                    global_reference=req.reference_image if ref_supported else None,
                    mode=req.mode,
                )
                if scene_cohesion_active:
                    obj_plan = _enrich_layout_plan_with_scene_cohesion(
                        obj_plan,
                        scene_cohesion_plan,
                        neg_allowed=neg_allowed,
                    )

        supports_tensor_inputs = self._pipe_accepts_kwarg(
            pipe, "callback_on_step_end_tensor_inputs"
        )

        def _build_early_latent_guidance(
            work_pil: Any,
            work_w: int,
            work_h: int,
            coarse_alpha_mask: bytes,
            gw: int,
            gh: int,
            seed_val: int,
            guidance_cfg: Any,
        ) -> tuple[
            Callable[[Any, int, Any, dict[str, Any]], dict[str, Any]] | None,
            dict[str, Any] | None,
        ]:
            if not (
                supports_step_cb
                and supports_tensor_inputs
                and hasattr(pipe, "vae")
                and hasattr(getattr(pipe, "vae", None), "encode")
                and hasattr(getattr(getattr(pipe, "vae", None), "config", None), "scaling_factor")
                and hasattr(getattr(pipe, "scheduler", None), "add_noise")
                and hasattr(torch_mod, "tensor")
                and hasattr(torch_mod, "randn")
            ):
                return None, None
            try:
                arr_g = [v / 127.5 - 1.0 for v in work_pil.tobytes()]
                vae_dtype = getattr(pipe.vae, "dtype", self._torch_dtype)
                g_tensor = (
                    torch_mod.tensor(arr_g, device="cuda", dtype=vae_dtype)
                    .reshape(1, work_h, work_w, 3)
                    .permute(0, 3, 1, 2)
                )
                with torch_mod.inference_mode():
                    enc = pipe.vae.encode(g_tensor)
                    if hasattr(enc, "latent_dist"):
                        guide_lat = enc.latent_dist.mean * pipe.vae.config.scaling_factor
                    elif hasattr(enc, "latents"):
                        guide_lat = enc.latents * getattr(
                            pipe.vae.config, "scaling_factor", 1.0
                        )
                    else:
                        return None, None
                unet_dtype = getattr(getattr(pipe, "unet", None), "dtype", guide_lat.dtype)
                if hasattr(guide_lat, "to"):
                    guide_lat = guide_lat.to(device="cuda", dtype=unet_dtype)

                env_pil_base = pil_mod.frombytes("L", (gw, gh), coarse_alpha_mask)
                if hasattr(env_pil_base, "resize"):
                    resampling = getattr(pil_mod, "Resampling", pil_mod)
                    bilinear = getattr(resampling, "BILINEAR", 2)
                    env_pil = env_pil_base.resize((work_w // 8, work_h // 8), bilinear)
                    env_vals = [v / 255.0 for v in env_pil.tobytes()]
                    env_tensor: Any = torch_mod.tensor(
                        env_vals, device="cuda", dtype=guide_lat.dtype
                    ).reshape(1, 1, work_h // 8, work_w // 8)
                else:
                    env_tensor = None

                noise_gen = torch_mod.Generator(device="cuda").manual_seed(
                    (seed_val + 9973) & 0xFFFFFFFF
                )
            except Exception:
                return None, None

            def _latent_hook(
                pipeline: Any,
                step_idx: int,
                timestep: Any,
                cb_kwargs: dict[str, Any],
            ) -> dict[str, Any]:
                sched_ts = getattr(getattr(pipeline, "scheduler", None), "timesteps", None)
                total_ts = len(sched_ts) if sched_ts is not None else effective_steps
                if (step_idx + 1) >= total_ts:
                    return cb_kwargs
                step_ratio = step_idx / float(max(1, total_ts))
                latents = cb_kwargs.get("latents")
                if latents is not None and compute_coarse_guidance_weight(step_ratio, guidance_cfg) > 0.0:
                    target_t = sched_ts[step_idx + 1] if sched_ts is not None else timestep
                    if hasattr(target_t, "ndim") and target_t.ndim == 0 and hasattr(target_t, "reshape"):
                        target_t = target_t.reshape(1)
                    eps = torch_mod.randn(
                        guide_lat.shape,
                        generator=noise_gen,
                        device=guide_lat.device,
                        dtype=guide_lat.dtype,
                    )
                    noisy_guide = pipeline.scheduler.add_noise(guide_lat, eps, target_t)
                    updated, _ = blend_latent_coarse_guidance(
                        latents,
                        noisy_guide,
                        step_ratio=step_ratio,
                        config=guidance_cfg,
                        latent_envelope=env_tensor,
                    )
                    cb_kwargs["latents"] = updated
                return cb_kwargs

            return _latent_hook, {"callback_on_step_end_tensor_inputs": ["latents"]}

        total_gpu_ms = 0.0
        total_steps_executed = 0
        pass_count = 0
        applied_regional_strategy = plan.strategy
        cropped_rgb = b""

        try:
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

            if obj_plan is not None:
                # Issue #86: resident-pipe isolated per-object layout-guided synthesis
                for item_idx, item in enumerate(obj_plan.items):
                    if not item.is_dirty:
                        continue
                    if cancel_event.is_set():
                        raise JobCancelledError(
                            f"Cancelled before Diffusers layout synthesis of '{item.material_id}'"
                        )
                    layout = item.layout
                    gw, gh = layout.generation_width, layout.generation_height
                    work_pil, work_w, work_h, was_scaled = _prepare_layout_crop_pil(
                        pil_mod,
                        layout.coarse_guide_rgb,
                        gw,
                        gh,
                        req.image.width,
                        req.image.height,
                    )
                    obj_seed = (req.settings.seed + item_idx) & 0xFFFFFFFF
                    latent_hook, extra_kw = _build_early_latent_guidance(
                        work_pil,
                        work_w,
                        work_h,
                        layout.coarse_alpha_mask,
                        gw,
                        gh,
                        obj_seed,
                        obj_plan.guidance_config,
                    )
                    resolved_obj_ref = ref_resolution.regions.get(
                        item.material_id, ref_resolution.unassigned
                    )
                    if (
                        resolved_obj_ref.reference is not None
                        and item.has_reference_color_conflict
                        and obj_plan.conflict_policy.base_color_priority == "painted_over_reference"
                    ):
                        adj_ref = MaterialReferenceSpec(
                            image=resolved_obj_ref.reference.image,
                            mode=resolved_obj_ref.reference.mode,
                            weight=item.effective_reference_weight,
                        )
                        resolved_obj_ref = ResolvedRegionReference(
                            region_id=resolved_obj_ref.region_id,
                            source=resolved_obj_ref.source,
                            reference=adj_ref,
                            warning=resolved_obj_ref.warning,
                        )
                    obj_neg = item.negative_prompt if neg_allowed else None
                    obj_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                        item.positive_prompt,
                        negative_prompt_text=obj_neg,
                        resolved_ref=resolved_obj_ref,
                        input_pil=work_pil,
                        target_size=(gw, gh),
                        resize_back=was_scaled,
                        seed_override=obj_seed,
                        step_hook=latent_hook,
                        extra_call_kwargs=extra_kw,
                    )
                    total_gpu_ms += pass_ms
                    total_steps_executed += pass_steps
                    pass_count += 1
                    obj_results[item.material_id] = ObjectSynthesisResult(
                        material_id=item.material_id,
                        generated_rgb=obj_rgb,
                        backdrop_rgb=layout.backdrop_rgb,
                        steps_executed=pass_steps,
                        gpu_ms=pass_ms,
                    )
                applied_regional_strategy = "layout_guided_per_object"
            elif plan.strategy == "regional_multidiffusion":
                can_run_latent_md = (
                    self._config.regional_strategy == "latent_multidiffusion"
                    and not ref_resolution.any_reference_applied
                    and all(hasattr(pipe, attr) for attr in ("vae", "unet", "encode_prompt"))
                    and callable(getattr(pipe, "encode_prompt", None))
                )
                has_genuine_unassigned = _has_genuinely_unassigned_pixels(req, plan)
                collapse_single_material = False
                if len(plan.regions) == 1:
                    only_region = plan.regions[0]
                    only_reg_neg = (
                        plan.negative_prompt_for_region(only_region) if neg_allowed else None
                    )
                    only_reg_ref = ref_resolution.regions[only_region.material_id]
                    if not has_genuine_unassigned:
                        # 1 material covers 100% of active painted pixels (unassigned pixels were
                        # solely anti-aliased/semi-transparent stroke edges where 0 < mask == alpha < 255).
                        collapse_single_material = True
                    elif (
                        only_region.combined_prompt == plan.global_prompt
                        and only_reg_neg == effective_neg
                        and only_reg_ref.reference == ref_resolution.unassigned.reference
                    ):
                        # Region and unassigned area share identical prompt, negative prompt, and reference.
                        collapse_single_material = True

                if collapse_single_material:
                    only_region = plan.regions[0]
                    only_reg_neg = (
                        plan.negative_prompt_for_region(only_region) if neg_allowed else None
                    )
                    cropped_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                        only_region.combined_prompt,
                        negative_prompt_text=only_reg_neg,
                        resolved_ref=ref_resolution.regions[only_region.material_id],
                    )
                    total_gpu_ms += pass_ms
                    total_steps_executed += pass_steps
                    pass_count = 1
                    applied_regional_strategy = "single_pass"
                elif can_run_latent_md:
                    latent_regions = build_latent_region_specs(
                        plan,
                        negative_prompt_allowed=neg_allowed,
                    )
                    md_pipe: Any = (
                        _PromptCachedPipeProxy(
                            pipe,
                            self._prompt_cache,
                            lora_signature=self._current_lora_signature(pipe),
                            dtype_key=self._config.dtype,
                            torch_dtype=self._torch_dtype,
                        )
                        if self._prompt_cache is not None
                        else pipe
                    )
                    md_res = run_latent_multidiffusion_img2img(
                        md_pipe,
                        rgb_bytes=rgb_in,
                        width=req.image.width,
                        height=req.image.height,
                        regions=latent_regions,
                        global_prompt=plan.global_prompt,
                        negative_prompt=effective_neg or "",
                        strength=run_strength,
                        num_inference_steps=run_steps,
                        guidance_scale=run_guidance_scale,
                        seed=req.settings.seed,
                        latent_feather_px=self._config.latent_feather_px,
                        device="cuda",
                        torch_dtype=self._torch_dtype,
                        cancel_event=cancel_event,
                        torch_module=torch_mod,
                        pil_image_module=pil_mod,
                    )
                    cropped_rgb = md_res.rgb_bytes
                    total_gpu_ms = md_res.gpu_ms
                    total_steps_executed = md_res.steps_executed
                    pass_count = 1
                    applied_regional_strategy = "latent_multidiffusion"
                elif ref_resolution.has_per_material_overrides:
                    regional_passes: list[tuple[bytes, bytes]] = []
                    for region in plan.regions:
                        reg_neg = plan.negative_prompt_for_region(region) if neg_allowed else None
                        reg_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                            region.combined_prompt,
                            negative_prompt_text=reg_neg,
                            resolved_ref=ref_resolution.regions[region.material_id],
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        regional_passes.append((region.mask_weights, reg_rgb))

                    fallback_rgb = rgb_in
                    if has_genuine_unassigned and plan.unassigned_mask_weights is not None:
                        base_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                            plan.global_prompt,
                            negative_prompt_text=effective_neg,
                            resolved_ref=ref_resolution.unassigned,
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        fallback_rgb = base_rgb
                        regional_passes.append((plan.unassigned_mask_weights, base_rgb))

                    pass_count = len(regional_passes)
                    cropped_rgb = composite_regional_rgb(
                        req.image.width,
                        req.image.height,
                        regional_passes,
                        fallback_rgb=fallback_rgb,
                        feather_radius=self._config.regional_feather_radius_px,
                    )
                elif guard is not None and ref_resolution.global_reference is not None:
                    # Global-only reference across multiple regions: isolate once for the full request
                    if cancel_event.is_set():
                        raise JobCancelledError("Cancelled before Diffusers global reference pass")
                    regional_passes = []
                    with guard.isolate(ref_resolution.unassigned) as global_ctx:
                        if guard._pipe is not None:
                            pipe = guard._pipe
                            self._pipe = pipe
                        if global_ctx.warning and global_ctx.warning not in warnings:
                            warnings.append(global_ctx.warning)
                        for region in plan.regions:
                            reg_neg = (
                                plan.negative_prompt_for_region(region) if neg_allowed else None
                            )
                            reg_rgb, pass_ms, pass_steps = _run_single_pass(
                                region.combined_prompt,
                                negative_prompt_text=reg_neg,
                                ip_adapter_kwargs=global_ctx.call_kwargs(),
                            )
                            total_gpu_ms += pass_ms
                            total_steps_executed += pass_steps
                            regional_passes.append((region.mask_weights, reg_rgb))

                        fallback_rgb = rgb_in
                        if has_genuine_unassigned and plan.unassigned_mask_weights is not None:
                            base_rgb, pass_ms, pass_steps = _run_single_pass(
                                plan.global_prompt,
                                negative_prompt_text=effective_neg,
                                ip_adapter_kwargs=global_ctx.call_kwargs(),
                            )
                            total_gpu_ms += pass_ms
                            total_steps_executed += pass_steps
                            fallback_rgb = base_rgb
                            regional_passes.append((plan.unassigned_mask_weights, base_rgb))

                        pass_count = len(regional_passes)
                        cropped_rgb = composite_regional_rgb(
                            req.image.width,
                            req.image.height,
                            regional_passes,
                            fallback_rgb=fallback_rgb,
                            feather_radius=self._config.regional_feather_radius_px,
                        )
                        if global_ctx.fallback_rgb is not None:
                            cropped_rgb = _apply_reference_color_tone_blend(
                                cropped_rgb,
                                global_ctx.fallback_rgb,
                                ref_resolution.global_reference.weight,
                            )
                        if global_ctx.active:
                            ref_applied = True
                            if global_ctx.ip_adapter_loaded:
                                ref_method = self._presets.reference_style.method
                            elif ref_method is None:
                                ref_method = "color_tone_baseline"
                else:
                    regional_passes = []
                    for region in plan.regions:
                        reg_neg = plan.negative_prompt_for_region(region) if neg_allowed else None
                        reg_rgb, pass_ms, pass_steps = _run_single_pass(
                            region.combined_prompt,
                            negative_prompt_text=reg_neg,
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        regional_passes.append((region.mask_weights, reg_rgb))

                    fallback_rgb = rgb_in
                    if has_genuine_unassigned and plan.unassigned_mask_weights is not None:
                        base_rgb, pass_ms, pass_steps = _run_single_pass(
                            plan.global_prompt,
                            negative_prompt_text=effective_neg,
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        fallback_rgb = base_rgb
                        regional_passes.append((plan.unassigned_mask_weights, base_rgb))

                    pass_count = len(regional_passes)
                    cropped_rgb = composite_regional_rgb(
                        req.image.width,
                        req.image.height,
                        regional_passes,
                        fallback_rgb=fallback_rgb,
                        feather_radius=self._config.regional_feather_radius_px,
                    )
            else:
                single_resolved_ref = (
                    ref_resolution.regions[plan.regions[0].material_id]
                    if (len(plan.regions) == 1 and plan.unassigned_pixel_count == 0)
                    else ref_resolution.unassigned
                )
                single_neg = plan.single_pass_negative_prompt if neg_allowed else None
                cropped_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                    plan.single_pass_prompt,
                    negative_prompt_text=single_neg,
                    resolved_ref=single_resolved_ref,
                )
                total_gpu_ms += pass_ms
                total_steps_executed += pass_steps
                pass_count = 1

            peak_alloc_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_allocated(0)))
            peak_reserved_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_reserved(0)))
        except JobCancelledError:
            if hasattr(pipe, "_interrupt"):
                pipe._interrupt = False
            if self._ip_adapter_mgr.is_attached:
                self._ip_adapter_mgr.detach(pipe)
            self.clear_reference_cache()
            if self._stream_engine is not None:
                self.reset_stream_state(reason="job_cancelled")
            try:
                torch_mod.cuda.synchronize(0)
            except Exception:
                pass
            self._cleanup_cuda(torch_mod)
            raise
        except BaseException as exc:
            if hasattr(pipe, "_interrupt"):
                pipe._interrupt = False
            if self._ip_adapter_mgr.is_attached:
                self._ip_adapter_mgr.detach(pipe)
            if self._is_oom(torch_mod, exc):
                self.clear_reference_cache()
                self.clear_prompt_cache()
                if self._stream_engine is not None:
                    self.reset_stream_state(reason="cuda_oom", clear_prompt_cache=True)
                details = self._snapshot_cuda_mb(torch_mod)
                self._cleanup_cuda(torch_mod)
                raise GpuOutOfMemoryError(
                    f"CUDA out of memory during inference ({req.image.width}x{req.image.height}): {exc}",
                    details=details,
                ) from exc
            raise EngineRuntimeError(f"SDXL inference failed: {exc}") from exc

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled immediately after Diffusers inference")

        if obj_plan is not None:
            composed = compose_object_synthesis_results(
                req.image,
                obj_plan,
                obj_results,
                region_mask_weights=req.region_mask_weights,
            )
            output_image = composed.image
            layout_guided_applied = True
            layout_object_count = len(obj_plan.items)
            layout_fingerprints = dict(obj_plan.fingerprints)
            layout_prompts_applied = {
                it.material_id: it.positive_prompt for it in obj_plan.items
            }
        elif is_refine:
            output_image = extract_refined_foreground_alpha(
                req.image,
                cropped_rgb,
                backdrop_rgb,
                region_mask_weights=req.region_mask_weights,
                margin_px=refinement_margin_px,
            )
        else:
            output_image = compose_output_rgba(req.image, cropped_rgb, req.region_mask_weights)

        # Issue #76: opt-in small-region crop-upscale detail refinement (standard mode only).
        # Runs BEFORE Issue #77 interior material translucency on the opaque/base straight-alpha
        # output_image so zoomed lace threads & openwork pores are present when interior alpha
        # is carved.
        if (
            not layout_guided_applied
            and effective_synthesis_mode == "standard"
            and effective_crop_detail_mode in ("auto", "force")
            and req.materials
        ):
            region_by_id = {r.material_id: r for r in plan.regions}
            crop_materials = [
                CropDetailMaterial(
                    material_id=m.id,
                    mask_weights=m.mask_weights,
                    prompt=(
                        region_by_id[m.id].combined_prompt
                        if m.id in region_by_id
                        else (m.prompt or m.name or plan.global_prompt)
                    ),
                    name=m.name,
                    color=m.color,
                    opacity=m.opacity,
                )
                for m in req.materials
            ]
            min_for_one_step = (1.0 / float(max(1, run_steps))) + 1e-4
            detail_strength = min(
                run_strength,
                max(min_for_one_step, min(0.55, run_strength * 0.75)),
            )

            orig_mat_by_id = {m.id: m for m in req.materials}

            def _generate_crop_diffusers(
                crop_img: RgbaImage,
                crop_mask: bytes,
                roi: CropRoiPlan,
                mat: CropDetailMaterial,
            ) -> bytes:
                nonlocal total_gpu_ms, total_steps_executed, pass_count, texture_prior_applied
                if cancel_event.is_set():
                    raise JobCancelledError(
                        f"Cancelled before Diffusers crop-detail pass for '{mat.material_id}'"
                    )
                crop_sketch = crop_img
                if effective_texture_prior:
                    orig_m = orig_mat_by_id.get(mat.material_id)
                    crop_tp = apply_material_texture_prior_with_report(
                        crop_img,
                        [
                            {
                                "id": mat.material_id,
                                "name": orig_m.name if orig_m is not None else mat.name,
                                "prompt": orig_m.prompt if orig_m is not None else mat.prompt,
                                "mask_weights": crop_mask,
                            }
                        ],
                        scale_factor=roi.upscale_factor,
                    )
                    crop_sketch = crop_tp.image
                    if crop_tp.applied:
                        texture_prior_applied = True
                        for entry in crop_tp.entries:
                            if entry.applied:
                                texture_prior_materials[entry.material_id] = entry.kind
                crop_rgb_in = composite_rgba_over_rgb(crop_sketch, backdrop_rgb)
                c_padded, c_pad_w, c_pad_h = pad_rgb_to_multiple(
                    crop_rgb_in, crop_img.width, crop_img.height, 8
                )
                crop_pil = pil_mod.frombytes("RGB", (c_pad_w, c_pad_h), c_padded)
                resolved_c = ref_resolution.regions.get(
                    mat.material_id, ref_resolution.unassigned
                )
                reg_obj = region_by_id.get(mat.material_id)
                c_neg = (
                    plan.negative_prompt_for_region(reg_obj)
                    if (neg_allowed and reg_obj is not None)
                    else effective_neg
                )
                if scene_cohesion_active and mat.prompt:
                    detail_prompt = fit_prompt_to_clip_budget(
                        [(1, mat.prompt), (2, "crisp fine detail")],
                        max_tokens=CLIP_MAX_TOKENS,
                    )[0]
                else:
                    detail_prompt = (
                        f"{mat.prompt}, crisp fine detail" if mat.prompt else "crisp fine detail"
                    )
                c_rgb, c_ms, c_steps = _run_pass_with_resolved_ref(
                    detail_prompt,
                    negative_prompt_text=c_neg,
                    resolved_ref=resolved_c,
                    input_pil=crop_pil,
                    target_size=(crop_img.width, crop_img.height),
                    strength_override=detail_strength,
                    seed_override=(req.settings.seed + roi.component_index + 1) & 0xFFFFFFFF,
                )
                total_gpu_ms += c_ms
                total_steps_executed += c_steps
                pass_count += 1
                return c_rgb

            is_force = effective_crop_detail_mode == "force"
            try:
                crop_res = run_crop_detail_refinement(
                    output_image,
                    crop_materials,
                    _generate_crop_diffusers,
                    region_mask_weights=req.region_mask_weights,
                    max_area_ratio=1.0 if is_force else 0.20,
                    min_upscale_factor=1.0 if is_force else 1.10,
                    max_components=16 if is_force else 4,
                    min_pad_px=min(24, max(8, min(req.image.width, req.image.height) // 4)),
                    target_crop_size=min(512, max(128, max(req.image.width, req.image.height) * 2)),
                    cancel_event=cancel_event,
                )
                output_image = crop_res.image
                crop_detail_rois_processed = crop_res.rois_processed
                crop_detail_applied = crop_res.rois_processed > 0
                peak_alloc_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_allocated(0)))
                peak_reserved_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_reserved(0)))
            except JobCancelledError:
                if hasattr(pipe, "_interrupt"):
                    pipe._interrupt = False
                if self._ip_adapter_mgr.is_attached:
                    self._ip_adapter_mgr.detach(pipe)
                self.clear_reference_cache()
                try:
                    torch_mod.cuda.synchronize(0)
                except Exception:
                    pass
                self._cleanup_cuda(torch_mod)
                raise
            except BaseException as exc:
                if hasattr(pipe, "_interrupt"):
                    pipe._interrupt = False
                if self._ip_adapter_mgr.is_attached:
                    self._ip_adapter_mgr.detach(pipe)
                if self._is_oom(torch_mod, exc):
                    self.clear_reference_cache()
                    self.clear_prompt_cache()
                    details = self._snapshot_cuda_mb(torch_mod)
                    self._cleanup_cuda(torch_mod)
                    raise GpuOutOfMemoryError(
                        f"CUDA out of memory during crop-detail refinement ({req.image.width}x{req.image.height}): {exc}",
                        details=details,
                    ) from exc
                raise EngineRuntimeError(f"SDXL crop-detail refinement failed: {exc}") from exc

        # Issue #77: interior material translucency (runs AFTER Issue #76 crop-detail refinement)
        interior_materials = (
            req.materials if layout_guided_applied else (plan.regions if is_refine else req.materials)
        )
        if scene_cohesion_active and interior_materials:
            output_image = _apply_scene_cohesion_glass_stain_guard(
                output_image,
                interior_materials,
                scene_cohesion_plan,
                region_mask_weights=req.region_mask_weights,
            )
        interior_alpha_applied = False
        if effective_interior_alpha_mode != "preserve" and interior_materials:
            output_image = apply_interior_material_translucency(
                req.image,
                output_image,
                interior_materials,
                backdrop_rgb=backdrop_rgb,
                region_mask_weights=req.region_mask_weights,
                mode_overrides=effective_interior_alpha_mode,
                exterior_refined=(is_refine or layout_guided_applied),
            )
            interior_alpha_applied = any(m != "preserve" for m in material_interior_modes.values())

        plan_applied = plan.to_applied_settings(
            negative_prompt_allowed=neg_allowed,
            regional_strategy_override=applied_regional_strategy,
        )
        if layout_prompts_applied is not None:
            plan_applied["material_prompts_applied"] = layout_prompts_applied
        ref_summary = ref_resolution.to_applied_settings_summary()
        any_neg_applied = bool(
            effective_neg or (neg_allowed and plan.has_regional_negative_hints)
        )
        if guard is not None:
            ip_tel = guard.telemetry()
        else:
            ip_snap = self._ip_adapter_mgr.telemetry_snapshot()
            ip_tel = {
                "ip_adapter_load_ms": 0.0,
                "ip_adapter_attach_ms": 0.0,
                "ip_adapter_encode_ms": 0.0,
                "ip_adapter_detach_ms": 0.0,
                "ip_adapter_cache_hit": 0,
                "ip_adapter_load_count": ip_snap["ip_adapter_load_count"],
                "ip_adapter_embed_cache_entries": ip_snap["ip_adapter_embed_cache_entries"],
                "ip_adapter_embed_cache_bytes": ip_snap["ip_adapter_embed_cache_bytes"],
            }
        result_timings: dict[str, Any] = {
            "gpu_ms": round(total_gpu_ms, 3),
            **ip_tel,
            "generation_pass_count": pass_count,
        }
        applied: dict[str, Any] = {
            "mode": req.mode,
            "preview_preset": active_preview_preset.name if req.mode != "finish" else None,
            "configured_preview_preset": self._preview_preset.name,
            "preview_preset_override_applied": bool(use_preset_overrides),
            "steps": run_steps,
            "effective_steps": effective_steps,
            "strength": run_strength,
            "guidance_scale": run_guidance_scale,
            "seed": req.settings.seed,
            "scheduler": active_scheduler,
            "lcm_lora_active": lora_active,
            "switch_ms": switch_ms,
            "mode_switched": mode_switched,
            "weights_reloaded": False,
            "dtype": self._metadata.dtype,
            "model_id": self._metadata.model_id,
            "model_revision": self._metadata.model_revision,
            "preset_id": self._presets.preset_id,
            "backend": "diffusers",
            "timing_method": "cuda_event",
            "model_load_count": self._load_count,
            "lora_load_count": self._lora_load_count,
            "ip_adapter_load_count": ip_tel["ip_adapter_load_count"],
            "ip_adapter_cache_hit": ip_tel["ip_adapter_cache_hit"],
            "ip_adapter_embed_cache_entries": ip_tel["ip_adapter_embed_cache_entries"],
            "ip_adapter_embed_cache_bytes": ip_tel["ip_adapter_embed_cache_bytes"],
            "ip_adapter_resident_swap_active": self._ip_adapter_mgr.supports_resident_swap,
            "generation_pass_count": pass_count,
            "silhouette_mode": self._config.silhouette_mode,
            "interior_alpha_mode": effective_interior_alpha_mode,
            "interior_alpha_applied": interior_alpha_applied,
            "material_interior_alpha_modes": material_interior_modes,
            "crop_detail_mode": effective_crop_detail_mode,
            "crop_detail_applied": crop_detail_applied,
            "crop_detail_rois_processed": crop_detail_rois_processed,
            "texture_prior_enabled": effective_texture_prior,
            "texture_prior_applied": texture_prior_applied,
            "texture_prior_materials": dict(texture_prior_materials),
            "synthesis_mode": effective_synthesis_mode,
            "layout_guided_applied": layout_guided_applied,
            "layout_object_count": layout_object_count,
            "layout_fingerprints": layout_fingerprints,
            "studio_backdrop_rgb": list(backdrop_rgb),
            "silhouette_margin_px": refinement_margin_px,
            "alpha_preserved": (not is_refine) and (not interior_alpha_applied) and (not layout_guided_applied),
            "negative_prompt_applied": any_neg_applied,
            **ref_summary,
            "reference_image_applied": ref_applied,
            "reference_image_method": ref_method,
            "region_mask_applied": req.region_mask_weights is not None,
            "material_ids_applied": [m.id for m in req.materials],
            **plan_applied,
            "scene_cohesion_applied": scene_cohesion_active,
            "scene_cohesion": scene_cohesion_summary,
            "regional_pass_count": pass_count,
            "regional_feather_radius_px": self._config.regional_feather_radius_px,
            "active_vae": self._active_vae,
            "preview_tiny_vae_active": self._active_vae == "tiny",
            "prompt_cache_enabled": self._prompt_cache is not None,
            "prompt_cache_stats": self._prompt_cache.stats() if self._prompt_cache is not None else None,
            "prompt_embed_cache": self.prompt_embed_cache_stats(),
            "stream_preview_applied": stream_preview_applied,
            "stream_fallback_reason": stream_fallback_reason,
            "stream_fallback_reasons": stream_fallback_reasons,
            "similarity_skip_enabled": False,
            "stream_epoch": self.stream_epoch,
            "stream_phase": stream_phase,
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_reserved_mb,
        }
        return DiffusersInferenceOutput(
            image=output_image,
            gpu_ms=total_gpu_ms,
            timing_method="cuda_event",
            peak_vram_allocated_mb=peak_alloc_mb,
            peak_vram_reserved_mb=peak_reserved_mb,
            steps_executed=total_steps_executed,
            applied_settings=applied,
            warnings=tuple(warnings),
            switch_ms=switch_ms,
            mode_switched=mode_switched,
            weights_reloaded=False,
            timings=result_timings,
        )
