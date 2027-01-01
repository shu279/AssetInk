"""Zero-dependency deterministic CPU stub engine for Issue #9/#11 verification without GPU."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
import threading
import time
from typing import Any

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.base import (
    _EQ255_TO_FF,
    _NONZERO_TO_FF,
    _SEMI_LUT,
    _ZERO_TO_FF,
    VALID_CROP_DETAIL_MODES,
    VALID_INTERIOR_ALPHA_MODES,
    VALID_SYNTHESIS_MODES,
    EngineLoadError,
    InferenceEngineConfig,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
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
from server.inference.layout_synthesis import (
    StubLayoutObjectSynthesizer,
    build_object_synthesis_plan,
    compose_object_synthesis_results,
    extract_object_layouts,
)
from server.inference.material_reference import (
    compute_average_opaque_rgb,
    resolve_regional_references,
)
from server.inference.presets import LoadedPresets, load_inference_presets
from server.inference.prompt_i18n import contains_japanese
from server.inference.regional import (
    MaterialRegionPlan,
    RegionalConditioningPlan,
    build_regional_conditioning_plan,
    composite_regional_rgb,
)
from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    CompiledObjectConditioning,
    SceneCohesionPlan,
    SceneLightingProfile,
    SceneObjectInput,
    build_scene_cohesion_plan,
    fit_prompt_to_clip_budget,
)
from server.inference.stream_preview import (
    SdxlStreamBatchConfig,
    SdxlStreamBatchEngine,
    StreamConditioningRequest,
    StreamFrameInput,
    check_stream_conditioning_support,
)
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, MaterialSpec, ReferenceImageSpec


def _compute_stream_settings_version(req: GenerateRequest) -> int:
    """Compute a deterministic 32-bit version integer for stream deduplication."""
    s = req.settings
    raw = (
        f"{s.steps}|{s.strength:.4f}|{s.guidance_scale:.4f}|{s.seed}|"
        f"{s.interior_alpha_mode}|{s.crop_detail_mode}|{s.synthesis_mode}"
    )
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:4], "big")


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    return (
        int(hex_color[1:3], 16),
        int(hex_color[3:5], 16),
        int(hex_color[5:7], 16),
    )


def _overlay_masked_rgb_exact(
    base_rgb: bytes,
    overlay_rgb: bytes,
    mask_weights: bytes,
) -> bytes:
    """Composite `overlay_rgb` onto `base_rgb` strictly inside `mask_weights > 0` with 0px bleed."""
    mw = bytes(mask_weights) if not isinstance(mask_weights, bytes) else mask_weights
    n = len(mw)
    if mw.count(0) == n:
        return base_rgb
    if mw.count(255) == n:
        return overlay_rgb
    if _NP is not None:
        mw_arr = _NP.frombuffer(mw, dtype=_NP.uint8).reshape(-1, 1)
        nz = mw_arr[:, 0] > 0
        out_arr = _NP.frombuffer(base_rgb, dtype=_NP.uint8).reshape(-1, 3).copy()
        ov_arr = _NP.frombuffer(overlay_rgb, dtype=_NP.uint8).reshape(-1, 3)
        full = mw_arr[:, 0] == 255
        if bool(full.any()):
            out_arr[full] = ov_arr[full]
        soft = nz & (~full)
        if bool(soft.any()):
            sw = mw_arr[soft].astype(_NP.uint16)
            inv = _NP.uint16(255) - sw
            out_arr[soft] = (
                (
                    out_arr[soft].astype(_NP.uint16) * inv
                    + ov_arr[soft].astype(_NP.uint16) * sw
                    + _NP.uint16(127)
                )
                // _NP.uint16(255)
            ).astype(_NP.uint8)
        return out_arr.tobytes()

    keep_base_i = int.from_bytes(mw.translate(_ZERO_TO_FF), "little")
    take_ov_i = int.from_bytes(mw.translate(_EQ255_TO_FF), "little")
    b_r, b_g, b_b = base_rgb[0::3], base_rgb[1::3], base_rgb[2::3]
    o_r, o_g, o_b = overlay_rgb[0::3], overlay_rgb[1::3], overlay_rgb[2::3]

    out_r = bytearray(
        ((int.from_bytes(b_r, "little") & keep_base_i) | (int.from_bytes(o_r, "little") & take_ov_i)).to_bytes(
            n, "little"
        )
    )
    out_g = bytearray(
        ((int.from_bytes(b_g, "little") & keep_base_i) | (int.from_bytes(o_g, "little") & take_ov_i)).to_bytes(
            n, "little"
        )
    )
    out_b = bytearray(
        ((int.from_bytes(b_b, "little") & keep_base_i) | (int.from_bytes(o_b, "little") & take_ov_i)).to_bytes(
            n, "little"
        )
    )

    semi = mw.translate(_SEMI_LUT)
    semi_count = semi.count(1)
    if semi_count > 0:
        if semi_count <= n // 4:
            pos = semi.find(1, 0)
            while pos != -1:
                w = mw[pos]
                inv = 255 - w
                out_r[pos] = (b_r[pos] * inv + o_r[pos] * w + 127) // 255
                out_g[pos] = (b_g[pos] * inv + o_g[pos] * w + 127) // 255
                out_b[pos] = (b_b[pos] * inv + o_b[pos] * w + 127) // 255
                pos = semi.find(1, pos + 1)
        else:
            for pos in range(n):
                if semi[pos]:
                    w = mw[pos]
                    inv = 255 - w
                    out_r[pos] = (b_r[pos] * inv + o_r[pos] * w + 127) // 255
                    out_g[pos] = (b_g[pos] * inv + o_g[pos] * w + 127) // 255
                    out_b[pos] = (b_b[pos] * inv + o_b[pos] * w + 127) // 255

    out = bytearray(n * 3)
    out[0::3] = out_r
    out[1::3] = out_g
    out[2::3] = out_b
    return bytes(out)


def _resolve_material_interior_modes(
    materials: tuple[MaterialSpec, ...],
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


def _near_channel_lut(target: int, tol: int = 4) -> bytes:
    return bytes(255 if abs(v - target) <= tol else 0 for v in range(256))


def _prepare_stub_lace_backdrop_rgb(
    original: RgbaImage,
    stylized_rgb: bytes,
    materials: tuple[MaterialSpec, ...],
    material_modes: dict[str, str],
    backdrop_rgb: tuple[int, int, int],
) -> bytes:
    """Keep explicit backdrop lace openings intact (and render deterministic openwork for flat lace)."""
    lace_materials = [m for m in materials if material_modes.get(m.id) == "lace_mesh"]
    if not lace_materials:
        return stylized_rgb

    width, height = original.width, original.height
    total = width * height
    src = original.pixels
    br, bg, bb = backdrop_rgb

    preserve_masks = [
        m.mask_weights for m in materials if material_modes.get(m.id) == "preserve"
    ]
    opaque_block: bytes | bytearray | None = None
    if len(preserve_masks) == 1:
        opaque_block = preserve_masks[0]
    elif len(preserve_masks) > 1:
        if _NP is not None:
            blk = _NP.frombuffer(preserve_masks[0], dtype=_NP.uint8).copy()
            for pm in preserve_masks[1:]:
                _NP.maximum(blk, _NP.frombuffer(pm, dtype=_NP.uint8), out=blk)
            opaque_block = blk.tobytes()
        else:
            blk_ba = bytearray(preserve_masks[0])
            for pm in preserve_masks[1:]:
                pm_b = bytes(pm) if not isinstance(pm, bytes) else pm
                if pm_b.count(0) == total:
                    continue
                nz_bytes = pm_b.translate(_NONZERO_TO_FF)
                pos = nz_bytes.find(255, 0)
                while pos != -1:
                    if pm_b[pos] > blk_ba[pos]:
                        blk_ba[pos] = pm_b[pos]
                    pos = nz_bytes.find(255, pos + 1)
            opaque_block = blk_ba

    near_bg_i = (
        int.from_bytes(src[3::4].translate(_NONZERO_TO_FF), "little")
        & int.from_bytes(src[0::4].translate(_near_channel_lut(br, 4)), "little")
        & int.from_bytes(src[1::4].translate(_near_channel_lut(bg, 4)), "little")
        & int.from_bytes(src[2::4].translate(_near_channel_lut(bb, 4)), "little")
    )

    out = bytearray(stylized_rgb)
    for mat in lace_materials:
        mw = bytes(mat.mask_weights) if not isinstance(mat.mask_weights, bytes) else mat.mask_weights
        backdrop_hits = 0
        if near_bg_i:
            hits_i = near_bg_i & int.from_bytes(mw.translate(_NONZERO_TO_FF), "little")
            if hits_i:
                hits_bytes = hits_i.to_bytes(total, "little")
                pos = hits_bytes.find(255, 0)
                while pos != -1:
                    if opaque_block is None or opaque_block[pos] < mw[pos]:
                        off3 = pos * 3
                        out[off3] = br
                        out[off3 + 1] = bg
                        out[off3 + 2] = bb
                        backdrop_hits += 1
                    pos = hits_bytes.find(255, pos + 1)

        # If a genuinely lace-classified material has a flat solid sketch (zero backdrop openings),
        # synthesize deterministic 4x4 openwork cells strictly inside its interior so CPU stub
        # end-to-end verification exercises `apply_interior_material_translucency(..., "lace_mesh")`.
        if (
            backdrop_hits == 0
            and infer_material_translucency_mode(
                prompt=mat.prompt, name=mat.name, opacity=mat.opacity
            )
            == "lace_mesh"
        ):
            for base_y in range(4, height - 2, 12):
                for y in range(base_y, min(height - 2, base_y + 4)):
                    row = y * width
                    for base_x in range(4, width - 2, 12):
                        for x in range(base_x, min(width - 2, base_x + 4)):
                            idx = row + x
                            if (
                                mw[idx] == 255
                                and (opaque_block is None or opaque_block[idx] == 0)
                                and src[idx * 4 + 3] == 255
                                and mw[idx - 1] == 255
                                and mw[idx + 1] == 255
                                and mw[idx - width] == 255
                                and mw[idx + width] == 255
                            ):
                                off3 = idx * 3
                                out[off3] = br
                                out[off3 + 1] = bg
                                out[off3 + 2] = bb

    return bytes(out)


def _stylize_rgb_with_prompt(
    padded_rgb: bytes,
    *,
    mode: str,
    prompt: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    guidance_scale: float,
    eff_strength: float,
    material_color: str | None = None,
    material_opacity: float = 1.0,
    ref_rgb: tuple[int, int, int] | None = None,
    ref_weight: float = 0.0,
    ref_mode: str | None = None,
    ref_digest: str | None = None,
) -> bytes:
    """Fast C-level channel LUT stylizer keyed deterministically by prompt/color/reference."""
    if ref_rgb is not None:
        if ref_mode is None and ref_digest is None:
            ref_tag = f"{ref_rgb}:{ref_weight:.3f}"
        else:
            ref_tag = f"{ref_rgb}:{ref_weight:.3f}:{ref_mode or ''}:{ref_digest or ''}"
    else:
        ref_tag = "noref"
    digest = hashlib.sha256(
        (
            f"{mode}|{prompt}|{negative_prompt}|{material_color or 'none'}|"
            f"{material_opacity:.3f}|{ref_tag}|{seed}|{steps}|{guidance_scale:.3f}|{eff_strength:.4f}"
        ).encode("utf-8")
    ).digest()

    levels = max(6, int(round(48 - eff_strength * 30)))
    step_size = 255.0 / float(levels - 1)
    shifts = [((digest[c] / 255.0) - 0.5) * 64.0 * eff_strength for c in range(3)]
    contrast = 1.0 + 0.42 * eff_strength

    mat_rgb = _hex_to_rgb(material_color) if material_color else None
    mat_blend = (0.28 * material_opacity * eff_strength) if mat_rgb is not None else 0.0
    ref_blend = max(0.0, min(0.35, ref_weight * 0.30)) if ref_rgb is not None else 0.0

    luts: list[bytes] = []
    for c in range(3):
        table = bytearray(256)
        shift = shifts[c]
        for v in range(256):
            stylized = (v - 127.5) * contrast + 127.5 + shift
            stylized = round(stylized / step_size) * step_size
            blended = v * (1.0 - eff_strength) + stylized * eff_strength
            if mat_rgb is not None and mat_blend > 0.0:
                blended = blended * (1.0 - mat_blend) + mat_rgb[c] * mat_blend
            if ref_rgb is not None and ref_blend > 0.0:
                blended = blended * (1.0 - ref_blend) + ref_rgb[c] * ref_blend
            table[v] = 0 if blended < 0 else (255 if blended > 255 else int(round(blended)))
        luts.append(bytes(table))

    out = bytearray(len(padded_rgb))
    out[0::3] = padded_rgb[0::3].translate(luts[0])
    out[1::3] = padded_rgb[1::3].translate(luts[1])
    out[2::3] = padded_rgb[2::3].translate(luts[2])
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
    """Return True when scene-level lighting/style or cross-layer category cohesion should enrich prompts."""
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
) -> RegionalConditioningPlan:
    """Enrich a `RegionalConditioningPlan` with scene lighting & cross-layer cohesion within 77 CLIP tokens."""
    enriched_global_pos = cohesion_plan.global_compiled_prompt

    global_neg_clauses: list[tuple[int, str]] = []
    if cohesion_plan.global_negative_prompt:
        global_neg_clauses.append((1, cohesion_plan.global_negative_prompt))
    if plan.negative_prompt:
        global_neg_clauses.append((2, plan.negative_prompt))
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
                combined_prompt=obj.compiled_prompt,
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


def _apply_scene_cohesion_directional_shading(
    rgb_bytes: bytes,
    width: int,
    height: int,
    mask_weights: bytes,
    bbox: tuple[int, int, int, int],
    lighting: SceneLightingProfile,
    obj: CompiledObjectConditioning,
    *,
    eff_strength: float,
) -> bytes:
    """Apply subtle deterministic directional lighting & material-specific finish shading inside `mask_weights`.

    Reflects `lighting.light_vector_2d`, `lighting.light_temperature` (warm vs cool), and
    per-object finish overrides (`frosted` glass diffused scatter vs clear glass crisp specular
    vs soft diffuse wood grain) strictly inside `mask_weights > 0` with zero bleed outside.
    """
    x0, y0, x1, y1 = bbox
    if x1 <= x0 or y1 <= y0:
        return rgb_bytes

    lx, ly = lighting.light_vector_2d
    is_warm = lighting.light_temperature == "warm"
    is_cool = lighting.light_temperature == "cool"
    tr, tg, tb = (
        (30.0, 8.0, -26.0)
        if is_warm
        else ((-24.0, 6.0, 30.0) if is_cool else (0.0, 0.0, 0.0))
    )
    amb_r, amb_g, amb_b = (
        (10.0, 3.0, -9.0)
        if is_warm
        else ((-9.0, 2.0, 10.0) if is_cool else (0.0, 0.0, 0.0))
    )
    s = max(0.25, min(1.0, float(eff_strength)))

    category = obj.category
    overrides = frozenset(obj.overrides_applied)
    is_frosted_glass = category == "glass" and "frosted" in overrides
    is_clear_glass = (
        category == "glass"
        and not is_frosted_glass
        and "matte" not in overrides
        and "opaque" not in overrides
    )
    is_wood = category == "wood"
    is_metal = category == "metal" and "matte" not in overrides and "worn" not in overrides

    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    cx = x0 + (bw - 1) * 0.5
    cy = y0 + (bh - 1) * 0.5
    hx = max(1.0, bw * 0.5)
    hy = max(1.0, bh * 0.5)

    if _NP is not None:
        arr = _NP.frombuffer(rgb_bytes, dtype=_NP.uint8).reshape(height, width, 3).copy()
        mw_roi = _NP.frombuffer(mask_weights, dtype=_NP.uint8).reshape(height, width)[y0:y1, x0:x1]
        nz = mw_roi > 0
        if not bool(nz.any()):
            return rgb_bytes

        roi = arr[y0:y1, x0:x1].astype(_NP.float64)
        ys = _NP.arange(y0, y1, dtype=_NP.float64)[:, None]
        xs = _NP.arange(x0, x1, dtype=_NP.float64)[None, :]
        nx = (xs - cx) / hx
        ny = (ys - cy) / hy
        dot = _NP.clip(nx * lx + ny * ly, -1.0, 1.0)
        lit_w = (0.5 + 0.5 * dot) * s

        if is_clear_glass:
            luma_shift = dot * (22.0 * s)
            spec = _NP.square(_NP.maximum(0.0, dot - 0.35) / 0.65) * (34.0 * s)
            base_add = luma_shift + spec
            target_r = roi[:, :, 0] + base_add + tr * lit_w + amb_r * s
            target_g = roi[:, :, 1] + base_add + tg * lit_w + amb_g * s
            target_b = roi[:, :, 2] + base_add + tb * lit_w + amb_b * s
        elif is_frosted_glass:
            veil = 0.16 * s
            inv_veil = 1.0 - veil
            luma_shift = dot * (13.0 * s)
            tint_w = lit_w * 0.75
            target_r = roi[:, :, 0] * inv_veil + 218.0 * veil + luma_shift + tr * tint_w + amb_r * s
            target_g = roi[:, :, 1] * inv_veil + 220.0 * veil + luma_shift + tg * tint_w + amb_g * s
            target_b = roi[:, :, 2] * inv_veil + 222.0 * veil + luma_shift + tb * tint_w + amb_b * s
        elif is_wood:
            luma_shift = dot * (15.0 * s)
            grain = _NP.sin(ys * 0.75 + xs * 0.12) * (5.0 * s)
            tint_w = lit_w * 0.75
            base_add = luma_shift + grain
            target_r = roi[:, :, 0] + base_add + tr * tint_w + amb_r * s
            target_g = roi[:, :, 1] + base_add + tg * tint_w + amb_g * s
            target_b = roi[:, :, 2] + base_add + tb * tint_w + amb_b * s
        elif is_metal:
            luma_shift = dot * (24.0 * s)
            spec = _NP.square(_NP.maximum(0.0, dot - 0.35) / 0.65) * (30.0 * s)
            base_add = luma_shift + spec
            target_r = roi[:, :, 0] + base_add + tr * lit_w + amb_r * s
            target_g = roi[:, :, 1] + base_add + tg * lit_w + amb_g * s
            target_b = roi[:, :, 2] + base_add + tb * lit_w + amb_b * s
        else:
            luma_shift = dot * (16.0 * s)
            tint_w = lit_w * 0.80
            target_r = roi[:, :, 0] + luma_shift + tr * tint_w + amb_r * s
            target_g = roi[:, :, 1] + luma_shift + tg * tint_w + amb_g * s
            target_b = roi[:, :, 2] + luma_shift + tb * tint_w + amb_b * s

        w_norm = mw_roi.astype(_NP.float64) / 255.0
        inv_w = 1.0 - w_norm
        out_r = _NP.clip(_NP.rint(roi[:, :, 0] * inv_w + target_r * w_norm), 0, 255).astype(_NP.uint8)
        out_g = _NP.clip(_NP.rint(roi[:, :, 1] * inv_w + target_g * w_norm), 0, 255).astype(_NP.uint8)
        out_b = _NP.clip(_NP.rint(roi[:, :, 2] * inv_w + target_b * w_norm), 0, 255).astype(_NP.uint8)

        sub = arr[y0:y1, x0:x1]
        sub[:, :, 0] = _NP.where(nz, out_r, sub[:, :, 0])
        sub[:, :, 1] = _NP.where(nz, out_g, sub[:, :, 1])
        sub[:, :, 2] = _NP.where(nz, out_b, sub[:, :, 2])
        return arr.tobytes()

    out = bytearray(rgb_bytes)
    veil = 0.16 * s
    inv_veil = 1.0 - veil
    nx_vals = [(x - cx) / hx for x in range(x0, x1)]
    kind = (
        1
        if is_clear_glass
        else (2 if is_frosted_glass else (3 if is_wood else (4 if is_metal else 0)))
    )
    amb_rs, amb_gs, amb_bs = amb_r * s, amb_g * s, amb_b * s
    luma_k = (22.0 if kind in (1,) else (13.0 if kind == 2 else (15.0 if kind == 3 else (24.0 if kind == 4 else 16.0)))) * s
    spec_k = (34.0 if kind == 1 else 30.0) * s
    tint_scale = 1.0 if kind in (1, 4) else (0.75 if kind in (2, 3) else 0.80)

    for y in range(y0, y1):
        ny = (y - cy) / hy
        row_off = y * width
        row_mw = mask_weights[row_off + x0 : row_off + x1]
        if not any(row_mw):
            continue
        for dx, mw in enumerate(row_mw):
            if mw == 0:
                continue
            x = x0 + dx
            dot = nx_vals[dx] * lx + ny * ly
            if dot < -1.0:
                dot = -1.0
            elif dot > 1.0:
                dot = 1.0
            lit_w = (0.5 + 0.5 * dot) * s
            off3 = (row_off + x) * 3
            r0 = float(rgb_bytes[off3])
            g0 = float(rgb_bytes[off3 + 1])
            b0 = float(rgb_bytes[off3 + 2])

            tint_w = lit_w * tint_scale
            luma_shift = dot * luma_k
            if kind == 1 or kind == 4:
                spec_d = (dot - 0.35) / 0.65 if dot > 0.35 else 0.0
                base_add = luma_shift + (spec_d * spec_d) * spec_k
                target_r = r0 + base_add + tr * tint_w + amb_rs
                target_g = g0 + base_add + tg * tint_w + amb_gs
                target_b = b0 + base_add + tb * tint_w + amb_bs
            elif kind == 2:
                target_r = r0 * inv_veil + 218.0 * veil + luma_shift + tr * tint_w + amb_rs
                target_g = g0 * inv_veil + 220.0 * veil + luma_shift + tg * tint_w + amb_gs
                target_b = b0 * inv_veil + 222.0 * veil + luma_shift + tb * tint_w + amb_bs
            elif kind == 3:
                grain = math.sin(y * 0.75 + x * 0.12) * (5.0 * s)
                base_add = luma_shift + grain
                target_r = r0 + base_add + tr * tint_w + amb_rs
                target_g = g0 + base_add + tg * tint_w + amb_gs
                target_b = b0 + base_add + tb * tint_w + amb_bs
            else:
                target_r = r0 + luma_shift + tr * tint_w + amb_rs
                target_g = g0 + luma_shift + tg * tint_w + amb_gs
                target_b = b0 + luma_shift + tb * tint_w + amb_bs

            w_norm = mw / 255.0
            inv_w = 1.0 - w_norm
            rv = int(round(r0 * inv_w + target_r * w_norm))
            gv = int(round(g0 * inv_w + target_g * w_norm))
            bv = int(round(b0 * inv_w + target_b * w_norm))
            out[off3] = 0 if rv < 0 else (255 if rv > 255 else rv)
            out[off3 + 1] = 0 if gv < 0 else (255 if gv > 255 else gv)
            out[off3 + 2] = 0 if bv < 0 else (255 if bv > 255 else bv)
    return bytes(out)


class StubInferenceEngine:
    """Deterministic resident stub engine supporting Issue #8 presets & Issue #11 regional masks."""

    def __init__(self, config: InferenceEngineConfig | None = None) -> None:
        self._config = config or InferenceEngineConfig(backend="stub", device="cpu")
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
        self._presets: LoadedPresets = load_inference_presets(
            self._config.presets_path,
            preview_no_cfg=self._config.preview_no_cfg,
            reference_image_mode=self._config.reference_image_mode,
        )
        self._load_count = 0
        self._lora_load_count = 0
        self._active_mode: str | None = None
        self._metadata: ModelMetadata | None = None
        self._stream_lock = threading.RLock()
        self._stream_epoch = 0
        self._stream_engine: SdxlStreamBatchEngine | None = None
        if self._config.enable_stream_preview:
            stream_guidance = float(self._presets.preview.default_guidance_scale)
            stream_cfg_type = (
                "none"
                if (self._config.preview_no_cfg or stream_guidance <= 1.0)
                else self._config.stream_cfg_type
            )
            stream_cfg = SdxlStreamBatchConfig(
                backend="stub",
                device="cpu",
                dtype=self._config.dtype,
                model_id=self._config.model_id,
                t_index_list=self._config.stream_t_index_list,
                strength=float(self._presets.preview.default_strength),
                guidance_scale=stream_guidance,
                cfg_type=stream_cfg_type,
                seed=int(self._presets.preview.default_seed),
                similarity_skip=False,
            )
            self._stream_engine = SdxlStreamBatchEngine(stream_cfg)
            self._stream_engine.load()

    @property
    def presets(self) -> LoadedPresets:
        return self._presets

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
    ) -> dict[str, Any]:
        """Clear resident stream preview queue/state cleanly (Issue #108)."""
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
                }
            self._stream_epoch += 1
            return {
                "stream_epoch": self._stream_epoch,
                "cleared_slots": 0,
                "reason": str(reason),
                "cleared_prompt_cache": bool(clear_prompt_cache),
            }

    @property
    def silhouette_mode(self) -> str:
        return "preserve"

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

    def load(self) -> ModelMetadata:
        t0 = time.perf_counter()
        self._load_count += 1
        if self._presets.preview.lcm_lora_enabled:
            self._lora_load_count = 1
        load_wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._metadata = ModelMetadata(
            backend="stub",
            model_id=self._config.model_id,
            model_revision=self._config.model_revision or "stub-v2",
            scheduler=self._presets.finish.scheduler,
            dtype=self._config.dtype,
            pipeline_class="StubResidentRegionalImg2ImgPipeline",
            gpu_available=False,
            gpu_device_name="CPU (stub backend - not real GPU)",
            gpu_policy_matched=None,
            vram_total_mb=None,
            load_wall_ms=load_wall_ms,
            model_load_count=self._load_count,
            real_gpu_verified=False,
            supports_preview_negative_prompt=self._presets.preview.supports_negative_prompt,
            lora_load_count=self._lora_load_count,
            lcm_lora_loaded=self._presets.preview.lcm_lora_enabled,
            preset_id=self._presets.preset_id,
            preset_verification_status=self._presets.verification_status,
        )
        return self._metadata

    def current_vram_used_mb(self) -> float | None:
        return None

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput:
        if self._metadata is None:
            raise RuntimeError("StubInferenceEngine.load() must be called before generate()")

        if cancel_event.is_set():
            if req.wants_stream_preview or self._active_mode == "stream_preview":
                self.reset_stream_state(reason="job_cancelled")
            raise JobCancelledError("Cancelled before stub inference start")

        mode_preset = self._presets.finish if req.mode == "finish" else self._presets.preview
        plan = build_regional_conditioning_plan(req)
        ref_supported = self._presets.reference_style.method != "disabled"
        scene_cohesion_plan, scene_cohesion_active, scene_cohesion_summary = (
            _build_scene_cohesion_context(req, ref_supported=ref_supported)
        )
        if scene_cohesion_active:
            plan = _enrich_regional_plan_with_scene_cohesion(
                plan,
                scene_cohesion_plan,
                raw_global_prompt=req.global_prompt,
            )
        effective_steps = max(1, int(req.settings.steps * req.settings.strength))

        warnings: list[str] = []
        neg_allowed = mode_preset.supports_negative_prompt and req.settings.guidance_scale > 1.0
        effective_neg = plan.negative_prompt if neg_allowed else ""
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
        material_interior_modes = _resolve_material_interior_modes(
            req.materials, effective_interior_alpha_mode
        )

        # Issue #108: Condition C StreamDiffusion preview routing & C -> B fallback
        stream_preview_applied = False
        stream_fallback_reason: str | None = None
        stream_fallback_reasons: list[str] = []
        stream_phase: str | None = None

        if req.is_pen_up_final:
            self.reset_stream_state(reason="pen_up_final")
            stream_phase = "pen_up_final"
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
                guidance_scale=req.settings.guidance_scale,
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

            all_unsupported = list(support.unsupported_reasons) + extra_unsupported
            for w in support.warnings:
                if w not in warnings:
                    warnings.append(w)

            if support.supported_in_condition_c and not extra_unsupported and self._stream_engine is not None:
                t_sw = time.perf_counter()
                prev_mode = self._active_mode
                mode_switched = prev_mode is not None and prev_mode != "stream_preview"
                if mode_switched:
                    self.reset_stream_state(reason=f"mode_switch:{prev_mode}->stream_preview")
                self._active_mode = "stream_preview"
                switch_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)

                t_gpu_start = time.perf_counter()
                step_delay_s = self._config.stub_step_delay_ms / 1000.0
                steps_executed = 0
                stream_steps = max(1, len(self._config.stream_t_index_list))
                for _ in range(stream_steps):
                    if cancel_event.is_set():
                        self.reset_stream_state(reason="job_cancelled")
                        raise JobCancelledError(
                            f"Cancelled during stub stream denoising at step {steps_executed}"
                        )
                    if step_delay_s > 0:
                        if cancel_event.wait(timeout=step_delay_s):
                            self.reset_stream_state(reason="job_cancelled")
                            raise JobCancelledError(
                                f"Cancelled during stub stream denoising wait at step {steps_executed}"
                            )
                    steps_executed += 1

                rgb_in = composite_rgba_over_rgb(req.image, self._config.background_rgb)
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
                with self._stream_lock:
                    stream_out = self._stream_engine.process_frame(frame)

                if cancel_event.is_set():
                    self.reset_stream_state(reason="job_cancelled")
                    raise JobCancelledError("Cancelled after stub stream step")

                assert stream_out.rgb_bytes is not None
                cropped_rgb = stream_out.rgb_bytes
                interior_alpha_applied = False
                if effective_interior_alpha_mode != "preserve" and req.materials:
                    cropped_rgb = _prepare_stub_lace_backdrop_rgb(
                        req.image,
                        cropped_rgb,
                        req.materials,
                        material_interior_modes,
                        self._config.background_rgb,
                    )
                output_image = compose_output_rgba(req.image, cropped_rgb, None)
                if effective_interior_alpha_mode != "preserve" and req.materials:
                    output_image = apply_interior_material_translucency(
                        req.image,
                        output_image,
                        req.materials,
                        backdrop_rgb=self._config.background_rgb,
                        region_mask_weights=None,
                        mode_overrides=effective_interior_alpha_mode,
                        exterior_refined=(self.silhouette_mode == "refine"),
                    )
                    interior_alpha_applied = any(
                        m != "preserve" for m in material_interior_modes.values()
                    )

                gpu_ms = (time.perf_counter() - t_gpu_start) * 1000.0
                plan_applied = plan.to_applied_settings(negative_prompt_allowed=neg_allowed)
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
                applied_stream: dict[str, Any] = {
                    "mode": req.mode,
                    "steps": req.settings.steps,
                    "effective_steps": effective_steps,
                    "strength": req.settings.strength,
                    "guidance_scale": req.settings.guidance_scale,
                    "seed": req.settings.seed,
                    "scheduler": mode_preset.scheduler,
                    "lcm_lora_active": mode_preset.lcm_lora_enabled,
                    "switch_ms": switch_ms,
                    "mode_switched": mode_switched,
                    "weights_reloaded": False,
                    "dtype": self._metadata.dtype,
                    "model_id": self._metadata.model_id,
                    "model_revision": self._metadata.model_revision,
                    "preset_id": self._presets.preset_id,
                    "backend": "stub",
                    "timing_method": stream_out.timing_method,
                    "model_load_count": self._load_count,
                    "lora_load_count": self._lora_load_count,
                    "silhouette_mode": "preserve",
                    "interior_alpha_mode": effective_interior_alpha_mode,
                    "interior_alpha_applied": interior_alpha_applied,
                    "material_interior_alpha_modes": material_interior_modes,
                    "crop_detail_mode": effective_crop_detail_mode,
                    "crop_detail_applied": False,
                    "crop_detail_rois_processed": 0,
                    "synthesis_mode": effective_synthesis_mode,
                    "layout_guided_applied": False,
                    "layout_object_count": 0,
                    "layout_fingerprints": {},
                    "alpha_preserved": not interior_alpha_applied,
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
                    "peak_vram_allocated_mb": None,
                    "peak_vram_reserved_mb": None,
                }
                return InferenceOutput(
                    image=output_image,
                    gpu_ms=gpu_ms,
                    timing_method=stream_out.timing_method,
                    peak_vram_allocated_mb=None,
                    peak_vram_reserved_mb=None,
                    steps_executed=steps_executed,
                    applied_settings=applied_stream,
                    warnings=tuple(warnings),
                    switch_ms=switch_ms,
                    mode_switched=mode_switched,
                    weights_reloaded=False,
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

        # Mode switch (zero weight reload)
        t_sw = time.perf_counter()
        target_active_mode = "finish" if req.mode == "finish" else "preview"
        prev_mode = self._active_mode
        mode_switched = prev_mode is not None and prev_mode != target_active_mode
        if (
            prev_mode == "stream_preview"
            and target_active_mode != "stream_preview"
            and not req.is_pen_up_final
            and stream_fallback_reason is None
        ):
            self.reset_stream_state(reason=f"mode_switch:stream_preview->{target_active_mode}")
        self._active_mode = target_active_mode
        switch_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)

        t_gpu_start = time.perf_counter()

        # Simulate per-step denoising loop checking cancel_event between steps
        steps_executed = 0
        step_delay_s = self._config.stub_step_delay_ms / 1000.0
        for _ in range(effective_steps):
            if cancel_event.is_set():
                raise JobCancelledError(f"Cancelled during stub denoising at step {steps_executed}")
            if step_delay_s > 0:
                if cancel_event.wait(timeout=step_delay_s):
                    raise JobCancelledError(
                        f"Cancelled during stub denoising wait at step {steps_executed}"
                    )
            steps_executed += 1

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled after stub denoising steps")

        # Resolve global & per-material references (strict priority + unsupported-server guard)
        ref_resolution = resolve_regional_references(
            {m.id: m.reference for m in req.materials},
            req.reference_image,
            [r.material_id for r in plan.regions],
            server_supports_reference=ref_supported,
        )
        for ref_warn in ref_resolution.warnings:
            if ref_warn not in warnings:
                warnings.append(ref_warn)

        global_ref_rgb: tuple[int, int, int] | None = None
        global_ref_weight = 0.0
        if ref_resolution.global_reference is not None:
            global_ref_rgb = compute_average_opaque_rgb(ref_resolution.global_reference.image)
            global_ref_weight = ref_resolution.global_reference.weight
        ref_applied = ref_resolution.any_reference_applied
        ref_method = self._presets.reference_style.method if ref_applied else None

        crop_detail_applied = False
        crop_detail_rois_processed = 0
        layout_guided_applied = False
        layout_object_count = 0
        layout_fingerprints: dict[str, str] = {}
        layout_prompts_applied: dict[str, str] | None = None

        strength = req.settings.strength
        mode_scale = 1.0 if req.mode == "finish" else 0.72
        eff_strength = max(0.05, min(1.0, strength * mode_scale))

        interior_alpha_applied = False

        # Issue #86: opt-in coarse layout-guided per-object synthesis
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
                synth = StubLayoutObjectSynthesizer()
                obj_results = {}
                for item in obj_plan.items:
                    if not item.is_dirty:
                        continue
                    if cancel_event.is_set():
                        raise JobCancelledError(
                            f"Cancelled before stub layout synthesis of '{item.material_id}'"
                        )
                    obj_results[item.material_id] = synth.synthesize_object(
                        item,
                        plan=obj_plan,
                        seed=req.settings.seed,
                        steps=max(2, effective_steps),
                        cancel_event=cancel_event,
                    )
                composed = compose_object_synthesis_results(
                    req.image,
                    obj_plan,
                    obj_results,
                    region_mask_weights=req.region_mask_weights,
                )
                output_image = composed.image
                if effective_interior_alpha_mode != "preserve" and req.materials:
                    output_image = apply_interior_material_translucency(
                        req.image,
                        output_image,
                        req.materials,
                        backdrop_rgb=self._config.background_rgb,
                        region_mask_weights=req.region_mask_weights,
                        mode_overrides=effective_interior_alpha_mode,
                        exterior_refined=True,
                    )
                    interior_alpha_applied = any(
                        m != "preserve" for m in material_interior_modes.values()
                    )
                layout_guided_applied = True
                layout_object_count = len(obj_plan.items)
                layout_fingerprints = dict(obj_plan.fingerprints)
                layout_prompts_applied = {
                    it.material_id: it.positive_prompt for it in obj_plan.items
                }
                pass_count = len(obj_results)

        if not layout_guided_applied:
            rgb_in = composite_rgba_over_rgb(req.image, self._config.background_rgb)
            padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(
                rgb_in, req.image.width, req.image.height, 8
            )

            if plan.strategy == "regional_multidiffusion":
                regional_passes: list[tuple[bytes, bytes]] = []
                for region in plan.regions:
                    if cancel_event.is_set():
                        raise JobCancelledError("Cancelled during stub regional material pass")
                    reg_neg = plan.negative_prompt_for_region(region) if neg_allowed else ""
                    styled_pad = _stylize_rgb_with_prompt(
                        padded_rgb,
                        mode=req.mode,
                        prompt=region.combined_prompt,
                        negative_prompt=reg_neg,
                        seed=req.settings.seed,
                        steps=req.settings.steps,
                        guidance_scale=req.settings.guidance_scale,
                        eff_strength=eff_strength,
                        material_color=region.color,
                        material_opacity=region.opacity,
                        ref_rgb=global_ref_rgb,
                        ref_weight=global_ref_weight,
                    )
                    cropped_reg = crop_rgb(
                        styled_pad, pad_w, pad_h, req.image.width, req.image.height
                    )
                    if scene_cohesion_active and region.material_id in scene_cohesion_plan.objects:
                        cropped_reg = _apply_scene_cohesion_directional_shading(
                            cropped_reg,
                            req.image.width,
                            req.image.height,
                            region.mask_weights,
                            region.bbox,
                            scene_cohesion_plan.lighting,
                            scene_cohesion_plan.objects[region.material_id],
                            eff_strength=eff_strength,
                        )
                    regional_passes.append((region.mask_weights, cropped_reg))

                fallback_rgb = rgb_in
                if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
                    base_pad = _stylize_rgb_with_prompt(
                        padded_rgb,
                        mode=req.mode,
                        prompt=plan.global_prompt,
                        negative_prompt=effective_neg,
                        seed=req.settings.seed,
                        steps=req.settings.steps,
                        guidance_scale=req.settings.guidance_scale,
                        eff_strength=eff_strength,
                        ref_rgb=global_ref_rgb,
                        ref_weight=global_ref_weight,
                    )
                    fallback_rgb = crop_rgb(
                        base_pad, pad_w, pad_h, req.image.width, req.image.height
                    )
                    regional_passes.append((plan.unassigned_mask_weights, fallback_rgb))

                pass_count = len(regional_passes)
                cropped_rgb = composite_regional_rgb(
                    req.image.width,
                    req.image.height,
                    regional_passes,
                    fallback_rgb=fallback_rgb,
                    feather_radius=self._config.regional_feather_radius_px,
                )

                # Overlay per-material reference passes strictly inside each material's own mask
                # with 0px feathering so replacing/clearing one material never bleeds onto siblings.
                if ref_resolution.has_per_material_overrides:
                    for region in plan.regions:
                        resolved_reg = ref_resolution.regions[region.material_id]
                        if resolved_reg.source != "material" or resolved_reg.reference is None:
                            continue
                        if cancel_event.is_set():
                            raise JobCancelledError(
                                "Cancelled during stub per-material reference pass"
                            )
                        reg_ref = resolved_reg.reference
                        reg_neg = plan.negative_prompt_for_region(region) if neg_allowed else ""
                        mat_ref_rgb = compute_average_opaque_rgb(reg_ref.image)
                        styled_mat_pad = _stylize_rgb_with_prompt(
                            padded_rgb,
                            mode=req.mode,
                            prompt=region.combined_prompt,
                            negative_prompt=reg_neg,
                            seed=req.settings.seed,
                            steps=req.settings.steps,
                            guidance_scale=req.settings.guidance_scale,
                            eff_strength=eff_strength,
                            material_color=region.color,
                            material_opacity=region.opacity,
                            ref_rgb=mat_ref_rgb,
                            ref_weight=reg_ref.weight,
                            ref_mode=reg_ref.mode,
                            ref_digest=reg_ref.image_digest(),
                        )
                        mat_cropped = crop_rgb(
                            styled_mat_pad, pad_w, pad_h, req.image.width, req.image.height
                        )
                        if scene_cohesion_active and region.material_id in scene_cohesion_plan.objects:
                            mat_cropped = _apply_scene_cohesion_directional_shading(
                                mat_cropped,
                                req.image.width,
                                req.image.height,
                                region.mask_weights,
                                region.bbox,
                                scene_cohesion_plan.lighting,
                                scene_cohesion_plan.objects[region.material_id],
                                eff_strength=eff_strength,
                            )
                        cropped_rgb = _overlay_masked_rgb_exact(
                            cropped_rgb, mat_cropped, region.mask_weights
                        )
            else:
                single_mat = plan.regions[0] if len(plan.regions) == 1 else None
                single_neg = plan.single_pass_negative_prompt if neg_allowed else ""
                single_ref_rgb = global_ref_rgb
                single_ref_weight = global_ref_weight
                single_ref_mode: str | None = None
                single_ref_digest: str | None = None
                if single_mat is not None and plan.unassigned_pixel_count == 0:
                    resolved_single = ref_resolution.regions[single_mat.material_id]
                    if resolved_single.source == "material" and resolved_single.reference is not None:
                        single_ref_rgb = compute_average_opaque_rgb(resolved_single.reference.image)
                        single_ref_weight = resolved_single.reference.weight
                        single_ref_mode = resolved_single.reference.mode
                        single_ref_digest = resolved_single.reference.image_digest()
                styled_pad = _stylize_rgb_with_prompt(
                    padded_rgb,
                    mode=req.mode,
                    prompt=plan.single_pass_prompt,
                    negative_prompt=single_neg,
                    seed=req.settings.seed,
                    steps=req.settings.steps,
                    guidance_scale=req.settings.guidance_scale,
                    eff_strength=eff_strength,
                    material_color=single_mat.color if single_mat is not None else None,
                    material_opacity=single_mat.opacity if single_mat is not None else 1.0,
                    ref_rgb=single_ref_rgb,
                    ref_weight=single_ref_weight,
                    ref_mode=single_ref_mode,
                    ref_digest=single_ref_digest,
                )
                cropped_rgb = crop_rgb(styled_pad, pad_w, pad_h, req.image.width, req.image.height)
                if (
                    scene_cohesion_active
                    and single_mat is not None
                    and single_mat.material_id in scene_cohesion_plan.objects
                ):
                    cropped_rgb = _apply_scene_cohesion_directional_shading(
                        cropped_rgb,
                        req.image.width,
                        req.image.height,
                        single_mat.mask_weights,
                        single_mat.bbox,
                        scene_cohesion_plan.lighting,
                        scene_cohesion_plan.objects[single_mat.material_id],
                        eff_strength=eff_strength,
                    )
                pass_count = 1

            if effective_interior_alpha_mode != "preserve" and req.materials:
                cropped_rgb = _prepare_stub_lace_backdrop_rgb(
                    req.image,
                    cropped_rgb,
                    req.materials,
                    material_interior_modes,
                    self._config.background_rgb,
                )

            output_image = compose_output_rgba(req.image, cropped_rgb, req.region_mask_weights)

            # Issue #76: opt-in small-region crop-upscale detail refinement (standard mode only).
            # Runs BEFORE Issue #77 interior material translucency on the opaque/base straight-alpha
            # output_image so zoomed lace threads & openwork pores are present when interior alpha
            # is carved.
            if (
                effective_synthesis_mode == "standard"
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
                detail_strength = max(0.15, min(0.55, eff_strength * 0.65))

                def _generate_crop_stub(
                    crop_img: RgbaImage,
                    crop_mask: bytes,
                    roi: CropRoiPlan,
                    mat: CropDetailMaterial,
                ) -> bytes:
                    if cancel_event.is_set():
                        raise JobCancelledError(
                            f"Cancelled during stub crop-detail pass for '{mat.material_id}'"
                        )
                    if step_delay_s > 0 and cancel_event.wait(timeout=step_delay_s):
                        raise JobCancelledError(
                            f"Cancelled during stub crop-detail wait for '{mat.material_id}'"
                        )
                    crop_rgb_in = composite_rgba_over_rgb(crop_img, self._config.background_rgb)
                    resolved_c = ref_resolution.regions.get(
                        mat.material_id, ref_resolution.unassigned
                    )
                    c_ref_rgb: tuple[int, int, int] | None = None
                    c_ref_weight = 0.0
                    c_ref_mode: str | None = None
                    c_ref_digest: str | None = None
                    if resolved_c.source != "none" and resolved_c.reference is not None:
                        c_ref_rgb = compute_average_opaque_rgb(resolved_c.reference.image)
                        c_ref_weight = resolved_c.reference.weight
                        if resolved_c.source == "material":
                            c_ref_mode = resolved_c.reference.mode
                            c_ref_digest = resolved_c.reference.image_digest()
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
                    return _stylize_rgb_with_prompt(
                        crop_rgb_in,
                        mode=req.mode,
                        prompt=detail_prompt,
                        negative_prompt=c_neg,
                        seed=(req.settings.seed + roi.component_index + 1) & 0xFFFFFFFF,
                        steps=req.settings.steps,
                        guidance_scale=req.settings.guidance_scale,
                        eff_strength=detail_strength,
                        material_color=mat.color,
                        material_opacity=mat.opacity,
                        ref_rgb=c_ref_rgb,
                        ref_weight=c_ref_weight,
                        ref_mode=c_ref_mode,
                        ref_digest=c_ref_digest,
                    )

                is_force = effective_crop_detail_mode == "force"
                crop_res = run_crop_detail_refinement(
                    output_image,
                    crop_materials,
                    _generate_crop_stub,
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
                pass_count += crop_res.rois_processed

            # Issue #77: interior material translucency (runs AFTER Issue #76 crop-detail refinement)
            if effective_interior_alpha_mode != "preserve" and req.materials:
                output_image = apply_interior_material_translucency(
                    req.image,
                    output_image,
                    req.materials,
                    backdrop_rgb=self._config.background_rgb,
                    region_mask_weights=req.region_mask_weights,
                    mode_overrides=effective_interior_alpha_mode,
                    exterior_refined=(self.silhouette_mode == "refine"),
                )
                interior_alpha_applied = any(
                    m != "preserve" for m in material_interior_modes.values()
                )

        gpu_ms = (time.perf_counter() - t_gpu_start) * 1000.0

        plan_applied = plan.to_applied_settings(
            negative_prompt_allowed=neg_allowed,
            regional_strategy_override=(
                "layout_guided_per_object" if layout_guided_applied else None
            ),
        )
        if layout_prompts_applied is not None:
            plan_applied["material_prompts_applied"] = layout_prompts_applied
        ref_summary = ref_resolution.to_applied_settings_summary()
        any_neg_applied = bool(
            effective_neg or (neg_allowed and plan.has_regional_negative_hints)
        )
        applied: dict[str, Any] = {
            "mode": req.mode,
            "steps": req.settings.steps,
            "effective_steps": effective_steps,
            "strength": req.settings.strength,
            "guidance_scale": req.settings.guidance_scale,
            "seed": req.settings.seed,
            "scheduler": mode_preset.scheduler,
            "lcm_lora_active": mode_preset.lcm_lora_enabled,
            "switch_ms": switch_ms,
            "mode_switched": mode_switched,
            "weights_reloaded": False,
            "dtype": self._metadata.dtype,
            "model_id": self._metadata.model_id,
            "model_revision": self._metadata.model_revision,
            "preset_id": self._presets.preset_id,
            "backend": "stub",
            "timing_method": "perf_counter_stub",
            "model_load_count": self._load_count,
            "lora_load_count": self._lora_load_count,
            "silhouette_mode": "preserve",
            "interior_alpha_mode": effective_interior_alpha_mode,
            "interior_alpha_applied": interior_alpha_applied,
            "material_interior_alpha_modes": material_interior_modes,
            "crop_detail_mode": effective_crop_detail_mode,
            "crop_detail_applied": crop_detail_applied,
            "crop_detail_rois_processed": crop_detail_rois_processed,
            "synthesis_mode": effective_synthesis_mode,
            "layout_guided_applied": layout_guided_applied,
            "layout_object_count": layout_object_count,
            "layout_fingerprints": layout_fingerprints,
            "alpha_preserved": (not interior_alpha_applied) and (not layout_guided_applied),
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
            "stream_preview_applied": stream_preview_applied,
            "stream_fallback_reason": stream_fallback_reason,
            "stream_fallback_reasons": stream_fallback_reasons,
            "similarity_skip_enabled": False,
            "stream_epoch": self.stream_epoch,
            "stream_phase": stream_phase,
            "peak_vram_allocated_mb": None,
            "peak_vram_reserved_mb": None,
        }
        return InferenceOutput(
            image=output_image,
            gpu_ms=gpu_ms,
            timing_method="perf_counter_stub",
            peak_vram_allocated_mb=None,
            peak_vram_reserved_mb=None,
            steps_executed=steps_executed,
            applied_settings=applied,
            warnings=tuple(warnings),
            switch_ms=switch_ms,
            mode_switched=mode_switched,
            weights_reloaded=False,
        )
