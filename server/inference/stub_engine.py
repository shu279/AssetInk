"""Zero-dependency deterministic CPU stub engine for Issue #9/#11 verification without GPU."""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

try:
    import numpy as _NP  # type: ignore[import-not-found]
except ImportError:
    _NP = None

from server.inference.base import (
    VALID_INTERIOR_ALPHA_MODES,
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
from server.inference.interior_alpha import (
    apply_interior_material_translucency,
    infer_material_translucency_mode,
)
from server.inference.material_reference import (
    compute_average_opaque_rgb,
    resolve_regional_references,
)
from server.inference.presets import LoadedPresets, load_inference_presets
from server.inference.regional import (
    build_regional_conditioning_plan,
    composite_regional_rgb,
)
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, MaterialSpec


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
    if not any(mask_weights):
        return base_rgb
    if _NP is not None:
        mw = _NP.frombuffer(mask_weights, dtype=_NP.uint8).reshape(-1, 1)
        nz = mw[:, 0] > 0
        if not bool(nz.any()):
            return base_rgb
        out_arr = _NP.frombuffer(base_rgb, dtype=_NP.uint8).reshape(-1, 3).copy()
        ov_arr = _NP.frombuffer(overlay_rgb, dtype=_NP.uint8).reshape(-1, 3)
        full = mw[:, 0] == 255
        if bool(full.any()):
            out_arr[full] = ov_arr[full]
        soft = nz & (~full)
        if bool(soft.any()):
            sw = mw[soft].astype(_NP.uint16)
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

    out = bytearray(base_rgb)
    for px_idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        off = px_idx * 3
        if mw == 255:
            out[off] = overlay_rgb[off]
            out[off + 1] = overlay_rgb[off + 1]
            out[off + 2] = overlay_rgb[off + 2]
        else:
            inv = 255 - mw
            out[off] = (base_rgb[off] * inv + overlay_rgb[off] * mw + 127) // 255
            out[off + 1] = (base_rgb[off + 1] * inv + overlay_rgb[off + 1] * mw + 127) // 255
            out[off + 2] = (base_rgb[off + 2] * inv + overlay_rgb[off + 2] * mw + 127) // 255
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
            w = mw[i]
            if w == 0 or opaque_block[i] >= w:
                continue
            off4 = i * 4
            if src[off4 + 3] == 0:
                continue
            if (
                abs(src[off4] - br) <= 4
                and abs(src[off4 + 1] - bg) <= 4
                and abs(src[off4 + 2] - bb) <= 4
            ):
                off3 = i * 3
                out[off3] = br
                out[off3 + 1] = bg
                out[off3 + 2] = bb
                backdrop_hits += 1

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


class StubInferenceEngine:
    """Deterministic resident stub engine supporting Issue #8 presets & Issue #11 regional masks."""

    def __init__(self, config: InferenceEngineConfig | None = None) -> None:
        self._config = config or InferenceEngineConfig(backend="stub", device="cpu")
        if self._config.interior_alpha_mode not in VALID_INTERIOR_ALPHA_MODES:
            raise EngineLoadError(
                f"Unsupported interior_alpha_mode '{self._config.interior_alpha_mode}' "
                f"(expected one of {VALID_INTERIOR_ALPHA_MODES})"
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

    @property
    def presets(self) -> LoadedPresets:
        return self._presets

    @property
    def silhouette_mode(self) -> str:
        return "preserve"

    @property
    def interior_alpha_mode(self) -> str:
        return self._config.interior_alpha_mode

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
            raise JobCancelledError("Cancelled before stub inference start")

        mode_preset = self._presets.preview if req.mode == "preview" else self._presets.finish

        # Mode switch (zero weight reload)
        t_sw = time.perf_counter()
        prev_mode = self._active_mode
        mode_switched = prev_mode is not None and prev_mode != req.mode
        self._active_mode = req.mode
        switch_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)

        plan = build_regional_conditioning_plan(req)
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
        ref_supported = self._presets.reference_style.method != "disabled"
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

        rgb_in = composite_rgba_over_rgb(req.image, self._config.background_rgb)
        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(rgb_in, req.image.width, req.image.height, 8)

        strength = req.settings.strength
        mode_scale = 1.0 if req.mode == "finish" else 0.72
        eff_strength = max(0.05, min(1.0, strength * mode_scale))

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
                cropped_reg = crop_rgb(styled_pad, pad_w, pad_h, req.image.width, req.image.height)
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
                fallback_rgb = crop_rgb(base_pad, pad_w, pad_h, req.image.width, req.image.height)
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
                        raise JobCancelledError("Cancelled during stub per-material reference pass")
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
            pass_count = 1

        effective_interior_alpha_mode = (
            req.settings.interior_alpha_mode
            if req.settings.interior_alpha_mode is not None
            else self._config.interior_alpha_mode
        )
        material_interior_modes = _resolve_material_interior_modes(
            req.materials, effective_interior_alpha_mode
        )
        if effective_interior_alpha_mode != "preserve" and req.materials:
            cropped_rgb = _prepare_stub_lace_backdrop_rgb(
                req.image,
                cropped_rgb,
                req.materials,
                material_interior_modes,
                self._config.background_rgb,
            )

        output_image = compose_output_rgba(req.image, cropped_rgb, req.region_mask_weights)

        interior_alpha_applied = False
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
            interior_alpha_applied = any(m != "preserve" for m in material_interior_modes.values())

        gpu_ms = (time.perf_counter() - t_gpu_start) * 1000.0

        plan_applied = plan.to_applied_settings(negative_prompt_allowed=neg_allowed)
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
            "alpha_preserved": not interior_alpha_applied,
            "negative_prompt_applied": any_neg_applied,
            **ref_summary,
            "reference_image_applied": ref_applied,
            "reference_image_method": ref_method,
            "region_mask_applied": req.region_mask_weights is not None,
            "material_ids_applied": [m.id for m in req.materials],
            **plan_applied,
            "regional_pass_count": pass_count,
            "regional_feather_radius_px": self._config.regional_feather_radius_px,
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
