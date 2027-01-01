"""Zero-dependency deterministic CPU stub engine for Issue #9/#11 verification without GPU."""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from server.inference.base import (
    InferenceEngineConfig,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.presets import LoadedPresets, load_inference_presets
from server.inference.regional import (
    build_regional_conditioning_plan,
    composite_regional_rgb,
)
from server.protocol import GenerateRequest


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    return (
        int(hex_color[1:3], 16),
        int(hex_color[3:5], 16),
        int(hex_color[5:7], 16),
    )


def _average_opaque_rgb(pixels: bytes) -> tuple[int, int, int]:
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
) -> bytes:
    """Fast C-level channel LUT stylizer keyed deterministically by prompt/color/reference."""
    ref_tag = f"{ref_rgb}:{ref_weight:.3f}" if ref_rgb is not None else "noref"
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

        # Stateless per-request reference image tone cue (zero state retained across requests)
        ref_rgb: tuple[int, int, int] | None = None
        ref_weight = 0.0
        ref_applied = False
        ref_method: str | None = None
        if req.reference_image is not None and self._presets.reference_style.method != "disabled":
            ref_rgb = _average_opaque_rgb(req.reference_image.image.pixels)
            ref_weight = req.reference_image.weight
            ref_applied = True
            ref_method = self._presets.reference_style.method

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
                    ref_rgb=ref_rgb,
                    ref_weight=ref_weight,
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
                    ref_rgb=ref_rgb,
                    ref_weight=ref_weight,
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
        else:
            single_mat = plan.regions[0] if len(plan.regions) == 1 else None
            single_neg = plan.single_pass_negative_prompt if neg_allowed else ""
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
                ref_rgb=ref_rgb,
                ref_weight=ref_weight,
            )
            cropped_rgb = crop_rgb(styled_pad, pad_w, pad_h, req.image.width, req.image.height)
            pass_count = 1

        output_image = compose_output_rgba(req.image, cropped_rgb, req.region_mask_weights)
        gpu_ms = (time.perf_counter() - t_gpu_start) * 1000.0

        plan_applied = plan.to_applied_settings(negative_prompt_allowed=neg_allowed)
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
            "alpha_preserved": True,
            "negative_prompt_applied": any_neg_applied,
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
