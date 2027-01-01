"""Preset loader and capability builder bridging Issue #8 presets to Issue #11 server."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from server.protocol import (
    VALID_CROP_DETAIL_MODES,
    VALID_INTERIOR_ALPHA_MODES,
    VALID_SYNTHESIS_MODES,
    default_mock_capabilities,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PRESETS_PATH = REPO_ROOT / "experiments" / "presets" / "mvp_inference_presets.json"

_PRESETS_CACHE_LOCK = threading.Lock()
_PRESETS_CACHE: dict[tuple[str, int, int, bool, str | None], LoadedPresets] = {}
_MAX_PRESETS_CACHE_ENTRIES = 64


def clear_presets_cache() -> None:
    """Clear the in-memory `load_inference_presets` cache."""
    with _PRESETS_CACHE_LOCK:
        _PRESETS_CACHE.clear()


def _freeze_limits(limits: Mapping[str, Any]) -> Mapping[str, Mapping[str, float | int]]:
    return MappingProxyType(
        {str(k): MappingProxyType(dict(v)) for k, v in limits.items()}
    )


def _thaw_limits(limits: Mapping[str, Mapping[str, float | int]]) -> dict[str, dict[str, float | int]]:
    return {k: dict(v) for k, v in limits.items()}


@dataclass(frozen=True)
class ModePreset:
    name: str
    label: str
    scheduler: str
    lcm_lora_enabled: bool
    lcm_lora_repo: str | None
    lcm_lora_adapter_name: str
    lcm_lora_scale: float
    default_steps: int
    default_strength: float
    default_guidance_scale: float
    default_seed: int
    recommended_limits: Mapping[str, Mapping[str, float | int]]
    supports_negative_prompt: bool
    supports_reference_image: bool
    supports_region_mask: bool
    supports_material_masks: bool
    supports_controlnet: bool


@dataclass(frozen=True)
class ReferenceStylePreset:
    method: str  # "instantstyle" | "ip_adapter" | "disabled"
    ip_adapter_repo: str
    ip_adapter_subfolder: str
    ip_adapter_weight: str
    default_scale: float
    instantstyle_mode: str


@dataclass(frozen=True)
class LoadedPresets:
    preset_id: str
    verification_status: str
    source_path: str | None
    base_model_id: str
    base_variant: str | None
    base_dtype: str
    preview: ModePreset
    finish: ModePreset
    reference_style: ReferenceStylePreset
    switch_mechanism: str
    reloads_base_weights: bool
    reloads_lora_weights: bool
    unsupported_combinations: tuple[Mapping[str, str], ...]


def load_inference_presets(
    presets_path: str | Path | None = None,
    *,
    preview_no_cfg: bool = False,
    reference_image_mode: str | None = None,
) -> LoadedPresets:
    """Load Issue #8 MVP presets JSON with optional runtime overrides (cached by file mtime/size)."""
    path = Path(presets_path) if presets_path is not None else DEFAULT_PRESETS_PATH
    try:
        st = os.stat(path)
    except OSError as exc:
        raise FileNotFoundError(f"Inference presets file not found: {path}") from exc
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Inference presets file not found: {path}")

    cache_key = (
        os.path.abspath(os.fspath(path)),
        st.st_mtime_ns,
        st.st_size,
        bool(preview_no_cfg),
        reference_image_mode,
    )
    with _PRESETS_CACHE_LOCK:
        cached = _PRESETS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    raw = json.loads(path.read_text(encoding="utf-8"))

    base = raw.get("base_model", {})
    modes_raw = raw.get("modes", {})
    prev_raw = modes_raw.get("preview", {})
    fin_raw = modes_raw.get("finish", {})
    switch_raw = raw.get("switch_strategy", {})

    ref_primary = fin_raw.get("reference_style_default", {}).get("candidate_primary", {})
    resolved_ref_method = (
        reference_image_mode
        if reference_image_mode is not None
        else str(ref_primary.get("method", "instantstyle"))
    )
    if resolved_ref_method not in ("instantstyle", "ip_adapter", "disabled"):
        raise ValueError(
            f"Unsupported reference_image_mode '{resolved_ref_method}' "
            "(expected instantstyle, ip_adapter, or disabled)"
        )
    ref_enabled = resolved_ref_method != "disabled"

    # Preview defaults: optionally switch to fastest CFG-off variant (guidance_scale=1.0)
    prev_defaults = dict(prev_raw.get("defaults", {}))
    prev_supports_neg = bool(prev_raw.get("supports_negative_prompt", True))
    if preview_no_cfg:
        alt = prev_raw.get("alternative_no_cfg_fastest", {})
        prev_defaults["steps"] = int(alt.get("steps", 4))
        prev_defaults["strength"] = float(alt.get("strength", prev_defaults.get("strength", 0.55)))
        prev_defaults["guidance_scale"] = float(alt.get("guidance_scale", 1.0))
        prev_supports_neg = False
    elif float(prev_defaults.get("guidance_scale", 1.5)) <= 1.0:
        prev_supports_neg = False

    prev_lora = prev_raw.get("lcm_lora", {})
    preview_preset = ModePreset(
        name="preview",
        label=str(prev_raw.get("label", "SDXL + LCM-LoRA preview")),
        scheduler=str(prev_raw.get("scheduler", "lcm")),
        lcm_lora_enabled=bool(prev_lora.get("enabled", True)),
        lcm_lora_repo=prev_lora.get("repo", "latent-consistency/lcm-lora-sdxl"),
        lcm_lora_adapter_name=str(prev_lora.get("adapter_name", "lcm")),
        lcm_lora_scale=float(prev_lora.get("adapter_scale", 1.0)),
        default_steps=int(prev_defaults.get("steps", 8)),
        default_strength=float(prev_defaults.get("strength", 0.72)),
        default_guidance_scale=float(prev_defaults.get("guidance_scale", 1.5)),
        default_seed=int(prev_defaults.get("seed", 42)),
        recommended_limits=_freeze_limits(prev_raw.get("limits", {})),
        supports_negative_prompt=prev_supports_neg,
        supports_reference_image=bool(prev_raw.get("supports_reference_image", True)) and ref_enabled,
        supports_region_mask=bool(prev_raw.get("supports_region_mask", True)),
        supports_material_masks=bool(prev_raw.get("supports_material_masks", True)),
        supports_controlnet=bool(prev_raw.get("supports_controlnet", False)),
    )

    fin_defaults = fin_raw.get("defaults", {})
    fin_lora = fin_raw.get("lcm_lora", {})
    finish_preset = ModePreset(
        name="finish",
        label=str(fin_raw.get("label", "SDXL Standard finish")),
        scheduler=str(fin_raw.get("scheduler", "euler")),
        lcm_lora_enabled=bool(fin_lora.get("enabled", False)),
        lcm_lora_repo=fin_lora.get("repo"),
        lcm_lora_adapter_name=str(fin_lora.get("adapter_name", "lcm")),
        lcm_lora_scale=float(fin_lora.get("adapter_scale", 1.0)),
        default_steps=int(fin_defaults.get("steps", 28)),
        default_strength=float(fin_defaults.get("strength", 0.74)),
        default_guidance_scale=float(fin_defaults.get("guidance_scale", 7.5)),
        default_seed=int(fin_defaults.get("seed", 42)),
        recommended_limits=_freeze_limits(fin_raw.get("limits", {})),
        supports_negative_prompt=bool(fin_raw.get("supports_negative_prompt", True))
        and float(fin_defaults.get("guidance_scale", 7.5)) > 1.0,
        supports_reference_image=bool(fin_raw.get("supports_reference_image", True)) and ref_enabled,
        supports_region_mask=bool(fin_raw.get("supports_region_mask", True)),
        supports_material_masks=bool(fin_raw.get("supports_material_masks", True)),
        supports_controlnet=bool(fin_raw.get("supports_controlnet", True)),
    )

    ref_style = ReferenceStylePreset(
        method=resolved_ref_method,
        ip_adapter_repo=str(ref_primary.get("ip_adapter_repo", "h94/IP-Adapter")),
        ip_adapter_subfolder=str(ref_primary.get("ip_adapter_subfolder", "sdxl_models")),
        ip_adapter_weight=str(ref_primary.get("ip_adapter_weight", "ip-adapter_sdxl.bin")),
        default_scale=float(ref_primary.get("instantstyle_scale", 0.8)),
        instantstyle_mode=str(ref_primary.get("instantstyle_mode", "style_only")),
    )

    loaded = LoadedPresets(
        preset_id=str(raw.get("preset_id", "assetink-mvp-sdxl-preview-finish-v1")),
        verification_status=str(
            raw.get("verification_status", "provisional_cpu_dry_run_pending_a100_h100")
        ),
        source_path=str(path),
        base_model_id=str(base.get("model_id", "stabilityai/stable-diffusion-xl-base-1.0")),
        base_variant=base.get("variant", "fp16"),
        base_dtype=str(base.get("dtype", "bf16")),
        preview=preview_preset,
        finish=finish_preset,
        reference_style=ref_style,
        switch_mechanism=str(
            switch_raw.get("mechanism", "single_resident_unet_lora_toggle_and_scheduler_swap")
        ),
        reloads_base_weights=bool(switch_raw.get("reloads_base_weights", False)),
        reloads_lora_weights=bool(switch_raw.get("reloads_lora_weights", False)),
        unsupported_combinations=tuple(
            MappingProxyType(dict(item)) for item in raw.get("unsupported_combinations", [])
        ),
    )

    with _PRESETS_CACHE_LOCK:
        if len(_PRESETS_CACHE) >= _MAX_PRESETS_CACHE_ENTRIES:
            _PRESETS_CACHE.clear()
        _PRESETS_CACHE[cache_key] = loaded
    return loaded


def build_capabilities_from_presets(
    presets: LoadedPresets,
    *,
    server_kind: str = "gpu",
    mock_fault_injection: bool = False,
    silhouette_mode: str = "refine",
    interior_alpha_mode: str = "preserve",
    crop_detail_mode: str = "off",
    synthesis_mode: str = "standard",
    enable_stream_preview: bool = False,
) -> dict[str, Any]:
    """Build GET /capabilities dynamically reflecting Issue #8/#11/#70/#76/#77/#79/#86/#108 presets and toggles."""
    caps = default_mock_capabilities(
        server_kind=server_kind,
        mock_fault_injection=mock_fault_injection,
        preview_supports_negative_prompt=presets.preview.supports_negative_prompt,
        interior_alpha_mode=interior_alpha_mode,
        crop_detail_mode=crop_detail_mode,
        synthesis_mode=synthesis_mode,
        enable_stream_preview=enable_stream_preview,
    )
    ref_supported = presets.reference_style.method != "disabled"

    caps["preset_id"] = presets.preset_id
    caps["preset_verification_status"] = presets.verification_status
    caps["silhouette_mode"] = silhouette_mode
    caps["interior_alpha_mode"] = interior_alpha_mode
    caps["interior_alpha_modes"] = list(VALID_INTERIOR_ALPHA_MODES)
    caps["crop_detail_mode"] = crop_detail_mode
    caps["crop_detail_modes"] = list(VALID_CROP_DETAIL_MODES)
    caps["synthesis_mode"] = synthesis_mode
    caps["synthesis_modes"] = list(VALID_SYNTHESIS_MODES)
    caps["switch_strategy"] = {
        "mechanism": presets.switch_mechanism,
        "reloads_base_weights": presets.reloads_base_weights,
        "reloads_lora_weights": presets.reloads_lora_weights,
    }

    for mode_key, mp in (("preview", presets.preview), ("finish", presets.finish)):
        mode_entry = caps["modes"][mode_key]
        mode_entry["label"] = mp.label
        mode_entry["scheduler"] = mp.scheduler
        mode_entry["lcm_lora_enabled"] = mp.lcm_lora_enabled
        mode_entry["supports_negative_prompt"] = mp.supports_negative_prompt
        mode_entry["supports_reference_image"] = mp.supports_reference_image
        mode_entry["supports_per_material_reference"] = mp.supports_reference_image
        mode_entry["supports_region_mask"] = mp.supports_region_mask
        mode_entry["supports_material_masks"] = mp.supports_material_masks
        mode_entry["supports_controlnet"] = mp.supports_controlnet
        mode_entry["defaults"] = {
            "steps": mp.default_steps,
            "strength": mp.default_strength,
            "guidance_scale": mp.default_guidance_scale,
            "seed": mp.default_seed,
        }
        mode_entry["recommended_limits"] = _thaw_limits(mp.recommended_limits)

    if enable_stream_preview and "stream_preview" in caps["modes"]:
        sp_entry = caps["modes"]["stream_preview"]
        sp_entry["label"] = "SDXL + LCM-LoRA StreamDiffusion preview"
        sp_entry["scheduler"] = presets.preview.scheduler
        sp_entry["lcm_lora_enabled"] = presets.preview.lcm_lora_enabled
        sp_entry["supports_negative_prompt"] = presets.preview.supports_negative_prompt
        sp_entry["supports_multi_material"] = False
        sp_entry["supports_reference_image"] = False
        sp_entry["supports_per_material_reference"] = False
        sp_entry["supports_region_mask"] = False
        sp_entry["supports_material_masks"] = False
        sp_entry["supports_controlnet"] = False
        sp_entry["accepts_stream_tags"] = True
        sp_entry["similarity_skip_enabled"] = False
        sp_entry["fallback_mode"] = "preview"
        sp_entry["defaults"] = dict(caps["modes"]["preview"]["defaults"])
        sp_entry["limits"] = _thaw_limits(caps["modes"]["preview"]["limits"])
        sp_entry["recommended_limits"] = _thaw_limits(presets.preview.recommended_limits)

    caps["reference_image"]["supported"] = ref_supported
    caps["reference_image"]["per_material_supported"] = ref_supported
    caps["reference_image"]["method"] = presets.reference_style.method
    caps["reference_image"]["default_weight"] = presets.reference_style.default_scale

    caps["materials"]["supports_per_material_reference"] = ref_supported

    caps["features"]["reference_image"] = ref_supported
    caps["features"]["supports_reference_image"] = ref_supported
    caps["features"]["supports_per_material_reference"] = ref_supported
    caps["features"]["regional_materials"] = True
    caps["features"]["lasso_region_mask"] = True
    caps["features"]["single_unet_mode_switch"] = True
    caps["features"]["silhouette_refinement"] = silhouette_mode == "refine"
    caps["features"]["interior_alpha_translucency"] = True
    caps["features"]["crop_detail_refinement"] = True
    caps["features"]["layout_guided_synthesis"] = True
    caps["features"]["stream_diffusion"] = bool(enable_stream_preview)
    return caps
