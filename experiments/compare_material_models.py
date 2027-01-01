#!/usr/bin/env python3
"""Reproducible blinded model-comparison framework for AssetInk Issue #78 (parent #72).

Evaluates flat-fill-to-material-detail synthesis across candidate open-weight models
(current SDXL baseline, tuned SDXL, SDXL illustration derivatives, SD3.5, FLUX.1,
and FLUX.2) under controlled same-color contrast pairs:

1. Same-color contrast pairs (identical flat RGB input pixels):
   - Pink floral lace vs plain pink cloth (`#FFD4D4`)
   - Carved grained wood vs smooth brown resin (`#8B5A2B`)
   - Polished brushed silver metal vs flat matte gray plate (`#B0B8C1`)
   Generated as deterministic 512x512 RGBA fixtures in both single-material and
   adjacent 3-material layouts (plus incremental stroke-addition and lasso checks).
2. Three strictly separated prompt/conditioning tracks:
   - `jp_only` (primary baseline: Japanese material prompts only, no reference image)
   - `en_equivalent` (equivalent English material prompts, no reference image)
   - `with_reference` (Japanese prompts + shared reference image; skipped explicitly
     for candidates whose `supports_reference_image` is False)
3. Multi-seed variance (`seeds=[42, 101, 202]`), stroke-addition stability, blinded
   outputs (`blinded/candidate_A`, `candidate_B`, ... with separate `blind_key.json`),
   and separate cold-load vs first-inference vs warm-inference latency + peak VRAM.
4. Supports CPU `--dry-run` / `--backend stub` verification now (zero extra pip
   dependencies, `real_gpu_verified=false`) and NVIDIA A100/H100 `--backend diffusers
   --device cuda` execution later (`real_gpu_verified=true`).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from operator import sub
import os
from pathlib import Path
import re
import shlex
import sys
import time
from typing import Any, Protocol, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.hf_revision import is_commit_sha, resolve_hf_commit_hash
from experiments.png_utils import (
    RgbaImage,
    apply_alpha_to_rgb,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
    read_png_file,
    sha256_file,
    write_png_file,
)
from experiments.sdxl_baseline import (
    BaselineError,
    CudaOomError,
    EXIT_CUDA_OOM,
    EXIT_ENV_POLICY_ERROR,
    EXIT_INVALID_IMAGE,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_VALIDATION_ERROR,
    EnvironmentPolicyError,
    InferenceRuntimeError,
    InvalidImageError,
    VALID_DTYPES,
    ValidationError,
    _collect_environment_info,
    _query_nvidia_driver_version,
    bytes_to_mib,
    check_allowed_gpu_name,
    compute_percentile,
)

DEFAULT_SIZE = 512
DEFAULT_SEEDS: tuple[int, ...] = (42, 101, 202)
DEFAULT_BLIND_SEED = 7801
DEFAULT_TRACKS: tuple[str, ...] = ("jp_only", "en_equivalent", "with_reference")
DEFAULT_MODES: tuple[str, ...] = ("preview", "finish")
DEFAULT_LAYOUTS: tuple[str, ...] = ("single", "adjacent_3mat")
VALID_TRACKS = DEFAULT_TRACKS
VALID_MODES = DEFAULT_MODES
VALID_LAYOUTS = DEFAULT_LAYOUTS
VALID_BACKENDS = ("dry-run", "stub", "diffusers")

SDXL_VERIFIED_REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
DEFAULT_LCM_LORA_REPO = "latent-consistency/lcm-lora-sdxl"
DEFAULT_TINY_VAE_REPO = "madebyollin/taesdxl"
DEFAULT_IP_ADAPTER_REPO = "h94/IP-Adapter"
DEFAULT_IP_ADAPTER_SUBFOLDER = "sdxl_models"
DEFAULT_IP_ADAPTER_WEIGHT = "ip-adapter_sdxl.bin"

AUXILIARY_MODEL_REPOS: tuple[tuple[str, str], ...] = (
    ("lcm_lora", DEFAULT_LCM_LORA_REPO),
    ("taesdxl", DEFAULT_TINY_VAE_REPO),
    ("ip_adapter", DEFAULT_IP_ADAPTER_REPO),
)
_SNAPSHOT_SHA_PATH_RE = re.compile(r"(?:^|[\\/])snapshots[\\/]([0-9a-fA-F]{40})(?:[\\/]|$)")


def _empty_auxiliary_model_revisions() -> dict[str, dict[str, Any]]:
    return {
        role: {
            "repo_id": repo_id,
            "used": False,
            "model_revision": None,
        }
        for role, repo_id in AUXILIARY_MODEL_REPOS
    }


def _extract_sha_from_loaded_component(obj: Any) -> str | None:
    """Inspect a loaded Diffusers/Transformers subcomponent for an embedded commit SHA."""
    if obj is None:
        return None
    raw = getattr(obj, "_commit_hash", None)
    if is_commit_sha(raw):
        return raw.strip()
    cfg = getattr(obj, "config", None)
    if isinstance(cfg, dict):
        cfg_hash = cfg.get("_commit_hash")
        if is_commit_sha(cfg_hash):
            return cfg_hash.strip()
        name_or_path = cfg.get("_name_or_path")
    elif cfg is not None:
        cfg_hash = getattr(cfg, "_commit_hash", None)
        if is_commit_sha(cfg_hash):
            return cfg_hash.strip()
        name_or_path = getattr(cfg, "_name_or_path", None)
    else:
        name_or_path = None
    for candidate_path in (name_or_path, getattr(obj, "_name_or_path", None)):
        if isinstance(candidate_path, (str, os.PathLike)):
            match = _SNAPSHOT_SHA_PATH_RE.search(os.fspath(candidate_path))
            if match:
                return match.group(1)
    return None


def _resolve_loaded_repo_revision(
    repo_id: str,
    *,
    requested_revision: str | None = None,
    loaded_obj: Any = None,
    cache_dir: str | Path | None = None,
) -> str | None:
    """Resolve the exact HF commit SHA for a loaded Diffusers model/aux repo offline."""
    resolved = resolve_hf_commit_hash(
        repo_id,
        requested_revision=requested_revision,
        pipe=loaded_obj,
        cache_dir=cache_dir,
    )
    if is_commit_sha(resolved):
        return resolved

    # Inspect additional pipeline components (e.g. vae/scheduler/components) before fallback lookups
    if loaded_obj is not None:
        extra_components: list[Any] = []
        for attr in ("vae", "scheduler", "tokenizer", "tokenizer_2"):
            comp = getattr(loaded_obj, attr, None)
            if comp is not None:
                extra_components.append(comp)
        comp_map = getattr(loaded_obj, "components", None)
        if isinstance(comp_map, dict):
            extra_components.extend(v for v in comp_map.values() if v is not None)
        for comp in extra_components:
            comp_rev = _extract_sha_from_loaded_component(comp)
            if is_commit_sha(comp_rev):
                return comp_rev

    # If a non-SHA branch/tag (e.g. "main") came from pipe metadata, try resolving it from cache
    lookup_rev = resolved if (resolved and not is_commit_sha(resolved)) else requested_revision
    if resolved and not is_commit_sha(resolved):
        from_cache = resolve_hf_commit_hash(
            repo_id,
            requested_revision=lookup_rev,
            pipe=None,
            cache_dir=cache_dir,
        )
        if is_commit_sha(from_cache):
            return from_cache

    # Check alternate HF hub cache locations (huggingface_hub.constants.HF_HUB_CACHE, XDG_CACHE_HOME)
    if cache_dir is None:
        alt_dirs: list[Path] = []
        try:
            from huggingface_hub import constants as hf_constants  # type: ignore[import-not-found]

            hub_const = getattr(hf_constants, "HF_HUB_CACHE", None)
            if hub_const:
                alt_dirs.append(Path(hub_const))
        except Exception:
            pass
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        if xdg_cache:
            alt_dirs.append(Path(xdg_cache) / "huggingface" / "hub")
        for alt_dir in alt_dirs:
            alt_rev = resolve_hf_commit_hash(
                repo_id,
                requested_revision=lookup_rev,
                pipe=None,
                cache_dir=alt_dir,
            )
            if is_commit_sha(alt_rev):
                return alt_rev
            if resolved is None and alt_rev:
                resolved = alt_rev

    return resolved

REQUIRED_CANDIDATE_KEYS: tuple[str, ...] = (
    "candidate_id",
    "label",
    "model_id",
    "license",
    "min_vram_gb",
    "supports_material_masks",
    "supports_reference_image",
    "supports_region_mask",
    "supports_negative_prompt",
    "recommended_dtype",
    "notes",
)

# Structured candidate registry for Issue #78.
# Verified A100 facts come strictly from experiments/presets/mvp_inference_presets.json
# and Issues #7, #8, #47-#49. Unmeasured candidates are evaluated via this runner on A100/H100.
MODEL_CANDIDATES: tuple[dict[str, Any], ...] = (
    {
        "candidate_id": "sdxl_baseline",
        "label": "Current SDXL Baseline (MVP #8/#47-#49 defaults)",
        "category": "baseline",
        "pipeline_family": "sdxl",
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "model_revision": SDXL_VERIFIED_REVISION,
        "variant": "fp16",
        "license": "CreativeML Open RAIL++-M",
        "commercial_use": "permitted_with_rail_terms",
        "gated_access": False,
        "min_vram_gb": 10.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 6,
            "strength": 0.55,
            "guidance_scale": 1.5,
            "scheduler": "lcm",
            "use_lcm_lora": True,
            "use_tiny_vae": True,
        },
        "finish_defaults": {
            "steps": 25,
            "strength": 0.55,
            "guidance_scale": 7.5,
            "scheduler": "dpmpp_2m_karras",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "Current AssetInk MVP anchor (assetink-mvp-sdxl-preview-finish-v1). "
            "Verified on A100 40GB (1024x1024): 673.9 ms preview (TAESDXL + LCM-LoRA, "
            "7515 MiB peak) and 1715.8 ms finish (DPM++ 2M Karras 25 steps). "
            "Baseline reference for separating tuning gains from model-swap gains."
        ),
    },
    {
        "candidate_id": "sdxl_tuned",
        "label": "Tuned SDXL (Higher Detail Budget + Material Prompt Tuning)",
        "category": "tuned_sdxl",
        "pipeline_family": "sdxl",
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "model_revision": SDXL_VERIFIED_REVISION,
        "variant": "fp16",
        "license": "CreativeML Open RAIL++-M",
        "commercial_use": "permitted_with_rail_terms",
        "gated_access": False,
        "min_vram_gb": 10.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 8,
            "strength": 0.72,
            "guidance_scale": 1.8,
            "scheduler": "lcm",
            "use_lcm_lora": True,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 30,
            "strength": 0.75,
            "guidance_scale": 7.5,
            "scheduler": "dpmpp_2m_karras",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "Identical SDXL 1.0 base weights with higher effective denoising steps, "
            "stronger flat-fill transformation strength, full VAE in preview, and "
            "material-focused prompt adaptation. Isolates tuning gains from weight changes."
        ),
    },
    {
        "candidate_id": "animagine_xl_4",
        "label": "Animagine XL 4.0 (SDXL Illustration Derivative)",
        "category": "sdxl_derivative",
        "pipeline_family": "sdxl",
        "model_id": "cagliostrolab/animagine-xl-4.0",
        "model_revision": None,
        "variant": None,
        "license": "CreativeML Open RAIL++-M",
        "commercial_use": "permitted_with_rail_terms",
        "gated_access": False,
        "min_vram_gb": 10.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 8,
            "strength": 0.70,
            "guidance_scale": 1.8,
            "scheduler": "lcm",
            "use_lcm_lora": True,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.72,
            "guidance_scale": 6.0,
            "scheduler": "euler_a",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "SDXL-architecture anime/illustration derivative with strong fabric, lace, "
            "and ornamental detail priors. Drop-in compatible with SDXL Latent MultiDiffusion "
            "and InstantStyle; LCM-LoRA and raw Japanese CLIP handling require A100 check."
        ),
    },
    {
        "candidate_id": "illustrious_xl",
        "label": "Illustrious-XL (SDXL Illustration Derivative)",
        "category": "sdxl_derivative",
        "pipeline_family": "sdxl",
        "model_id": "OnomaAIResearch/Illustrious-xl-early-release-v0",
        "model_revision": None,
        "variant": None,
        "license": "Fair AI Public License 1.0-SD",
        "commercial_use": "permitted_with_faipl_terms",
        "gated_access": False,
        "min_vram_gb": 10.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 8,
            "strength": 0.70,
            "guidance_scale": 1.8,
            "scheduler": "lcm",
            "use_lcm_lora": True,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.72,
            "guidance_scale": 6.5,
            "scheduler": "dpmpp_2m_karras",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "SDXL-architecture illustration fine-tune known for crisp ornamental detail. "
            "Confirm exact checkpoint model card license before adoption (early-release-v0 "
            "uses FAIPL-1.0-SD; v2.0 uses CreativeML Open RAIL-M). Pending A100 verification."
        ),
    },
    {
        "candidate_id": "kohaku_xl_zeta",
        "label": "Kohaku-XL-Zeta (SDXL Illustration Derivative)",
        "category": "sdxl_derivative",
        "pipeline_family": "sdxl",
        "model_id": "KBlueLeaf/Kohaku-XL-Zeta",
        "model_revision": None,
        "variant": None,
        "license": "Fair AI Public License 1.0-SD",
        "commercial_use": "permitted_with_faipl_terms",
        "gated_access": False,
        "min_vram_gb": 10.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 8,
            "strength": 0.70,
            "guidance_scale": 1.8,
            "scheduler": "lcm",
            "use_lcm_lora": True,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.72,
            "guidance_scale": 6.5,
            "scheduler": "dpmpp_2m_karras",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "SDXL successor to Kohaku V2.1 documented in model.md. Drop-in SDXL UNet/VAE "
            "compatibility keeps Latent MultiDiffusion and InstantStyle wiring intact; "
            "flat-fill texture synthesis and LCM-LoRA behavior require A100 verification."
        ),
    },
    {
        "candidate_id": "sd35_medium",
        "label": "Stable Diffusion 3.5 Medium (MMDiT 2.5B + T5-XXL)",
        "category": "alternative_architecture",
        "pipeline_family": "sd3",
        "model_id": "stabilityai/stable-diffusion-3.5-medium",
        "model_revision": None,
        "license": "Stability AI Community License (free under $1M USD annual revenue)",
        "commercial_use": "conditional_under_1m_usd_revenue",
        "gated_access": True,
        "min_vram_gb": 14.0,
        "supports_material_masks": True,
        "supports_reference_image": False,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 12,
            "strength": 0.68,
            "guidance_scale": 4.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.72,
            "guidance_scale": 5.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "2.5B MMDiT with CLIP-L/G + T5-XXL text encoders. Material masks run via masked "
            "regional compositing until MMDiT Latent MultiDiffusion is built; no verified "
            "AssetInk reference-image adapter yet. Gated HF access required."
        ),
    },
    {
        "candidate_id": "sd35_large",
        "label": "Stable Diffusion 3.5 Large (MMDiT 8B + T5-XXL)",
        "category": "alternative_architecture",
        "pipeline_family": "sd3",
        "model_id": "stabilityai/stable-diffusion-3.5-large",
        "model_revision": None,
        "license": "Stability AI Community License (free under $1M USD annual revenue)",
        "commercial_use": "conditional_under_1m_usd_revenue",
        "gated_access": True,
        "min_vram_gb": 24.0,
        "supports_material_masks": True,
        "supports_reference_image": False,
        "supports_region_mask": True,
        "supports_negative_prompt": True,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 12,
            "strength": 0.68,
            "guidance_scale": 4.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.72,
            "guidance_scale": 5.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "8B MMDiT finish-focused candidate with T5-XXL prompt fidelity. Fits A100 40GB "
            "in bf16, but cold load and latency may limit auto-preview use. No verified "
            "AssetInk reference-image adapter yet; gated HF access required."
        ),
    },
    {
        "candidate_id": "flux1_schnell",
        "label": "FLUX.1 [schnell] (Rectified Flow DiT 12B, 4-Step Distilled)",
        "category": "alternative_architecture",
        "pipeline_family": "flux1",
        "model_id": "black-forest-labs/FLUX.1-schnell",
        "model_revision": None,
        "license": "Apache-2.0",
        "commercial_use": "permitted_apache_2_0",
        "gated_access": False,
        "min_vram_gb": 24.0,
        "supports_material_masks": True,
        "supports_reference_image": False,
        "supports_region_mask": True,
        "supports_negative_prompt": False,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 4,
            "strength": 0.70,
            "guidance_scale": 0.0,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 8,
            "strength": 0.75,
            "guidance_scale": 0.0,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "Permissive Apache-2.0 12B rectified-flow DiT distilled for 4-step generation. "
            "Timestep distillation disables standard CFG negative_prompt; material masks use "
            "masked regional compositing. Reference-image adapter not yet verified in AssetInk."
        ),
    },
    {
        "candidate_id": "flux1_dev",
        "label": "FLUX.1 [dev] (Rectified Flow DiT 12B, Non-Commercial)",
        "category": "alternative_architecture",
        "pipeline_family": "flux1",
        "model_id": "black-forest-labs/FLUX.1-dev",
        "model_revision": None,
        "license": "FLUX.1 [dev] Non-Commercial License",
        "commercial_use": "prohibited_without_paid_bfl_license",
        "gated_access": True,
        "min_vram_gb": 24.0,
        "supports_material_masks": True,
        "supports_reference_image": False,
        "supports_region_mask": True,
        "supports_negative_prompt": False,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 12,
            "strength": 0.70,
            "guidance_scale": 3.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.75,
            "guidance_scale": 3.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "High-fidelity 12B guidance-distilled DiT quality reference. Non-commercial "
            "license prohibits commercial deployment without a separate BFL license, and "
            "default guidance-distilled inference does not use standard CFG negative prompts."
        ),
    },
    {
        "candidate_id": "flux2_klein_4b",
        "label": "FLUX.2 [klein] 4B (Compact Multi-Reference DiT)",
        "category": "alternative_architecture",
        "pipeline_family": "flux2",
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "model_revision": None,
        "license": "Apache-2.0",
        "commercial_use": "permitted_apache_2_0",
        "gated_access": False,
        "min_vram_gb": 14.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": False,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 4,
            "strength": 0.70,
            "guidance_scale": 1.0,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 16,
            "strength": 0.75,
            "guidance_scale": 3.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "Compact 4B Apache-2.0 FLUX.2 variant supporting text+multi-reference image "
            "editing (model.md). Fits comfortably in A100 40GB; Diffusers FLUX.2 pipeline "
            "support and Japanese material synthesis quality require A100 verification."
        ),
    },
    {
        "candidate_id": "flux2_dev",
        "label": "FLUX.2 [dev] (32B Multi-Reference DiT, Non-Commercial)",
        "category": "alternative_architecture",
        "pipeline_family": "flux2",
        "model_id": "black-forest-labs/FLUX.2-dev",
        "model_revision": None,
        "license": "FLUX Non-Commercial License",
        "commercial_use": "prohibited_without_paid_bfl_license",
        "gated_access": True,
        "min_vram_gb": 64.0,
        "supports_material_masks": True,
        "supports_reference_image": True,
        "supports_region_mask": True,
        "supports_negative_prompt": False,
        "recommended_dtype": "bf16",
        "preview_defaults": {
            "steps": 12,
            "strength": 0.70,
            "guidance_scale": 3.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "finish_defaults": {
            "steps": 28,
            "strength": 0.75,
            "guidance_scale": 3.5,
            "scheduler": "flow_match_euler",
            "use_lcm_lora": False,
            "use_tiny_vae": False,
        },
        "notes": (
            "Flagship 32B open-weight FLUX.2 model with native multi-reference editing "
            "(model.md). Unquantized bf16 requires H100 80GB (exceeds A100 40GB without "
            "quantization/offload) and carries a non-commercial license."
        ),
    },
)

MODEL_CANDIDATES_BY_ID: dict[str, dict[str, Any]] = {
    entry["candidate_id"]: entry for entry in MODEL_CANDIDATES
}


def get_model_candidate(candidate_id: str) -> dict[str, Any]:
    """Return candidate metadata dict by `candidate_id`, raising ValidationError if unknown."""
    if candidate_id not in MODEL_CANDIDATES_BY_ID:
        valid = ", ".join(MODEL_CANDIDATES_BY_ID.keys())
        raise ValidationError(
            f"Unknown candidate_id '{candidate_id}'. Valid candidates: {valid}.",
            stage="validate_args",
            details={"candidate_id": candidate_id, "valid_candidates": list(MODEL_CANDIDATES_BY_ID)},
        )
    return MODEL_CANDIDATES_BY_ID[candidate_id]


@dataclass(frozen=True)
class ContrastPairSpec:
    """Exact same-color contrast pair specification from Issue #78."""

    pair_id: str
    material_slot: str  # "lace" | "wood" | "metal"
    hex_color: str
    rgb: tuple[int, int, int]
    detailed_id: str
    control_id: str
    detailed_prompt_jp: str
    control_prompt_jp: str
    detailed_prompt_en: str
    control_prompt_en: str


CONTRAST_PAIRS: tuple[ContrastPairSpec, ...] = (
    ContrastPairSpec(
        pair_id="lace_vs_plain_cloth",
        material_slot="lace",
        hex_color="#FFD4D4",
        rgb=(255, 212, 212),
        detailed_id="pink_floral_lace",
        control_id="plain_pink_cloth",
        detailed_prompt_jp="美しいふんわりしたレース。装飾感のある花柄がある。",
        control_prompt_jp="無地のピンクの布。模様や刺繍のない平らな生地。",
        detailed_prompt_en=(
            "delicate fluffy pink floral lace, ornate embroidered flower motifs, "
            "intricate woven openwork mesh, soft dimensional shading"
        ),
        control_prompt_en=(
            "plain solid pink cloth fabric, smooth unpatterned matte textile surface, "
            "no lace, no floral pattern, no embroidery"
        ),
    ),
    ContrastPairSpec(
        pair_id="wood_vs_brown_resin",
        material_slot="wood",
        hex_color="#8B5A2B",
        rgb=(139, 90, 43),
        detailed_id="carved_grained_wood",
        control_id="smooth_brown_resin",
        detailed_prompt_jp="彫刻と木目のある天然木。繊維の流れと自然な色むらがある。",
        control_prompt_jp="滑らかな茶色の樹脂。木目や彫刻のない均一でつるっとした表面。",
        detailed_prompt_en=(
            "carved grained natural wood, flowing timber grain fibers, "
            "subtle organic tonal variation, carved relief shading"
        ),
        control_prompt_en=(
            "smooth solid brown resin block, uniform featureless surface, "
            "no wood grain, no timber fibers, no carving"
        ),
    ),
    ContrastPairSpec(
        pair_id="metal_vs_matte_gray",
        material_slot="metal",
        hex_color="#B0B8C1",
        rgb=(176, 184, 193),
        detailed_id="brushed_silver_metal",
        control_id="flat_matte_gray_plate",
        detailed_prompt_jp="磨かれたヘアライン仕上げの銀色の金属。光沢と縁のハイライトがある。",
        control_prompt_jp="平らでマットな灰色の板。光沢や反射のない均一なつや消し面。",
        detailed_prompt_en=(
            "polished brushed silver metal plate, directional metallic sheen, "
            "specular reflection, crisp beveled edge highlights"
        ),
        control_prompt_en=(
            "flat matte gray plate, completely uniform non-reflective chalky board, "
            "no metallic sheen, no specular highlights"
        ),
    ),
)

CONTRAST_PAIRS_BY_SLOT: dict[str, ContrastPairSpec] = {
    pair.material_slot: pair for pair in CONTRAST_PAIRS
}


@dataclass(frozen=True)
class MaterialMaskRegion:
    """Single flat-fill material region with exact binary mask and bounding box."""

    slot: str
    hex_color: str
    rgb: tuple[int, int, int]
    bbox: tuple[int, int, int, int]  # (x0, y0, x1_exclusive, y1_exclusive)
    mask: bytes  # width * height bytes (0 or 255)
    pixel_count: int


@dataclass(frozen=True)
class FixtureCase:
    """Deterministic test case passed to every evaluated model candidate."""

    case_id: str
    layout: str  # "single" | "adjacent_3mat"
    role: str  # "detailed" | "control" | "lace_swap" | "stroke_added" | "lasso_check"
    pair_id: str | None
    image: RgbaImage
    regions: tuple[MaterialMaskRegion, ...]
    prompts_jp: dict[str, str]  # slot -> JP prompt
    prompts_en: dict[str, str]  # slot -> EN prompt
    region_mask: bytes | None = None  # optional lasso binary mask (0 or 255)
    touched_bbox: tuple[int, int, int, int] | None = None  # for stroke-addition stability


@dataclass(frozen=True)
class MaterialBenchmarkSuite:
    """Complete deterministic fixture bundle for Issue #78."""

    size: int
    cases: tuple[FixtureCase, ...]
    reference_image: RgbaImage
    reference_source: str
    invariants: dict[str, Any]

    def get_case(self, case_id: str) -> FixtureCase:
        for case in self.cases:
            if case.case_id == case_id:
                return case
        raise KeyError(f"Unknown fixture case '{case_id}'")


def _make_rect_mask(width: int, height: int, bbox: tuple[int, int, int, int]) -> bytes:
    x0, y0, x1, y1 = bbox
    out = bytearray(width * height)
    span = bytes([255]) * (x1 - x0)
    for y in range(y0, y1):
        row_start = y * width
        out[row_start + x0 : row_start + x1] = span
    return bytes(out)


def _make_flat_rect_rgba(
    width: int,
    height: int,
    rects: Sequence[tuple[tuple[int, int, int, int], tuple[int, int, int]]],
) -> RgbaImage:
    """Create straight-alpha RGBA image with exact flat RGB rectangles on transparent bg."""
    buf = bytearray(width * height * 4)
    stride = width * 4
    for (x0, y0, x1, y1), (r, g, b) in rects:
        row_px = bytes((r, g, b, 255)) * (x1 - x0)
        for y in range(y0, y1):
            start = y * stride + x0 * 4
            buf[start : start + len(row_px)] = row_px
    return RgbaImage(width=width, height=height, pixels=bytes(buf), source_color_type=6)


def generate_synthetic_reference_image(size: int = DEFAULT_SIZE) -> RgbaImage:
    """Deterministically generate a clean material-detail studio swatch reference PNG."""
    buf = bytearray(size * size * 4)
    tile = max(8, size // 16)
    half = max(4, tile // 2)
    for y in range(size):
        row_off = y * size * 4
        ty = y % tile
        dy = abs(ty - half)
        band = (y * 3) // size  # 0: warm carved wood, 1: cool brushed metal, 2: rosy lace
        for x in range(size):
            tx = x % tile
            dx = abs(tx - half)
            if band == 0:
                grain = int(18 * math.sin((x / max(1, size)) * math.pi * 10.0 + (y % 9) * 0.4))
                r, g, b = 152 + grain, 102 + (grain // 2), 54 + (grain // 3)
            elif band == 1:
                sheen = int(28 * math.cos(((x + y * 0.25) / max(1, size)) * math.pi * 6.0))
                r, g, b = 180 + sheen, 188 + sheen, 198 + sheen
            else:
                floral = 24 if (dx + dy) <= half // 2 else (-16 if (tx == 0 or ty == 0) else 6)
                r, g, b = 244 + floral, 206 + floral, 212 + floral
            p = row_off + x * 4
            buf[p] = max(0, min(255, r))
            buf[p + 1] = max(0, min(255, g))
            buf[p + 2] = max(0, min(255, b))
            buf[p + 3] = 255
    return RgbaImage(width=size, height=size, pixels=bytes(buf), source_color_type=6)


def build_material_benchmark_suite(
    *,
    size: int = DEFAULT_SIZE,
    layouts: Sequence[str] = DEFAULT_LAYOUTS,
    reference_image_path: Path | None = None,
) -> MaterialBenchmarkSuite:
    """Build deterministic same-color single & adjacent 3-material RGBA fixtures + masks."""
    if size < 48 or size % 8 != 0:
        raise ValidationError(
            f"Fixture size must be >= 48 and a multiple of 8, got {size}.",
            stage="build_fixtures",
            details={"size": size},
        )
    for layout in layouts:
        if layout not in VALID_LAYOUTS:
            raise ValidationError(
                f"Invalid layout '{layout}'. Valid layouts: {VALID_LAYOUTS}.",
                stage="build_fixtures",
            )

    margin = max(8, (size // 8) // 8 * 8)
    x0, y0 = margin, margin
    x1, y1 = size - margin, size - margin
    panel_w = x1 - x0
    band_w = panel_w // 3
    split_1 = x0 + band_w
    split_2 = split_1 + band_w
    # Ensure zero gap and full panel coverage inside [x0, x1)
    wood_bbox = (x0, y0, split_1, y1)
    metal_bbox = (split_1, y0, split_2, y1)
    lace_bbox = (split_2, y0, x1, y1)

    cases: list[FixtureCase] = []

    if "single" in layouts:
        single_bbox = (x0, y0, x1, y1)
        single_mask = _make_rect_mask(size, size, single_bbox)
        single_px = (x1 - x0) * (y1 - y0)
        for pair in CONTRAST_PAIRS:
            img = _make_flat_rect_rgba(size, size, [(single_bbox, pair.rgb)])
            region = MaterialMaskRegion(
                slot=pair.material_slot,
                hex_color=pair.hex_color,
                rgb=pair.rgb,
                bbox=single_bbox,
                mask=single_mask,
                pixel_count=single_px,
            )
            cases.append(
                FixtureCase(
                    case_id=f"single_{pair.material_slot}_detailed",
                    layout="single",
                    role="detailed",
                    pair_id=pair.pair_id,
                    image=img,
                    regions=(region,),
                    prompts_jp={pair.material_slot: pair.detailed_prompt_jp},
                    prompts_en={pair.material_slot: pair.detailed_prompt_en},
                )
            )
            cases.append(
                FixtureCase(
                    case_id=f"single_{pair.material_slot}_control",
                    layout="single",
                    role="control",
                    pair_id=pair.pair_id,
                    image=img,  # identical RGBA pixels as detailed case!
                    regions=(region,),
                    prompts_jp={pair.material_slot: pair.control_prompt_jp},
                    prompts_en={pair.material_slot: pair.control_prompt_en},
                )
            )

    if "adjacent_3mat" in layouts:
        wood_pair = CONTRAST_PAIRS_BY_SLOT["wood"]
        metal_pair = CONTRAST_PAIRS_BY_SLOT["metal"]
        lace_pair = CONTRAST_PAIRS_BY_SLOT["lace"]

        adj_img = _make_flat_rect_rgba(
            size,
            size,
            [
                (wood_bbox, wood_pair.rgb),
                (metal_bbox, metal_pair.rgb),
                (lace_bbox, lace_pair.rgb),
            ],
        )
        wood_reg = MaterialMaskRegion(
            slot="wood",
            hex_color=wood_pair.hex_color,
            rgb=wood_pair.rgb,
            bbox=wood_bbox,
            mask=_make_rect_mask(size, size, wood_bbox),
            pixel_count=(wood_bbox[2] - wood_bbox[0]) * (wood_bbox[3] - wood_bbox[1]),
        )
        metal_reg = MaterialMaskRegion(
            slot="metal",
            hex_color=metal_pair.hex_color,
            rgb=metal_pair.rgb,
            bbox=metal_bbox,
            mask=_make_rect_mask(size, size, metal_bbox),
            pixel_count=(metal_bbox[2] - metal_bbox[0]) * (metal_bbox[3] - metal_bbox[1]),
        )
        lace_reg = MaterialMaskRegion(
            slot="lace",
            hex_color=lace_pair.hex_color,
            rgb=lace_pair.rgb,
            bbox=lace_bbox,
            mask=_make_rect_mask(size, size, lace_bbox),
            pixel_count=(lace_bbox[2] - lace_bbox[0]) * (lace_bbox[3] - lace_bbox[1]),
        )
        adj_regions = (wood_reg, metal_reg, lace_reg)

        detailed_jp = {
            "wood": wood_pair.detailed_prompt_jp,
            "metal": metal_pair.detailed_prompt_jp,
            "lace": lace_pair.detailed_prompt_jp,
        }
        detailed_en = {
            "wood": wood_pair.detailed_prompt_en,
            "metal": metal_pair.detailed_prompt_en,
            "lace": lace_pair.detailed_prompt_en,
        }
        control_jp = {
            "wood": wood_pair.control_prompt_jp,
            "metal": metal_pair.control_prompt_jp,
            "lace": lace_pair.control_prompt_jp,
        }
        control_en = {
            "wood": wood_pair.control_prompt_en,
            "metal": metal_pair.control_prompt_en,
            "lace": lace_pair.control_prompt_en,
        }
        lace_swap_jp = {
            "wood": wood_pair.detailed_prompt_jp,
            "metal": metal_pair.detailed_prompt_jp,
            "lace": lace_pair.control_prompt_jp,
        }
        lace_swap_en = {
            "wood": wood_pair.detailed_prompt_en,
            "metal": metal_pair.detailed_prompt_en,
            "lace": lace_pair.control_prompt_en,
        }

        cases.append(
            FixtureCase(
                case_id="adjacent_3mat_detailed",
                layout="adjacent_3mat",
                role="detailed",
                pair_id="adjacent_all_3",
                image=adj_img,
                regions=adj_regions,
                prompts_jp=detailed_jp,
                prompts_en=detailed_en,
            )
        )
        cases.append(
            FixtureCase(
                case_id="adjacent_3mat_control",
                layout="adjacent_3mat",
                role="control",
                pair_id="adjacent_all_3",
                image=adj_img,  # identical RGBA pixels!
                regions=adj_regions,
                prompts_jp=control_jp,
                prompts_en=control_en,
            )
        )
        cases.append(
            FixtureCase(
                case_id="adjacent_3mat_lace_swap",
                layout="adjacent_3mat",
                role="lace_swap",
                pair_id="lace_vs_plain_cloth",
                image=adj_img,  # identical RGBA pixels; ONLY pink band prompt swaps!
                regions=adj_regions,
                prompts_jp=lace_swap_jp,
                prompts_en=lace_swap_en,
            )
        )

        # Stroke-addition stability case: add a small incremental stroke strictly inside wood band
        sw_pad_x = max(2, (wood_bbox[2] - wood_bbox[0]) // 5)
        sw_x0 = wood_bbox[0] + sw_pad_x
        sw_x1 = max(sw_x0 + 2, wood_bbox[2] - sw_pad_x)
        sw_cy = (y0 + y1) // 2
        sw_half_h = max(2, (y1 - y0) // 24)
        stroke_bbox = (sw_x0, sw_cy - sw_half_h, sw_x1, sw_cy + sw_half_h)
        stroke_buf = bytearray(adj_img.pixels)
        stroke_rgb = (92, 56, 24)  # dark wood carving accent stroke strictly inside wood mask
        stroke_row = bytes((*stroke_rgb, 255)) * (stroke_bbox[2] - stroke_bbox[0])
        stride = size * 4
        for y in range(stroke_bbox[1], stroke_bbox[3]):
            pos = y * stride + stroke_bbox[0] * 4
            stroke_buf[pos : pos + len(stroke_row)] = stroke_row
        stroke_img = RgbaImage(
            width=size,
            height=size,
            pixels=bytes(stroke_buf),
            source_color_type=6,
        )
        cases.append(
            FixtureCase(
                case_id="adjacent_3mat_stroke_added",
                layout="adjacent_3mat",
                role="stroke_added",
                pair_id="stroke_stability",
                image=stroke_img,
                regions=adj_regions,
                prompts_jp=detailed_jp,
                prompts_en=detailed_en,
                touched_bbox=stroke_bbox,
            )
        )

        # Lasso-mask invariance check: restrict stylization strictly to the pink lace band
        cases.append(
            FixtureCase(
                case_id="adjacent_3mat_lasso_lace",
                layout="adjacent_3mat",
                role="lasso_check",
                pair_id="lasso_invariance",
                image=adj_img,
                regions=adj_regions,
                prompts_jp=detailed_jp,
                prompts_en=detailed_en,
                region_mask=lace_reg.mask,
            )
        )

    if reference_image_path is not None:
        try:
            ref_img = read_png_file(reference_image_path)
        except Exception as exc:
            raise InvalidImageError(
                f"Failed to read reference image '{reference_image_path}': {exc}",
                stage="load_reference_image",
                details={"path": str(reference_image_path)},
            ) from exc
        ref_source = str(reference_image_path)
    else:
        ref_img = generate_synthetic_reference_image(size=size)
        ref_source = "synthetic_deterministic_material_swatch"

    invariants = {
        "size": size,
        "layouts": list(layouts),
        "target_hex_colors": {p.material_slot: p.hex_color for p in CONTRAST_PAIRS},
        "contrast_pair_rgb_identical": True,
        "adjacent_3mat_masks_disjoint": "adjacent_3mat" in layouts,
        "adjacent_3mat_seam_x": [split_1, split_2] if "adjacent_3mat" in layouts else [],
        "case_count": len(cases),
    }
    return MaterialBenchmarkSuite(
        size=size,
        cases=tuple(cases),
        reference_image=ref_img,
        reference_source=ref_source,
        invariants=invariants,
    )


def _index_to_blind_label(index: int) -> str:
    """Convert 0 -> 'candidate_A', 25 -> 'candidate_Z', 26 -> 'candidate_AA'."""
    letters: list[str] = []
    n = index
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = (n // 26) - 1
        if n < 0:
            break
    return "candidate_" + "".join(reversed(letters))


def build_blind_key(
    candidate_ids: Sequence[str],
    *,
    blind_seed: int = DEFAULT_BLIND_SEED,
) -> dict[str, Any]:
    """Deterministically permute candidates into blinded IDs (`candidate_A`, ...).

    Order-invariant with respect to the input list order: sorting by
    `sha256(f"{blind_seed}:{candidate_id}")` guarantees the same set of candidates
    and `blind_seed` always yield the exact same blinded assignment across runs
    and Python versions.
    """
    unique_ids = sorted(set(candidate_ids))
    if not unique_ids:
        raise ValidationError(
            "At least one candidate_id is required to build a blinded key.",
            stage="build_blind_key",
        )
    for cid in unique_ids:
        get_model_candidate(cid)

    permuted = sorted(
        unique_ids,
        key=lambda cid: hashlib.sha256(f"{blind_seed}:{cid}".encode("utf-8")).hexdigest(),
    )
    blind_to_candidate: dict[str, dict[str, Any]] = {}
    candidate_to_blind: dict[str, str] = {}
    for idx, cid in enumerate(permuted):
        blind_id = _index_to_blind_label(idx)
        spec = get_model_candidate(cid)
        blind_to_candidate[blind_id] = {
            "candidate_id": cid,
            "label": spec["label"],
            "model_id": spec["model_id"],
            "model_revision": spec.get("model_revision"),
            "category": spec["category"],
            "license": spec["license"],
        }
        candidate_to_blind[cid] = blind_id

    return {
        "schema_version": "1.0",
        "issue": "#78",
        "parent_issue": "#72",
        "blind_seed": int(blind_seed),
        "blind_ids": list(blind_to_candidate.keys()),
        "blind_to_candidate": blind_to_candidate,
        "candidate_to_blind": candidate_to_blind,
        "evaluator_notice": (
            "Score outputs under blinded/ using blind_rubric.json BEFORE opening this "
            "unblinding key so model names do not bias visual evaluation."
        ),
    }


def build_blind_rubric(
    blind_ids: Sequence[str],
    *,
    tracks: Sequence[str],
    modes: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Create evaluator-facing rubric JSON containing ONLY blinded IDs (no model names)."""
    criteria = [
        {
            "id": "pattern_distinguishability",
            "label": "Same-color pattern & texture distinguishability (1-5)",
            "description": (
                "Can an evaluator clearly tell floral lace vs plain pink cloth (#FFD4D4), "
                "carved grained wood vs smooth brown resin (#8B5A2B), and brushed silver "
                "metal vs flat matte gray plate (#B0B8C1)?"
            ),
        },
        {
            "id": "cross_material_isolation",
            "label": "Cross-material bleed resistance (1-5)",
            "description": (
                "In the adjacent 3-material layout, do floral motifs or metallic sheen "
                "stay strictly inside their assigned material bands without leaking?"
            ),
        },
        {
            "id": "composition_and_base_color",
            "label": "Composition & base-color preservation (1-5)",
            "description": (
                "Are the band silhouette, seam positions, and user-chosen base hues "
                "(#FFD4D4, #8B5A2B, #B0B8C1) preserved without unwanted shifts?"
            ),
        },
        {
            "id": "stroke_addition_stability",
            "label": "Incremental stroke-addition stability (1-5)",
            "description": (
                "When a small stroke is added inside the wood band, do untouched metal "
                "and lace patterns stay visually consistent while the stroke is reflected?"
            ),
        },
    ]
    entries: list[dict[str, Any]] = []
    for bid in blind_ids:
        entries.append(
            {
                "blind_id": bid,
                "tracks": {
                    track: {
                        mode: {
                            "scores": {c["id"]: None for c in criteria},
                            "failure_notes": "",
                        }
                        for mode in modes
                    }
                    for track in tracks
                },
            }
        )
    return {
        "schema_version": "1.0",
        "issue": "#78",
        "blinded": True,
        "tracks": list(tracks),
        "modes": list(modes),
        "seeds": list(seeds),
        "criteria": criteria,
        "candidates": entries,
    }


# ---------------------------------------------------------------------------
# Fast exact stdlib pixel metrics & strict RGBA invariant verification
# ---------------------------------------------------------------------------


def _extract_bbox_rgb(image: RgbaImage, bbox: tuple[int, int, int, int]) -> bytes:
    """Extract contiguous RGB bytes inside `bbox = (x0, y0, x1, y1)`."""
    x0, y0, x1, y1 = bbox
    row_w = x1 - x0
    stride = image.width * 4
    src = memoryview(image.pixels)
    out = bytearray(row_w * (y1 - y0) * 3)
    dst_stride = row_w * 3
    for idx, y in enumerate(range(y0, y1)):
        row_rgba = bytes(src[y * stride + x0 * 4 : y * stride + x1 * 4])
        dst_off = idx * dst_stride
        out[dst_off : dst_off + dst_stride : 3] = row_rgba[0::4]
        out[dst_off + 1 : dst_off + dst_stride : 3] = row_rgba[1::4]
        out[dst_off + 2 : dst_off + dst_stride : 3] = row_rgba[2::4]
    return bytes(out)


def _is_full_bbox_mask(region: MaterialMaskRegion, width: int) -> bool:
    x0, y0, x1, y1 = region.bbox
    return region.pixel_count == (x1 - x0) * (y1 - y0) and region.pixel_count > 0


def compute_region_l1_rgb(
    img_a: RgbaImage,
    img_b: RgbaImage,
    region: MaterialMaskRegion,
    *,
    erode_x: int = 0,
) -> float:
    """Compute exact mean per-channel L1 RGB difference inside `region` (0..255)."""
    x0, y0, x1, y1 = region.bbox
    if erode_x > 0 and (x1 - x0) > 2 * erode_x:
        x0 += erode_x
        x1 -= erode_x
    if _is_full_bbox_mask(region, img_a.width):
        buf_a = _extract_bbox_rgb(img_a, (x0, y0, x1, y1))
        buf_b = _extract_bbox_rgb(img_b, (x0, y0, x1, y1))
        if not buf_a:
            return 0.0
        total = sum(map(abs, map(sub, buf_a, buf_b)))
        return round(total / float(len(buf_a)), 4)

    mask = region.mask
    pa = img_a.pixels
    pb = img_b.pixels
    width = img_a.width
    total = 0
    count = 0
    for y in range(y0, y1):
        m_row = y * width
        p_row = m_row * 4
        for x in range(x0, x1):
            if mask[m_row + x] > 0:
                p = p_row + x * 4
                total += abs(pa[p] - pb[p]) + abs(pa[p + 1] - pb[p + 1]) + abs(pa[p + 2] - pb[p + 2])
                count += 3
    return round(total / float(count), 4) if count else 0.0


def compute_bbox_l1_rgb(
    img_a: RgbaImage,
    img_b: RgbaImage,
    bbox: tuple[int, int, int, int],
) -> float:
    """Compute exact mean per-channel L1 RGB difference inside rectangular `bbox`."""
    buf_a = _extract_bbox_rgb(img_a, bbox)
    buf_b = _extract_bbox_rgb(img_b, bbox)
    if not buf_a:
        return 0.0
    total = sum(map(abs, map(sub, buf_a, buf_b)))
    return round(total / float(len(buf_a)), 4)


def compute_region_detail_energy(image: RgbaImage, region: MaterialMaskRegion) -> float:
    """Compute mean local horizontal+vertical RGB gradient magnitude inside `region`.

    Higher values indicate richer synthesized internal texture/pattern energy compared
    to a uniform flat fill (whose detail energy is strictly 0.0).
    """
    x0, y0, x1, y1 = region.bbox
    w = x1 - x0
    h = y1 - y0
    if w < 2 or h < 2:
        return 0.0
    rgb = _extract_bbox_rgb(image, (x0, y0, x1, y1))
    stride = w * 3
    # Horizontal gradient across adjacent pixels in every row
    h_left = bytearray()
    h_right = bytearray()
    mv = memoryview(rgb)
    for r in range(h):
        off = r * stride
        h_left.extend(mv[off : off + stride - 3])
        h_right.extend(mv[off + 3 : off + stride])
    h_sum = sum(map(abs, map(sub, h_left, h_right)))
    # Vertical gradient between consecutive rows
    v_sum = sum(map(abs, map(sub, mv[:-stride], mv[stride:])))
    denom = float(len(h_left) + (len(rgb) - stride))
    return round((h_sum + v_sum) / denom, 4) if denom > 0 else 0.0


def compute_region_base_color_drift(image: RgbaImage, region: MaterialMaskRegion) -> float:
    """Compute mean RGB L1 distance between output region's mean color and target flat RGB."""
    rgb = _extract_bbox_rgb(image, region.bbox)
    n_px = len(rgb) // 3
    if n_px == 0:
        return 0.0
    mean_r = sum(rgb[0::3]) / float(n_px)
    mean_g = sum(rgb[1::3]) / float(n_px)
    mean_b = sum(rgb[2::3]) / float(n_px)
    tr, tg, tb = region.rgb
    return round((abs(mean_r - tr) + abs(mean_g - tg) + abs(mean_b - tb)) / 3.0, 4)


_NONZERO_TO_FF = b"\x00" + b"\xff" * 255
_INV_FF_LUT = bytes(255 - i for i in range(256))


def _fast_rgba_to_rgb_white(image: RgbaImage) -> bytes:
    """Fast C-level straight-alpha RGBA -> RGB over white (255, 255, 255).

    Uses big-int bitwise compositing when alpha is binary (0 or 255, true for all
    flat-fill fixtures) and falls back to exact per-pixel alpha blending otherwise.
    """
    px = image.pixels
    n = image.width * image.height
    alpha = px[3::4]
    # Check if every alpha byte is strictly 0 or 255 (O(n) in C)
    if len(alpha.translate(None, b"\x00\xff")) == 0:
        rgb = bytearray(n * 3)
        rgb[0::3] = px[0::4]
        rgb[1::3] = px[1::4]
        rgb[2::3] = px[2::4]
        if b"\x00" not in alpha:
            return bytes(rgb)
        # Where alpha == 0, set RGB to (255, 255, 255) via C big-int OR
        bg_ff = alpha.translate(_INV_FF_LUT)  # 0xFF where alpha==0, 0x00 where alpha==255
        bg_rgb = bytearray(n * 3)
        bg_rgb[0::3] = bg_ff
        bg_rgb[1::3] = bg_ff
        bg_rgb[2::3] = bg_ff
        merged_int = int.from_bytes(rgb, "big") | int.from_bytes(bg_rgb, "big")
        return merged_int.to_bytes(n * 3, "big")
    return composite_rgba_over_rgb(image, (255, 255, 255))


def verify_output_invariants(
    src: RgbaImage,
    out: RgbaImage,
    *,
    region_mask: bytes | None = None,
) -> dict[str, int]:
    """Strictly verify transparent background, alpha, and outside-lasso pixel invariants."""
    if (src.width, src.height) != (out.width, out.height):
        raise InferenceRuntimeError(
            f"Output dimensions {out.width}x{out.height} do not match input {src.width}x{src.height}.",
            stage="verify_invariants",
        )
    sp = src.pixels
    op = out.pixels
    n = src.width * src.height
    src_a = sp[3::4]
    out_a = op[3::4]

    alpha_mismatch = 0 if src_a == out_a else sum(1 for a, b in zip(src_a, out_a) if a != b)

    # Transparent background pixels (src A == 0) must be strictly (0, 0, 0, 0)
    bg_changed = 0
    if sp != op and b"\x00" in src_a:
        bg_ff = src_a.translate(_NONZERO_TO_FF).translate(_INV_FF_LUT)
        bg_mask = bytearray(n * 4)
        bg_mask[0::4] = bg_ff
        bg_mask[1::4] = bg_ff
        bg_mask[2::4] = bg_ff
        bg_mask[3::4] = bg_ff
        if (int.from_bytes(op, "big") & int.from_bytes(bg_mask, "big")) != 0:
            for idx, a in enumerate(src_a):
                if a == 0:
                    p = idx * 4
                    if op[p] or op[p + 1] or op[p + 2] or op[p + 3]:
                        bg_changed += 1

    outside_lasso_changed = 0
    if region_mask is not None and sp != op:
        out_ff = region_mask.translate(_NONZERO_TO_FF).translate(_INV_FF_LUT)
        out_mask = bytearray(n * 4)
        out_mask[0::4] = out_ff
        out_mask[1::4] = out_ff
        out_mask[2::4] = out_ff
        out_mask[3::4] = out_ff
        if ((int.from_bytes(sp, "big") ^ int.from_bytes(op, "big")) & int.from_bytes(out_mask, "big")) != 0:
            for idx, m in enumerate(region_mask):
                if m == 0:
                    p = idx * 4
                    if sp[p : p + 4] != op[p : p + 4]:
                        outside_lasso_changed += 1

    return {
        "transparent_bg_changed_pixels": bg_changed,
        "alpha_mismatch_pixels": alpha_mismatch,
        "outside_lasso_changed_pixels": outside_lasso_changed,
    }


def apply_strict_rgba_and_lasso(
    src: RgbaImage,
    generated_rgb: bytes,
    *,
    region_mask: bytes | None = None,
) -> RgbaImage:
    """Attach straight alpha from `src`, zero transparent pixels, and lock outside-lasso pixels."""
    n = src.width * src.height
    if len(generated_rgb) != n * 3:
        raise InferenceRuntimeError(
            f"Generated RGB buffer length mismatch: expected {n * 3}, got {len(generated_rgb)}.",
            stage="apply_rgba",
        )
    sp = src.pixels
    src_a = sp[3::4]

    rgba = bytearray(n * 4)
    rgba[0::4] = generated_rgb[0::3]
    rgba[1::4] = generated_rgb[1::3]
    rgba[2::4] = generated_rgb[2::3]
    rgba[3::4] = src_a

    # Zero RGB bytes wherever straight alpha == 0 -> exact (0, 0, 0, 0)
    if b"\x00" in src_a:
        nz_ff = src_a.translate(_NONZERO_TO_FF)
        alpha_mask = bytearray(n * 4)
        alpha_mask[0::4] = nz_ff
        alpha_mask[1::4] = nz_ff
        alpha_mask[2::4] = nz_ff
        alpha_mask[3::4] = nz_ff
        rgba_int = int.from_bytes(rgba, "big") & int.from_bytes(alpha_mask, "big")
    else:
        rgba_int = int.from_bytes(rgba, "big")

    if region_mask is not None:
        in_ff = region_mask.translate(_NONZERO_TO_FF)
        out_ff = in_ff.translate(_INV_FF_LUT)
        in_mask = bytearray(n * 4)
        in_mask[0::4] = in_ff
        in_mask[1::4] = in_ff
        in_mask[2::4] = in_ff
        in_mask[3::4] = in_ff
        out_mask = bytearray(n * 4)
        out_mask[0::4] = out_ff
        out_mask[1::4] = out_ff
        out_mask[2::4] = out_ff
        out_mask[3::4] = out_ff
        rgba_int = (rgba_int & int.from_bytes(in_mask, "big")) | (
            int.from_bytes(sp, "big") & int.from_bytes(out_mask, "big")
        )

    return RgbaImage(
        width=src.width,
        height=src.height,
        pixels=rgba_int.to_bytes(n * 4, "big"),
        source_color_type=6,
    )


# ---------------------------------------------------------------------------
# Backends: DryRun / Stub (CPU, zero extra deps) and Diffusers (A100/H100 GPU)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateLoadInfo:
    execution_mode: str  # "dry_run" | "stub" | "gpu_diffusers"
    real_gpu_verified: bool
    disclaimer: str | None
    pipeline_class: str
    resolved_revision: str | None
    cold_model_load_ms: float
    gpu: dict[str, Any]


@dataclass(frozen=True)
class GenerationCallResult:
    image: RgbaImage
    gpu_ms: float
    wall_ms: float
    peak_vram_allocated_mib: float | None
    peak_vram_reserved_mib: float | None
    timing_method: str
    effective_steps: int


class MaterialModelBackend(Protocol):
    """Protocol implemented by CPU dry-run/stub and CUDA Diffusers backends."""

    def load_candidate(self, candidate: dict[str, Any]) -> CandidateLoadInfo: ...

    def generate_case(
        self,
        candidate: dict[str, Any],
        case: FixtureCase,
        *,
        track: str,
        mode: str,
        seed: int,
        reference_image: RgbaImage | None,
    ) -> GenerationCallResult: ...

    def unload_candidate(self) -> None: ...


def _is_control_prompt(prompt: str) -> bool:
    lower = prompt.lower()
    return (
        "plain solid" in lower
        or "smooth solid" in lower
        or "flat matte" in lower
        or "無地" in prompt
        or "滑らかな茶色の樹脂" in prompt
        or "平らでマット" in prompt
    )


def _candidate_synthetic_profile(candidate: dict[str, Any], track: str, mode: str) -> tuple[float, float]:
    """Deterministic synthetic amplitude & bleed factors ONLY for non-GPU dry-run/stub verification."""
    cat = candidate["category"]
    base_amp = {
        "baseline": 0.42,
        "tuned_sdxl": 0.68,
        "sdxl_derivative": 0.74,
        "alternative_architecture": 0.80,
    }.get(cat, 0.55)
    track_mult = {"jp_only": 0.88, "en_equivalent": 1.00, "with_reference": 1.06}[track]
    if candidate["candidate_id"] == "sdxl_baseline" and track == "jp_only":
        track_mult = 0.62
    mode_mult = 0.78 if mode == "preview" else 1.0
    # Slight deterministic per-candidate signature derived from candidate_id hash
    cid_byte = hashlib.sha256(candidate["candidate_id"].encode("utf-8")).digest()[0]
    jitter = ((cid_byte / 255.0) - 0.5) * 0.08
    amp = max(0.15, min(1.0, (base_amp + jitter) * track_mult * mode_mult))
    bleed = 0.0 if candidate["pipeline_family"] == "sdxl" else 0.02
    return amp, bleed


def _render_synthetic_region_tile(
    *,
    slot: str,
    base_rgb: tuple[int, int, int],
    prompt: str,
    candidate_id: str,
    track: str,
    mode: str,
    seed: int,
    amplitude: float,
    ref_tint: tuple[int, int, int] | None,
) -> tuple[bytes, int]:
    """Precompute a 16x16 deterministic texture tile (RGB bytes) for fast C-level stamping."""
    tile_sz = 16
    digest = hashlib.sha256(
        f"{candidate_id}|{track}|{mode}|{slot}|{prompt}|{seed}".encode("utf-8")
    ).digest()
    control = _is_control_prompt(prompt)
    br, bg, bb = base_rgb
    phase_x = digest[0] % tile_sz
    phase_y = digest[1] % tile_sz
    seed_shift = [((digest[2 + c] / 255.0) - 0.5) * (6.0 if control else 10.0) for c in range(3)]
    ref_blend = 0.10 if ref_tint is not None else 0.0

    tile = bytearray(tile_sz * tile_sz * 3)
    for ty in range(tile_sz):
        sy = (ty + phase_y) % tile_sz
        for tx in range(tile_sz):
            sx = (tx + phase_x) % tile_sz
            if control:
                # Flat control: very subtle smooth shading only
                wave = math.sin((sx + sy) * math.pi / 16.0) * 3.0 * amplitude
            elif slot == "lace":
                # Floral embroidered motif + fine openwork grid
                dx = abs(sx - 8)
                dy = abs(sy - 8)
                petal = 1.0 if (dx + dy <= 4 or (dx <= 2 and dy <= 2)) else 0.0
                mesh = -0.65 if (sx % 4 == 0 or sy % 4 == 0) else 0.25
                wave = (petal * 26.0 + mesh * 18.0) * amplitude
            elif slot == "wood":
                # Directional carved wood grain fibers
                grain = math.sin((sx * 0.9) + math.sin(sy * 0.5) * 1.4)
                ridge = 1.0 if (sx % 5 == 0) else -0.2
                wave = (grain * 24.0 + ridge * 14.0) * amplitude
            else:
                # Brushed directional silver metal sheen + crisp bevel edge
                sheen = math.cos((sx * 0.45 + sy * 0.15) * math.pi / 2.0)
                brush = 0.6 if (sy % 2 == 0) else -0.6
                wave = (sheen * 26.0 + brush * 12.0) * amplitude

            off = (ty * tile_sz + tx) * 3
            for c, base_val in enumerate((br, bg, bb)):
                val = base_val + wave + seed_shift[c]
                if ref_tint is not None:
                    val = val * (1.0 - ref_blend) + ref_tint[c] * ref_blend
                tile[off + c] = 0 if val < 0 else (255 if val > 255 else int(round(val)))
    return bytes(tile), tile_sz


def _average_rgba_rgb(img: RgbaImage) -> tuple[int, int, int]:
    px = img.pixels
    step = max(1, (img.width * img.height) // 512)
    rs = gs = bs = cnt = 0
    for i in range(0, img.width * img.height, step):
        p = i * 4
        if px[p + 3] > 0:
            rs += px[p]
            gs += px[p + 1]
            bs += px[p + 2]
            cnt += 1
    return (rs // cnt, gs // cnt, bs // cnt) if cnt else (128, 128, 128)


class CpuSyntheticModelBackend:
    """Fast deterministic zero-dependency CPU backend for `--dry-run` and `--backend stub`."""

    def __init__(self, *, mode_name: str = "dry_run") -> None:
        if mode_name not in ("dry_run", "stub"):
            raise ValueError(f"Expected mode_name 'dry_run' or 'stub', got {mode_name!r}")
        self._mode_name = mode_name

    def load_candidate(self, candidate: dict[str, Any]) -> CandidateLoadInfo:
        t0 = time.perf_counter()
        # Deterministic lightweight setup (no weights loaded)
        _ = hashlib.sha256(candidate["model_id"].encode("utf-8")).digest()
        load_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        mode_tag = "DryRun" if self._mode_name == "dry_run" else "Stub"
        return CandidateLoadInfo(
            execution_mode=self._mode_name,
            real_gpu_verified=False,
            disclaimer=(
                f"CPU {self._mode_name} execution ONLY — synthetic deterministic pixel "
                "stylizer for CLI, fixture, blinding, and manifest verification. "
                "NOT real GPU model quality, latency, or VRAM measurements."
            ),
            pipeline_class=f"Cpu{mode_tag}MaterialModelPipeline({candidate['pipeline_family']})",
            resolved_revision=None,
            cold_model_load_ms=load_ms,
            gpu={
                "available": False,
                "device_name": f"CPU ({self._mode_name} - not real GPU)",
                "policy_matched": None,
                "driver_version": None,
            },
        )

    def generate_case(
        self,
        candidate: dict[str, Any],
        case: FixtureCase,
        *,
        track: str,
        mode: str,
        seed: int,
        reference_image: RgbaImage | None,
    ) -> GenerationCallResult:
        t0 = time.perf_counter()
        defaults = candidate["preview_defaults"] if mode == "preview" else candidate["finish_defaults"]
        eff_steps = max(1, int(defaults["steps"] * defaults["strength"]))

        rgb_in = _fast_rgba_to_rgb_white(case.image)
        out_rgb = bytearray(rgb_in)
        width = case.image.width
        stride = width * 3
        amp, _ = _candidate_synthetic_profile(candidate, track, mode)
        ref_tint = _average_rgba_rgb(reference_image) if reference_image is not None else None
        prompts = case.prompts_en if track == "en_equivalent" else case.prompts_jp

        for region in case.regions:
            prompt = prompts[region.slot]
            tile, tsz = _render_synthetic_region_tile(
                slot=region.slot,
                base_rgb=region.rgb,
                prompt=prompt,
                candidate_id=candidate["candidate_id"],
                track=track,
                mode=mode,
                seed=seed,
                amplitude=amp,
                ref_tint=ref_tint,
            )
            x0, y0, x1, y1 = region.bbox
            rw = x1 - x0
            reps = (rw // tsz) + 2
            tile_rows = [
                (tile[ty * tsz * 3 : (ty + 1) * tsz * 3] * reps)[: rw * 3]
                for ty in range(tsz)
            ]
            for y in range(y0, y1):
                dst_start = y * stride + x0 * 3
                out_rgb[dst_start : dst_start + rw * 3] = tile_rows[y % tsz]

        # If an incremental stroke was added, reflect the stroke cleanly inside touched_bbox
        if case.touched_bbox is not None:
            sx0, sy0, sx1, sy1 = case.touched_bbox
            sw = sx1 - sx0
            for y in range(sy0, sy1):
                off = y * stride + sx0 * 3
                src_slice = rgb_in[off : off + sw * 3]
                cur_slice = out_rgb[off : off + sw * 3]
                out_rgb[off : off + sw * 3] = bytes(
                    (cur_slice[i] * 3 + src_slice[i] * 5) // 8 for i in range(len(src_slice))
                )

        out_img = apply_strict_rgba_and_lasso(
            case.image,
            bytes(out_rgb),
            region_mask=case.region_mask,
        )
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return GenerationCallResult(
            image=out_img,
            gpu_ms=wall_ms,
            wall_ms=wall_ms,
            peak_vram_allocated_mib=None,
            peak_vram_reserved_mib=None,
            timing_method=f"perf_counter_{self._mode_name}",
            effective_steps=eff_steps,
        )

    def get_auxiliary_model_revisions(self) -> dict[str, dict[str, Any]]:
        return _empty_auxiliary_model_revisions()

    def unload_candidate(self) -> None:
        return None


class DiffusersMaterialModelBackend:
    """NVIDIA A100/H100 Diffusers backend supporting SDXL, SD3.5, FLUX.1, and FLUX.2."""

    def __init__(
        self,
        *,
        device: str = "cuda",
        dtype: str = "bf16",
        local_files_only: bool = False,
        cache_dir: str | Path | None = None,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        if device != "cuda":
            raise EnvironmentPolicyError(
                f"DiffusersMaterialModelBackend requires --device cuda on A100/H100, got '{device}'.",
                stage="init_backend",
                remediation="Use --dry-run or --backend stub for CPU verification.",
            )
        if dtype not in VALID_DTYPES:
            raise ValidationError(
                f"Unsupported dtype '{dtype}'. Valid values: {VALID_DTYPES}.",
                stage="init_backend",
            )
        self._device = device
        self._dtype_name = dtype
        self._local_files_only = local_files_only
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe: Any | None = None
        self._loaded_candidate_id: str | None = None
        self._torch_dtype: Any | None = None
        self._lcm_lora_loaded: bool = False
        self._full_vae: Any | None = None
        self._tiny_vae: Any | None = None
        self._auxiliary_revisions: dict[str, dict[str, Any]] = _empty_auxiliary_model_revisions()

    def _import_deps(self) -> tuple[Any, Any, Any]:
        torch_mod = self._torch
        diffusers_mod = self._diffusers
        pil_mod = self._pil_image
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentPolicyError(
                    f"PyTorch is not installed: {exc}",
                    stage="import_deps",
                    remediation="Install GPU dependencies from experiments/requirements-gpu.txt on A100/H100.",
                ) from exc
        if diffusers_mod is None:
            try:
                import diffusers as diffusers_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentPolicyError(
                    f"Diffusers is not installed: {exc}",
                    stage="import_deps",
                    remediation="Install GPU dependencies from experiments/requirements-gpu.txt on A100/H100.",
                ) from exc
        if pil_mod is None:
            try:
                from PIL import Image as pil_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise EnvironmentPolicyError(
                    f"Pillow is not installed: {exc}",
                    stage="import_deps",
                    remediation="Install Pillow on the GPU VM.",
                ) from exc
        return torch_mod, diffusers_mod, pil_mod

    def _resolve_torch_dtype(self, torch_mod: Any, dtype_name: str) -> Any:
        mapping = {
            "bf16": getattr(torch_mod, "bfloat16", None),
            "fp16": getattr(torch_mod, "float16", None),
            "fp32": getattr(torch_mod, "float32", None),
        }
        dt = mapping.get(dtype_name)
        if dt is None:
            raise EnvironmentPolicyError(
                f"PyTorch does not expose dtype '{dtype_name}'.",
                stage="resolve_dtype",
            )
        return dt

    def _select_pipeline_cls(self, diffusers_mod: Any, family: str) -> Any:
        preferred = {
            "sdxl": ("StableDiffusionXLImg2ImgPipeline", "AutoPipelineForImage2Image"),
            "sd3": ("StableDiffusion3Img2ImgPipeline", "AutoPipelineForImage2Image"),
            "flux1": ("FluxImg2ImgPipeline", "AutoPipelineForImage2Image"),
            "flux2": ("Flux2Img2ImgPipeline", "Flux2Pipeline", "AutoPipelineForImage2Image"),
        }.get(family, ("AutoPipelineForImage2Image",))
        for attr in preferred:
            cls = getattr(diffusers_mod, attr, None)
            if cls is not None:
                return cls
        raise InferenceRuntimeError(
            f"Installed diffusers lacks a pipeline class for family '{family}' ({preferred}).",
            stage="load_candidate",
            remediation="Upgrade diffusers in .venv-gpu on the A100/H100 VM.",
        )

    def load_candidate(self, candidate: dict[str, Any]) -> CandidateLoadInfo:
        self.unload_candidate()
        torch_mod, diffusers_mod, _ = self._import_deps()
        if not torch_mod.cuda.is_available():
            raise EnvironmentPolicyError(
                "CUDA is not available; Diffusers backend requires NVIDIA A100 or H100.",
                stage="check_gpu",
                remediation="Run on an NVIDIA A100/H100 VM or use --dry-run / --backend stub.",
            )
        gpu_name = str(torch_mod.cuda.get_device_name(0))
        if not check_allowed_gpu_name(gpu_name):
            raise EnvironmentPolicyError(
                f"Disallowed GPU '{gpu_name}'. AssetInk policy restricts GPU runs to NVIDIA A100 or H100.",
                stage="check_gpu",
                details={"gpu_name": gpu_name},
                remediation="Run only on a2-highgpu-1g (A100) or a3-highgpu-1g (H100).",
            )

        torch_dtype = self._resolve_torch_dtype(torch_mod, self._dtype_name)
        self._torch_dtype = torch_dtype
        pipe_cls = self._select_pipeline_cls(diffusers_mod, candidate["pipeline_family"])

        kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "local_files_only": self._local_files_only,
        }
        if candidate.get("model_revision"):
            kwargs["revision"] = candidate["model_revision"]
        if candidate.get("variant"):
            kwargs["variant"] = candidate["variant"]
        if candidate["pipeline_family"] == "sdxl":
            kwargs["use_safetensors"] = True

        t0 = time.perf_counter()
        try:
            try:
                pipe = pipe_cls.from_pretrained(candidate["model_id"], **kwargs)
            except (ValueError, OSError) as var_exc:
                if "variant" in kwargs and "variant" in str(var_exc).lower():
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs.pop("variant", None)
                    pipe = pipe_cls.from_pretrained(candidate["model_id"], **fallback_kwargs)
                else:
                    raise
            pipe = pipe.to(device=self._device, dtype=torch_dtype)
        except Exception as exc:
            if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                raise CudaOomError(
                    f"CUDA OOM while loading '{candidate['model_id']}': {exc}",
                    stage="load_candidate",
                    details={"candidate_id": candidate["candidate_id"]},
                ) from exc
            raise InferenceRuntimeError(
                f"Failed to load candidate '{candidate['candidate_id']}' ({candidate['model_id']}): {exc}",
                stage="load_candidate",
                details={"candidate_id": candidate["candidate_id"]},
            ) from exc
        load_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        self._pipe = pipe
        self._loaded_candidate_id = candidate["candidate_id"]
        self._auxiliary_revisions = _empty_auxiliary_model_revisions()
        resolved_rev = _resolve_loaded_repo_revision(
            candidate["model_id"],
            requested_revision=candidate.get("model_revision"),
            loaded_obj=pipe,
            cache_dir=self._cache_dir,
        )
        return CandidateLoadInfo(
            execution_mode="gpu_diffusers",
            real_gpu_verified=True,
            disclaimer=None,
            pipeline_class=type(pipe).__name__,
            resolved_revision=resolved_rev,
            cold_model_load_ms=load_ms,
            gpu={
                "available": True,
                "device_name": gpu_name,
                "policy_matched": True,
                "driver_version": _query_nvidia_driver_version(),
            },
        )

    def _record_auxiliary_revision(
        self,
        role: str,
        repo_id: str,
        *,
        loaded_obj: Any = None,
    ) -> None:
        entry = self._auxiliary_revisions.setdefault(
            role,
            {"repo_id": repo_id, "used": False, "model_revision": None},
        )
        entry["repo_id"] = repo_id
        entry["used"] = True
        if entry.get("model_revision") is None:
            entry["model_revision"] = _resolve_loaded_repo_revision(
                repo_id,
                requested_revision=None,
                loaded_obj=loaded_obj,
                cache_dir=self._cache_dir,
            )

    def get_auxiliary_model_revisions(self) -> dict[str, dict[str, Any]]:
        return {role: dict(info) for role, info in self._auxiliary_revisions.items()}

    def _configure_sdxl_mode(self, diffusers_mod: Any, candidate: dict[str, Any], mode: str) -> None:
        """Apply mode-specific scheduler and LCM-LoRA toggle on SDXL pipelines when available."""
        assert self._pipe is not None
        if candidate["pipeline_family"] != "sdxl":
            return
        defaults = candidate["preview_defaults"] if mode == "preview" else candidate["finish_defaults"]
        sched_name = str(defaults.get("scheduler", "euler"))
        sched_map = {
            "lcm": "LCMScheduler",
            "dpmpp_2m_karras": "DPMSolverMultistepScheduler",
            "euler_a": "EulerAncestralDiscreteScheduler",
            "euler": "EulerDiscreteScheduler",
        }
        cls_name = sched_map.get(sched_name)
        sched_cls = getattr(diffusers_mod, cls_name, None) if cls_name else None
        if sched_cls is not None and hasattr(self._pipe, "scheduler") and hasattr(self._pipe.scheduler, "config"):
            cfg = dict(self._pipe.scheduler.config)
            if sched_name == "dpmpp_2m_karras":
                cfg["use_karras_sigmas"] = True
            self._pipe.scheduler = sched_cls.from_config(cfg)

        want_lora = bool(defaults.get("use_lcm_lora", False))
        if want_lora and hasattr(self._pipe, "load_lora_weights"):
            if not self._lcm_lora_loaded:
                self._pipe.load_lora_weights(DEFAULT_LCM_LORA_REPO, adapter_name="lcm")
                self._lcm_lora_loaded = True
                self._record_auxiliary_revision("lcm_lora", DEFAULT_LCM_LORA_REPO)
            if hasattr(self._pipe, "enable_lora"):
                self._pipe.enable_lora()
        elif not want_lora and self._lcm_lora_loaded and hasattr(self._pipe, "disable_lora"):
            self._pipe.disable_lora()

        want_tiny_vae = bool(defaults.get("use_tiny_vae", False))
        if hasattr(self._pipe, "vae"):
            if want_tiny_vae:
                if self._full_vae is None:
                    self._full_vae = self._pipe.vae
                tiny_cls = getattr(diffusers_mod, "AutoencoderTiny", None)
                if self._tiny_vae is None and tiny_cls is not None:
                    tiny = tiny_cls.from_pretrained(
                        DEFAULT_TINY_VAE_REPO,
                        torch_dtype=self._torch_dtype,
                        local_files_only=self._local_files_only,
                    )
                    if hasattr(tiny, "to"):
                        tiny = tiny.to(device=self._device, dtype=self._torch_dtype)
                    self._tiny_vae = tiny
                    self._record_auxiliary_revision("taesdxl", DEFAULT_TINY_VAE_REPO, loaded_obj=tiny)
                if self._tiny_vae is not None:
                    self._pipe.vae = self._tiny_vae
            elif self._full_vae is not None:
                self._pipe.vae = self._full_vae

    def _run_single_pass_rgb(
        self,
        torch_mod: Any,
        pil_mod: Any,
        padded_rgb: bytes,
        pad_w: int,
        pad_h: int,
        *,
        pipeline_family: str,
        prompt: str,
        steps: int,
        strength: float,
        guidance_scale: float,
        seed: int,
        supports_negative_prompt: bool,
        reference_pil: Any | None,
    ) -> bytes:
        assert self._pipe is not None
        init_img = pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb)
        gen = torch_mod.Generator(device=self._device).manual_seed(int(seed))
        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "image": init_img,
            "num_inference_steps": int(steps),
            "strength": float(strength),
            "guidance_scale": float(guidance_scale),
            "generator": gen,
        }
        if supports_negative_prompt and guidance_scale > 1.0:
            call_kwargs["negative_prompt"] = ""
        ip_loaded = False
        try:
            if reference_pil is not None:
                if pipeline_family == "sdxl" and hasattr(self._pipe, "load_ip_adapter"):
                    self._pipe.load_ip_adapter(
                        DEFAULT_IP_ADAPTER_REPO,
                        subfolder=DEFAULT_IP_ADAPTER_SUBFOLDER,
                        weight_name=DEFAULT_IP_ADAPTER_WEIGHT,
                    )
                    self._record_auxiliary_revision("ip_adapter", DEFAULT_IP_ADAPTER_REPO)
                    if hasattr(self._pipe, "set_ip_adapter_scale"):
                        self._pipe.set_ip_adapter_scale({"up": {"block_0": [0.0, 0.8, 0.0]}})
                    if self._torch_dtype is not None and hasattr(self._pipe, "to"):
                        self._pipe = self._pipe.to(device=self._device, dtype=self._torch_dtype)
                    ip_loaded = True
                    call_kwargs["ip_adapter_image"] = reference_pil
                elif pipeline_family == "flux2":
                    call_kwargs["image"] = [init_img, reference_pil]
            result = self._pipe(**call_kwargs)
        finally:
            if ip_loaded and hasattr(self._pipe, "unload_ip_adapter"):
                self._pipe.unload_ip_adapter()
        out_pil = result.images[0].convert("RGB")
        if out_pil.size != (pad_w, pad_h):
            out_pil = out_pil.resize((pad_w, pad_h))
        return out_pil.tobytes()

    def generate_case(
        self,
        candidate: dict[str, Any],
        case: FixtureCase,
        *,
        track: str,
        mode: str,
        seed: int,
        reference_image: RgbaImage | None,
    ) -> GenerationCallResult:
        if self._pipe is None:
            raise InferenceRuntimeError(
                "load_candidate() must be called before generate_case().",
                stage="generate_case",
            )
        torch_mod, diffusers_mod, pil_mod = self._import_deps()
        self._configure_sdxl_mode(diffusers_mod, candidate, mode)
        defaults = candidate["preview_defaults"] if mode == "preview" else candidate["finish_defaults"]
        steps = int(defaults["steps"])
        strength = float(defaults["strength"])
        guidance_scale = float(defaults["guidance_scale"])
        eff_steps = max(1, int(steps * strength))
        prompts = case.prompts_en if track == "en_equivalent" else case.prompts_jp

        rgb_in = _fast_rgba_to_rgb_white(case.image)
        padded_rgb, pad_w, pad_h, _ = pad_rgb_to_multiple(rgb_in, case.image.width, case.image.height, 8)
        ref_pil = None
        if reference_image is not None:
            ref_rgb = composite_rgba_over_rgb(reference_image, (255, 255, 255))
            ref_pil = pil_mod.frombytes("RGB", (reference_image.width, reference_image.height), ref_rgb)

        torch_mod.cuda.reset_peak_memory_stats(0)
        start_ev = torch_mod.cuda.Event(enable_timing=True)
        end_ev = torch_mod.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        start_ev.record()
        try:
            with torch_mod.inference_mode():
                if len(case.regions) == 1:
                    slot = case.regions[0].slot
                    gen_pad = self._run_single_pass_rgb(
                        torch_mod,
                        pil_mod,
                        padded_rgb,
                        pad_w,
                        pad_h,
                        pipeline_family=candidate["pipeline_family"],
                        prompt=prompts[slot],
                        steps=steps,
                        strength=strength,
                        guidance_scale=guidance_scale,
                        seed=seed,
                        supports_negative_prompt=bool(candidate["supports_negative_prompt"]),
                        reference_pil=ref_pil,
                    )
                    final_rgb = crop_rgb(gen_pad, pad_w, pad_h, case.image.width, case.image.height)
                else:
                    merged = bytearray(rgb_in)
                    stride = case.image.width * 3
                    for region in case.regions:
                        gen_pad = self._run_single_pass_rgb(
                            torch_mod,
                            pil_mod,
                            padded_rgb,
                            pad_w,
                            pad_h,
                            pipeline_family=candidate["pipeline_family"],
                            prompt=prompts[region.slot],
                            steps=steps,
                            strength=strength,
                            guidance_scale=guidance_scale,
                            seed=seed,
                            supports_negative_prompt=bool(candidate["supports_negative_prompt"]),
                            reference_pil=ref_pil,
                        )
                        reg_rgb = crop_rgb(gen_pad, pad_w, pad_h, case.image.width, case.image.height)
                        x0, y0, x1, y1 = region.bbox
                        rw = x1 - x0
                        for y in range(y0, y1):
                            off = y * stride + x0 * 3
                            merged[off : off + rw * 3] = reg_rgb[off : off + rw * 3]
                    final_rgb = bytes(merged)
        except Exception as exc:
            if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
                gc.collect()
                torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM during inference for '{candidate['candidate_id']}': {exc}",
                    stage="generate_case",
                    details={"candidate_id": candidate["candidate_id"], "case_id": case.case_id},
                ) from exc
            raise InferenceRuntimeError(
                f"Inference failed for '{candidate['candidate_id']}' on '{case.case_id}': {exc}",
                stage="generate_case",
                details={"candidate_id": candidate["candidate_id"], "case_id": case.case_id},
            ) from exc

        end_ev.record()
        torch_mod.cuda.synchronize(0)
        gpu_ms = round(float(start_ev.elapsed_time(end_ev)), 3)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        peak_alloc = round(bytes_to_mib(int(torch_mod.cuda.max_memory_allocated(0))), 2)
        peak_res = round(bytes_to_mib(int(torch_mod.cuda.max_memory_reserved(0))), 2)

        out_img = apply_strict_rgba_and_lasso(case.image, final_rgb, region_mask=case.region_mask)
        return GenerationCallResult(
            image=out_img,
            gpu_ms=gpu_ms,
            wall_ms=wall_ms,
            peak_vram_allocated_mib=peak_alloc,
            peak_vram_reserved_mib=peak_res,
            timing_method="torch_cuda_event",
            effective_steps=eff_steps,
        )

    def unload_candidate(self) -> None:
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
            self._loaded_candidate_id = None
            self._lcm_lora_loaded = False
            self._full_vae = None
            self._tiny_vae = None
            self._auxiliary_revisions = _empty_auxiliary_model_revisions()
            gc.collect()
            if self._torch is not None and getattr(self._torch, "cuda", None) is not None:
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Blinded Contact Sheet Rendering (pure Python stdlib, 5x7 bitmap labels)
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _draw_text_rgb(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    text: str,
    *,
    color: tuple[int, int, int] = (235, 240, 245),
) -> None:
    cx = x0
    r, g, b = color
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            py = y0 + gy
            if py < 0 or py >= height:
                continue
            for gx, bit in enumerate(row_bits):
                if bit == "1":
                    px = cx + gx
                    if 0 <= px < width:
                        off = (py * width + px) * 3
                        buf[off] = r
                        buf[off + 1] = g
                        buf[off + 2] = b
        cx += 6


def _resize_rgba_to_rgb_thumb(image: RgbaImage, thumb_size: int) -> bytes:
    """Nearest-neighbor thumbnail composited over light checker/neutral canvas."""
    src = image.pixels
    sw, sh = image.width, image.height
    out = bytearray(thumb_size * thumb_size * 3)
    for y in range(thumb_size):
        sy = (y * sh) // thumb_size
        src_row = sy * sw * 4
        dst_row = y * thumb_size * 3
        for x in range(thumb_size):
            sx = (x * sw) // thumb_size
            sp = src_row + sx * 4
            a = src[sp + 3]
            bg = 236 if ((x // 8 + y // 8) % 2 == 0) else 220
            dp = dst_row + x * 3
            if a == 255:
                out[dp] = src[sp]
                out[dp + 1] = src[sp + 1]
                out[dp + 2] = src[sp + 2]
            elif a == 0:
                out[dp] = bg
                out[dp + 1] = bg
                out[dp + 2] = bg
            else:
                inv = 255 - a
                out[dp] = (src[sp] * a + bg * inv) // 255
                out[dp + 1] = (src[sp + 1] * a + bg * inv) // 255
                out[dp + 2] = (src[sp + 2] * a + bg * inv) // 255
    return bytes(out)


def build_blinded_contact_sheet(
    rows: Sequence[tuple[str, Sequence[tuple[str, RgbaImage]]]],
    *,
    thumb_size: int = 96,
) -> tuple[int, int, bytes]:
    """Render a blinded contact sheet PNG (RGB bytes) showing ONLY blind IDs (`CANDIDATE A`, ...)."""
    if not rows or not rows[0][1]:
        return 64, 32, bytes([32] * (64 * 32 * 3))
    num_cols = max(len(cells) for _, cells in rows)
    pad = 8
    header_h = 20
    row_label_w = 96
    cell_w = thumb_size + pad
    cell_h = thumb_size + header_h + pad
    sheet_w = row_label_w + num_cols * cell_w + pad
    sheet_h = len(rows) * cell_h + pad

    buf = bytearray([26, 28, 34] * (sheet_w * sheet_h))
    stride = sheet_w * 3

    for r_idx, (row_label, cells) in enumerate(rows):
        ry = pad + r_idx * cell_h
        _draw_text_rgb(buf, sheet_w, sheet_h, pad, ry + header_h + thumb_size // 2 - 4, row_label)
        for c_idx, (col_label, img) in enumerate(cells):
            cx = row_label_w + c_idx * cell_w
            _draw_text_rgb(buf, sheet_w, sheet_h, cx + 2, ry + 6, col_label[:15])
            thumb = _resize_rgba_to_rgb_thumb(img, thumb_size)
            t_stride = thumb_size * 3
            for ty in range(thumb_size):
                dst_off = (ry + header_h + ty) * stride + cx * 3
                buf[dst_off : dst_off + t_stride] = thumb[ty * t_stride : (ty + 1) * t_stride]
    return sheet_w, sheet_h, bytes(buf)


# ---------------------------------------------------------------------------
# Statistics, Deltas, Orchestration, and Summary Rendering
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return round(sum(values) / float(len(values)), 4) if values else 0.0


def _std(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / float(len(values))
    var = sum((v - m) ** 2 for v in values) / float(len(values))
    return round(math.sqrt(var), 4)


def _mean_pairwise_l1(images: Sequence[RgbaImage], region: MaterialMaskRegion) -> float:
    if len(images) < 2:
        return 0.0
    diffs: list[float] = []
    for i in range(len(images)):
        for j in range(i + 1, len(images)):
            diffs.append(compute_region_l1_rgb(images[i], images[j], region))
    return _mean(diffs)


def _compute_latency_stats(values_ms: Sequence[float]) -> dict[str, Any]:
    """Compute count/median/p95/mean latency stats for a list of millisecond durations."""
    sorted_vals = sorted(float(v) for v in values_ms)
    return {
        "count": len(sorted_vals),
        "values_ms": [round(float(v), 3) for v in values_ms],
        "median_gpu_ms": round(compute_percentile(sorted_vals, 50.0), 3) if sorted_vals else 0.0,
        "p95_gpu_ms": round(compute_percentile(sorted_vals, 95.0), 3) if sorted_vals else 0.0,
        "mean_gpu_ms": round(sum(sorted_vals) / float(len(sorted_vals)), 3) if sorted_vals else 0.0,
    }


def _summarize_mode_track(
    *,
    suite: MaterialBenchmarkSuite,
    outputs_by_case_seed: dict[str, dict[int, RgbaImage]],
    warm_gpu_ms: Sequence[float],
    peak_alloc_mib: float | None,
    peak_res_mib: float | None,
    invariants_list: Sequence[dict[str, int]],
    case_records: list[dict[str, Any]],
    seeds: Sequence[int],
    warm_gpu_ms_by_layout: dict[str, Sequence[float]] | None = None,
    passes_by_layout: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Compute contrast, multi-seed variance, bleed, stroke stability, and latency stats."""
    same_color_contrasts: dict[str, dict[str, Any]] = {}

    # 1. Single-material same-color contrast pairs
    for pair in CONTRAST_PAIRS:
        det_id = f"single_{pair.material_slot}_detailed"
        ctl_id = f"single_{pair.material_slot}_control"
        if det_id in outputs_by_case_seed and ctl_id in outputs_by_case_seed:
            reg = suite.get_case(det_id).regions[0]
            l1s: list[float] = []
            det_e: list[float] = []
            ctl_e: list[float] = []
            drift: list[float] = []
            det_imgs: list[RgbaImage] = []
            for seed in seeds:
                d_img = outputs_by_case_seed[det_id][seed]
                c_img = outputs_by_case_seed[ctl_id][seed]
                det_imgs.append(d_img)
                l1s.append(compute_region_l1_rgb(d_img, c_img, reg))
                det_e.append(compute_region_detail_energy(d_img, reg))
                ctl_e.append(compute_region_detail_energy(c_img, reg))
                drift.append(compute_region_base_color_drift(d_img, reg))
            same_color_contrasts[f"single_{pair.pair_id}"] = {
                "layout": "single",
                "pair_id": pair.pair_id,
                "target_hex": pair.hex_color,
                "contrast_l1_mean": _mean(l1s),
                "contrast_l1_std": _std(l1s),
                "detail_energy_detailed_mean": _mean(det_e),
                "detail_energy_detailed_std": _std(det_e),
                "detail_energy_control_mean": _mean(ctl_e),
                "detail_energy_delta_mean": round(_mean(det_e) - _mean(ctl_e), 4),
                "base_color_drift_mean": _mean(drift),
                "seed_pairwise_l1_mean": _mean_pairwise_l1(det_imgs, reg),
            }

    # 2. Adjacent 3-material same-color contrast + cross-material bleed + stroke stability
    cross_material_bleed: dict[str, float] | None = None
    stroke_stability: dict[str, Any] | None = None
    if "adjacent_3mat_detailed" in outputs_by_case_seed and "adjacent_3mat_control" in outputs_by_case_seed:
        adj_case = suite.get_case("adjacent_3mat_detailed")
        regs_by_slot = {r.slot: r for r in adj_case.regions}
        for pair in CONTRAST_PAIRS:
            reg = regs_by_slot[pair.material_slot]
            l1s = []
            det_e = []
            ctl_e = []
            drift = []
            det_imgs = []
            for seed in seeds:
                d_img = outputs_by_case_seed["adjacent_3mat_detailed"][seed]
                c_img = outputs_by_case_seed["adjacent_3mat_control"][seed]
                det_imgs.append(d_img)
                l1s.append(compute_region_l1_rgb(d_img, c_img, reg, erode_x=2))
                det_e.append(compute_region_detail_energy(d_img, reg))
                ctl_e.append(compute_region_detail_energy(c_img, reg))
                drift.append(compute_region_base_color_drift(d_img, reg))
            same_color_contrasts[f"adjacent_3mat_{pair.pair_id}"] = {
                "layout": "adjacent_3mat",
                "pair_id": pair.pair_id,
                "target_hex": pair.hex_color,
                "contrast_l1_mean": _mean(l1s),
                "contrast_l1_std": _std(l1s),
                "detail_energy_detailed_mean": _mean(det_e),
                "detail_energy_detailed_std": _std(det_e),
                "detail_energy_control_mean": _mean(ctl_e),
                "detail_energy_delta_mean": round(_mean(det_e) - _mean(ctl_e), 4),
                "base_color_drift_mean": _mean(drift),
                "seed_pairwise_l1_mean": _mean_pairwise_l1(det_imgs, reg),
            }

        if "adjacent_3mat_lace_swap" in outputs_by_case_seed:
            pink_l1s: list[float] = []
            wood_bleeds: list[float] = []
            metal_bleeds: list[float] = []
            for seed in seeds:
                d_img = outputs_by_case_seed["adjacent_3mat_detailed"][seed]
                s_img = outputs_by_case_seed["adjacent_3mat_lace_swap"][seed]
                pink_l1s.append(compute_region_l1_rgb(d_img, s_img, regs_by_slot["lace"], erode_x=2))
                wood_bleeds.append(compute_region_l1_rgb(d_img, s_img, regs_by_slot["wood"], erode_x=2))
                metal_bleeds.append(compute_region_l1_rgb(d_img, s_img, regs_by_slot["metal"], erode_x=2))
            cross_material_bleed = {
                "pink_swap_l1_mean": _mean(pink_l1s),
                "wood_neighbor_bleed_l1_mean": _mean(wood_bleeds),
                "metal_neighbor_bleed_l1_mean": _mean(metal_bleeds),
            }

        if "adjacent_3mat_stroke_added" in outputs_by_case_seed:
            stroke_case = suite.get_case("adjacent_3mat_stroke_added")
            assert stroke_case.touched_bbox is not None
            untouched_drifts: list[float] = []
            touched_deltas: list[float] = []
            for seed in seeds:
                base_img = outputs_by_case_seed["adjacent_3mat_detailed"][seed]
                st_img = outputs_by_case_seed["adjacent_3mat_stroke_added"][seed]
                m_drift = compute_region_l1_rgb(base_img, st_img, regs_by_slot["metal"], erode_x=2)
                l_drift = compute_region_l1_rgb(base_img, st_img, regs_by_slot["lace"], erode_x=2)
                untouched_drifts.append((m_drift + l_drift) / 2.0)
                touched_deltas.append(compute_bbox_l1_rgb(base_img, st_img, stroke_case.touched_bbox))
            stroke_stability = {
                "untouched_regions_l1_mean": _mean(untouched_drifts),
                "untouched_regions_l1_std": _std(untouched_drifts),
                "touched_stroke_box_l1_mean": _mean(touched_deltas),
            }

    all_contrast_l1 = [v["contrast_l1_mean"] for v in same_color_contrasts.values()]
    all_detail_delta = [v["detail_energy_delta_mean"] for v in same_color_contrasts.values()]
    all_seed_var = [v["seed_pairwise_l1_mean"] for v in same_color_contrasts.values()]

    layout_values: dict[str, list[float]] = {}
    layout_passes: dict[str, int] = dict(passes_by_layout or {})
    if warm_gpu_ms_by_layout is not None:
        for kind, vals in warm_gpu_ms_by_layout.items():
            if vals:
                layout_values[kind] = [float(v) for v in vals]
    else:
        for rec in case_records:
            kind = rec.get("layout")
            if not kind and rec.get("case_id"):
                try:
                    kind = suite.get_case(str(rec["case_id"])).layout
                except KeyError:
                    kind = None
            if kind:
                layout_values.setdefault(str(kind), []).append(float(rec["gpu_ms"]))
                if str(kind) not in layout_passes and "passes_per_case" in rec:
                    layout_passes[str(kind)] = int(rec["passes_per_case"])

    ordered_kinds = [k for k in VALID_LAYOUTS if k in layout_values] + sorted(
        k for k in layout_values if k not in VALID_LAYOUTS
    )
    by_fixture_kind: dict[str, dict[str, Any]] = {}
    for kind in ordered_kinds:
        by_fixture_kind[kind] = {
            "passes_per_case": layout_passes.get(kind, 1 if kind == "single" else 3),
            **_compute_latency_stats(layout_values[kind]),
        }

    warm_stats = {
        **_compute_latency_stats(warm_gpu_ms),
        "by_fixture_kind": by_fixture_kind,
    }

    invariants_summary = {
        "transparent_bg_changed_pixels_total": sum(
            item["transparent_bg_changed_pixels"] for item in invariants_list
        ),
        "alpha_mismatch_pixels_total": sum(
            item["alpha_mismatch_pixels"] for item in invariants_list
        ),
        "outside_lasso_changed_pixels_total": sum(
            item["outside_lasso_changed_pixels"] for item in invariants_list
        ),
    }

    return {
        "aggregate_metrics": {
            "mean_contrast_l1": _mean(all_contrast_l1),
            "mean_detail_energy_delta": _mean(all_detail_delta),
            "mean_seed_pairwise_l1": _mean(all_seed_var),
        },
        "warm_latency_stats": warm_stats,
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_res_mib,
        "same_color_contrasts": same_color_contrasts,
        "cross_material_bleed": cross_material_bleed,
        "stroke_addition_stability": stroke_stability,
        "invariants": invariants_summary,
        "cases": case_records,
    }


def _compute_comparison_deltas(
    candidates_results: dict[str, Any],
    *,
    tracks: Sequence[str],
    modes: Sequence[str],
) -> dict[str, Any]:
    """Separate tuned-SDXL gains (`sdxl_tuned - sdxl_baseline`) from model-swap gains."""
    tuning_delta: dict[str, dict[str, Any]] = {}
    alt_deltas: dict[str, dict[str, dict[str, Any]]] = {}

    def _extract(cid: str, track: str, mode: str) -> dict[str, Any] | None:
        rec = candidates_results.get(cid)
        if not rec or rec.get("status") != "ok":
            return None
        trec = rec["tracks"].get(track)
        if not trec or trec.get("status") != "ok":
            return None
        return trec["modes"].get(mode)

    def _diff_modes(target: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
        t_agg = target["aggregate_metrics"]
        r_agg = ref["aggregate_metrics"]
        t_vram = target.get("peak_vram_allocated_mib")
        r_vram = ref.get("peak_vram_allocated_mib")
        t_by_kind = (target.get("warm_latency_stats") or {}).get("by_fixture_kind") or {}
        r_by_kind = (ref.get("warm_latency_stats") or {}).get("by_fixture_kind") or {}
        kind_deltas: dict[str, float] = {}
        for kind in VALID_LAYOUTS:
            if kind in t_by_kind and kind in r_by_kind:
                kind_deltas[kind] = round(
                    t_by_kind[kind]["median_gpu_ms"] - r_by_kind[kind]["median_gpu_ms"],
                    3,
                )
        return {
            "contrast_l1_delta": round(t_agg["mean_contrast_l1"] - r_agg["mean_contrast_l1"], 4),
            "detail_energy_delta_diff": round(
                t_agg["mean_detail_energy_delta"] - r_agg["mean_detail_energy_delta"], 4
            ),
            "warm_median_gpu_ms_delta": round(
                target["warm_latency_stats"]["median_gpu_ms"]
                - ref["warm_latency_stats"]["median_gpu_ms"],
                3,
            ),
            "warm_median_gpu_ms_delta_by_fixture_kind": kind_deltas,
            "peak_vram_mib_delta": (
                round(t_vram - r_vram, 2)
                if (t_vram is not None and r_vram is not None)
                else None
            ),
        }

    for track in tracks:
        for mode in modes:
            key = f"{track}:{mode}"
            base = _extract("sdxl_baseline", track, mode)
            tuned = _extract("sdxl_tuned", track, mode)
            if base is not None and tuned is not None:
                tuning_delta[key] = _diff_modes(tuned, base)
            for cid in candidates_results:
                if cid in ("sdxl_baseline", "sdxl_tuned"):
                    continue
                alt = _extract(cid, track, mode)
                if alt is None:
                    continue
                alt_deltas.setdefault(cid, {})[key] = {
                    "vs_sdxl_baseline": _diff_modes(alt, base) if base is not None else None,
                    "vs_sdxl_tuned": _diff_modes(alt, tuned) if tuned is not None else None,
                }

    return {
        "tuned_sdxl_vs_baseline": tuning_delta,
        "alternatives_vs_baseline_and_tuned": alt_deltas,
    }


def _fmt_opt(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "N/A (CPU)"
    return f"{val:.2f}{suffix}"


def _fmt_med_p95(stats: dict[str, Any] | None) -> str:
    if not stats or not stats.get("count"):
        return "N/A"
    return f"{stats['median_gpu_ms']:.2f} / {stats['p95_gpu_ms']:.2f}"


def _fmt_signed_opt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:+.{digits}f}"


def _render_summary_md(manifest: dict[str, Any]) -> str:
    """Render concise Markdown summary separating cold/warm latency, VRAM, tracks, and deltas."""
    lines: list[str] = []
    lines.append("# AssetInk Issue #78 — Material Model Comparison Summary")
    lines.append("")
    lines.append(f"- Run ID: `{manifest['run_id']}`")
    lines.append(f"- Execution mode: `{manifest['execution_mode']}`")
    lines.append(f"- Real GPU verified: `{manifest['real_gpu_verified']}`")
    lines.append(f"- Resolution: `{manifest['config']['size']}x{manifest['config']['size']}`")
    lines.append(f"- Seeds: `{manifest['config']['seeds']}`")
    lines.append(f"- Tracks: `{', '.join(manifest['config']['tracks'])}`")
    lines.append(f"- Modes: `{', '.join(manifest['config']['modes'])}`")
    lines.append(f"- Layouts: `{', '.join(manifest['config']['layouts'])}`")
    lines.append(f"- Blind key: `{manifest['blind_key_path']}` (keep closed during visual scoring)")
    lines.append("")
    if not manifest["real_gpu_verified"]:
        lines.append(
            "> **WARNING (Non-GPU Execution)**: `real_gpu_verified=false`. "
            "Synthetic pixel metrics and CPU timings below validate pipeline mechanics only "
            "and MUST NOT be treated as A100/H100 model quality or latency results."
        )
        lines.append("")

    # 1. Cold-load vs Warm-inference Latency & Peak VRAM Tables
    lines.append("## 1. Cold Load vs Warm Inference Latency & Peak VRAM")
    lines.append("")
    lines.append("### 1.1 Candidate Cold Load, First Inference, Provenance & Peak VRAM")
    lines.append("")
    lines.append(
        "| Candidate | Blind ID | Status | Model Revision | License | Min VRAM (GB) | "
        "Cold Load (ms) | First Infer (ms) | Peak VRAM Alloc / Res (MiB) |"
    )
    lines.append("| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |")
    for cid, rec in manifest["candidates"].items():
        meta = rec["model_metadata"]
        bid = rec["blind_id"]
        rev = rec.get("model_revision")
        if rev is None:
            rev = meta.get("resolved_revision")
        rev_str = f"`{rev}`" if rev else "`null`"
        alloc = rec.get("peak_vram_allocated_mib")
        res = rec.get("peak_vram_reserved_mib")
        vram_str = "N/A (CPU)" if (alloc is None and res is None) else f"{_fmt_opt(alloc)} / {_fmt_opt(res)}"
        if rec.get("status") != "ok":
            err = rec.get("error") or {}
            err_code = err.get("error_code", "FAILED")
            status_str = f"`failed` (`{err_code}`)"
        else:
            status_str = "`ok`"
        lines.append(
            f"| `{cid}` | `{bid}` | {status_str} | {rev_str} | {meta['license']} | "
            f"{meta['min_vram_gb']:.1f} | {rec['cold_model_load_ms']:.2f} | "
            f"{rec['first_inference_ms']:.2f} | {vram_str} |"
        )
    lines.append("")

    lines.append("### 1.2 Warm Inference Latency by Track, Mode & Fixture Kind (`single` 1-pass vs `adjacent_3mat` 3-pass)")
    lines.append("")
    lines.append(
        "> Pooled warm latency mixes 1-pass (`single`) and 3-pass (`adjacent_3mat`) fixtures into a "
        "bimodal distribution. Compare models using the split `single` and `adjacent_3mat` columns below."
    )
    lines.append("")
    lines.append(
        "| Candidate | Track | Mode | Status | `single` Med / p95 (ms) | "
        "`adjacent_3mat` Med / p95 (ms) | Pooled Med / p95 (ms) | Peak VRAM (MiB) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | ---: |")
    for cid, rec in manifest["candidates"].items():
        if rec.get("status") != "ok":
            err = rec.get("error") or {}
            err_code = err.get("error_code", "FAILED")
            lines.append(
                f"| `{cid}` | all | all | `failed` (`{err_code}`) | — | — | — | "
                f"{_fmt_opt(rec.get('peak_vram_allocated_mib'))} |"
            )
            continue
        for track in manifest["config"]["tracks"]:
            t_rec = rec.get("tracks", {}).get(track)
            if t_rec is None:
                lines.append(f"| `{cid}` | `{track}` | all | `not_run` | — | — | — | — |")
                continue
            if t_rec.get("status") != "ok":
                lines.append(f"| `{cid}` | `{track}` | all | `{t_rec['status']}` | — | — | — | — |")
                continue
            for mode in manifest["config"]["modes"]:
                m_rec = t_rec.get("modes", {}).get(mode)
                if m_rec is None:
                    lines.append(f"| `{cid}` | `{track}` | `{mode}` | `not_run` | — | — | — | — |")
                    continue
                wstats = m_rec.get("warm_latency_stats") or {}
                by_kind = wstats.get("by_fixture_kind") or {}
                lines.append(
                    f"| `{cid}` | `{track}` | `{mode}` | `ok` | "
                    f"{_fmt_med_p95(by_kind.get('single'))} | "
                    f"{_fmt_med_p95(by_kind.get('adjacent_3mat'))} | "
                    f"{_fmt_med_p95(wstats)} | "
                    f"{_fmt_opt(m_rec.get('peak_vram_allocated_mib'))} |"
                )
    lines.append("")

    aux_revs = manifest.get("auxiliary_model_revisions") or {}
    if aux_revs:
        lines.append("### 1.3 Auxiliary Model Revisions")
        lines.append("")
        lines.append("| Role | Repo ID | Used | Used By Candidates | Resolved Revision |")
        lines.append("| --- | --- | --- | --- | --- |")
        for role, aux in aux_revs.items():
            used_by = ", ".join(f"`{c}`" for c in aux.get("used_by_candidates", [])) or "—"
            aux_rev = f"`{aux['model_revision']}`" if aux.get("model_revision") else "`null`"
            lines.append(
                f"| `{role}` | `{aux['repo_id']}` | `{aux['used']}` | {used_by} | {aux_rev} |"
            )
        lines.append("")

    # 2. Strictly Separated Track Results
    lines.append("## 2. Results by Conditioning Track (Strictly Separated)")
    lines.append("")
    for track in manifest["config"]["tracks"]:
        lines.append(f"### Track: `{track}`")
        lines.append("")
        lines.append(
            "| Candidate | Mode | Status | Mean Contrast L1 | Detail Energy Delta | "
            "Seed Pairwise L1 | Neighbor Bleed L1 | Stroke Untouched L1 | Invariant Errors |"
        )
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for cid, rec in manifest["candidates"].items():
            if rec.get("status") != "ok":
                err = rec.get("error") or {}
                err_code = err.get("error_code", "FAILED")
                err_msg = str(err.get("message", "")).replace("|", "/")[:120]
                lines.append(
                    f"| `{cid}` | all | `failed` (`{err_code}`: {err_msg}) | "
                    f"— | — | — | — | — | — |"
                )
                continue
            t_rec = rec.get("tracks", {}).get(track)
            if t_rec is None:
                lines.append(
                    f"| `{cid}` | all | `not_run` | — | — | — | — | — | — |"
                )
                continue
            if t_rec.get("status") != "ok":
                lines.append(
                    f"| `{cid}` | all | `{t_rec['status']}` ({t_rec.get('skip_reason', '')}) | "
                    f"— | — | — | — | — | — |"
                )
                continue
            for mode in manifest["config"]["modes"]:
                m_rec = t_rec.get("modes", {}).get(mode)
                if m_rec is None:
                    lines.append(
                        f"| `{cid}` | `{mode}` | `not_run` | — | — | — | — | — | — |"
                    )
                    continue
                agg = m_rec["aggregate_metrics"]
                bleed = m_rec.get("cross_material_bleed")
                bleed_val = (
                    f"{(bleed['wood_neighbor_bleed_l1_mean'] + bleed['metal_neighbor_bleed_l1_mean']) / 2.0:.4f}"
                    if bleed
                    else "—"
                )
                st = m_rec.get("stroke_addition_stability")
                st_val = f"{st['untouched_regions_l1_mean']:.4f}" if st else "—"
                inv = m_rec["invariants"]
                inv_errs = (
                    inv["transparent_bg_changed_pixels_total"]
                    + inv["alpha_mismatch_pixels_total"]
                    + inv["outside_lasso_changed_pixels_total"]
                )
                lines.append(
                    f"| `{cid}` | `{mode}` | `ok` | {agg['mean_contrast_l1']:.4f} | "
                    f"{agg['mean_detail_energy_delta']:.4f} | {agg['mean_seed_pairwise_l1']:.4f} | "
                    f"{bleed_val} | {st_val} | {inv_errs} |"
                )
        lines.append("")

    # 3. Tuned-SDXL vs Alternative-Model Deltas
    lines.append("## 3. Tuned-SDXL vs Alternative-Model Deltas")
    lines.append("")
    deltas = manifest["comparison_deltas"]
    lines.append("### 3.1 SDXL Parameter/Prompt Tuning Effect (`sdxl_tuned - sdxl_baseline`)")
    lines.append("")
    if deltas["tuned_sdxl_vs_baseline"]:
        lines.append(
            "| Track:Mode | Contrast L1 Delta | Detail Energy Delta Diff | "
            "`single` Med ms Delta | `adjacent_3mat` Med ms Delta | Peak VRAM MiB Delta |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for key, item in deltas["tuned_sdxl_vs_baseline"].items():
            by_kind_d = item.get("warm_median_gpu_ms_delta_by_fixture_kind") or {}
            lines.append(
                f"| `{key}` | {item['contrast_l1_delta']:+.4f} | "
                f"{item['detail_energy_delta_diff']:+.4f} | "
                f"{_fmt_signed_opt(by_kind_d.get('single'))} | "
                f"{_fmt_signed_opt(by_kind_d.get('adjacent_3mat'))} | "
                f"{_fmt_opt(item['peak_vram_mib_delta'])} |"
            )
    else:
        lines.append("_Both `sdxl_baseline` and `sdxl_tuned` must be evaluated to compute tuning deltas._")
    lines.append("")

    lines.append("### 3.2 Alternative Models vs `sdxl_baseline` and `sdxl_tuned`")
    lines.append("")
    if deltas["alternatives_vs_baseline_and_tuned"]:
        lines.append(
            "| Candidate | Track:Mode | Contrast L1 vs Baseline | Contrast L1 vs Tuned SDXL | "
            "Detail Delta vs Tuned SDXL | `single` Med ms vs Tuned | `adjacent_3mat` Med ms vs Tuned |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for cid, per_key in deltas["alternatives_vs_baseline_and_tuned"].items():
            for key, pair_d in per_key.items():
                vs_b = pair_d["vs_sdxl_baseline"]
                vs_t = pair_d["vs_sdxl_tuned"]
                b_l1 = f"{vs_b['contrast_l1_delta']:+.4f}" if vs_b else "—"
                t_l1 = f"{vs_t['contrast_l1_delta']:+.4f}" if vs_t else "—"
                t_de = f"{vs_t['detail_energy_delta_diff']:+.4f}" if vs_t else "—"
                t_kind = (vs_t.get("warm_median_gpu_ms_delta_by_fixture_kind") or {}) if vs_t else {}
                t_single = _fmt_signed_opt(t_kind.get("single"))
                t_adj = _fmt_signed_opt(t_kind.get("adjacent_3mat"))
                lines.append(
                    f"| `{cid}` | `{key}` | {b_l1} | {t_l1} | {t_de} | {t_single} | {t_adj} |"
                )
    else:
        lines.append("_No alternative models evaluated alongside baseline/tuned SDXL in this run._")
    lines.append("")

    lines.append("## 4. Reproducibility")
    lines.append("")
    lines.append("```sh")
    lines.append(manifest["config"]["reproduce_command"])
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True)
class ModelComparisonConfig:
    output_dir: Path
    run_id: str | None = None
    candidates: tuple[str, ...] = tuple(c["candidate_id"] for c in MODEL_CANDIDATES)
    tracks: tuple[str, ...] = DEFAULT_TRACKS
    modes: tuple[str, ...] = DEFAULT_MODES
    layouts: tuple[str, ...] = DEFAULT_LAYOUTS
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    size: int = DEFAULT_SIZE
    blind_seed: int = DEFAULT_BLIND_SEED
    backend: str = "dry-run"  # "dry-run" | "stub" | "diffusers"
    device: str = "cpu"
    dtype: str = "bf16"
    reference_image_path: Path | None = None
    local_files_only: bool = False
    save_contact_sheets: bool = True
    continue_on_error: bool = False


def validate_config(cfg: ModelComparisonConfig) -> None:
    if cfg.backend not in VALID_BACKENDS:
        raise ValidationError(
            f"Unsupported backend '{cfg.backend}'. Valid backends: {VALID_BACKENDS}.",
            stage="validate_args",
        )
    if cfg.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported dtype '{cfg.dtype}'. Valid dtypes: {VALID_DTYPES}.",
            stage="validate_args",
        )
    if not cfg.candidates:
        raise ValidationError("At least one candidate must be selected.", stage="validate_args")
    if len(set(cfg.candidates)) != len(cfg.candidates):
        raise ValidationError("Duplicate candidate_ids provided.", stage="validate_args")
    for cid in cfg.candidates:
        get_model_candidate(cid)
    if not cfg.tracks or any(t not in VALID_TRACKS for t in cfg.tracks):
        raise ValidationError(
            f"Invalid tracks {cfg.tracks}. Valid tracks: {VALID_TRACKS}.",
            stage="validate_args",
        )
    if not cfg.modes or any(m not in VALID_MODES for m in cfg.modes):
        raise ValidationError(
            f"Invalid modes {cfg.modes}. Valid modes: {VALID_MODES}.",
            stage="validate_args",
        )
    if not cfg.layouts or any(l not in VALID_LAYOUTS for l in cfg.layouts):
        raise ValidationError(
            f"Invalid layouts {cfg.layouts}. Valid layouts: {VALID_LAYOUTS}.",
            stage="validate_args",
        )
    if not cfg.seeds or len(set(cfg.seeds)) != len(cfg.seeds):
        raise ValidationError("Seeds must be non-empty and unique.", stage="validate_args")
    if cfg.size < 48 or cfg.size % 8 != 0:
        raise ValidationError(
            f"Size must be >= 48 and divisible by 8, got {cfg.size}.",
            stage="validate_args",
        )


def _build_reproduce_command(cfg: ModelComparisonConfig) -> str:
    parts = ["python3", "experiments/compare_material_models.py"]
    if cfg.backend == "dry-run":
        parts.append("--dry-run")
    else:
        parts.extend(["--backend", cfg.backend, "--device", cfg.device, "--dtype", cfg.dtype])
    parts.extend(["--output-dir", str(cfg.output_dir)])
    parts.extend(["--size", str(cfg.size)])
    parts.extend(["--blind-seed", str(cfg.blind_seed)])
    parts.append("--candidates")
    parts.extend(cfg.candidates)
    parts.append("--tracks")
    parts.extend(cfg.tracks)
    parts.append("--modes")
    parts.extend(cfg.modes)
    parts.append("--layouts")
    parts.extend(cfg.layouts)
    parts.append("--seeds")
    parts.extend(str(s) for s in cfg.seeds)
    if cfg.reference_image_path is not None:
        parts.extend(["--reference-image", str(cfg.reference_image_path)])
    return " ".join(shlex.quote(p) for p in parts)


def run_material_model_comparison(
    cfg: ModelComparisonConfig,
    *,
    backend_override: MaterialModelBackend | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    """Run the blinded material-model comparison benchmark and emit all run artifacts."""
    validate_config(cfg)
    now_utc = datetime.now(timezone.utc)
    run_id = cfg.run_id or f"issue78-{cfg.backend}-{now_utc.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = cfg.output_dir / run_id
    fixtures_dir = run_dir / "fixtures"
    blinded_dir = run_dir / "blinded"
    run_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    blinded_dir.mkdir(parents=True, exist_ok=True)

    suite = build_material_benchmark_suite(
        size=cfg.size,
        layouts=cfg.layouts,
        reference_image_path=cfg.reference_image_path,
    )
    png_level = 1 if cfg.backend in ("dry-run", "stub") else 6

    # Save deterministic input fixtures (inputs only; zero model labels)
    fixture_manifest: dict[str, Any] = {
        "invariants": suite.invariants,
        "reference_source": suite.reference_source,
        "files": {},
    }
    saved_unique_inputs: dict[str, str] = {}
    for case in suite.cases:
        f_path = fixtures_dir / f"{case.case_id}.png"
        write_png_file(
            f_path,
            case.image.width,
            case.image.height,
            case.image.pixels,
            color_type=6,
            compression_level=png_level,
        )
        saved_unique_inputs[case.case_id] = sha256_file(f_path)
        fixture_manifest["files"][case.case_id] = {
            "path": str(f_path),
            "sha256": saved_unique_inputs[case.case_id],
            "layout": case.layout,
            "role": case.role,
            "prompts_jp": case.prompts_jp,
            "prompts_en": case.prompts_en,
        }
    ref_path = fixtures_dir / "shared_reference_image.png"
    write_png_file(
        ref_path,
        suite.reference_image.width,
        suite.reference_image.height,
        suite.reference_image.pixels,
        color_type=6,
        compression_level=png_level,
    )
    fixture_manifest["reference_image_path"] = str(ref_path)
    fixture_manifest["reference_image_sha256"] = sha256_file(ref_path)

    # Create deterministic blinded key + evaluator rubric
    blind_key = build_blind_key(cfg.candidates, blind_seed=cfg.blind_seed)
    blind_key_path = run_dir / "blind_key.json"
    blind_key_path.write_text(json.dumps(blind_key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rubric = build_blind_rubric(
        blind_key["blind_ids"],
        tracks=cfg.tracks,
        modes=cfg.modes,
        seeds=cfg.seeds,
    )
    rubric_path = blinded_dir / "blind_rubric.json"
    rubric_path.write_text(json.dumps(rubric, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Select backend
    if backend_override is not None:
        backend = backend_override
    elif cfg.backend == "dry-run":
        backend = CpuSyntheticModelBackend(mode_name="dry_run")
    elif cfg.backend == "stub":
        backend = CpuSyntheticModelBackend(mode_name="stub")
    else:
        backend = DiffusersMaterialModelBackend(
            device=cfg.device,
            dtype=cfg.dtype,
            local_files_only=cfg.local_files_only,
        )

    candidates_results: dict[str, Any] = {}
    # Store seed[0] blinded images for contact sheets: (track, mode) -> blind_id -> case_id -> RgbaImage
    sheet_cache: dict[tuple[str, str], dict[str, dict[str, RgbaImage]]] = {}
    execution_mode = "dry_run" if cfg.backend == "dry-run" else ("stub" if cfg.backend == "stub" else "gpu_diffusers")
    real_gpu_verified = False
    disclaimer: str | None = None
    gpu_info: dict[str, Any] = {}
    had_failures = False
    blind_key_updated = False

    def _snapshot_backend_aux() -> dict[str, dict[str, Any]]:
        getter = getattr(backend, "get_auxiliary_model_revisions", None)
        if callable(getter):
            raw = getter()
            if isinstance(raw, dict):
                return {role: dict(info) for role, info in raw.items()}
        return _empty_auxiliary_model_revisions()

    for cid in cfg.candidates:
        spec = get_model_candidate(cid)
        blind_id = blind_key["candidate_to_blind"][cid]
        try:
            load_info = backend.load_candidate(spec)
        except BaselineError as exc:
            if not cfg.continue_on_error:
                raise
            had_failures = True
            candidates_results[cid] = {
                "candidate_id": cid,
                "blind_id": blind_id,
                "status": "failed",
                "error": exc.to_dict(),
                "model_revision": None,
                "model_metadata": {
                    **spec,
                    "requested_revision": spec.get("model_revision"),
                    "model_revision": None,
                    "resolved_revision": None,
                },
                "auxiliary_model_revisions": _empty_auxiliary_model_revisions(),
                "cold_model_load_ms": 0.0,
                "first_inference_ms": 0.0,
                "peak_vram_allocated_mib": None,
                "peak_vram_reserved_mib": None,
                "tracks": {},
            }
            continue

        execution_mode = load_info.execution_mode
        real_gpu_verified = load_info.real_gpu_verified
        disclaimer = load_info.disclaimer
        gpu_info = load_info.gpu
        if load_info.resolved_revision is not None:
            if blind_key["blind_to_candidate"][blind_id].get("model_revision") != load_info.resolved_revision:
                blind_key["blind_to_candidate"][blind_id]["model_revision"] = load_info.resolved_revision
                blind_key_updated = True

        first_inference_ms: float | None = None
        cand_peak_alloc: float | None = None
        cand_peak_res: float | None = None
        tracks_out: dict[str, Any] = {}
        cand_aux_revisions = _empty_auxiliary_model_revisions()

        try:
            # Explicit cold first-inference warmup so every recorded track/mode call is strictly warm
            warmup_res = backend.generate_case(
                spec,
                suite.cases[0],
                track=cfg.tracks[0],
                mode=cfg.modes[0],
                seed=cfg.seeds[0],
                reference_image=(
                    suite.reference_image
                    if (cfg.tracks[0] == "with_reference" and spec["supports_reference_image"])
                    else None
                ),
            )
            first_inference_ms = warmup_res.gpu_ms
            if warmup_res.peak_vram_allocated_mib is not None:
                cand_peak_alloc = warmup_res.peak_vram_allocated_mib
            if warmup_res.peak_vram_reserved_mib is not None:
                cand_peak_res = warmup_res.peak_vram_reserved_mib

            for track in cfg.tracks:
                if track == "with_reference" and not spec["supports_reference_image"]:
                    tracks_out[track] = {
                        "status": "skipped_unsupported",
                        "skip_reason": (
                            f"Candidate '{cid}' has supports_reference_image=False "
                            "(no verified AssetInk reference-image integration yet)."
                        ),
                        "modes": {},
                    }
                    continue

                ref_img = suite.reference_image if track == "with_reference" else None
                modes_out: dict[str, Any] = {}
                for mode in cfg.modes:
                    outputs_by_case_seed: dict[str, dict[int, RgbaImage]] = {}
                    warm_gpu_ms: list[float] = []
                    warm_gpu_ms_by_layout: dict[str, list[float]] = {}
                    passes_by_layout: dict[str, int] = {}
                    invariants_list: list[dict[str, int]] = []
                    case_records: list[dict[str, Any]] = []
                    mode_peak_alloc: float | None = None
                    mode_peak_res: float | None = None

                    for case in suite.cases:
                        outputs_by_case_seed[case.case_id] = {}
                        passes_by_layout[case.layout] = len(case.regions)
                        for seed in cfg.seeds:
                            call_res = backend.generate_case(
                                spec,
                                case,
                                track=track,
                                mode=mode,
                                seed=seed,
                                reference_image=ref_img,
                            )
                            inv = verify_output_invariants(
                                case.image,
                                call_res.image,
                                region_mask=case.region_mask,
                            )
                            invariants_list.append(inv)
                            outputs_by_case_seed[case.case_id][seed] = call_res.image
                            warm_gpu_ms.append(call_res.gpu_ms)
                            warm_gpu_ms_by_layout.setdefault(case.layout, []).append(call_res.gpu_ms)

                            if call_res.peak_vram_allocated_mib is not None:
                                mode_peak_alloc = max(
                                    mode_peak_alloc or 0.0,
                                    call_res.peak_vram_allocated_mib,
                                )
                                cand_peak_alloc = max(
                                    cand_peak_alloc or 0.0,
                                    call_res.peak_vram_allocated_mib,
                                )
                            if call_res.peak_vram_reserved_mib is not None:
                                mode_peak_res = max(
                                    mode_peak_res or 0.0,
                                    call_res.peak_vram_reserved_mib,
                                )
                                cand_peak_res = max(
                                    cand_peak_res or 0.0,
                                    call_res.peak_vram_reserved_mib,
                                )

                            out_rel = Path("blinded") / blind_id / track / mode / f"{case.case_id}_seed{seed}.png"
                            out_abs = run_dir / out_rel
                            write_png_file(
                                out_abs,
                                call_res.image.width,
                                call_res.image.height,
                                call_res.image.pixels,
                                color_type=6,
                                compression_level=png_level,
                            )
                            case_records.append(
                                {
                                    "case_id": case.case_id,
                                    "layout": case.layout,
                                    "passes_per_case": len(case.regions),
                                    "seed": seed,
                                    "blinded_output_path": str(out_rel),
                                    "output_sha256": sha256_file(out_abs),
                                    "gpu_ms": call_res.gpu_ms,
                                    "wall_ms": call_res.wall_ms,
                                    "effective_steps": call_res.effective_steps,
                                    "invariants": inv,
                                }
                            )
                            if seed == cfg.seeds[0] and cfg.save_contact_sheets:
                                sheet_cache.setdefault((track, mode), {}).setdefault(blind_id, {})[
                                    case.case_id
                                ] = call_res.image

                    # If only a single generation existed, keep warm_gpu_ms non-empty using first_inference_ms
                    if not warm_gpu_ms and first_inference_ms is not None:
                        warm_gpu_ms.append(first_inference_ms)

                    modes_out[mode] = _summarize_mode_track(
                        suite=suite,
                        outputs_by_case_seed=outputs_by_case_seed,
                        warm_gpu_ms=warm_gpu_ms,
                        warm_gpu_ms_by_layout=warm_gpu_ms_by_layout,
                        passes_by_layout=passes_by_layout,
                        peak_alloc_mib=mode_peak_alloc,
                        peak_res_mib=mode_peak_res,
                        invariants_list=invariants_list,
                        case_records=case_records,
                        seeds=cfg.seeds,
                    )

                tracks_out[track] = {
                    "status": "ok",
                    "skip_reason": None,
                    "modes": modes_out,
                }
            cand_aux_revisions = _snapshot_backend_aux()
        except BaselineError as exc:
            cand_aux_revisions = _snapshot_backend_aux()
            if not cfg.continue_on_error:
                raise
            had_failures = True
            candidates_results[cid] = {
                "candidate_id": cid,
                "blind_id": blind_id,
                "status": "failed",
                "error": exc.to_dict(),
                "model_revision": load_info.resolved_revision,
                "model_metadata": {
                    **spec,
                    "requested_revision": spec.get("model_revision"),
                    "model_revision": load_info.resolved_revision,
                    "resolved_revision": load_info.resolved_revision,
                    "pipeline_class": load_info.pipeline_class,
                },
                "auxiliary_model_revisions": cand_aux_revisions,
                "cold_model_load_ms": load_info.cold_model_load_ms,
                "first_inference_ms": first_inference_ms if first_inference_ms is not None else 0.0,
                "peak_vram_allocated_mib": cand_peak_alloc,
                "peak_vram_reserved_mib": cand_peak_res,
                "tracks": tracks_out,
            }
            continue
        finally:
            backend.unload_candidate()

        candidates_results[cid] = {
            "candidate_id": cid,
            "blind_id": blind_id,
            "status": "ok",
            "model_revision": load_info.resolved_revision,
            "model_metadata": {
                **spec,
                "requested_revision": spec.get("model_revision"),
                "model_revision": load_info.resolved_revision,
                "resolved_revision": load_info.resolved_revision,
                "pipeline_class": load_info.pipeline_class,
            },
            "auxiliary_model_revisions": cand_aux_revisions,
            "cold_model_load_ms": load_info.cold_model_load_ms,
            "first_inference_ms": first_inference_ms if first_inference_ms is not None else 0.0,
            "peak_vram_allocated_mib": cand_peak_alloc,
            "peak_vram_reserved_mib": cand_peak_res,
            "tracks": tracks_out,
        }

    if blind_key_updated:
        blind_key_path.write_text(
            json.dumps(blind_key, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Aggregate auxiliary HF repo provenance across all evaluated candidates
    auxiliary_model_revisions: dict[str, dict[str, Any]] = {
        role: {
            "repo_id": repo_id,
            "used": False,
            "used_by_candidates": [],
            "model_revision": None,
        }
        for role, repo_id in AUXILIARY_MODEL_REPOS
    }
    for cid, crec in candidates_results.items():
        for role, aux in (crec.get("auxiliary_model_revisions") or {}).items():
            agg_entry = auxiliary_model_revisions.setdefault(
                role,
                {
                    "repo_id": aux.get("repo_id", ""),
                    "used": False,
                    "used_by_candidates": [],
                    "model_revision": None,
                },
            )
            if aux.get("used"):
                agg_entry["used"] = True
                agg_entry["used_by_candidates"].append(cid)
            if agg_entry["model_revision"] is None and aux.get("model_revision") is not None:
                agg_entry["model_revision"] = aux["model_revision"]

    # Build blinded contact sheets (ordered strictly by blind_id: candidate_A, candidate_B, ...)
    contact_sheet_paths: dict[str, str] = {}
    if cfg.save_contact_sheets:
        preferred_cols = [
            ("single_lace_detailed", "LACE DET"),
            ("single_lace_control", "LACE CTL"),
            ("single_wood_detailed", "WOOD DET"),
            ("single_wood_control", "WOOD CTL"),
            ("single_metal_detailed", "METAL DET"),
            ("single_metal_control", "METAL CTL"),
            ("adjacent_3mat_detailed", "3MAT DET"),
            ("adjacent_3mat_control", "3MAT CTL"),
            ("adjacent_3mat_lace_swap", "3MAT SWAP"),
            ("adjacent_3mat_stroke_added", "STROKE+"),
        ]
        avail_ids = {c.case_id for c in suite.cases}
        active_cols = [(cid_k, lbl) for cid_k, lbl in preferred_cols if cid_k in avail_ids]
        for (track, mode), by_blind in sorted(sheet_cache.items()):
            rows: list[tuple[str, list[tuple[str, RgbaImage]]]] = [
                ("INPUT", [(lbl, suite.get_case(case_k).image) for case_k, lbl in active_cols])
            ]
            for bid in blind_key["blind_ids"]:
                if bid not in by_blind or any(case_k not in by_blind[bid] for case_k, _ in active_cols):
                    continue
                row_label = bid.replace("_", " ").upper()
                rows.append(
                    (row_label, [(lbl, by_blind[bid][case_k]) for case_k, lbl in active_cols])
                )
            sw, sh, rgb_bytes = build_blinded_contact_sheet(rows, thumb_size=min(96, cfg.size))
            sheet_file = blinded_dir / f"contact_sheet_{track}_{mode}.png"
            write_png_file(sheet_file, sw, sh, rgb_bytes, color_type=2, compression_level=png_level)
            contact_sheet_paths[f"{track}_{mode}"] = str(sheet_file)

    deltas = _compute_comparison_deltas(
        candidates_results,
        tracks=cfg.tracks,
        modes=cfg.modes,
    )

    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.md"
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#78",
        "parent_issue": "#72",
        "status": "partial" if had_failures else "ok",
        "run_id": run_id,
        "timestamp_utc": now_utc.isoformat(),
        "execution_mode": execution_mode,
        "real_gpu_verified": real_gpu_verified,
        "disclaimer": disclaimer,
        "gpu": gpu_info,
        "environment": _collect_environment_info(),
        "config": {
            "output_dir": str(cfg.output_dir),
            "run_dir": str(run_dir),
            "candidates": list(cfg.candidates),
            "tracks": list(cfg.tracks),
            "modes": list(cfg.modes),
            "layouts": list(cfg.layouts),
            "seeds": list(cfg.seeds),
            "size": cfg.size,
            "blind_seed": cfg.blind_seed,
            "backend": cfg.backend,
            "device": cfg.device,
            "dtype": cfg.dtype,
            "reproduce_command": _build_reproduce_command(cfg),
        },
        "fixtures": fixture_manifest,
        "model_catalog": [get_model_candidate(c) for c in cfg.candidates],
        "auxiliary_model_revisions": auxiliary_model_revisions,
        "blind_key_path": str(blind_key_path),
        "candidates": candidates_results,
        "comparison_deltas": deltas,
        "artifacts": {
            "manifest_json": str(manifest_path),
            "blind_key_json": str(blind_key_path),
            "blind_rubric_json": str(rubric_path),
            "summary_md": str(summary_path),
            "contact_sheets": contact_sheet_paths,
        },
    }

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary_path.write_text(_render_summary_md(manifest), encoding="utf-8")
    return EXIT_OK, manifest, manifest_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible blinded model-comparison benchmark for AssetInk Issue #78 "
            "(flat-fill-to-material-detail synthesis)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/issue78-material-models"),
        help="Root directory for timestamped run artifacts (never committed to Git).",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Explicit run subdirectory name.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic zero-dependency CPU dry-run verification (real_gpu_verified=false).",
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default=None,
        help="Execution backend: 'dry-run', 'stub', or 'diffusers' (A100/H100 CUDA).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device ('cpu' for dry-run/stub, 'cuda' for diffusers on A100/H100).",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Model precision on GPU (default: bf16).",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=None,
        help="Subset of candidate_ids from MODEL_CANDIDATES (default: all registered candidates).",
    )
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=VALID_TRACKS,
        default=list(DEFAULT_TRACKS),
        help="Prompt/conditioning tracks to run (strictly separated).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=VALID_MODES,
        default=list(DEFAULT_MODES),
        help="Inference modes to evaluate (preview and/or finish).",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        choices=VALID_LAYOUTS,
        default=list(DEFAULT_LAYOUTS),
        help="Fixture layouts to evaluate (single and/or adjacent_3mat).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Deterministic seeds for multi-seed variance (default: 42 101 202).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=DEFAULT_SIZE,
        help="Square fixture resolution in pixels, multiple of 8 (default: 512).",
    )
    parser.add_argument(
        "--blind-seed",
        type=int,
        default=DEFAULT_BLIND_SEED,
        help="Seed for deterministic blinded candidate ID permutation.",
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        default=None,
        help="Optional PNG reference image path for the with_reference track.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Restrict Diffusers model loads to local Hugging Face cache.",
    )
    parser.add_argument(
        "--no-contact-sheets",
        action="store_true",
        help="Skip blinded contact sheet PNG rendering.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue evaluating remaining candidates if one candidate fails to load.",
    )
    parser.add_argument(
        "--list-candidates",
        action="store_true",
        help="Print structured MODEL_CANDIDATES catalog as JSON and exit 0.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_candidates:
        print(json.dumps(list(MODEL_CANDIDATES), indent=2, ensure_ascii=False))
        return EXIT_OK

    if args.dry_run:
        backend = "dry-run"
        device = args.device or "cpu"
    elif args.backend is not None:
        backend = args.backend
        device = args.device or ("cuda" if backend == "diffusers" else "cpu")
    else:
        backend = "dry-run"
        device = args.device or "cpu"

    candidates = (
        tuple(args.candidates)
        if args.candidates is not None
        else tuple(c["candidate_id"] for c in MODEL_CANDIDATES)
    )
    cfg = ModelComparisonConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        candidates=candidates,
        tracks=tuple(args.tracks),
        modes=tuple(args.modes),
        layouts=tuple(args.layouts),
        seeds=tuple(args.seeds),
        size=int(args.size),
        blind_seed=int(args.blind_seed),
        backend=backend,
        device=device,
        dtype=args.dtype,
        reference_image_path=args.reference_image,
        local_files_only=bool(args.local_files_only),
        save_contact_sheets=not bool(args.no_contact_sheets),
        continue_on_error=bool(args.continue_on_error),
    )

    try:
        code, manifest, mpath = run_material_model_comparison(cfg)
    except BaselineError as exc:
        print(json.dumps(exc.to_dict(), indent=2, ensure_ascii=False), file=sys.stderr)
        return exc.exit_code
    except Exception as exc:  # pragma: no cover
        err = {
            "error_code": "UNEXPECTED_ERROR",
            "exit_code": EXIT_RUNTIME_ERROR,
            "message": str(exc),
        }
        print(json.dumps(err, indent=2, ensure_ascii=False), file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    print(
        json.dumps(
            {
                "status": manifest["status"],
                "run_id": manifest["run_id"],
                "execution_mode": manifest["execution_mode"],
                "real_gpu_verified": manifest["real_gpu_verified"],
                "manifest_json": str(mpath),
                "blind_key_json": manifest["artifacts"]["blind_key_json"],
                "summary_md": manifest["artifacts"]["summary_md"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
