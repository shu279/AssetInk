#!/usr/bin/env python3
"""Reproducible preview material-detail benchmark CLI for AssetInk Issue #75 (parent #72).

Evaluates whether fine material details (floral lace pattern on `#FFD4D4` pink,
directional wood grain, metallic rim specular highlights) are distinguishable
directly in Auto-Preview BEFORE running Manual Finish.

Starting baseline (exact from #72/#75):
  `512x512`, `6 steps`, `strength=0.55` (effective `3` steps), `CFG=1.5`,
  `LCM-LoRA` + `LCMScheduler`, `TAESDXL`.

Single-factor sweeps on identical 3-material sketch, masks, prompts, and seed:
  1. LCM steps & CFG sweep within recommended LCM-LoRA bounds
     (`steps in (4, 6, 8, 10)`, `cfg in (1.2, 1.5, 1.8)`, `strength=0.55` fixed).
  2. Lightweight TAESDXL (`madebyollin/taesdxl`) vs full SDXL VAE (`AutoencoderKL`).
  3. `512x512` vs `1024x1024` resolution (tested on both TAESDXL and full VAE).
  4. Preview vs Finish (`30 steps`, `EulerDiscreteScheduler`, `CFG=7.5`, full VAE)
     side-by-side at both `512x512` and `1024x1024`.
  5. Opt-in `--include-strength-sweep` (or named conditions via `--conditions`):
     full SDXL VAE combined with higher preview denoising strength
     (`0.65`, `0.70`, `0.75`) to test sculpted lace ruffles under sub-2.5s latency.
  6. Opt-in `--include-nonlcm-preview-sweep` (or named conditions via `--conditions`):
     fast non-LCM high-CFG preview (`DPMSolverMultistepScheduler` Karras, `CFG=5.0`,
     `8..10 steps`, `strength=0.65..0.75`, Full SDXL VAE, LCM-LoRA disabled)
     to recover crisp floral embroidery and wood grain within the `< 5s` SLA.

Plus for every condition:
  - Contrast control: floral lace (`#FFD4D4`) vs plain cloth (`#FFD4D4`) on
    identical base pixels & masks (also checking zero bleed into adjacent wood/metal).
  - 2-step incremental stroke stability: adds a small localized stroke inside the
    lower metal band and measures drift across untouched wood, lace, and upper metal.
  - Strict invariants: `0px` transparent background drift and `0px` alpha mismatch.

Supports zero-dependency CPU `--dry-run` / `--backend stub` AND strict NVIDIA
A100/H100 `--backend diffusers --device cuda` with real `torch.cuda.Event`
timing, peak VRAM stats, and cold vs warm timing split.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
import threading
import time
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.benchmark_quality_multidiffusion import build_grid_contact_sheet_rgb
from experiments.compare_preview_finish import DEFAULT_LCM_LORA_REPO
from experiments.hf_revision import resolve_hf_commit_hash
from experiments.png_utils import sha256_file, write_png_file
from experiments.sdxl_baseline import (
    BaselineError,
    CudaOomError,
    DEFAULT_MODEL_ID,
    EXIT_CUDA_OOM,
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_VALIDATION_ERROR,
    EnvironmentPolicyError,
    InferenceRuntimeError,
    VALID_DTYPES,
    ValidationError,
    _collect_environment_info,
    _query_nvidia_driver_version,
    bytes_to_mib,
    check_allowed_gpu_name,
    compute_percentile,
)
from server.inference.base import (
    compose_output_rgba,
    composite_rgba_over_rgb as server_composite_rgba_over_rgb,
)
from server.inference.detail_metrics import (
    compute_untouched_region_stability,
    evaluate_material_detail_report,
)
from server.inference.latent_multidiffusion import (
    LatentRegionSpec,
    run_latent_multidiffusion_rgba,
)
from server.inference.material_texture_prior import (
    MaterialTexturePriorResult,
    apply_material_texture_prior_with_report,
)
from server.inference.preview_accel import (
    DEFAULT_TAESDXL_REPO,
    TinyVaePreviewManager,
)
from server.png_codec import RgbaImage as ServerRgbaImage

DEFAULT_SEED = 42
DEFAULT_STRENGTH = 0.55
DEFAULT_BASE_SIZE = 512
DEFAULT_HIGH_SIZE = 1024
BASELINE_CONDITION_ID = "baseline_lcm_s6_cfg1p5_512_taesdxl"

# Exact #72/#75 material prompts (global & negative prompts default to empty per #72 repro)
DEFAULT_GLOBAL_PROMPT = ""
DEFAULT_NEGATIVE_PROMPT = ""
DEFAULT_WOOD_PROMPT = (
    "carved natural oak wood grain, directional horizontal timber fibers, "
    "subtle natural color variation, matte organic wood texture"
)
DEFAULT_METAL_PROMPT = (
    "brushed polished silver metal plate, crisp metallic sheen, reflective "
    "shading gradient, bright beveled rim specular highlights"
)
DEFAULT_LACE_FLORAL_PROMPT = (
    "delicate fluffy pale pink floral lace fabric, ornate embroidered flower "
    "patterns, interwoven fine threads, openwork mesh, soft shading"
)
DEFAULT_PLAIN_CLOTH_PROMPT = (
    "plain smooth matte pale pink cotton cloth, uniform solid unpatterned "
    "fabric, simple soft shading, no floral pattern, no lace embroidery"
)

# Exact RGB base colors matching Issue #72/#75
WOOD_BASE_RGB = (139, 90, 43)       # #8B5A2B
METAL_BASE_RGB = (176, 184, 193)    # #B0B8C1
LACE_PINK_BASE_RGB = (255, 212, 212)  # #FFD4D4 (exact Issue #72 pink)
STROKE_ACCENT_RGB = (232, 194, 102)   # #E8C266 localized gold collar accent stroke


@dataclass(frozen=True)
class ThreeMaterialCanvasFixture:
    """Deterministic #72/#75 3-material RGBA canvas + masks + 2-step stroke history."""

    image: ServerRgbaImage
    step2_image: ServerRgbaImage
    width: int
    height: int
    mat_wood_mask: bytes
    mat_metal_mask: bytes
    mat_lace_mask: bytes
    untouched_mask: bytes
    touched_mask: bytes
    wood_bbox: tuple[int, int, int, int]
    metal_bbox: tuple[int, int, int, int]
    lace_bbox: tuple[int, int, int, int]
    stroke_bbox: tuple[int, int, int, int]
    global_prompt: str = DEFAULT_GLOBAL_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    wood_prompt: str = DEFAULT_WOOD_PROMPT
    metal_prompt: str = DEFAULT_METAL_PROMPT
    lace_prompt: str = DEFAULT_LACE_FLORAL_PROMPT
    plain_cloth_prompt: str = DEFAULT_PLAIN_CLOTH_PROMPT
    lace_base_hex: str = "#FFD4D4"


@dataclass(frozen=True)
class DetailSweepCondition:
    """Single experimental condition for Issue #75 single-factor sweeps."""

    condition_id: str
    short_label: str
    sweep_groups: tuple[str, ...]  # subset of ("steps_cfg", "vae", "resolution", "preview_vs_finish", "strength_vae", "nonlcm_preview")
    role: str  # "preview" | "finish"
    size_tier: str  # "base" (512) | "high" (1024)
    num_inference_steps: int
    guidance_scale: float
    vae_kind: str  # "taesdxl" | "full"
    use_lcm_lora: bool
    scheduler: str  # "lcm" | "euler" | "dpmpp_2m_karras"
    description: str
    strength_override: float | None = None
    enable_texture_prior: bool | None = None

    def resolve_size(self, config: "PreviewDetailConfig") -> int:
        return config.base_size if self.size_tier == "base" else config.high_size

    def resolve_strength(self, config: "PreviewDetailConfig") -> float:
        return self.strength_override if self.strength_override is not None else config.strength

    def resolve_enable_texture_prior(self, config: "PreviewDetailConfig") -> bool:
        return (
            self.enable_texture_prior
            if self.enable_texture_prior is not None
            else config.enable_texture_prior
        )


def _build_strength_sweep_conditions() -> tuple[DetailSweepCondition, ...]:
    """Build opt-in high-detail preview conditions combining full SDXL VAE with higher strength.

    Step counts are chosen so every condition maps to a distinct Diffusers discrete
    `init_timestep = int(num_inference_steps * strength)` schedule without collapsing
    onto the `6 * 0.55 = 3` baseline:
      - `full_vae_str065_lcm8`: 8 steps, strength=0.65 -> eff 5/8 (62.5%)
      - `full_vae_str070_lcm6`: 6 steps, strength=0.70 -> eff 4/6 (66.7%)
      - `full_vae_str075_lcm4`: 4 steps, strength=0.75 -> eff 3/4 (75.0%, fast budget)
      - `full_vae_str075`:      8 steps, strength=0.75 -> eff 6/8 (75.0%, high detail)
    """
    return (
        DetailSweepCondition(
            condition_id="full_vae_str065_lcm8",
            short_label="512 FVAE S8 .65",
            sweep_groups=("strength_vae",),
            role="preview",
            size_tier="base",
            num_inference_steps=8,
            guidance_scale=1.5,
            vae_kind="full",
            use_lcm_lora=True,
            scheduler="lcm",
            strength_override=0.65,
            description=(
                "High-detail preview sweep: Full SDXL VAE, 512x512, 8 steps (eff 5), "
                "strength=0.65, CFG 1.5, LCM-LoRA"
            ),
        ),
        DetailSweepCondition(
            condition_id="full_vae_str070_lcm6",
            short_label="512 FVAE S6 .70",
            sweep_groups=("strength_vae",),
            role="preview",
            size_tier="base",
            num_inference_steps=6,
            guidance_scale=1.5,
            vae_kind="full",
            use_lcm_lora=True,
            scheduler="lcm",
            strength_override=0.70,
            description=(
                "High-detail preview sweep: Full SDXL VAE, 512x512, 6 steps (eff 4), "
                "strength=0.70, CFG 1.5, LCM-LoRA"
            ),
        ),
        DetailSweepCondition(
            condition_id="full_vae_str075_lcm4",
            short_label="512 FVAE S4 .75",
            sweep_groups=("strength_vae",),
            role="preview",
            size_tier="base",
            num_inference_steps=4,
            guidance_scale=1.5,
            vae_kind="full",
            use_lcm_lora=True,
            scheduler="lcm",
            strength_override=0.75,
            description=(
                "High-detail preview sweep: Full SDXL VAE, 512x512, 4 steps (eff 3), "
                "strength=0.75, CFG 1.5, LCM-LoRA"
            ),
        ),
        DetailSweepCondition(
            condition_id="full_vae_str075",
            short_label="512 FVAE S8 .75",
            sweep_groups=("strength_vae",),
            role="preview",
            size_tier="base",
            num_inference_steps=8,
            guidance_scale=1.5,
            vae_kind="full",
            use_lcm_lora=True,
            scheduler="lcm",
            strength_override=0.75,
            description=(
                "High-detail preview sweep: Full SDXL VAE, 512x512, 8 steps (eff 6), "
                "strength=0.75, CFG 1.5, LCM-LoRA"
            ),
        ),
    )


STRENGTH_SWEEP_CONDITION_IDS: tuple[str, ...] = tuple(
    c.condition_id for c in _build_strength_sweep_conditions()
)


def _build_nonlcm_preview_conditions() -> tuple[DetailSweepCondition, ...]:
    """Build opt-in fast non-LCM high-CFG preview conditions (DPM++ 2M Karras + Full VAE).

    Wave 3 real-A100 sweeps showed LCM-LoRA (`CFG=1.5`) turns narrow floral lace strips
    into glossy smooth bars even with Full VAE at `str=0.75`. Disabling LCM-LoRA and
    running `DPMSolverMultistepScheduler` with Karras sigmas at `CFG=5.0`, `8..10` total
    steps (`strength=0.65..0.75` -> 5–7 effective steps) keeps `512x512` latency well
    inside the `< 5s` preview SLA while restoring full CFG detail guidance:
      - `nonlcm_dpmpp_s8_cfg5_str065_512`:  8 steps, str=0.65 (eff 5), CFG=5.0, Full VAE
      - `nonlcm_dpmpp_s10_cfg5_str070_512`: 10 steps, str=0.70 (eff 7), CFG=5.0, Full VAE
      - `nonlcm_dpmpp_s10_cfg5_str075_512`: 10 steps, str=0.75 (eff 7), CFG=5.0, Full VAE
    """
    return (
        DetailSweepCondition(
            condition_id="nonlcm_dpmpp_s8_cfg5_str065_512",
            short_label="512 DPMK S8 .65",
            sweep_groups=("nonlcm_preview",),
            role="preview",
            size_tier="base",
            num_inference_steps=8,
            guidance_scale=5.0,
            vae_kind="full",
            use_lcm_lora=False,
            scheduler="dpmpp_2m_karras",
            strength_override=0.65,
            description=(
                "Fast non-LCM high-CFG preview: DPM++ 2M Karras, Full SDXL VAE, "
                "512x512, 8 steps (eff 5), strength=0.65, CFG 5.0, LCM-LoRA disabled"
            ),
        ),
        DetailSweepCondition(
            condition_id="nonlcm_dpmpp_s10_cfg5_str070_512",
            short_label="512 DPMK S10 .70",
            sweep_groups=("nonlcm_preview",),
            role="preview",
            size_tier="base",
            num_inference_steps=10,
            guidance_scale=5.0,
            vae_kind="full",
            use_lcm_lora=False,
            scheduler="dpmpp_2m_karras",
            strength_override=0.70,
            description=(
                "Fast non-LCM high-CFG preview: DPM++ 2M Karras, Full SDXL VAE, "
                "512x512, 10 steps (eff 7), strength=0.70, CFG 5.0, LCM-LoRA disabled"
            ),
        ),
        DetailSweepCondition(
            condition_id="nonlcm_dpmpp_s10_cfg5_str075_512",
            short_label="512 DPMK S10 .75",
            sweep_groups=("nonlcm_preview",),
            role="preview",
            size_tier="base",
            num_inference_steps=10,
            guidance_scale=5.0,
            vae_kind="full",
            use_lcm_lora=False,
            scheduler="dpmpp_2m_karras",
            strength_override=0.75,
            description=(
                "Fast non-LCM high-CFG preview: DPM++ 2M Karras, Full SDXL VAE, "
                "512x512, 10 steps (eff 7), strength=0.75, CFG 5.0, LCM-LoRA disabled"
            ),
        ),
    )


NONLCM_PREVIEW_CONDITION_IDS: tuple[str, ...] = tuple(
    c.condition_id for c in _build_nonlcm_preview_conditions()
)


def _build_texture_prior_comparison_conditions() -> tuple[DetailSweepCondition, ...]:
    """Build opt-in texture-prior comparison condition for Issue #75."""
    return (
        DetailSweepCondition(
            condition_id="nonlcm_dpmpp_s10_cfg5_str070_512_prior",
            short_label="512 DPMK .70+PR",
            sweep_groups=("texture_prior",),
            role="preview",
            size_tier="base",
            num_inference_steps=10,
            guidance_scale=5.0,
            vae_kind="full",
            use_lcm_lora=False,
            scheduler="dpmpp_2m_karras",
            strength_override=0.70,
            enable_texture_prior=True,
            description=(
                "Fast non-LCM high-CFG preview with flat-region texture prior: "
                "DPM++ 2M Karras, Full SDXL VAE, 512x512, 10 steps (eff 7), "
                "strength=0.70, CFG 5.0, LCM-LoRA disabled, texture_prior=True"
            ),
        ),
    )


TEXTURE_PRIOR_COMPARISON_CONDITION_IDS: tuple[str, ...] = tuple(
    c.condition_id for c in _build_texture_prior_comparison_conditions()
)


def build_detail_sweep_conditions(
    *,
    full_steps_cfg_grid: bool = False,
    include_strength_sweep: bool = False,
    include_nonlcm_preview_sweep: bool = False,
    include_texture_prior_comparison: bool = False,
) -> tuple[DetailSweepCondition, ...]:
    """Construct the ordered Issue #75 single-factor sweep matrix."""
    conds: list[DetailSweepCondition] = [
        # Baseline (512, 6 steps, CFG 1.5, TAESDXL) — anchor for all 4 sweeps
        DetailSweepCondition(
            condition_id=BASELINE_CONDITION_ID,
            short_label="BASE 512 S6 C1.5",
            sweep_groups=("steps_cfg", "vae", "resolution", "preview_vs_finish"),
            role="preview",
            size_tier="base",
            num_inference_steps=6,
            guidance_scale=1.5,
            vae_kind="taesdxl",
            use_lcm_lora=True,
            scheduler="lcm",
            description="Baseline Auto-Preview: 512x512, 6 steps (eff 3), CFG 1.5, TAESDXL, LCM-LoRA",
        ),
        # Sweep 1a: Steps sweep at fixed CFG=1.5
        DetailSweepCondition(
            condition_id="lcm_s4_cfg1p5_512_taesdxl",
            short_label="LCM S4 C1.5",
            sweep_groups=("steps_cfg",),
            role="preview",
            size_tier="base",
            num_inference_steps=4,
            guidance_scale=1.5,
            vae_kind="taesdxl",
            use_lcm_lora=True,
            scheduler="lcm",
            description="Steps sweep: 4 steps (eff 2), CFG 1.5, 512x512, TAESDXL",
        ),
        DetailSweepCondition(
            condition_id="lcm_s8_cfg1p5_512_taesdxl",
            short_label="LCM S8 C1.5",
            sweep_groups=("steps_cfg",),
            role="preview",
            size_tier="base",
            num_inference_steps=8,
            guidance_scale=1.5,
            vae_kind="taesdxl",
            use_lcm_lora=True,
            scheduler="lcm",
            description="Steps sweep: 8 steps (eff 4), CFG 1.5, 512x512, TAESDXL",
        ),
        DetailSweepCondition(
            condition_id="lcm_s10_cfg1p5_512_taesdxl",
            short_label="LCM S10 C1.5",
            sweep_groups=("steps_cfg",),
            role="preview",
            size_tier="base",
            num_inference_steps=10,
            guidance_scale=1.5,
            vae_kind="taesdxl",
            use_lcm_lora=True,
            scheduler="lcm",
            description="Steps sweep: 10 steps (eff 5), CFG 1.5, 512x512, TAESDXL",
        ),
        # Sweep 1b: CFG sweep at fixed steps=6
        DetailSweepCondition(
            condition_id="lcm_s6_cfg1p2_512_taesdxl",
            short_label="LCM S6 C1.2",
            sweep_groups=("steps_cfg",),
            role="preview",
            size_tier="base",
            num_inference_steps=6,
            guidance_scale=1.2,
            vae_kind="taesdxl",
            use_lcm_lora=True,
            scheduler="lcm",
            description="CFG sweep: 6 steps (eff 3), CFG 1.2, 512x512, TAESDXL",
        ),
        DetailSweepCondition(
            condition_id="lcm_s6_cfg1p8_512_taesdxl",
            short_label="LCM S6 C1.8",
            sweep_groups=("steps_cfg",),
            role="preview",
            size_tier="base",
            num_inference_steps=6,
            guidance_scale=1.8,
            vae_kind="taesdxl",
            use_lcm_lora=True,
            scheduler="lcm",
            description="CFG sweep: 6 steps (eff 3), CFG 1.8, 512x512, TAESDXL",
        ),
    ]

    if full_steps_cfg_grid:
        existing = {(c.num_inference_steps, c.guidance_scale) for c in conds}
        for st in (4, 6, 8, 10):
            for cfg in (1.2, 1.5, 1.8):
                if (st, cfg) in existing:
                    continue
                cfg_slug = f"{cfg:.1f}".replace(".", "p")
                conds.append(
                    DetailSweepCondition(
                        condition_id=f"lcm_s{st}_cfg{cfg_slug}_512_taesdxl",
                        short_label=f"LCM S{st} C{cfg:.1f}",
                        sweep_groups=("steps_cfg",),
                        role="preview",
                        size_tier="base",
                        num_inference_steps=st,
                        guidance_scale=cfg,
                        vae_kind="taesdxl",
                        use_lcm_lora=True,
                        scheduler="lcm",
                        description=f"Grid sweep: {st} steps, CFG {cfg:.1f}, 512x512, TAESDXL",
                    )
                )

    conds.extend(
        [
            # Sweep 2: Lightweight TAESDXL vs Full SDXL VAE (512x512)
            DetailSweepCondition(
                condition_id="vae_full_lcm_s6_cfg1p5_512",
                short_label="512 FULL VAE",
                sweep_groups=("vae", "resolution"),
                role="preview",
                size_tier="base",
                num_inference_steps=6,
                guidance_scale=1.5,
                vae_kind="full",
                use_lcm_lora=True,
                scheduler="lcm",
                description="VAE sweep: Full SDXL AutoencoderKL, 512x512, 6 steps, CFG 1.5",
            ),
            # Sweep 3: 512x512 vs 1024x1024 resolution (both TAESDXL and Full VAE)
            DetailSweepCondition(
                condition_id="res1024_lcm_s6_cfg1p5_taesdxl",
                short_label="1024 TAESDXL",
                sweep_groups=("resolution", "vae", "preview_vs_finish"),
                role="preview",
                size_tier="high",
                num_inference_steps=6,
                guidance_scale=1.5,
                vae_kind="taesdxl",
                use_lcm_lora=True,
                scheduler="lcm",
                description="Resolution sweep: 1024x1024, 6 steps, CFG 1.5, TAESDXL",
            ),
            DetailSweepCondition(
                condition_id="res1024_lcm_s6_cfg1p5_full_vae",
                short_label="1024 FULL VAE",
                sweep_groups=("resolution", "vae", "preview_vs_finish"),
                role="preview",
                size_tier="high",
                num_inference_steps=6,
                guidance_scale=1.5,
                vae_kind="full",
                use_lcm_lora=True,
                scheduler="lcm",
                description="Resolution+VAE check: 1024x1024, 6 steps, CFG 1.5, Full SDXL VAE",
            ),
            # Sweep 4: Preview vs Finish side-by-side (512 and 1024)
            DetailSweepCondition(
                condition_id="finish_euler_30step_cfg7p5_512",
                short_label="FINISH 512",
                sweep_groups=("preview_vs_finish",),
                role="finish",
                size_tier="base",
                num_inference_steps=30,
                guidance_scale=7.5,
                vae_kind="full",
                use_lcm_lora=False,
                scheduler="euler",
                description="Manual Finish reference at 512x512: 30 steps (eff 16), Euler, CFG 7.5, Full VAE",
            ),
            DetailSweepCondition(
                condition_id="finish_euler_30step_cfg7p5_1024",
                short_label="FINISH 1024",
                sweep_groups=("preview_vs_finish",),
                role="finish",
                size_tier="high",
                num_inference_steps=30,
                guidance_scale=7.5,
                vae_kind="full",
                use_lcm_lora=False,
                scheduler="euler",
                description="Manual Finish reference at 1024x1024: 30 steps (eff 16), Euler, CFG 7.5, Full VAE",
            ),
        ]
    )
    if include_strength_sweep:
        conds.extend(_build_strength_sweep_conditions())
    if include_nonlcm_preview_sweep:
        conds.extend(_build_nonlcm_preview_conditions())
    if include_texture_prior_comparison:
        conds.extend(_build_texture_prior_comparison_conditions())
    return tuple(conds)


@dataclass(frozen=True)
class PreviewDetailConfig:
    output_dir: Path = Path("experiments/runs/issue75-preview-detail")
    run_id: str | None = None
    flat_output: bool = False
    base_size: int = DEFAULT_BASE_SIZE
    high_size: int = DEFAULT_HIGH_SIZE
    strength: float = DEFAULT_STRENGTH
    seed: int = DEFAULT_SEED
    global_prompt: str = DEFAULT_GLOBAL_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    wood_prompt: str = DEFAULT_WOOD_PROMPT
    metal_prompt: str = DEFAULT_METAL_PROMPT
    lace_prompt: str = DEFAULT_LACE_FLORAL_PROMPT
    plain_cloth_prompt: str = DEFAULT_PLAIN_CLOTH_PROMPT
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    vae_id: str | None = None
    lcm_lora_repo: str = DEFAULT_LCM_LORA_REPO
    lcm_lora_revision: str | None = None
    taesdxl_repo: str = DEFAULT_TAESDXL_REPO
    taesdxl_revision: str | None = None
    dtype: str = "bf16"
    device: str = "cuda"
    backend: str = "auto"  # "auto" | "diffusers" | "dry-run" | "stub"
    local_files_only: bool = False
    repeats: int = 2
    warmup: bool = True
    latent_feather_px: int = 1
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    full_steps_cfg_grid: bool = False
    include_strength_sweep: bool = False
    include_nonlcm_preview_sweep: bool = False
    enable_texture_prior: bool = False
    include_texture_prior_comparison: bool = False
    conditions: tuple[str, ...] | None = None
    tile_size: int = 160
    json_summary: bool = False


@dataclass(frozen=True)
class DetailBaseLoad:
    execution_mode: str  # "dry_run" | "cpu_stub" | "gpu_diffusers"
    real_gpu_verified: bool
    disclaimer: str | None
    pipeline_class: str
    resolved_model_revision: str | None
    tf32_enabled: bool
    gpu: dict[str, Any]
    cold_base_load: dict[str, Any]
    cold_lcm_lora_load: dict[str, Any]
    cold_taesdxl_load: dict[str, Any]
    auxiliary_model_revisions: dict[str, dict[str, Any]] | None = None


def resolve_preview_detail_model_revision(
    *,
    backend: str,
    model_id: str,
    requested_revision: str | None = None,
    pipe: Any = None,
    cache_dir: str | Path | None = None,
) -> str | None:
    """Resolve offline HF commit SHA for base SDXL under `diffusers` runs only.

    Stays strictly `None` on CPU `--dry-run` / `--backend stub` so no HF/GPU
    provenance is fabricated.
    """
    if backend != "diffusers":
        return None
    rev = resolve_hf_commit_hash(
        model_id,
        requested_revision=requested_revision,
        pipe=pipe,
        cache_dir=cache_dir,
    )
    return str(rev) if rev else None


def resolve_preview_detail_auxiliary_revisions(
    *,
    backend: str,
    lcm_lora_repo: str | None,
    taesdxl_repo: str | None,
    lcm_lora_revision: str | None = None,
    taesdxl_revision: str | None = None,
    lcm_lora_loaded: bool = False,
    taesdxl_loaded: bool = False,
    taesdxl_vae: Any = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve offline HF commit SHAs for `lcm_lora_sdxl` and `taesdxl` under `diffusers`.

    Stays strictly `None` (with `loaded=False`) on CPU `--dry-run` / `--backend stub`
    so no HF/GPU provenance is fabricated.
    """
    is_diffusers = backend == "diffusers"
    lcm_rev = (
        resolve_hf_commit_hash(
            lcm_lora_repo,
            requested_revision=lcm_lora_revision,
            cache_dir=cache_dir,
        )
        if (is_diffusers and lcm_lora_repo and lcm_lora_loaded)
        else None
    )
    taesdxl_rev = (
        resolve_hf_commit_hash(
            taesdxl_repo,
            requested_revision=taesdxl_revision,
            pipe=taesdxl_vae,
            cache_dir=cache_dir,
        )
        if (is_diffusers and taesdxl_repo and taesdxl_loaded)
        else None
    )
    return {
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_lora_loaded) if is_diffusers else False,
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(taesdxl_loaded) if is_diffusers else False,
        },
    }


@dataclass(frozen=True)
class DetailPassOutput:
    rgba: ServerRgbaImage
    rgb_preview: bytes
    gpu_ms: float
    wall_ms: float
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str
    vae_active: str
    lora_active: bool
    scheduler_active: str
    steps_executed: int


class PreviewDetailBackend(Protocol):
    def load_models(self, config: PreviewDetailConfig) -> DetailBaseLoad: ...

    def run_pass(
        self,
        *,
        input_image: ServerRgbaImage,
        regions: list[LatentRegionSpec],
        condition: DetailSweepCondition,
        config: PreviewDetailConfig,
        stage_label: str,
    ) -> DetailPassOutput: ...

    def vae_manager_stats(self) -> dict[str, Any]: ...


# ---------------------------------------------------------------------------
# Deterministic #72/#75 3-Material Canvas Fixture Builder
# ---------------------------------------------------------------------------


def _rounded_rect_sdf(
    px: float,
    py: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
) -> float:
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hw = 0.5 * (x1 - x0) - radius
    hh = 0.5 * (y1 - y0) - radius
    qx = max(abs(px - cx) - hw, 0.0)
    qy = max(abs(py - cy) - hh, 0.0)
    return math.hypot(qx, qy) + min(max(abs(px - cx) - hw, abs(py - cy) - hh), 0.0) - radius


def render_three_material_canvas(
    size: int = DEFAULT_BASE_SIZE,
    *,
    global_prompt: str = DEFAULT_GLOBAL_PROMPT,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    wood_prompt: str = DEFAULT_WOOD_PROMPT,
    metal_prompt: str = DEFAULT_METAL_PROMPT,
    lace_prompt: str = DEFAULT_LACE_FLORAL_PROMPT,
    plain_cloth_prompt: str = DEFAULT_PLAIN_CLOTH_PROMPT,
) -> ThreeMaterialCanvasFixture:
    """Render deterministic #72/#75 3-material canvas (wood, metal, #FFD4D4 pink lace).

    Layout on a transparent `(size x size)` RGBA canvas with anti-aliased edges:
    - Left vertical band: rough wood fill (`#8B5A2B`)
    - Center vertical band: rough brushed-steel fill (`#B0B8C1`)
    - Right vertical band: exact `#FFD4D4` pale pink rough fill (shared between floral lace
      and plain cloth control)

    Step-2 incremental stroke adds a small localized gold accent stroke ONLY in the lower
    quarter of the center metal band; `untouched_mask` covers all foreground pixels in the
    wood band, the pink lace band, and the upper half of the metal band (with a generous
    buffer away from the added stroke).
    """
    if size < 32 or size > 2048:
        raise ValueError(f"Canvas size must be in [32, 2048], got {size}.")

    w = h = int(size)
    s = float(size)
    feather = max(1.0, s / 256.0)
    corner_r = max(2.0, 0.025 * s)

    # Three clearly separated vertical strips with comfortable margins
    y_top = int(round(0.12 * s))
    y_bot = int(round(0.88 * s))
    wood_bbox = (int(round(0.08 * s)), y_top, int(round(0.32 * s)), y_bot)
    metal_bbox = (int(round(0.38 * s)), y_top, int(round(0.62 * s)), y_bot)
    lace_bbox = (int(round(0.68 * s)), y_top, int(round(0.92 * s)), y_bot)

    base_buf = bytearray(w * h * 4)
    wood_mask = bytearray(w * h)
    metal_mask = bytearray(w * h)
    lace_mask = bytearray(w * h)

    bands = (
        (wood_bbox, WOOD_BASE_RGB, wood_mask),
        (metal_bbox, METAL_BASE_RGB, metal_mask),
        (lace_bbox, LACE_PINK_BASE_RGB, lace_mask),
    )

    for (bx0, by0, bx1, by1), (cr, cg, cb), mmask in bands:
        pad = int(math.ceil(feather)) + 1
        ry0 = max(0, by0 - pad)
        ry1 = min(h, by1 + pad)
        rx0 = max(0, bx0 - pad)
        rx1 = min(w, bx1 + pad)
        for y in range(ry0, ry1):
            py = y + 0.5
            row_off = y * w
            for x in range(rx0, rx1):
                px = x + 0.5
                sdf = _rounded_rect_sdf(px, py, float(bx0), float(by0), float(bx1), float(by1), corner_r)
                if sdf >= feather:
                    continue
                cov = 1.0 if sdf <= -feather else (feather - sdf) / (2.0 * feather)
                a = int(round(cov * 255.0))
                if a <= 0:
                    continue
                p_idx = row_off + x
                off = p_idx * 4
                base_buf[off] = cr
                base_buf[off + 1] = cg
                base_buf[off + 2] = cb
                base_buf[off + 3] = a
                mmask[p_idx] = 255

    # Step 2: add a small localized horizontal accent stroke near bottom of the center metal band
    step2_buf = bytearray(base_buf)
    mx0, my0, mx1, my1 = metal_bbox
    sx0 = mx0 + max(2, int(round(0.18 * (mx1 - mx0))))
    sx1 = mx1 - max(2, int(round(0.18 * (mx1 - mx0))))
    sy_center = int(round(my0 + 0.80 * (my1 - my0)))
    s_half_h = max(2, int(round(0.035 * (my1 - my0))))
    sy0 = max(my0 + 2, sy_center - s_half_h)
    sy1 = min(my1 - 2, sy_center + s_half_h)
    stroke_bbox = (sx0, sy0, sx1, sy1)

    touched_mask = bytearray(w * h)
    sr, sg, sb = STROKE_ACCENT_RGB
    for y in range(sy0, sy1):
        row_off = y * w
        for x in range(sx0, sx1):
            p_idx = row_off + x
            if metal_mask[p_idx] == 0:
                continue
            off = p_idx * 4
            if step2_buf[off + 3] == 0:
                continue
            step2_buf[off] = sr
            step2_buf[off + 1] = sg
            step2_buf[off + 2] = sb
            touched_mask[p_idx] = 255

    # Untouched mask: ALL wood pixels + ALL pink lace pixels + upper half of metal band
    untouched_mask = bytearray(w * h)
    metal_safe_y = int(round(my0 + 0.55 * (my1 - my0)))
    for y in range(h):
        row_off = y * w
        for x in range(w):
            p_idx = row_off + x
            if wood_mask[p_idx] > 0 or lace_mask[p_idx] > 0:
                untouched_mask[p_idx] = 255
            elif metal_mask[p_idx] > 0 and y < metal_safe_y:
                untouched_mask[p_idx] = 255

    return ThreeMaterialCanvasFixture(
        image=ServerRgbaImage(width=w, height=h, pixels=bytes(base_buf)),
        step2_image=ServerRgbaImage(width=w, height=h, pixels=bytes(step2_buf)),
        width=w,
        height=h,
        mat_wood_mask=bytes(wood_mask),
        mat_metal_mask=bytes(metal_mask),
        mat_lace_mask=bytes(lace_mask),
        untouched_mask=bytes(untouched_mask),
        touched_mask=bytes(touched_mask),
        wood_bbox=wood_bbox,
        metal_bbox=metal_bbox,
        lace_bbox=lace_bbox,
        stroke_bbox=stroke_bbox,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        wood_prompt=wood_prompt,
        metal_prompt=metal_prompt,
        lace_prompt=lace_prompt,
        plain_cloth_prompt=plain_cloth_prompt,
    )


def _clamp_u8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


# ---------------------------------------------------------------------------
# Zero-Dependency Deterministic CPU Stub Backend (`--dry-run` / `--backend stub`)
# ---------------------------------------------------------------------------


def _stub_detail_gain(condition: DetailSweepCondition, strength: float) -> float:
    """Deterministic texture sharpness gain modeling single-factor sweep trends in stub mode."""
    eff_steps = max(1, int(condition.num_inference_steps * strength))
    if condition.role == "finish":
        step_factor = 1.28
        cfg_factor = 1.12
    elif not condition.use_lcm_lora:
        step_factor = 0.70 + 0.065 * min(eff_steps, 10)
        cfg_factor = 0.96 + 0.035 * max(0.0, condition.guidance_scale - 1.0)
    else:
        step_factor = 0.50 + 0.14 * min(eff_steps, 6)
        cfg_factor = 0.88 + 0.18 * (condition.guidance_scale - 1.0)
    vae_factor = 0.84 if condition.vae_kind == "taesdxl" else 1.04
    res_factor = 1.0 if condition.size_tier == "base" else 1.16
    strength_factor = 1.0 + 0.40 * (strength - DEFAULT_STRENGTH)
    return max(0.25, min(1.85, step_factor * cfg_factor * vae_factor * res_factor * strength_factor))


class StubPreviewDetailBackend:
    """Deterministic pure-Python CPU stub backend for `--dry-run` and `--backend stub`."""

    def __init__(self, *, mode_label: str = "dry_run") -> None:
        self._mode_label = mode_label
        self._taesdxl_load_count = 0
        self._active_vae = "full"

    def load_models(self, config: PreviewDetailConfig) -> DetailBaseLoad:
        t0 = time.perf_counter()
        base_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._taesdxl_load_count = 1
        aux_revs = resolve_preview_detail_auxiliary_revisions(
            backend="stub",
            lcm_lora_repo=config.lcm_lora_repo,
            taesdxl_repo=config.taesdxl_repo,
            lcm_lora_revision=config.lcm_lora_revision,
            taesdxl_revision=config.taesdxl_revision,
            lcm_lora_loaded=False,
            taesdxl_loaded=False,
        )
        return DetailBaseLoad(
            execution_mode=self._mode_label,
            real_gpu_verified=False,
            disclaimer=(
                "Simulated CPU stub/dry-run output; NOT real SDXL / LCM-LoRA / TAESDXL "
                "image quality or timing on NVIDIA A100/H100."
            ),
            pipeline_class="StubPreviewDetailPipeline",
            resolved_model_revision=None,
            tf32_enabled=False,
            gpu={
                "available": False,
                "device": "cpu-stub",
                "device_index": None,
                "device_name": "cpu-stub (no NVIDIA GPU)",
                "gpu_policy_matched": None,
                "total_memory_bytes": 0,
                "driver_version": None,
                "cuda_version": None,
                "cudnn_version": None,
            },
            cold_base_load={
                "wall_ms": base_ms,
                "gpu_memory_allocated_bytes": 0,
                "gpu_memory_peak_bytes": 0,
                "gpu_memory_reserved_peak_bytes": 0,
            },
            cold_lcm_lora_load={
                "wall_ms": 0.0,
                "lcm_lora_repo": config.lcm_lora_repo,
                "adapter_name": "lcm",
                "resolved_revision": None,
                "gpu_memory_allocated_bytes": 0,
            },
            cold_taesdxl_load={
                "wall_ms": 0.0,
                "taesdxl_repo": config.taesdxl_repo,
                "load_count": self._taesdxl_load_count,
                "resolved_revision": None,
                "gpu_memory_allocated_bytes": 0,
            },
            auxiliary_model_revisions=aux_revs,
        )

    def vae_manager_stats(self) -> dict[str, Any]:
        return {
            "taesdxl_repo": DEFAULT_TAESDXL_REPO,
            "is_loaded": self._taesdxl_load_count > 0,
            "active_vae": self._active_vae,
            "load_count": self._taesdxl_load_count,
            "weights_reloaded": self._taesdxl_load_count > 1,
        }

    def run_pass(
        self,
        *,
        input_image: ServerRgbaImage,
        regions: list[LatentRegionSpec],
        condition: DetailSweepCondition,
        config: PreviewDetailConfig,
        stage_label: str,
    ) -> DetailPassOutput:
        t0 = time.perf_counter()
        self._active_vae = "tiny" if condition.vae_kind == "taesdxl" else "full"
        w, h = input_image.width, input_image.height
        rgb_in = server_composite_rgba_over_rgb(input_image, config.background_rgb)
        out_rgb = bytearray(rgb_in)

        eff_strength = condition.resolve_strength(config)
        gain = _stub_detail_gain(condition, eff_strength)
        sig = hashlib.sha256(
            f"{condition.condition_id}|{config.seed}|{eff_strength:.4f}".encode("utf-8")
        ).digest()
        phase = (sig[0] / 255.0) * math.tau
        scale_f = max(1.0, float(w) / 128.0)

        for reg in regions:
            pl = reg.prompt.lower()
            mask = reg.mask_weights

            # Compute active bounding box for fast per-region synthesis
            min_x, max_x = w, -1
            min_y, max_y = h, -1
            for y in range(h):
                row_off = y * w
                for x in range(w):
                    if mask[row_off + x] > 0:
                        if x < min_x:
                            min_x = x
                        if x > max_x:
                            max_x = x
                        if y < min_y:
                            min_y = y
                        if y > max_y:
                            max_y = y
            if max_x < min_x:
                continue
            bw = max(1, max_x - min_x + 1)
            bh = max(1, max_y - min_y + 1)

            is_plain = "plain" in pl or "unpatterned" in pl or "no floral" in pl
            is_lace = ("lace" in pl or "floral" in pl) and not is_plain
            is_wood = "wood" in pl or "grain" in pl or "timber" in pl
            is_metal = "metal" in pl or "steel" in pl or "specular" in pl

            for y in range(min_y, max_y + 1):
                row_off = y * w
                ny = (y - min_y) / float(bh)
                for x in range(min_x, max_x + 1):
                    p_idx = row_off + x
                    if mask[p_idx] == 0:
                        continue
                    off = p_idx * 3
                    r0 = rgb_in[off]
                    g0 = rgb_in[off + 1]
                    b0 = rgb_in[off + 2]
                    nx = (x - min_x) / float(bw)

                    if is_lace:
                        # Ornate floral rosettes + openwork mesh centered around #FFD4D4
                        cell = max(6.0, 10.0 * scale_f)
                        u = ((x - min_x) % cell) / cell - 0.5
                        v = ((y - min_y) % cell) / cell - 0.5
                        rad = math.hypot(u, v)
                        ang = math.atan2(v, u)
                        petal = math.cos(5.0 * ang + phase) * math.exp(-((rad - 0.28) ** 2) / 0.018)
                        mesh_period = max(3.0, 3.0 * scale_f)
                        mesh = math.sin(x * math.tau / mesh_period) * math.sin(
                            y * math.tau / mesh_period
                        )
                        delta = (28.0 * petal + 12.0 * mesh) * gain
                        # Keep pink base color intact while adding crisp white/rose floral contrast
                        out_rgb[off] = _clamp_u8(r0 + delta * 0.55)
                        out_rgb[off + 1] = _clamp_u8(g0 + delta * 0.95)
                        out_rgb[off + 2] = _clamp_u8(b0 + delta * 0.85)
                    elif is_plain:
                        # Smooth low-frequency cloth shading only (zero high-freq pattern)
                        shade = 8.0 * math.sin(nx * math.pi) - 4.0
                        out_rgb[off] = _clamp_u8(r0 + shade * 0.4)
                        out_rgb[off + 1] = _clamp_u8(g0 + shade * 0.6)
                        out_rgb[off + 2] = _clamp_u8(b0 + shade * 0.6)
                    elif is_wood:
                        # Directional horizontal wood grain fibers (strong Gy, subtle Gx)
                        period_y = max(4.5, 5.0 * scale_f)
                        wobble = 0.12 * math.sin(nx * math.pi + phase)
                        phase_y = ((y - min_y) / period_y + wobble) * math.tau
                        grain = math.sin(phase_y) + 0.35 * math.sin(phase_y * 2.0 + 0.7)
                        delta = 24.0 * grain * gain
                        out_rgb[off] = _clamp_u8(r0 + delta * 1.05)
                        out_rgb[off + 1] = _clamp_u8(g0 + delta * 0.82)
                        out_rgb[off + 2] = _clamp_u8(b0 + delta * 0.52)
                    elif is_metal:
                        # Metallic shading + crisp bright beveled rim highlights
                        dx_edge = min(x - min_x, max_x - x)
                        dy_edge = min(y - min_y, max_y - y)
                        edge_dist = min(dx_edge, dy_edge)
                        rim_band = max(2, int(round(0.08 * min(bw, bh))))
                        # Dark reflection trough in core + bright specular highlight along bevel rim
                        reflection = -34.0 * math.sin((nx * 1.8 + ny * 0.4) * math.pi)
                        rim_boost = (
                            74.0 * math.exp(-float(edge_dist) / max(1.0, 0.55 * rim_band))
                            if edge_dist <= rim_band
                            else 0.0
                        )
                        diag_glint = 42.0 * math.exp(-((nx + ny - 0.85) ** 2) / 0.008)
                        delta = (reflection + rim_boost + diag_glint) * min(1.35, gain)
                        out_rgb[off] = _clamp_u8(r0 + delta * 0.96)
                        out_rgb[off + 1] = _clamp_u8(g0 + delta * 1.00)
                        out_rgb[off + 2] = _clamp_u8(b0 + delta * 1.08)

        out_rgba = compose_output_rgba(input_image, bytes(out_rgb), region_mask_weights=None)
        preview_rgb = server_composite_rgba_over_rgb(out_rgba, config.background_rgb)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        eff_steps = max(1, int(condition.num_inference_steps * eff_strength))
        return DetailPassOutput(
            rgba=out_rgba,
            rgb_preview=preview_rgb,
            gpu_ms=wall_ms,
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_stub",
            vae_active=self._active_vae,
            lora_active=condition.use_lcm_lora,
            scheduler_active=condition.scheduler,
            steps_executed=eff_steps,
        )


# ---------------------------------------------------------------------------
# Real NVIDIA A100/H100 Diffusers Backend (`--backend diffusers --device cuda`)
# ---------------------------------------------------------------------------


class DiffusersPreviewDetailBackend:
    """Real Diffusers SDXL + LCM-LoRA + TAESDXL + Latent MultiDiffusion backend for A100/H100."""

    def __init__(
        self,
        *,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe: Any | None = None
        self._schedulers: dict[str, Any] = {}
        self._base_scheduler_config: Any | None = None
        self._vae_manager: TinyVaePreviewManager | None = None
        self._torch_dtype: Any | None = None
        self._device: str = "cuda"
        self._lora_enabled: bool = False
        self._active_scheduler: str = "euler"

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
            raise EnvironmentPolicyError(
                f"Required GPU inference packages are not installed: {', '.join(missing)}.",
                stage="import_dependencies",
                details={"missing_packages": missing},
                remediation=(
                    "Install PyTorch CUDA + experiments/requirements-gpu.txt on NVIDIA A100/H100, "
                    "or run with --dry-run / --backend stub on CPU."
                ),
            )
        return torch_mod, diffusers_mod, pil_mod

    def _build_scheduler(self, scheduler_name: str) -> Any:
        assert self._diffusers is not None and self._base_scheduler_config is not None
        if scheduler_name == "euler":
            return self._diffusers.EulerDiscreteScheduler.from_config(
                self._base_scheduler_config
            )
        if scheduler_name == "lcm":
            return self._diffusers.LCMScheduler.from_config(self._base_scheduler_config)
        if scheduler_name == "dpmpp_2m_karras":
            dpmpp_cls = getattr(self._diffusers, "DPMSolverMultistepScheduler", None)
            if dpmpp_cls is None:
                raise InferenceRuntimeError(
                    "Diffusers DPMSolverMultistepScheduler is unavailable for "
                    "scheduler 'dpmpp_2m_karras'.",
                    stage="configure_scheduler",
                    details={"scheduler": scheduler_name},
                )
            return dpmpp_cls.from_config(
                self._base_scheduler_config,
                use_karras_sigmas=True,
            )
        raise ValidationError(
            f"Unsupported scheduler '{scheduler_name}'.",
            stage="configure_scheduler",
            details={"scheduler": scheduler_name},
        )

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def load_models(self, config: PreviewDetailConfig) -> DetailBaseLoad:
        torch_mod, diffusers_mod, pil_mod = self._import_deps()
        self._torch = torch_mod
        self._diffusers = diffusers_mod
        self._pil_image = pil_mod
        self._device = config.device

        if config.device == "cuda":
            if not torch_mod.cuda.is_available():
                raise EnvironmentPolicyError(
                    "CUDA is not available on this host.",
                    stage="cuda_check",
                    remediation="Run on NVIDIA A100/H100 or pass --dry-run / --backend stub.",
                )
            device_name = str(torch_mod.cuda.get_device_name(0))
            matched = check_allowed_gpu_name(device_name)
            props = torch_mod.cuda.get_device_properties(0)
            total_mem = int(getattr(props, "total_memory", 0))
            cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
            cudnn_mod = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
            cudnn_ver = (
                cudnn_mod.version()
                if (cudnn_mod is not None and hasattr(cudnn_mod, "version"))
                else None
            )

            tf32_enabled = False
            cuda_backend = getattr(getattr(torch_mod, "backends", None), "cuda", None)
            if cuda_backend is not None and hasattr(cuda_backend, "matmul"):
                cuda_backend.matmul.allow_tf32 = True
                tf32_enabled = True

            gpu_info: dict[str, Any] = {
                "available": True,
                "device": "cuda:0",
                "device_index": 0,
                "device_name": device_name,
                "gpu_policy_matched": matched,
                "total_memory_bytes": total_mem,
                "driver_version": _query_nvidia_driver_version(),
                "cuda_version": str(cuda_ver) if cuda_ver is not None else None,
                "cudnn_version": str(cudnn_ver) if cudnn_ver is not None else None,
            }
            real_gpu_verified = True
            disclaimer: str | None = None
        else:
            gpu_info = {
                "available": False,
                "device": config.device,
                "device_index": None,
                "device_name": config.device,
                "gpu_policy_matched": None,
                "total_memory_bytes": 0,
                "driver_version": None,
                "cuda_version": None,
                "cudnn_version": None,
            }
            tf32_enabled = False
            real_gpu_verified = False
            disclaimer = "Executed on non-CUDA device; NOT verified on NVIDIA A100/H100."

        dtype_map = {
            "bf16": torch_mod.bfloat16,
            "fp16": torch_mod.float16,
            "fp32": torch_mod.float32,
        }
        torch_dtype = dtype_map[config.dtype]
        self._torch_dtype = torch_dtype

        if config.device == "cuda":
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

        # 1. Cold base SDXL load
        t0 = time.perf_counter()
        try:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "use_safetensors": True,
                "local_files_only": config.local_files_only,
                "add_watermarker": False,
            }
            if config.model_revision:
                load_kwargs["revision"] = config.model_revision
            if config.variant and config.variant.lower() != "none":
                load_kwargs["variant"] = config.variant
            if config.vae_id:
                load_kwargs["vae"] = diffusers_mod.AutoencoderKL.from_pretrained(
                    config.vae_id,
                    torch_dtype=torch_dtype,
                    local_files_only=config.local_files_only,
                )
            pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained(
                config.model_id, **load_kwargs
            )
            base_sched_cfg = pipe.scheduler.config
            self._base_scheduler_config = base_sched_cfg
            self._schedulers = {
                "euler": self._build_scheduler("euler"),
                "lcm": self._build_scheduler("lcm"),
            }
            if getattr(diffusers_mod, "DPMSolverMultistepScheduler", None) is not None:
                self._schedulers["dpmpp_2m_karras"] = self._build_scheduler(
                    "dpmpp_2m_karras"
                )
            pipe.scheduler = self._schedulers["euler"]
            # Explicitly cast all components (including fp16 variant text_encoder_2) to target dtype
            pipe = pipe.to(device=config.device, dtype=torch_dtype)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if config.device == "cuda":
                    gc.collect()
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM loading base SDXL '{config.model_id}': {exc}",
                    stage="cold_base_load",
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Failed to load base SDXL '{config.model_id}': {exc}",
                stage="cold_base_load",
            ) from exc

        base_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        base_alloc = int(torch_mod.cuda.memory_allocated(0)) if config.device == "cuda" else 0
        base_peak = int(torch_mod.cuda.max_memory_allocated(0)) if config.device == "cuda" else 0
        base_res_peak = (
            int(torch_mod.cuda.max_memory_reserved(0)) if config.device == "cuda" else 0
        )

        # 2. Cold LCM-LoRA load onto resident UNet (kept unfused for O(1) toggle)
        t1 = time.perf_counter()
        try:
            lora_kwargs: dict[str, Any] = {
                "adapter_name": "lcm",
                "local_files_only": config.local_files_only,
            }
            if config.local_files_only:
                lora_kwargs["weight_name"] = "pytorch_lora_weights.safetensors"
            if config.lcm_lora_revision:
                lora_kwargs["revision"] = config.lcm_lora_revision
            pipe.load_lora_weights(config.lcm_lora_repo, **lora_kwargs)
            pipe.disable_lora()
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if config.device == "cuda":
                    gc.collect()
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM loading LCM-LoRA '{config.lcm_lora_repo}': {exc}",
                    stage="cold_lcm_lora_load",
                ) from exc
            raise InferenceRuntimeError(
                f"Failed to load LCM-LoRA '{config.lcm_lora_repo}': {exc}",
                stage="cold_lcm_lora_load",
            ) from exc

        lora_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        lora_alloc = int(torch_mod.cuda.memory_allocated(0)) if config.device == "cuda" else 0

        # 3. Cold TAESDXL load via TinyVaePreviewManager (zero reload during swaps)
        vae_mgr = TinyVaePreviewManager(
            taesdxl_repo=config.taesdxl_repo,
            revision=config.taesdxl_revision,
            local_files_only=config.local_files_only,
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
        )
        try:
            taesdxl_ms = vae_mgr.load_tiny_vae(
                pipe,
                device=config.device,
                torch_dtype=torch_dtype,
            )
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if config.device == "cuda":
                    gc.collect()
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM loading TAESDXL '{config.taesdxl_repo}': {exc}",
                    stage="cold_taesdxl_load",
                ) from exc
            raise InferenceRuntimeError(
                f"Failed to load TAESDXL '{config.taesdxl_repo}': {exc}",
                stage="cold_taesdxl_load",
            ) from exc

        taesdxl_alloc = int(torch_mod.cuda.memory_allocated(0)) if config.device == "cuda" else 0

        self._pipe = pipe
        self._vae_manager = vae_mgr
        self._lora_enabled = False
        self._active_scheduler = "euler"

        resolved_rev = resolve_preview_detail_model_revision(
            backend="diffusers",
            model_id=config.model_id,
            requested_revision=config.model_revision,
            pipe=pipe,
        )
        aux_revs = resolve_preview_detail_auxiliary_revisions(
            backend="diffusers",
            lcm_lora_repo=config.lcm_lora_repo,
            taesdxl_repo=config.taesdxl_repo,
            lcm_lora_revision=config.lcm_lora_revision,
            taesdxl_revision=config.taesdxl_revision,
            lcm_lora_loaded=True,
            taesdxl_loaded=vae_mgr.is_loaded,
            taesdxl_vae=vae_mgr.tiny_vae,
        )

        return DetailBaseLoad(
            execution_mode="gpu_diffusers" if config.device == "cuda" else "cpu_diffusers",
            real_gpu_verified=real_gpu_verified,
            disclaimer=disclaimer,
            pipeline_class=type(pipe).__name__,
            resolved_model_revision=resolved_rev,
            tf32_enabled=tf32_enabled,
            gpu=gpu_info,
            cold_base_load={
                "wall_ms": base_ms,
                "gpu_memory_allocated_bytes": base_alloc,
                "gpu_memory_peak_bytes": base_peak,
                "gpu_memory_reserved_peak_bytes": base_res_peak,
            },
            cold_lcm_lora_load={
                "wall_ms": lora_ms,
                "lcm_lora_repo": config.lcm_lora_repo,
                "adapter_name": "lcm",
                "resolved_revision": aux_revs["lcm_lora_sdxl"]["revision"],
                "gpu_memory_allocated_bytes": lora_alloc,
            },
            cold_taesdxl_load={
                "wall_ms": taesdxl_ms,
                "taesdxl_repo": config.taesdxl_repo,
                "load_count": vae_mgr.load_count,
                "resolved_revision": aux_revs["taesdxl"]["revision"],
                "gpu_memory_allocated_bytes": taesdxl_alloc,
            },
            auxiliary_model_revisions=aux_revs,
        )

    def vae_manager_stats(self) -> dict[str, Any]:
        if self._vae_manager is None:
            return {"is_loaded": False, "load_count": 0, "weights_reloaded": False}
        return self._vae_manager.stats()

    def _configure_for_condition(self, condition: DetailSweepCondition) -> None:
        assert self._pipe is not None and self._vae_manager is not None
        pipe = self._pipe

        # Toggle LCM-LoRA cleanly without reloading weights
        if condition.use_lcm_lora and not self._lora_enabled:
            pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["lcm"], adapter_weights=[1.0])
            self._lora_enabled = True
        elif not condition.use_lcm_lora and self._lora_enabled:
            pipe.disable_lora()
            self._lora_enabled = False

        # Swap scheduler cleanly without reloading base SDXL weights
        scheduler_obj = self._schedulers.get(condition.scheduler)
        if scheduler_obj is None:
            scheduler_obj = self._build_scheduler(condition.scheduler)
            self._schedulers[condition.scheduler] = scheduler_obj
        if condition.scheduler != self._active_scheduler or pipe.scheduler is not scheduler_obj:
            pipe.scheduler = scheduler_obj
            self._active_scheduler = condition.scheduler

        # Swap VAE (zero weight reload via TinyVaePreviewManager)
        if condition.vae_kind == "taesdxl":
            self._vae_manager.use_preview_vae(pipe)
        else:
            self._vae_manager.use_finish_vae(pipe)

    def run_pass(
        self,
        *,
        input_image: ServerRgbaImage,
        regions: list[LatentRegionSpec],
        condition: DetailSweepCondition,
        config: PreviewDetailConfig,
        stage_label: str,
    ) -> DetailPassOutput:
        assert self._pipe is not None and self._torch is not None and self._vae_manager is not None
        self._configure_for_condition(condition)
        eff_strength = condition.resolve_strength(config)

        try:
            out_rgba, md_res = run_latent_multidiffusion_rgba(
                self._pipe,
                image=input_image,
                regions=regions,
                global_prompt=config.global_prompt,
                negative_prompt=config.negative_prompt,
                region_mask_weights=None,
                strength=eff_strength,
                num_inference_steps=condition.num_inference_steps,
                guidance_scale=condition.guidance_scale,
                seed=config.seed,
                latent_feather_px=config.latent_feather_px,
                background_rgb=config.background_rgb,
                device=self._device,
                torch_dtype=self._torch_dtype,
                cancel_event=threading.Event(),
                torch_module=self._torch,
                pil_image_module=self._pil_image,
            )
        except BaseException as exc:
            if self._is_oom(self._torch, exc):
                if self._device == "cuda":
                    gc.collect()
                    self._torch.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM during {stage_label} ({condition.condition_id}): {exc}",
                    stage=stage_label,
                    details={"condition_id": condition.condition_id},
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Inference failed during {stage_label} ({condition.condition_id}): {exc}",
                stage=stage_label,
                details={"condition_id": condition.condition_id},
            ) from exc

        preview_rgb = server_composite_rgba_over_rgb(out_rgba, config.background_rgb)
        return DetailPassOutput(
            rgba=out_rgba,
            rgb_preview=preview_rgb,
            gpu_ms=md_res.gpu_ms,
            wall_ms=md_res.wall_ms,
            peak_gpu_memory_bytes=md_res.peak_vram_allocated_bytes,
            peak_gpu_memory_reserved_bytes=md_res.peak_vram_reserved_bytes,
            timing_method=md_res.timing_method,
            vae_active=self._vae_manager.active_vae,
            lora_active=self._lora_enabled,
            scheduler_active=self._active_scheduler,
            steps_executed=md_res.steps_executed,
        )


# ---------------------------------------------------------------------------
# Validation, Invariants, Contact Sheet (1x + Zoomed Crops), & Markdown Report
# ---------------------------------------------------------------------------


def validate_preview_detail_config(
    config: PreviewDetailConfig,
) -> tuple[DetailSweepCondition, ...]:
    if not (32 <= config.base_size <= 2048):
        raise ValidationError(
            f"--base-size must be in [32, 2048], got {config.base_size}.",
            stage="validate_config",
        )
    if not (32 <= config.high_size <= 2048):
        raise ValidationError(
            f"--high-size must be in [32, 2048], got {config.high_size}.",
            stage="validate_config",
        )
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError(
            f"--strength must be in (0.0, 1.0], got {config.strength}.",
            stage="validate_config",
        )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported --dtype '{config.dtype}'. Choices: {', '.join(VALID_DTYPES)}.",
            stage="validate_config",
        )
    if config.backend not in ("auto", "diffusers", "dry-run", "stub"):
        raise ValidationError(
            f"Unsupported --backend '{config.backend}'.",
            stage="validate_config",
        )
    if config.latent_feather_px < 0:
        raise ValidationError("--latent-feather-px must be >= 0.", stage="validate_config")
    if not (32 <= config.tile_size <= 512):
        raise ValidationError("--tile-size must be in [32, 512].", stage="validate_config")

    all_conds = build_detail_sweep_conditions(
        full_steps_cfg_grid=config.full_steps_cfg_grid,
        include_strength_sweep=config.include_strength_sweep,
        include_nonlcm_preview_sweep=config.include_nonlcm_preview_sweep,
        include_texture_prior_comparison=config.include_texture_prior_comparison,
    )
    known_conds = build_detail_sweep_conditions(
        full_steps_cfg_grid=config.full_steps_cfg_grid,
        include_strength_sweep=True,
        include_nonlcm_preview_sweep=True,
        include_texture_prior_comparison=True,
    )
    by_id = {c.condition_id: c for c in known_conds}

    if config.conditions is not None:
        chosen: list[DetailSweepCondition] = []
        seen: set[str] = set()
        for cid in config.conditions:
            if cid not in by_id:
                raise ValidationError(
                    f"Unknown condition '{cid}'. Valid: {', '.join(by_id)}.",
                    stage="validate_config",
                )
            if cid not in seen:
                chosen.append(by_id[cid])
                seen.add(cid)
        selected = tuple(chosen)
    else:
        selected = all_conds

    if not selected:
        raise ValidationError("At least one sweep condition must be selected.", stage="validate_config")

    for cond in selected:
        eff_strength = cond.resolve_strength(config)
        if not (0.0 < eff_strength <= 1.0):
            raise ValidationError(
                f"Strength must be in (0.0, 1.0], got {eff_strength} for '{cond.condition_id}'.",
                stage="validate_config",
            )
        if int(cond.num_inference_steps * eff_strength) < 1:
            raise ValidationError(
                f"Effective steps int({cond.num_inference_steps} * {eff_strength}) < 1 "
                f"for '{cond.condition_id}'.",
                stage="validate_config",
            )
    return selected


def _check_alpha_and_bg_invariants(
    input_img: ServerRgbaImage,
    output_img: ServerRgbaImage,
) -> dict[str, int]:
    in_px = input_img.pixels
    out_px = output_img.pixels
    transp_changed = 0
    alpha_mismatched = 0
    for off in range(0, len(in_px), 4):
        ia = in_px[off + 3]
        oa = out_px[off + 3]
        if ia != oa:
            alpha_mismatched += 1
        if ia == 0 and out_px[off : off + 4] != b"\x00\x00\x00\x00":
            transp_changed += 1
    return {
        "transparent_bg_changed_pixels": transp_changed,
        "alpha_mismatched_pixels": alpha_mismatched,
    }


def _crop_material_patch_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    bbox: tuple[int, int, int, int],
    *,
    include_rim: bool = False,
) -> tuple[bytes, int, int]:
    """Extract a tight square zoom crop inside (or centered on the rim of) a material band."""
    bx0, by0, bx1, by1 = bbox
    bw = max(8, bx1 - bx0)
    bh = max(8, by1 - by0)
    side = max(16, min(bw + (8 if include_rim else 0), bh, width, height))
    cx = (bx0 + bx1) // 2
    cy = (by0 + by1) // 2
    x0 = max(0, min(width - side, cx - side // 2))
    y0 = max(0, min(height - side, cy - side // 2))

    out = bytearray(side * side * 3)
    src_stride = width * 3
    dst_stride = side * 3
    for dy in range(side):
        src_off = (y0 + dy) * src_stride + x0 * 3
        dst_off = dy * dst_stride
        out[dst_off : dst_off + dst_stride] = rgb_bytes[src_off : src_off + dst_stride]
    return bytes(out), side, side


def _format_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _build_summary_markdown(manifest: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Issue #75 Preview Material-Detail Benchmark Summary")
    lines.append("")
    lines.append(f"- **Run ID**: `{manifest['run_id']}`")
    lines.append(f"- **Timestamp (UTC)**: `{manifest['timestamp_utc']}`")
    lines.append(f"- **Execution Mode**: `{manifest['execution_mode']}`")
    lines.append(f"- **Real GPU Verified**: `{manifest['real_gpu_verified']}`")
    lines.append(f"- **GPU**: `{manifest['gpu']['device_name']}`")
    aux_revs = manifest.get("auxiliary_model_revisions") or {}
    lcm_rev = (aux_revs.get("lcm_lora_sdxl") or {}).get("revision")
    tae_rev = (aux_revs.get("taesdxl") or {}).get("revision")
    lines.append(
        f"- **Model Provenance**: `{manifest['config']['model_id']}` "
        f"(`revision={manifest.get('model_revision')}`), "
        f"LCM-LoRA (`revision={lcm_rev}`), TAESDXL (`revision={tae_rev}`)"
    )
    lines.append(
        f"- **Fixed Controls**: `strength={manifest['config']['strength']}`, "
        f"`seed={manifest['config']['seed']}`, `dtype={manifest['config']['dtype']}`, "
        f"`repeats={manifest['config']['repeats']}`, "
        f"`enable_texture_prior={manifest['config'].get('enable_texture_prior', False)}`"
    )
    if manifest.get("disclaimer"):
        lines.append("")
        lines.append(f"> **Note**: {manifest['disclaimer']}")

    lines.append("")
    lines.append("## Cold Model Load")
    ml = manifest["model_load"]
    lines.append(
        f"- Base SDXL: `{ml['cold_base_load']['wall_ms']:.2f} ms` "
        f"(peak VRAM `{bytes_to_mib(ml['cold_base_load']['gpu_memory_peak_bytes']):.1f} MiB`)"
    )
    lines.append(f"- LCM-LoRA: `{ml['cold_lcm_lora_load']['wall_ms']:.2f} ms`")
    lines.append(
        f"- TAESDXL (`{ml['cold_taesdxl_load']['taesdxl_repo']}`): "
        f"`{ml['cold_taesdxl_load']['wall_ms']:.2f} ms` "
        f"(load_count=`{ml['cold_taesdxl_load']['load_count']}`)"
    )

    by_id = {c["condition_id"]: c for c in manifest["conditions"]}

    def _emit_sweep_table(title: str, cond_ids: list[str]) -> None:
        if not cond_ids:
            return
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Condition | Res | Steps (Eff) | Str | CFG | VAE | Prior | Cold ms | Warm Med ms | Warm P95 ms | "
            "Peak VRAM MiB | Lace HF | Wood Aniso | Metal Rim | Floral vs Plain Sep | Untouched Stability |"
        )
        lines.append(
            "| --- | --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for cid in cond_ids:
            rec = by_id.get(cid)
            if rec is None:
                continue
            prior_label = "Yes" if rec.get("texture_prior_applied") else "No"
            if rec["status"] != "ok":
                lines.append(
                    f"| `{cid}` | {rec['resolution']} | {rec['num_inference_steps']} ({rec['effective_steps']}) | "
                    f"{rec['strength']:.2f} | {rec['guidance_scale']} | {rec['vae_kind']} | {prior_label} | "
                    "FAILED | - | - | - | - | - | - | - | - |"
                )
                continue
            tm = rec["timings"]
            vr = rec["vram"]
            sm = rec["detail_report"]["summary"]
            lines.append(
                f"| `{cid}` | {rec['resolution']} | {rec['num_inference_steps']} ({rec['effective_steps']}) | "
                f"{rec['strength']:.2f} | {rec['guidance_scale']:.1f} | {rec['vae_kind']} | {prior_label} | "
                f"{_format_float(tm['cold_gpu_ms'], 2)} | {_format_float(tm['median_warm_gpu_ms'], 2)} | "
                f"{_format_float(tm['p95_warm_gpu_ms'], 2)} | {_format_float(vr['peak_allocated_mib'], 1)} | "
                f"{_format_float(sm['lace_high_freq_energy'], 4)} | "
                f"{_format_float(sm['wood_directional_anisotropy'], 4)} | "
                f"{_format_float(sm['metal_rim_specular_score'], 4)} | "
                f"{_format_float(sm['contrast_pair_separability'], 4)} | "
                f"{_format_float(sm['untouched_stability_score'], 4)} |"
            )

    sweeps = manifest["sweeps"]
    cfg_m = manifest["config"]
    bsz = cfg_m["base_size"]
    hsz = cfg_m["high_size"]
    st_val = cfg_m["strength"]
    _emit_sweep_table(
        f"Sweep 1: LCM Steps & CFG ({bsz}x{bsz}, strength={st_val} fixed)", sweeps["steps_cfg"]
    )
    _emit_sweep_table("Sweep 2: TAESDXL vs Full SDXL VAE", sweeps["vae"])
    _emit_sweep_table(
        f"Sweep 3: {bsz}x{bsz} vs {hsz}x{hsz} Resolution", sweeps["resolution"]
    )
    _emit_sweep_table("Sweep 4: Preview vs Manual Finish Side-by-Side", sweeps["preview_vs_finish"])
    _emit_sweep_table(
        f"Sweep 5: Full SDXL VAE + Higher Preview Strength ({bsz}x{bsz})",
        sweeps.get("strength_vae", []),
    )
    _emit_sweep_table(
        f"Sweep 6: Fast Non-LCM High-CFG Preview (DPM++ 2M Karras, Full VAE, {bsz}x{bsz})",
        sweeps.get("nonlcm_preview", []),
    )
    _emit_sweep_table(
        f"Sweep 7: Flat-Region Material Texture Prior ({bsz}x{bsz})",
        sweeps.get("texture_prior", []),
    )

    lines.append("")
    lines.append("## Invariants & Artifacts")
    inv_ok = all(
        c.get("status") == "ok"
        and c["invariants"]["transparent_bg_changed_pixels"] == 0
        and c["invariants"]["alpha_mismatched_pixels"] == 0
        for c in manifest["conditions"]
    )
    lines.append(f"- Strict alpha & transparent-background invariance (0px changed): `{inv_ok}`")
    prior_cids = [c["condition_id"] for c in manifest["conditions"] if c.get("texture_prior_applied")]
    lines.append(
        f"- `texture_prior_applied` conditions ({len(prior_cids)}/{len(manifest['conditions'])}): "
        f"`{', '.join(prior_cids) if prior_cids else 'none'}`"
    )
    for k, v in manifest["artifacts"].items():
        if k in ("png_files", "sha256"):
            continue
        lines.append(f"- `{k}`: `{v}`")
    png_files = manifest["artifacts"].get("png_files") or []
    lines.append(f"- Recorded PNG artifacts with SHA-256: `{len(png_files)}`")
    lines.append("")
    return "\n".join(lines)


def _resolve_backend(
    config: PreviewDetailConfig,
    explicit_backend: PreviewDetailBackend | None,
) -> PreviewDetailBackend:
    if explicit_backend is not None:
        return explicit_backend
    if config.backend == "dry-run":
        return StubPreviewDetailBackend(mode_label="dry_run")
    if config.backend == "stub":
        return StubPreviewDetailBackend(mode_label="cpu_stub")
    if config.backend == "diffusers":
        return DiffusersPreviewDetailBackend()
    # auto: try diffusers if CUDA torch is available, otherwise raise policy guidance
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return DiffusersPreviewDetailBackend()
    except ImportError:
        pass
    raise EnvironmentPolicyError(
        "No CUDA GPU / Diffusers environment available in --backend auto.",
        stage="backend_selection",
        remediation="Pass --dry-run or --backend stub on CPU, or run on an NVIDIA A100/H100 VM.",
    )


def _resolve_effective_device(
    config: PreviewDetailConfig,
    active_backend: PreviewDetailBackend | None = None,
) -> str:
    """Resolve honest execution device for config and active backend.

    Dry-run and CPU stub executions never touch CUDA and must record `"cpu"`
    in `manifest["config"]["device"]`, whereas real Diffusers runs preserve
    the requested device (defaulting to `"cuda"` for A100/H100).
    """
    if config.backend in ("dry-run", "stub") or isinstance(
        active_backend, StubPreviewDetailBackend
    ):
        return "cpu"
    return config.device or "cuda"


def run_preview_detail_benchmark(
    config: PreviewDetailConfig,
    *,
    backend: PreviewDetailBackend | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    """Execute the full Issue #75 single-factor preview material-detail benchmark."""
    ts_utc = datetime.now(timezone.utc)
    run_id = config.run_id or f"run-{ts_utc.strftime('%Y%m%dT%H%M%SZ')}"
    run_dir = config.output_dir if config.flat_output else (config.output_dir / run_id)

    try:
        selected_conditions = validate_preview_detail_config(config)
        active_backend = _resolve_backend(config, backend)
        effective_device = _resolve_effective_device(config, active_backend)
        if config.device != effective_device:
            config = replace(config, device=effective_device)
        load_info = active_backend.load_models(config)
    except BaselineError as exc:
        err_manifest = {
            "issue": 75,
            "parent_issue": 72,
            "run_id": run_id,
            "timestamp_utc": ts_utc.isoformat(),
            "status": "error",
            "execution_mode": "dry_run" if config.backend in ("dry-run", "stub") else "gpu_diffusers",
            "real_gpu_verified": False,
            "error": exc.to_dict(),
        }
        return exc.exit_code, err_manifest, None

    run_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir = run_dir / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Build deterministic #72/#75 3-material fixtures for each needed resolution
    needed_sizes = sorted({cond.resolve_size(config) for cond in selected_conditions})
    fixtures_by_size: dict[int, ThreeMaterialCanvasFixture] = {}
    input_artifacts: dict[str, str] = {}
    png_artifact_records: list[dict[str, Any]] = []
    png_sha256_by_relpath: dict[str, str] = {}

    def _write_and_record_png(
        png_path: Path,
        width: int,
        height: int,
        pixels: bytes,
        *,
        color_type: int,
        kind: str,
        condition_id: str | None = None,
    ) -> str:
        write_png_file(png_path, width, height, pixels, color_type=color_type)
        digest = sha256_file(png_path)
        rel_path = png_path.relative_to(run_dir).as_posix()
        png_artifact_records.append(
            {
                "path": str(png_path),
                "relative_path": rel_path,
                "kind": kind,
                "condition_id": condition_id,
                "width": width,
                "height": height,
                "sha256": digest,
            }
        )
        png_sha256_by_relpath[rel_path] = digest
        return digest

    for sz in needed_sizes:
        fx = render_three_material_canvas(
            size=sz,
            global_prompt=config.global_prompt,
            negative_prompt=config.negative_prompt,
            wood_prompt=config.wood_prompt,
            metal_prompt=config.metal_prompt,
            lace_prompt=config.lace_prompt,
            plain_cloth_prompt=config.plain_cloth_prompt,
        )
        fixtures_by_size[sz] = fx
        base_png = outputs_dir / f"input_3mat_{sz}_step1.png"
        step2_png = outputs_dir / f"input_3mat_{sz}_step2.png"
        _write_and_record_png(
            base_png,
            fx.width,
            fx.height,
            fx.image.pixels,
            color_type=6,
            kind="input_step1",
        )
        _write_and_record_png(
            step2_png,
            fx.width,
            fx.height,
            fx.step2_image.pixels,
            color_type=6,
            kind="input_step2",
        )
        input_artifacts[f"input_base_{sz}_png"] = str(base_png)
        input_artifacts[f"input_step2_{sz}_png"] = str(step2_png)

    condition_records: list[dict[str, Any]] = []
    # Keep preview RGBs + bboxes for assembling the 1x + zoomed-crops contact sheet
    sheet_entries: list[tuple[DetailSweepCondition, ThreeMaterialCanvasFixture, bytes | None, bytes | None]] = []

    for cond in selected_conditions:
        sz = cond.resolve_size(config)
        cond_strength = cond.resolve_strength(config)
        cond_eff_steps = int(cond.num_inference_steps * cond_strength)
        cond_enable_prior = cond.resolve_enable_texture_prior(config)
        fx = fixtures_by_size[sz]
        floral_regions = [
            LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
            LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
            LatentRegionSpec("mat_lace", fx.lace_prompt, fx.mat_lace_mask),
        ]
        plain_regions = [
            LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
            LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
            LatentRegionSpec("mat_lace", fx.plain_cloth_prompt, fx.mat_lace_mask),
        ]

        floral_prior_res: MaterialTexturePriorResult | None = None
        plain_prior_res: MaterialTexturePriorResult | None = None
        step2_prior_res: MaterialTexturePriorResult | None = None
        if cond_enable_prior:
            floral_prior_res = apply_material_texture_prior_with_report(
                fx.image,
                floral_regions,
                enable_texture_prior=True,
            )
            plain_prior_res = apply_material_texture_prior_with_report(
                fx.image,
                plain_regions,
                enable_texture_prior=True,
            )
            step2_prior_res = apply_material_texture_prior_with_report(
                fx.step2_image,
                floral_regions,
                enable_texture_prior=True,
            )
            floral_input_image = floral_prior_res.image
            plain_input_image = plain_prior_res.image
            step2_input_image = step2_prior_res.image
            texture_prior_applied = bool(floral_prior_res.applied)
            texture_prior_report: dict[str, Any] | None = {
                "floral": floral_prior_res.to_telemetry_dict(),
                "plain_control": plain_prior_res.to_telemetry_dict(),
                "step2": step2_prior_res.to_telemetry_dict(),
            }
        else:
            floral_input_image = fx.image
            plain_input_image = fx.image
            step2_input_image = fx.step2_image
            texture_prior_applied = False
            texture_prior_report = None

        try:
            cold_gpu_ms: float | None = None
            cold_wall_ms: float | None = None
            peak_alloc = 0
            peak_reserved = 0
            timing_method = "unknown"

            # 1) Cold / warmup pass separated from warm steady-state repeats
            if config.warmup:
                cold_res = active_backend.run_pass(
                    input_image=floral_input_image,
                    regions=floral_regions,
                    condition=cond,
                    config=config,
                    stage_label=f"{cond.condition_id}:cold",
                )
                cold_gpu_ms = cold_res.gpu_ms
                cold_wall_ms = cold_res.wall_ms
                peak_alloc = max(peak_alloc, cold_res.peak_gpu_memory_bytes)
                peak_reserved = max(peak_reserved, cold_res.peak_gpu_memory_reserved_bytes)
                timing_method = cold_res.timing_method

            # 2) Warm repeats on floral-lace 3-material canvas
            warm_gpu_ms: list[float] = []
            warm_wall_ms: list[float] = []
            floral_out: DetailPassOutput | None = None
            for rep in range(config.repeats):
                res = active_backend.run_pass(
                    input_image=floral_input_image,
                    regions=floral_regions,
                    condition=cond,
                    config=config,
                    stage_label=f"{cond.condition_id}:warm_{rep + 1}",
                )
                floral_out = res
                warm_gpu_ms.append(res.gpu_ms)
                warm_wall_ms.append(res.wall_ms)
                peak_alloc = max(peak_alloc, res.peak_gpu_memory_bytes)
                peak_reserved = max(peak_reserved, res.peak_gpu_memory_reserved_bytes)
                timing_method = res.timing_method
            assert floral_out is not None

            # 3) Contrast control: plain #FFD4D4 pink cloth on identical pixels & masks
            plain_out = active_backend.run_pass(
                input_image=plain_input_image,
                regions=plain_regions,
                condition=cond,
                config=config,
                stage_label=f"{cond.condition_id}:plain_control",
            )
            peak_alloc = max(peak_alloc, plain_out.peak_gpu_memory_bytes)
            peak_reserved = max(peak_reserved, plain_out.peak_gpu_memory_reserved_bytes)

            # 4) Step-2 incremental stroke pass (localized stroke added to lower metal band)
            step2_out = active_backend.run_pass(
                input_image=step2_input_image,
                regions=floral_regions,
                condition=cond,
                config=config,
                stage_label=f"{cond.condition_id}:stroke_step2",
            )
            peak_alloc = max(peak_alloc, step2_out.peak_gpu_memory_bytes)
            peak_reserved = max(peak_reserved, step2_out.peak_gpu_memory_reserved_bytes)

            # Evaluate quantitative material detail metrics
            detail_report = evaluate_material_detail_report(
                floral_out.rgba,
                {
                    "mat_wood": fx.mat_wood_mask,
                    "mat_metal": fx.mat_metal_mask,
                    "mat_lace": fx.mat_lace_mask,
                },
                material_roles={
                    "mat_wood": "wood",
                    "mat_metal": "metal",
                    "mat_lace": "lace",
                },
                contrast_control_image=plain_out.rgba,
                contrast_mask_key="mat_lace",
                next_stroke_image=step2_out.rgba,
                untouched_mask_weights=fx.untouched_mask,
                metadata={
                    "condition_id": cond.condition_id,
                    "resolution": f"{sz}x{sz}",
                    "steps": cond.num_inference_steps,
                    "strength": cond_strength,
                    "guidance_scale": cond.guidance_scale,
                    "vae": cond.vae_kind,
                    "use_lcm_lora": cond.use_lcm_lora,
                    "scheduler": cond.scheduler,
                    "enable_texture_prior": cond_enable_prior,
                    "texture_prior_applied": texture_prior_applied,
                },
            )
            # Also evaluate strict adjacent-material bleed between floral-lace and plain-cloth runs
            wood_bleed = compute_untouched_region_stability(
                floral_out.rgba, plain_out.rgba, fx.mat_wood_mask
            )
            metal_bleed = compute_untouched_region_stability(
                floral_out.rgba, plain_out.rgba, fx.mat_metal_mask
            )
            touched_delta = compute_untouched_region_stability(
                floral_out.rgba, step2_out.rgba, fx.touched_mask
            )

            inv_floral = _check_alpha_and_bg_invariants(fx.image, floral_out.rgba)
            inv_plain = _check_alpha_and_bg_invariants(fx.image, plain_out.rgba)
            inv_step2 = _check_alpha_and_bg_invariants(fx.step2_image, step2_out.rgba)

            floral_png = outputs_dir / f"{cond.condition_id}_floral.png"
            plain_png = outputs_dir / f"{cond.condition_id}_plain_control.png"
            step2_png = outputs_dir / f"{cond.condition_id}_stroke_step2.png"
            floral_sha = _write_and_record_png(
                floral_png,
                sz,
                sz,
                floral_out.rgba.pixels,
                color_type=6,
                kind="floral",
                condition_id=cond.condition_id,
            )
            plain_sha = _write_and_record_png(
                plain_png,
                sz,
                sz,
                plain_out.rgba.pixels,
                color_type=6,
                kind="plain_control",
                condition_id=cond.condition_id,
            )
            step2_sha = _write_and_record_png(
                step2_png,
                sz,
                sz,
                step2_out.rgba.pixels,
                color_type=6,
                kind="stroke_step2",
                condition_id=cond.condition_id,
            )

            med_gpu = round(compute_percentile(warm_gpu_ms, 50.0), 3)
            p95_gpu = round(compute_percentile(warm_gpu_ms, 95.0), 3)

            condition_records.append(
                {
                    "condition_id": cond.condition_id,
                    "short_label": cond.short_label,
                    "description": cond.description,
                    "sweep_groups": list(cond.sweep_groups),
                    "role": cond.role,
                    "status": "ok",
                    "resolution": f"{sz}x{sz}",
                    "width": sz,
                    "height": sz,
                    "num_inference_steps": cond.num_inference_steps,
                    "effective_steps": cond_eff_steps,
                    "strength": cond_strength,
                    "guidance_scale": cond.guidance_scale,
                    "vae_kind": cond.vae_kind,
                    "vae_active": floral_out.vae_active,
                    "use_lcm_lora": cond.use_lcm_lora,
                    "lora_active": floral_out.lora_active,
                    "scheduler": cond.scheduler,
                    "scheduler_active": floral_out.scheduler_active,
                    "enable_texture_prior": cond_enable_prior,
                    "texture_prior_applied": texture_prior_applied,
                    "texture_prior_report": texture_prior_report,
                    "timings": {
                        "timing_method": timing_method,
                        "cold_gpu_ms": cold_gpu_ms,
                        "cold_wall_ms": cold_wall_ms,
                        "warm_gpu_ms": warm_gpu_ms,
                        "warm_wall_ms": warm_wall_ms,
                        "median_warm_gpu_ms": med_gpu,
                        "p95_warm_gpu_ms": p95_gpu,
                        "repeats": config.repeats,
                    },
                    "vram": {
                        "peak_allocated_bytes": peak_alloc,
                        "peak_allocated_mib": round(bytes_to_mib(peak_alloc), 2),
                        "peak_reserved_bytes": peak_reserved,
                        "peak_reserved_mib": round(bytes_to_mib(peak_reserved), 2),
                    },
                    "detail_report": detail_report,
                    "invariants": {
                        "transparent_bg_changed_pixels": (
                            inv_floral["transparent_bg_changed_pixels"]
                            + inv_plain["transparent_bg_changed_pixels"]
                            + inv_step2["transparent_bg_changed_pixels"]
                        ),
                        "alpha_mismatched_pixels": (
                            inv_floral["alpha_mismatched_pixels"]
                            + inv_plain["alpha_mismatched_pixels"]
                            + inv_step2["alpha_mismatched_pixels"]
                        ),
                        "adjacent_wood_bleed_l1": wood_bleed["mean_l1_rgb_drift"],
                        "adjacent_metal_bleed_l1": metal_bleed["mean_l1_rgb_drift"],
                        "touched_stroke_zone_l1": touched_delta["mean_l1_rgb_drift"],
                    },
                    "output_paths": {
                        "floral_png": str(floral_png),
                        "plain_control_png": str(plain_png),
                        "stroke_step2_png": str(step2_png),
                    },
                    "output_sha256": {
                        "floral_png": floral_sha,
                        "plain_control_png": plain_sha,
                        "stroke_step2_png": step2_sha,
                    },
                }
            )
            sheet_entries.append((cond, fx, floral_out.rgb_preview, plain_out.rgb_preview))
        except BaselineError as exc:
            condition_records.append(
                {
                    "condition_id": cond.condition_id,
                    "short_label": cond.short_label,
                    "description": cond.description,
                    "sweep_groups": list(cond.sweep_groups),
                    "role": cond.role,
                    "status": "failed",
                    "resolution": f"{sz}x{sz}",
                    "width": sz,
                    "height": sz,
                    "num_inference_steps": cond.num_inference_steps,
                    "effective_steps": cond_eff_steps,
                    "strength": cond_strength,
                    "guidance_scale": cond.guidance_scale,
                    "vae_kind": cond.vae_kind,
                    "use_lcm_lora": cond.use_lcm_lora,
                    "scheduler": cond.scheduler,
                    "enable_texture_prior": cond_enable_prior,
                    "texture_prior_applied": texture_prior_applied,
                    "error": exc.to_dict(),
                }
            )
            sheet_entries.append((cond, fx, None, None))

    # Build side-by-side contact sheet PNG with 1x full-canvas row + 4 zoomed material crop rows
    base_fx = fixtures_by_size[needed_sizes[0]]
    base_in_rgb = server_composite_rgba_over_rgb(base_fx.image, config.background_rgb)

    row_1x: list[tuple[str, bytes | None, int, int]] = [
        ("INPUT 1X", base_in_rgb, base_fx.width, base_fx.height)
    ]
    in_lace_z, ilw, ilh = _crop_material_patch_rgb(
        base_in_rgb, base_fx.width, base_fx.height, base_fx.lace_bbox
    )
    in_wood_z, iww, iwh = _crop_material_patch_rgb(
        base_in_rgb, base_fx.width, base_fx.height, base_fx.wood_bbox
    )
    in_metal_z, imw, imh = _crop_material_patch_rgb(
        base_in_rgb, base_fx.width, base_fx.height, base_fx.metal_bbox, include_rim=True
    )

    row_lace_zoom: list[tuple[str, bytes | None, int, int]] = [("LACE ZOOM IN", in_lace_z, ilw, ilh)]
    row_plain_zoom: list[tuple[str, bytes | None, int, int]] = [("PLAIN ZOOM IN", in_lace_z, ilw, ilh)]
    row_wood_zoom: list[tuple[str, bytes | None, int, int]] = [("WOOD ZOOM IN", in_wood_z, iww, iwh)]
    row_metal_zoom: list[tuple[str, bytes | None, int, int]] = [("METAL ZOOM IN", in_metal_z, imw, imh)]

    for cond, fx, floral_rgb, plain_rgb in sheet_entries:
        lbl = cond.short_label
        if floral_rgb is None:
            row_1x.append((lbl, None, fx.width, fx.height))
            row_lace_zoom.append((f"LACE {lbl}", None, 64, 64))
            row_plain_zoom.append((f"PLAIN {lbl}", None, 64, 64))
            row_wood_zoom.append((f"WOOD {lbl}", None, 64, 64))
            row_metal_zoom.append((f"METAL {lbl}", None, 64, 64))
            continue

        row_1x.append((lbl, floral_rgb, fx.width, fx.height))
        lz, lw, lh = _crop_material_patch_rgb(floral_rgb, fx.width, fx.height, fx.lace_bbox)
        row_lace_zoom.append((f"LACE {lbl}", lz, lw, lh))

        if plain_rgb is not None:
            pz, pw, ph = _crop_material_patch_rgb(plain_rgb, fx.width, fx.height, fx.lace_bbox)
            row_plain_zoom.append((f"PLAIN {lbl}", pz, pw, ph))
        else:
            row_plain_zoom.append((f"PLAIN {lbl}", None, 64, 64))

        wz, ww, wh = _crop_material_patch_rgb(floral_rgb, fx.width, fx.height, fx.wood_bbox)
        row_wood_zoom.append((f"WOOD {lbl}", wz, ww, wh))

        mz, mw, mh = _crop_material_patch_rgb(
            floral_rgb, fx.width, fx.height, fx.metal_bbox, include_rim=True
        )
        row_metal_zoom.append((f"METAL {lbl}", mz, mw, mh))

    sheet_rows = [row_1x, row_lace_zoom, row_plain_zoom, row_wood_zoom, row_metal_zoom]
    sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(
        sheet_rows,
        tile_size=config.tile_size,
        header_h=28,
        gap=8,
    )
    contact_sheet_path = run_dir / "contact_sheet.png"
    contact_sheet_sha = _write_and_record_png(
        contact_sheet_path,
        sheet_w,
        sheet_h,
        sheet_rgb,
        color_type=2,
        kind="contact_sheet",
    )

    strength_vae_ids = [
        c.condition_id for c in selected_conditions if "strength_vae" in c.sweep_groups
    ]
    if strength_vae_ids:
        anchor_id = "vae_full_lcm_s6_cfg1p5_512"
        selected_id_set = {c.condition_id for c in selected_conditions}
        if anchor_id in selected_id_set and anchor_id not in strength_vae_ids:
            strength_vae_ids = [anchor_id, *strength_vae_ids]

    nonlcm_preview_ids = [
        c.condition_id for c in selected_conditions if "nonlcm_preview" in c.sweep_groups
    ]
    if nonlcm_preview_ids:
        selected_id_set = {c.condition_id for c in selected_conditions}
        anchors = [
            aid
            for aid in (BASELINE_CONDITION_ID, "vae_full_lcm_s6_cfg1p5_512")
            if aid in selected_id_set and aid not in nonlcm_preview_ids
        ]
        if anchors:
            nonlcm_preview_ids = [*anchors, *nonlcm_preview_ids]

    texture_prior_ids = [
        c.condition_id for c in selected_conditions if "texture_prior" in c.sweep_groups
    ]
    if texture_prior_ids:
        selected_id_set = {c.condition_id for c in selected_conditions}
        anchor_id = "nonlcm_dpmpp_s10_cfg5_str070_512"
        if anchor_id in selected_id_set and anchor_id not in texture_prior_ids:
            texture_prior_ids = [anchor_id, *texture_prior_ids]

    sweeps_map: dict[str, list[str]] = {
        "steps_cfg": [c.condition_id for c in selected_conditions if "steps_cfg" in c.sweep_groups],
        "vae": [c.condition_id for c in selected_conditions if "vae" in c.sweep_groups],
        "resolution": [c.condition_id for c in selected_conditions if "resolution" in c.sweep_groups],
        "preview_vs_finish": [
            c.condition_id for c in selected_conditions if "preview_vs_finish" in c.sweep_groups
        ],
        "strength_vae": strength_vae_ids,
        "nonlcm_preview": nonlcm_preview_ids,
        "texture_prior": texture_prior_ids,
    }

    succeeded = sum(1 for r in condition_records if r["status"] == "ok")
    failed = sum(1 for r in condition_records if r["status"] != "ok")

    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.md"

    aux_revisions = (
        load_info.auxiliary_model_revisions
        if load_info.auxiliary_model_revisions is not None
        else resolve_preview_detail_auxiliary_revisions(
            backend="diffusers" if load_info.real_gpu_verified else "stub",
            lcm_lora_repo=config.lcm_lora_repo,
            taesdxl_repo=config.taesdxl_repo,
            lcm_lora_revision=config.lcm_lora_revision,
            taesdxl_revision=config.taesdxl_revision,
            lcm_lora_loaded=bool(load_info.real_gpu_verified),
            taesdxl_loaded=bool(load_info.real_gpu_verified),
        )
    )

    artifacts: dict[str, Any] = {
        **input_artifacts,
        "contact_sheet_png": str(contact_sheet_path),
        "summary_md": str(summary_path),
        "manifest_json": str(manifest_path),
        "png_files": png_artifact_records,
        "sha256": png_sha256_by_relpath,
    }

    manifest: dict[str, Any] = {
        "issue": 75,
        "parent_issue": 72,
        "schema_version": 1,
        "run_id": run_id,
        "timestamp_utc": ts_utc.isoformat(),
        "status": "ok" if failed == 0 else ("partial" if succeeded > 0 else "failed"),
        "execution_mode": load_info.execution_mode,
        "real_gpu_verified": load_info.real_gpu_verified,
        "disclaimer": load_info.disclaimer,
        "command": " ".join(shlex.quote(a) for a in sys.argv),
        "environment": _collect_environment_info(),
        "gpu": load_info.gpu,
        "pipeline_class": load_info.pipeline_class,
        "model_revision": load_info.resolved_model_revision,
        "resolved_model_revision": load_info.resolved_model_revision,
        "auxiliary_model_revisions": aux_revisions,
        "tf32_enabled": load_info.tf32_enabled,
        "model_load": {
            "cold_base_load": load_info.cold_base_load,
            "cold_lcm_lora_load": load_info.cold_lcm_lora_load,
            "cold_taesdxl_load": load_info.cold_taesdxl_load,
        },
        "vae_manager_stats": active_backend.vae_manager_stats(),
        "config": {
            "base_size": config.base_size,
            "high_size": config.high_size,
            "strength": config.strength,
            "seed": config.seed,
            "dtype": config.dtype,
            "device": config.device,
            "backend": config.backend,
            "repeats": config.repeats,
            "warmup": config.warmup,
            "latent_feather_px": config.latent_feather_px,
            "include_strength_sweep": config.include_strength_sweep,
            "include_nonlcm_preview_sweep": config.include_nonlcm_preview_sweep,
            "enable_texture_prior": config.enable_texture_prior,
            "include_texture_prior_comparison": config.include_texture_prior_comparison,
            "model_id": config.model_id,
            "lcm_lora_repo": config.lcm_lora_repo,
            "taesdxl_repo": config.taesdxl_repo,
            "lace_base_hex": "#FFD4D4",
            "prompts": {
                "global_prompt": config.global_prompt,
                "negative_prompt": config.negative_prompt,
                "wood_prompt": config.wood_prompt,
                "metal_prompt": config.metal_prompt,
                "lace_prompt": config.lace_prompt,
                "plain_cloth_prompt": config.plain_cloth_prompt,
            },
        },
        "sweeps": sweeps_map,
        "counts": {
            "total": len(condition_records),
            "succeeded": succeeded,
            "failed": failed,
        },
        "contact_sheet_layout": {
            "rows": [
                "1x_full_canvas",
                "zoom_floral_lace",
                "zoom_plain_pink_control",
                "zoom_wood_grain",
                "zoom_metal_rim",
            ],
            "columns": ["input"] + [c.condition_id for c in selected_conditions],
            "width": sheet_w,
            "height": sheet_h,
            "tile_size": config.tile_size,
            "sha256": contact_sheet_sha,
        },
        "conditions": condition_records,
        "artifacts": artifacts,
    }

    summary_md = _build_summary_markdown(manifest)
    summary_path.write_text(summary_md, encoding="utf-8")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return EXIT_OK if failed == 0 else EXIT_RUNTIME_ERROR, manifest, manifest_path


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Reproducible Issue #75 preview material-detail benchmark "
            "(steps/CFG, TAESDXL vs full VAE, 512 vs 1024, Preview vs Finish, "
            "#FFD4D4 floral-vs-plain contrast, and untouched-region stroke stability)."
        )
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/issue75-preview-detail"),
        help="Root directory for run outputs (gitignored under experiments/runs/).",
    )
    p.add_argument("--run-id", type=str, default=None, help="Explicit run subfolder name.")
    p.add_argument("--flat-output", action="store_true", help="Write directly into --output-dir.")
    p.add_argument("--base-size", type=int, default=DEFAULT_BASE_SIZE, help="Base preview size (default: 512).")
    p.add_argument("--high-size", type=int, default=DEFAULT_HIGH_SIZE, help="High preview size (default: 1024).")
    p.add_argument("--strength", type=float, default=DEFAULT_STRENGTH, help="Fixed img2img strength (default: 0.55).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed random seed (default: 42).")
    p.add_argument("--global-prompt", type=str, default=DEFAULT_GLOBAL_PROMPT)
    p.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    p.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--model-revision", type=str, default=None)
    p.add_argument("--variant", type=str, default="fp16")
    p.add_argument("--vae-id", type=str, default=None)
    p.add_argument("--lcm-lora-repo", type=str, default=DEFAULT_LCM_LORA_REPO)
    p.add_argument("--lcm-lora-revision", type=str, default=None)
    p.add_argument("--taesdxl-repo", type=str, default=DEFAULT_TAESDXL_REPO)
    p.add_argument("--taesdxl-revision", type=str, default=None)
    p.add_argument("--dtype", choices=VALID_DTYPES, default="bf16")
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Execution device ('cpu' for --dry-run/--backend stub, 'cuda' for diffusers).",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "diffusers", "dry-run", "stub"),
        default="auto",
        help="Execution backend ('stub'/'dry-run' on CPU, 'diffusers' on A100/H100).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Shortcut for --backend dry-run (zero-dependency deterministic CPU run).",
    )
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--repeats", type=int, default=2, help="Warm repeats per condition (default: 2).")
    p.add_argument("--no-warmup", action="store_true", help="Disable separate cold warmup pass.")
    p.add_argument("--latent-feather-px", type=int, default=1)
    p.add_argument(
        "--full-steps-cfg-grid",
        action="store_true",
        help="Run full 4x3 (steps=4,6,8,10 x cfg=1.2,1.5,1.8) LCM grid instead of 1-factor slices.",
    )
    p.add_argument(
        "--include-strength-sweep",
        action="store_true",
        help=(
            "Append opt-in high-detail preview conditions combining full SDXL VAE with "
            "higher denoising strength (0.65, 0.70, 0.75: full_vae_str065_lcm8, "
            "full_vae_str070_lcm6, full_vae_str075_lcm4, full_vae_str075)."
        ),
    )
    p.add_argument(
        "--include-nonlcm-preview-sweep",
        action="store_true",
        help=(
            "Append opt-in fast non-LCM high-CFG preview conditions using "
            "DPMSolverMultistepScheduler (Karras sigmas), CFG=5.0, Full SDXL VAE "
            "(nonlcm_dpmpp_s8_cfg5_str065_512, nonlcm_dpmpp_s10_cfg5_str070_512, "
            "nonlcm_dpmpp_s10_cfg5_str075_512)."
        ),
    )
    p.add_argument(
        "--enable-texture-prior",
        action="store_true",
        help=(
            "Opt-in deterministic flat-region material texture prior before inference "
            "(default: False for 100%% backward compatibility)."
        ),
    )
    p.add_argument(
        "--include-texture-prior-comparison",
        action="store_true",
        help=(
            "Append opt-in texture-prior comparison condition "
            "(nonlcm_dpmpp_s10_cfg5_str070_512_prior) alongside existing conditions."
        ),
    )
    p.add_argument(
        "--conditions",
        type=str,
        default=None,
        help="Comma-separated subset of condition IDs to run.",
    )
    p.add_argument("--tile-size", type=int, default=160, help="Contact sheet tile size (default: 160).")
    p.add_argument("--json-summary", action="store_true", help="Print manifest JSON to stdout.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    backend_choice = "dry-run" if args.dry_run else args.backend
    effective_device = (
        "cpu"
        if backend_choice in ("dry-run", "stub")
        else (str(args.device) if args.device else "cuda")
    )
    cond_tuple = (
        tuple(c.strip() for c in args.conditions.split(",") if c.strip())
        if args.conditions
        else None
    )

    cfg = PreviewDetailConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        flat_output=bool(args.flat_output),
        base_size=int(args.base_size),
        high_size=int(args.high_size),
        strength=float(args.strength),
        seed=int(args.seed),
        global_prompt=str(args.global_prompt),
        negative_prompt=str(args.negative_prompt),
        model_id=str(args.model_id),
        model_revision=args.model_revision,
        variant=args.variant,
        vae_id=args.vae_id,
        lcm_lora_repo=str(args.lcm_lora_repo),
        lcm_lora_revision=args.lcm_lora_revision,
        taesdxl_repo=str(args.taesdxl_repo),
        taesdxl_revision=args.taesdxl_revision,
        dtype=str(args.dtype),
        device=effective_device,
        backend=backend_choice,
        local_files_only=bool(args.local_files_only),
        repeats=int(args.repeats),
        warmup=not bool(args.no_warmup),
        latent_feather_px=int(args.latent_feather_px),
        full_steps_cfg_grid=bool(args.full_steps_cfg_grid),
        include_strength_sweep=bool(args.include_strength_sweep),
        include_nonlcm_preview_sweep=bool(args.include_nonlcm_preview_sweep),
        enable_texture_prior=bool(args.enable_texture_prior),
        include_texture_prior_comparison=bool(args.include_texture_prior_comparison),
        conditions=cond_tuple,
        tile_size=int(args.tile_size),
        json_summary=bool(args.json_summary),
    )

    code, manifest, manifest_path = run_preview_detail_benchmark(cfg)
    if code != EXIT_OK and manifest_path is None:
        sys.stderr.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        return code

    if cfg.json_summary:
        sys.stdout.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(
            f"[issue75] status={manifest['status']} mode={manifest['execution_mode']} "
            f"real_gpu_verified={manifest['real_gpu_verified']} "
            f"conditions={manifest['counts']['succeeded']}/{manifest['counts']['total']} "
            f"manifest={manifest_path}\n"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
