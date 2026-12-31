#!/usr/bin/env python3
"""Reproducible A100 preview speedup benchmark CLI for AssetInk Issue #47.

Compares preview acceleration techniques on the identical baseline sketch
(`1024x1024`, `seed=42`, `strength=0.55`, `bf16`, default `--repeats 5`)
with separate cold/warmup vs warm measurements (`torch.cuda.Event` +
`torch.cuda.max_memory_allocated`):

  a. `baseline_lcm_6step_cfg1p5`      : Full VAE, no prompt cache (Issue #8 baseline)
  b. `lcm_6step_prompt_cache`         : + `PromptEmbedCache`
  c. `lcm_6step_taesdxl_cache`        : + `TAESDXL` (`madebyollin/taesdxl`) + `PromptEmbedCache`
  d. `lcm_6step_taesdxl_channels_last`: + `channels_last` UNet/VAE + `TAESDXL` + `PromptEmbedCache`
  e. `lcm_4step_cfg1p5_taesdxl_cache` : 4 steps (2 eff), CFG 1.5 + `TAESDXL` + `PromptEmbedCache`
  f. `lcm_6step_res768_taesdxl_cache` : `768x768` inference + Lanczos upscale + `TAESDXL` + `PromptEmbedCache`
  g. `sdxl_lightning_4step_taesdxl_cache` (`--include-lightning`, default ON):
     `ByteDance/SDXL-Lightning` (`sdxl_lightning_4step_lora.safetensors`) +
     `EulerDiscreteScheduler(..., timestep_spacing="trailing")` + `guidance_scale=1.0` + `TAESDXL` + cache
  h. `lcm_6step_taesdxl_compiled` (`--include-compile`, default OFF):
     `torch.compile(pipe.unet, mode="reduce-overhead")` with extra warmup + separate compile timing

Also benchmarks 7-frame stroke-history replay on the fastest CFG-enabled candidate
to verify small incremental edits (frames 6 & 7) are NOT dropped, computes quality
metrics vs `baseline_lcm_6step_cfg1p5` (thin-line recall, L1 diff, PSNR, edge IoU),
and writes `contact_sheet.png`, `contact_sheet_replay.png`, `manifest.json`,
`summary.md`, and individual PNG outputs.

Supports strict NVIDIA A100/H100 policy enforcement (`check_allowed_gpu_name`)
and zero-dependency CPU `--dry-run`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
import time
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.compare_preview_finish import (
    DEFAULT_LCM_LORA_REPO,
    cosine_similarity_rgb,
)
from experiments.compare_reference_style import (
    build_contact_sheet_rgb,
    extract_edge_contour,
    resize_rgb_nearest,
)
from experiments.generate_test_assets import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
    DEFAULT_STROKE_HISTORY_SPEC,
    render_stroke_history_frames,
)
from experiments.png_utils import (
    RgbaImage,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
    sha256_file,
    write_png_file,
)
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
    load_input_image,
)
from server.inference.preview_accel import (
    DEFAULT_TAESDXL_REPO,
    PreviewResolutionAdapter,
    PromptEmbedCache,
    TinyVaePreviewManager,
    prompt_kwargs_for_pipe,
)

DEFAULT_LIGHTNING_LORA_REPO = "ByteDance/SDXL-Lightning"
DEFAULT_LIGHTNING_LORA_WEIGHT = "sdxl_lightning_4step_lora.safetensors"
DEFAULT_PREVIEW_RES = 768
BASELINE_CONDITION_ID = "baseline_lcm_6step_cfg1p5"


@dataclass(frozen=True)
class SpeedupCondition:
    condition_id: str
    short_label: str
    description: str
    adapter: str  # "lcm" | "lightning"
    scheduler: str  # "lcm" | "euler_trailing"
    num_inference_steps: int
    guidance_scale: float
    use_prompt_cache: bool
    use_taesdxl: bool
    use_channels_last: bool = False
    use_preview_resolution: bool = False
    use_torch_compile: bool = False

    @property
    def negative_prompt_effective(self) -> bool:
        return self.guidance_scale > 1.0


ALL_CONDITIONS: tuple[SpeedupCondition, ...] = (
    SpeedupCondition(
        condition_id="baseline_lcm_6step_cfg1p5",
        short_label="A BASE LCM6",
        description="Full SDXL VAE, no prompt cache, 6 steps, CFG 1.5 (Issue #8 baseline)",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        use_prompt_cache=False,
        use_taesdxl=False,
    ),
    SpeedupCondition(
        condition_id="lcm_6step_prompt_cache",
        short_label="B PROMPT CACHE",
        description="Full SDXL VAE + PromptEmbedCache, 6 steps, CFG 1.5",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        use_prompt_cache=True,
        use_taesdxl=False,
    ),
    SpeedupCondition(
        condition_id="lcm_6step_taesdxl_cache",
        short_label="C TAESDXL",
        description="TAESDXL (madebyollin/taesdxl) + PromptEmbedCache, 6 steps, CFG 1.5",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        use_prompt_cache=True,
        use_taesdxl=True,
    ),
    SpeedupCondition(
        condition_id="lcm_6step_taesdxl_channels_last",
        short_label="D CHANNELS LAST",
        description="channels_last UNet/VAE + TAESDXL + PromptEmbedCache, 6 steps, CFG 1.5",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        use_prompt_cache=True,
        use_taesdxl=True,
        use_channels_last=True,
    ),
    SpeedupCondition(
        condition_id="lcm_4step_cfg1p5_taesdxl_cache",
        short_label="E LCM4 TAESDXL",
        description="4 steps (2 eff), CFG 1.5 + TAESDXL + PromptEmbedCache",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=4,
        guidance_scale=1.5,
        use_prompt_cache=True,
        use_taesdxl=True,
    ),
    SpeedupCondition(
        condition_id="lcm_6step_res768_taesdxl_cache",
        short_label="F RES768 TAESDXL",
        description="768x768 inference + Lanczos upscale + TAESDXL + PromptEmbedCache, 6 steps, CFG 1.5",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        use_prompt_cache=True,
        use_taesdxl=True,
        use_preview_resolution=True,
    ),
    SpeedupCondition(
        condition_id="sdxl_lightning_4step_taesdxl_cache",
        short_label="G LIGHTNING4",
        description="SDXL-Lightning 4-step LoRA + Euler trailing + CFG 1.0 (no neg prompt) + TAESDXL + cache",
        adapter="lightning",
        scheduler="euler_trailing",
        num_inference_steps=4,
        guidance_scale=1.0,
        use_prompt_cache=True,
        use_taesdxl=True,
    ),
    SpeedupCondition(
        condition_id="lcm_6step_taesdxl_compiled",
        short_label="H COMPILED",
        description="torch.compile(unet, mode='reduce-overhead') + TAESDXL + PromptEmbedCache, 6 steps, CFG 1.5",
        adapter="lcm",
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        use_prompt_cache=True,
        use_taesdxl=True,
        use_torch_compile=True,
    ),
)

CONDITIONS_BY_ID: dict[str, SpeedupCondition] = {c.condition_id: c for c in ALL_CONDITIONS}


@dataclass(frozen=True)
class PreviewSpeedupConfig:
    output_dir: Path = Path("experiments/runs/issue47-preview-speedup")
    run_id: str | None = None
    flat_output: bool = False
    input_path: Path | None = None
    size: int = 1024
    preview_res: int = DEFAULT_PREVIEW_RES
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    strength: float = 0.55
    seed: int = DEFAULT_SEED
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    vae_id: str | None = None
    lcm_lora_repo: str = DEFAULT_LCM_LORA_REPO
    lcm_lora_revision: str | None = None
    taesdxl_repo: str = DEFAULT_TAESDXL_REPO
    taesdxl_revision: str | None = None
    lightning_lora_repo: str = DEFAULT_LIGHTNING_LORA_REPO
    lightning_lora_weight: str = DEFAULT_LIGHTNING_LORA_WEIGHT
    lightning_lora_revision: str | None = None
    dtype: str = "bf16"
    device: str = "cuda"
    backend: str = "auto"  # "auto" | "diffusers" | "dry-run"
    local_files_only: bool = False
    repeats: int = 5
    warmup: bool = True
    include_lightning: bool = True
    include_compile: bool = False
    compile_mode: str = "reduce-overhead"
    compile_warmup_passes: int = 2
    conditions: tuple[str, ...] | None = None
    replay_condition_id: str | None = None
    simulate_fail_condition: str | None = None
    json_summary: bool = False


@dataclass(frozen=True)
class SpeedupBaseLoad:
    execution_mode: str
    real_gpu_verified: bool
    disclaimer: str | None
    pipeline_class: str
    resolved_model_revision: str | None
    tf32_enabled: bool
    gpu: dict[str, Any]
    cold_base_load: dict[str, Any]
    cold_lcm_lora_load: dict[str, Any]


@dataclass(frozen=True)
class ConditionPrepInfo:
    setup_ms: float
    vae_switch_ms: float
    vae_active: str  # "full" | "tiny"
    memory_format: str  # "contiguous" | "channels_last"
    adapter_active: str  # "lcm" | "lightning"
    scheduler_active: str
    taesdxl_cold_load_ms: float | None = None
    lightning_cold_load_ms: float | None = None
    compile_setup_ms: float | None = None


@dataclass(frozen=True)
class SpeedupStepResult:
    rgb_bytes: bytes
    width: int
    height: int
    infer_width: int
    infer_height: int
    gpu_inference_ms: float
    inference_wall_ms: float
    downscale_ms: float
    upscale_ms: float
    resize_method: str
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str
    prompt_cache_used: bool
    prompt_cache_hit: bool | None


class PreviewSpeedupBackend(Protocol):
    def load_models(self, config: PreviewSpeedupConfig) -> SpeedupBaseLoad: ...

    def prepare_condition(
        self, condition: SpeedupCondition, config: PreviewSpeedupConfig
    ) -> ConditionPrepInfo: ...

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        condition: SpeedupCondition,
        config: PreviewSpeedupConfig,
        stage_label: str,
    ) -> SpeedupStepResult: ...

    def cleanup_after_condition(
        self, condition: SpeedupCondition, config: PreviewSpeedupConfig
    ) -> None: ...

    def prompt_cache_stats(self) -> dict[str, int]: ...

    def vae_manager_stats(self) -> dict[str, Any]: ...


def resolve_selected_conditions(config: PreviewSpeedupConfig) -> tuple[SpeedupCondition, ...]:
    if config.conditions is not None:
        selected: list[SpeedupCondition] = []
        seen: set[str] = set()
        for cid in config.conditions:
            if cid not in CONDITIONS_BY_ID:
                raise ValidationError(
                    f"Unknown condition '{cid}'. Valid conditions: {', '.join(CONDITIONS_BY_ID)}.",
                    stage="validate_config",
                )
            if cid not in seen:
                selected.append(CONDITIONS_BY_ID[cid])
                seen.add(cid)
        return tuple(selected)

    chosen: list[SpeedupCondition] = []
    for cond in ALL_CONDITIONS:
        if cond.condition_id == "sdxl_lightning_4step_taesdxl_cache" and not config.include_lightning:
            continue
        if cond.condition_id == "lcm_6step_taesdxl_compiled" and not config.include_compile:
            continue
        chosen.append(cond)
    return tuple(chosen)


def validate_speedup_config(config: PreviewSpeedupConfig) -> list[str]:
    if not (64 <= config.size <= 2048):
        raise ValidationError(
            f"--size must be between 64 and 2048, got {config.size}.",
            stage="validate_config",
        )
    if not (64 <= config.preview_res <= 2048):
        raise ValidationError(
            f"--preview-res must be between 64 and 2048, got {config.preview_res}.",
            stage="validate_config",
        )
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError(
            f"--strength must be in (0.0, 1.0], got {config.strength}.",
            stage="validate_config",
        )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if config.compile_warmup_passes < 1:
        raise ValidationError("--compile-warmup-passes must be >= 1.", stage="validate_config")
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported dtype '{config.dtype}'. Choices: {', '.join(VALID_DTYPES)}.",
            stage="validate_config",
        )
    if not config.prompt.strip():
        raise ValidationError("--prompt must be non-empty.", stage="validate_config")

    selected = resolve_selected_conditions(config)
    if not selected:
        raise ValidationError(
            "At least one benchmark condition must be selected.",
            stage="validate_config",
        )
    for cond in selected:
        eff = int(cond.num_inference_steps * config.strength)
        if eff < 1:
            raise ValidationError(
                f"Effective steps int({cond.num_inference_steps} * {config.strength}) == 0 for '{cond.condition_id}'.",
                stage="validate_config",
            )

    if config.replay_condition_id is not None and config.replay_condition_id not in CONDITIONS_BY_ID:
        raise ValidationError(
            f"Unknown --replay-condition-id '{config.replay_condition_id}'.",
            stage="validate_config",
        )

    if config.simulate_fail_condition is not None:
        if config.backend != "dry-run":
            raise ValidationError(
                "--simulate-fail-condition is only permitted in --dry-run mode.",
                stage="validate_config",
            )
        if config.simulate_fail_condition not in CONDITIONS_BY_ID:
            raise ValidationError(
                f"Unknown --simulate-fail-condition '{config.simulate_fail_condition}'.",
                stage="validate_config",
            )

    return []


def compute_quality_metrics(
    *,
    sketch_rgb: bytes,
    candidate_rgb: bytes,
    baseline_rgb: bytes | None,
    width: int,
    height: int,
    edge_sample_size: int = 256,
) -> dict[str, Any]:
    """Compute thin-line recall, L1 diff, PSNR (dB), and edge IoU vs baseline & sketch."""
    sample = min(edge_sample_size, width, height)
    sk_s = resize_rgb_nearest(sketch_rgb, width, height, sample, sample)
    cand_s = resize_rgb_nearest(candidate_rgb, width, height, sample, sample)

    sk_edges = extract_edge_contour(sk_s, sample, sample, edge_threshold=65)
    cand_edges = extract_edge_contour(cand_s, sample, sample, edge_threshold=65)

    sk_edge_px = 0
    matched_sk_px = 0
    inter_sk = 0
    union_sk = 0
    for i in range(0, len(sk_edges), 3):
        a = sk_edges[i] > 0
        b = cand_edges[i] > 0
        if a:
            sk_edge_px += 1
            if b:
                matched_sk_px += 1
        if a and b:
            inter_sk += 1
            union_sk += 1
        elif a or b:
            union_sk += 1

    thin_line_recall = (matched_sk_px / sk_edge_px) if sk_edge_px > 0 else 1.0
    edge_iou_vs_sketch = (inter_sk / union_sk) if union_sk > 0 else 1.0

    l1_vs_baseline: float | None = None
    psnr_vs_baseline_db: float | None = None
    edge_iou_vs_baseline: float | None = None
    is_bit_exact_vs_baseline: bool | None = None
    pixel_metric_res = f"{width}x{height}"

    if baseline_rgb is not None:
        is_bit_exact_vs_baseline = candidate_rgb == baseline_rgb
        if is_bit_exact_vs_baseline:
            l1_vs_baseline = 0.0
            psnr_vs_baseline_db = None  # Exact match -> infinite PSNR
            edge_iou_vs_baseline = 1.0
        else:
            # Prefer NumPy for full-resolution exact L1/PSNR when available; fall back to
            # fast pure-Python computation without requiring third-party deps.
            used_numpy = False
            try:
                import numpy as np  # type: ignore[import-not-found]

                a_arr = np.frombuffer(baseline_rgb, dtype=np.uint8).astype(np.float32)
                b_arr = np.frombuffer(candidate_rgb, dtype=np.uint8).astype(np.float32)
                diff = a_arr - b_arr
                l1_vs_baseline = round(float(np.mean(np.abs(diff)) / 255.0), 6)
                mse = float(np.mean(diff * diff))
                psnr_vs_baseline_db = (
                    round(10.0 * math.log10((255.0 * 255.0) / mse), 3) if mse > 0.0 else None
                )
                used_numpy = True
            except ImportError:
                used_numpy = False

            if not used_numpy:
                if width * height <= 256 * 256:
                    base_cmp = baseline_rgb
                    cand_cmp = candidate_rgb
                    pixel_metric_res = f"{width}x{height}"
                else:
                    base_cmp = resize_rgb_nearest(baseline_rgb, width, height, sample, sample)
                    cand_cmp = cand_s
                    pixel_metric_res = f"{sample}x{sample}"
                n_vals = len(base_cmp)
                sum_abs = 0
                sum_sq = 0
                for a_val, b_val in zip(base_cmp, cand_cmp):
                    d = a_val - b_val
                    sum_abs += d if d >= 0 else -d
                    sum_sq += d * d
                l1_vs_baseline = round(sum_abs / (n_vals * 255.0), 6)
                mse = sum_sq / float(n_vals)
                psnr_vs_baseline_db = (
                    round(10.0 * math.log10((255.0 * 255.0) / mse), 3) if mse > 0.0 else None
                )

            base_s = resize_rgb_nearest(baseline_rgb, width, height, sample, sample)
            base_edges = extract_edge_contour(base_s, sample, sample, edge_threshold=65)
            inter_b = 0
            union_b = 0
            for i in range(0, len(base_edges), 3):
                a = base_edges[i] > 0
                b = cand_edges[i] > 0
                if a and b:
                    inter_b += 1
                    union_b += 1
                elif a or b:
                    union_b += 1
            edge_iou_vs_baseline = round((inter_b / union_b) if union_b > 0 else 1.0, 4)

    return {
        "thin_line_recall": round(thin_line_recall, 4),
        "edge_iou_vs_sketch": round(edge_iou_vs_sketch, 4),
        "l1_diff_vs_baseline": l1_vs_baseline,
        "psnr_vs_baseline_db": psnr_vs_baseline_db,
        "edge_iou_vs_baseline": edge_iou_vs_baseline,
        "is_bit_exact_vs_baseline": is_bit_exact_vs_baseline,
        "edge_metric_resolution": f"{sample}x{sample}",
        "pixel_metric_resolution": pixel_metric_res,
    }


def _apply_memory_format(module: Any, memory_format: Any) -> bool:
    if module is None or memory_format is None or not hasattr(module, "to"):
        return False
    try:
        module.to(memory_format=memory_format)
        return True
    except TypeError:
        return False


class _DryRunStubVae:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.memory_format = "contiguous"
        self.last_to: tuple[Any, Any] | None = None

    def to(self, device: Any = None, dtype: Any = None, *, memory_format: Any = None) -> "_DryRunStubVae":
        if memory_format is not None:
            self.memory_format = str(memory_format)
        if device is not None or dtype is not None:
            self.last_to = (device, dtype)
        return self

    def eval(self) -> "_DryRunStubVae":
        return self


class _DryRunStubDiffusers:
    class AutoencoderTiny:
        @classmethod
        def from_pretrained(cls, repo: str, **kwargs: Any) -> _DryRunStubVae:
            return _DryRunStubVae(f"taesdxl:{repo}")


class _DryRunStubPipe:
    def __init__(self) -> None:
        self.vae: Any = _DryRunStubVae("full_sdxl_vae")
        self.unet: Any = _DryRunStubVae("unet")
        self.scheduler: str = "lcm"
        self.active_adapter: str = "lcm"
        self.encode_calls: int = 0

    def encode_prompt(
        self,
        prompt: str,
        prompt_2: str | None = None,
        device: Any = None,
        num_images_per_prompt: int = 1,
        do_classifier_free_guidance: bool = True,
        negative_prompt: str | None = None,
        negative_prompt_2: str | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        self.encode_calls += 1
        pe = f"pe:{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:8]}"
        ppe = f"ppe:{hashlib.sha256(prompt.encode('utf-8')).hexdigest()[:8]}"
        if do_classifier_free_guidance:
            neg = negative_prompt or ""
            npe = f"npe:{hashlib.sha256(neg.encode('utf-8')).hexdigest()[:8]}"
            nppe = f"nppe:{hashlib.sha256(neg.encode('utf-8')).hexdigest()[:8]}"
            return (pe, npe, ppe, nppe)
        return (pe, None, ppe, None)


class DryRunPreviewSpeedupBackend:
    """Zero-dependency CPU stub backend exercising real PromptEmbedCache,
    TinyVaePreviewManager, and PreviewResolutionAdapter logic deterministically.
    """

    def __init__(self) -> None:
        self._pipe = _DryRunStubPipe()
        self._prompt_cache = PromptEmbedCache(maxsize=32)
        self._vae_manager = TinyVaePreviewManager(diffusers_module=_DryRunStubDiffusers)
        self._res_adapter: PreviewResolutionAdapter | None = None
        self._lightning_loaded = False
        self._compiled_once = False

    def load_models(self, config: PreviewSpeedupConfig) -> SpeedupBaseLoad:
        t0 = time.perf_counter()
        self._res_adapter = PreviewResolutionAdapter(max_side=config.preview_res)
        base_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        t1 = time.perf_counter()
        lora_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        return SpeedupBaseLoad(
            execution_mode="dry_run",
            real_gpu_verified=False,
            disclaimer=(
                "Simulated CPU dry-run output; NOT real SDXL / TAESDXL / Lightning / torch.compile "
                "timing or image quality on NVIDIA A100/H100."
            ),
            pipeline_class="DryRunPreviewSpeedupStubPipeline",
            resolved_model_revision=config.model_revision or "dry-run-stub",
            tf32_enabled=False,
            gpu={
                "available": False,
                "device": "cpu-dry-run",
                "device_index": None,
                "device_name": "dry-run-cpu-stub (no NVIDIA GPU)",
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
                "wall_ms": lora_ms,
                "lcm_lora_repo": config.lcm_lora_repo,
                "adapter_name": "lcm",
                "gpu_memory_allocated_bytes": 0,
            },
        )

    def prepare_condition(
        self, condition: SpeedupCondition, config: PreviewSpeedupConfig
    ) -> ConditionPrepInfo:
        if config.simulate_fail_condition == condition.condition_id:
            raise InferenceRuntimeError(
                f"Simulated condition failure for '{condition.condition_id}' (--dry-run).",
                stage=f"prepare_{condition.condition_id}",
                details={"simulated": True, "condition_id": condition.condition_id},
            )

        t0 = time.perf_counter()
        taesdxl_cold_ms: float | None = None
        lightning_cold_ms: float | None = None
        compile_setup_ms: float | None = None

        if condition.use_taesdxl:
            if not self._vae_manager.is_loaded:
                taesdxl_cold_ms = self._vae_manager.load_tiny_vae(
                    self._pipe, device="cpu", torch_dtype=config.dtype
                )
            vae_switch_ms = self._vae_manager.use_preview_vae(self._pipe)
        else:
            vae_switch_ms = self._vae_manager.use_finish_vae(self._pipe)

        if condition.adapter == "lightning" and not self._lightning_loaded:
            tl = time.perf_counter()
            self._lightning_loaded = True
            lightning_cold_ms = round((time.perf_counter() - tl) * 1000.0, 3)

        self._pipe.active_adapter = condition.adapter
        self._pipe.scheduler = condition.scheduler
        mem_fmt = "channels_last" if condition.use_channels_last else "contiguous"
        self._pipe.unet.to(memory_format=mem_fmt)
        self._pipe.vae.to(memory_format=mem_fmt)

        if condition.use_torch_compile and not self._compiled_once:
            tc = time.perf_counter()
            self._compiled_once = True
            compile_setup_ms = round((time.perf_counter() - tc) * 1000.0, 3)

        setup_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ConditionPrepInfo(
            setup_ms=setup_ms,
            vae_switch_ms=vae_switch_ms,
            vae_active=self._vae_manager.active_vae,
            memory_format=mem_fmt,
            adapter_active=condition.adapter,
            scheduler_active=condition.scheduler,
            taesdxl_cold_load_ms=taesdxl_cold_ms,
            lightning_cold_load_ms=lightning_cold_ms,
            compile_setup_ms=compile_setup_ms,
        )

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        condition: SpeedupCondition,
        config: PreviewSpeedupConfig,
        stage_label: str,
    ) -> SpeedupStepResult:
        assert self._res_adapter is not None
        downscale_ms = 0.0
        upscale_ms = 0.0
        resize_method = "identity"
        work_rgb = rgb_bytes
        work_w, work_h = width, height

        if condition.use_preview_resolution:
            down = self._res_adapter.downscale_for_preview(rgb_bytes, width, height)
            work_rgb = down.rgb_bytes
            work_w, work_h = down.width, down.height
            downscale_ms = down.resize_ms
            resize_method = down.method

        t0 = time.perf_counter()
        cache_hit: bool | None = None
        if condition.use_prompt_cache:
            before_hits = self._prompt_cache.stats()["hits"]
            embeds = self._prompt_cache.get_or_encode(
                self._pipe,
                prompt=config.prompt,
                negative_prompt=config.negative_prompt if condition.negative_prompt_effective else "",
                guidance_scale=condition.guidance_scale,
                do_cfg=condition.negative_prompt_effective,
                model_id=config.model_id,
                device="cpu",
                dtype=config.dtype,
            )
            _ = prompt_kwargs_for_pipe(
                embeds,
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                do_cfg=condition.negative_prompt_effective,
            )
            cache_hit = self._prompt_cache.stats()["hits"] > before_hits

        # Deterministic LUT reflecting condition characteristics:
        # - Prompt cache / channels_last / compile are mathematically near-identical to baseline/taesdxl
        # - TAESDXL introduces slight quantization shift vs full VAE
        # - 4-step / Lightning / 768px introduce distinct controlled shifts
        if condition.condition_id in ("baseline_lcm_6step_cfg1p5", "lcm_6step_prompt_cache"):
            sig_tag = "lcm6_fullvae"
        elif condition.condition_id in (
            "lcm_6step_taesdxl_cache",
            "lcm_6step_taesdxl_channels_last",
            "lcm_6step_taesdxl_compiled",
        ):
            sig_tag = "lcm6_taesdxl"
        else:
            sig_tag = condition.condition_id

        sig = hashlib.sha256(
            f"{sig_tag}|{config.seed}|{config.prompt}|{config.strength:.4f}|"
            f"{condition.num_inference_steps}|{condition.guidance_scale:.2f}".encode("utf-8")
        ).digest()

        levels = max(10, min(48, 12 + condition.num_inference_steps * 4 - (4 if condition.use_taesdxl else 0)))
        step_size = 255.0 / float(levels - 1)
        contrast = 1.0 + 0.16 + 0.015 * condition.num_inference_steps
        strength = config.strength
        luts: list[bytes] = []
        for c in range(3):
            table = bytearray(256)
            shift = ((sig[c] / 255.0) - 0.5) * (14.0 if condition.adapter == "lcm" else 18.0)
            for v in range(256):
                stylized = (v - 127.5) * contrast + 127.5 + shift
                stylized = round(stylized / step_size) * step_size
                blended = v * (1.0 - strength) + stylized * strength
                table[v] = 0 if blended < 0 else (255 if blended > 255 else int(round(blended)))
            luts.append(bytes(table))

        out = bytearray(len(work_rgb))
        out[0::3] = work_rgb[0::3].translate(luts[0])
        out[1::3] = work_rgb[1::3].translate(luts[1])
        out[2::3] = work_rgb[2::3].translate(luts[2])
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        final_rgb = bytes(out)
        if condition.use_preview_resolution and (work_w != width or work_h != height):
            up = self._res_adapter.upscale_to_original(final_rgb, work_w, work_h, width, height)
            final_rgb = up.rgb_bytes
            upscale_ms = up.resize_ms
            if resize_method == "identity":
                resize_method = up.method

        return SpeedupStepResult(
            rgb_bytes=final_rgb,
            width=width,
            height=height,
            infer_width=work_w,
            infer_height=work_h,
            gpu_inference_ms=wall_ms,
            inference_wall_ms=wall_ms,
            downscale_ms=downscale_ms,
            upscale_ms=upscale_ms,
            resize_method=resize_method,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
            prompt_cache_used=condition.use_prompt_cache,
            prompt_cache_hit=cache_hit,
        )

    def cleanup_after_condition(
        self, condition: SpeedupCondition, config: PreviewSpeedupConfig
    ) -> None:
        if condition.use_channels_last:
            self._pipe.unet.to(memory_format="contiguous")
            self._pipe.vae.to(memory_format="contiguous")
        if condition.adapter == "lightning":
            self._pipe.active_adapter = "lcm"
            self._pipe.scheduler = "lcm"

    def prompt_cache_stats(self) -> dict[str, int]:
        return self._prompt_cache.stats()

    def vae_manager_stats(self) -> dict[str, Any]:
        return self._vae_manager.stats()


class DiffusersPreviewSpeedupBackend:
    """Real Diffusers SDXL preview speedup benchmark backend for NVIDIA A100/H100.

    Always casts `pipe = pipe.to(device=device, dtype=torch_dtype)` after base load
    and after every LoRA load to prevent A100 `bf16` + `variant="fp16"` dtype mismatch
    errors (`c10::Half != c10::BFloat16`).
    """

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
        self._device: str = "cuda"
        self._torch_dtype: Any = None
        self._schedulers: dict[str, Any] = {}
        self._base_sched_cfg: Any = None
        self._prompt_cache: PromptEmbedCache | None = None
        self._vae_manager: TinyVaePreviewManager | None = None
        self._res_adapter: PreviewResolutionAdapter | None = None
        self._lightning_loaded: bool = False
        self._channels_last_active: bool = False
        self._uncompiled_unet: Any | None = None
        self._compiled_unet: Any | None = None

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
                    "Install PyTorch CUDA wheel and experiments/requirements-gpu.txt on an A100/H100 VM, "
                    "or run with --dry-run on CPU."
                ),
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _empty_cuda_cache(self) -> None:
        gc.collect()
        if self._device == "cuda" and self._torch is not None:
            cuda = getattr(self._torch, "cuda", None)
            if cuda is not None and hasattr(cuda, "empty_cache"):
                try:
                    cuda.empty_cache()
                except Exception:
                    pass

    def load_models(self, config: PreviewSpeedupConfig) -> SpeedupBaseLoad:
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
                    remediation="Run on NVIDIA A100/H100 (experiments/gpu_plan.md) or pass --dry-run.",
                )
            device_name = str(torch_mod.cuda.get_device_name(0))
            matched = check_allowed_gpu_name(device_name)
            props = torch_mod.cuda.get_device_properties(0)
            total_mem = int(getattr(props, "total_memory", 0))
            cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
            cudnn_mod = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
            cudnn_ver = cudnn_mod.version() if (cudnn_mod and hasattr(cudnn_mod, "version")) else None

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
                "device": "cpu",
                "device_index": None,
                "device_name": "cpu",
                "gpu_policy_matched": None,
                "total_memory_bytes": 0,
                "driver_version": None,
                "cuda_version": None,
                "cudnn_version": None,
            }
            tf32_enabled = False
            real_gpu_verified = False
            disclaimer = "Executed on CPU, NOT on NVIDIA A100/H100."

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

        # 1) Cold base SDXL load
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
            self._base_sched_cfg = pipe.scheduler.config
            self._schedulers = {
                "lcm": diffusers_mod.LCMScheduler.from_config(self._base_sched_cfg),
                "euler_trailing": diffusers_mod.EulerDiscreteScheduler.from_config(
                    self._base_sched_cfg, timestep_spacing="trailing"
                ),
            }
            pipe.scheduler = self._schedulers["lcm"]
            # Explicitly cast ALL components (incl. text_encoder_2 from fp16 variant) to torch_dtype!
            pipe = pipe.to(device=config.device, dtype=torch_dtype)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                self._empty_cuda_cache()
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
        base_res_peak = int(torch_mod.cuda.max_memory_reserved(0)) if config.device == "cuda" else 0

        # 2) Cold LCM-LoRA load + explicit bf16/device cast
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
            pipe = pipe.to(device=config.device, dtype=torch_dtype)
            if hasattr(pipe, "enable_lora"):
                pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["lcm"], adapter_weights=[1.0])
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                self._empty_cuda_cache()
                raise CudaOomError(
                    f"CUDA OOM loading LCM-LoRA '{config.lcm_lora_repo}': {exc}",
                    stage="cold_lcm_lora_load",
                ) from exc
            raise InferenceRuntimeError(
                f"Failed to load LCM-LoRA '{config.lcm_lora_repo}': {exc}",
                stage="cold_lcm_lora_load",
                remediation="Install peft>=0.13.0 from experiments/requirements-gpu.txt.",
            ) from exc

        lora_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        lora_alloc = int(torch_mod.cuda.memory_allocated(0)) if config.device == "cuda" else 0

        self._pipe = pipe
        self._uncompiled_unet = getattr(pipe, "unet", None)
        self._compiled_unet = None
        self._lightning_loaded = False
        self._channels_last_active = False
        self._prompt_cache = PromptEmbedCache(maxsize=32, torch_module=torch_mod)
        self._vae_manager = TinyVaePreviewManager(
            taesdxl_repo=config.taesdxl_repo,
            revision=config.taesdxl_revision,
            local_files_only=config.local_files_only,
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
        )
        self._res_adapter = PreviewResolutionAdapter(
            max_side=config.preview_res,
            pil_image_module=pil_mod,
        )
        resolved_rev = getattr(pipe, "_commit_hash", None) or config.model_revision

        return SpeedupBaseLoad(
            execution_mode="gpu_diffusers",
            real_gpu_verified=real_gpu_verified,
            disclaimer=disclaimer,
            pipeline_class=type(pipe).__name__,
            resolved_model_revision=str(resolved_rev) if resolved_rev else None,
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
                "gpu_memory_allocated_bytes": lora_alloc,
            },
        )

    def _set_channels_last(self, enabled: bool) -> str:
        assert self._pipe is not None and self._torch is not None
        if enabled == self._channels_last_active:
            return "channels_last" if enabled else "contiguous"

        fmt_attr = "channels_last" if enabled else "contiguous_format"
        mem_fmt = getattr(self._torch, fmt_attr, None)
        if mem_fmt is not None:
            unet_target = self._uncompiled_unet if self._uncompiled_unet is not None else getattr(self._pipe, "unet", None)
            _apply_memory_format(unet_target, mem_fmt)
            _apply_memory_format(getattr(self._pipe, "vae", None), mem_fmt)
            if self._vae_manager is not None and self._vae_manager.tiny_vae is not None:
                _apply_memory_format(self._vae_manager.tiny_vae, mem_fmt)
        self._channels_last_active = enabled
        return "channels_last" if enabled else "contiguous"

    def prepare_condition(
        self, condition: SpeedupCondition, config: PreviewSpeedupConfig
    ) -> ConditionPrepInfo:
        assert (
            self._pipe is not None
            and self._torch is not None
            and self._vae_manager is not None
        )
        torch_mod = self._torch
        pipe = self._pipe
        t0 = time.perf_counter()

        taesdxl_cold_ms: float | None = None
        lightning_cold_ms: float | None = None
        compile_setup_ms: float | None = None

        # Always start from uncompiled UNet before configuring this condition
        if self._uncompiled_unet is not None and hasattr(pipe, "unet"):
            pipe.unet = self._uncompiled_unet

        # 1) Configure VAE (full AutoencoderKL vs TAESDXL, zero reload after initial load)
        if condition.use_taesdxl:
            if not self._vae_manager.is_loaded:
                taesdxl_cold_ms = self._vae_manager.load_tiny_vae(
                    pipe, device=self._device, torch_dtype=self._torch_dtype
                )
            vae_switch_ms = self._vae_manager.use_preview_vae(pipe)
        else:
            vae_switch_ms = self._vae_manager.use_finish_vae(pipe)

        # 2) Configure LoRA adapter & scheduler (always re-cast pipe dtype after LoRA load!)
        if condition.adapter == "lightning":
            if not self._lightning_loaded:
                tl0 = time.perf_counter()
                lightning_kwargs: dict[str, Any] = {
                    "weight_name": config.lightning_lora_weight,
                    "adapter_name": "lightning",
                    "local_files_only": config.local_files_only,
                }
                if config.lightning_lora_revision:
                    lightning_kwargs["revision"] = config.lightning_lora_revision
                pipe.load_lora_weights(config.lightning_lora_repo, **lightning_kwargs)
                # Explicit bf16/device cast after loading Lightning LoRA weights
                pipe = pipe.to(device=self._device, dtype=self._torch_dtype)
                self._pipe = pipe
                if hasattr(pipe, "unet") and pipe.unet is not self._compiled_unet:
                    self._uncompiled_unet = pipe.unet
                if self._device == "cuda":
                    torch_mod.cuda.synchronize(0)
                lightning_cold_ms = round((time.perf_counter() - tl0) * 1000.0, 3)
                self._lightning_loaded = True

            if hasattr(pipe, "enable_lora"):
                pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["lightning"], adapter_weights=[1.0])
            pipe.scheduler = self._schedulers["euler_trailing"]
        else:
            if hasattr(pipe, "enable_lora"):
                pipe.enable_lora()
            if hasattr(pipe, "set_adapters"):
                pipe.set_adapters(["lcm"], adapter_weights=[1.0])
            pipe.scheduler = self._schedulers["lcm"]

        # 3) Configure memory format (revert cleanly when condition does not request channels_last)
        mem_fmt_label = self._set_channels_last(condition.use_channels_last)

        # 4) Configure torch.compile(pipe.unet, mode=...) if requested
        if condition.use_torch_compile:
            compile_fn = getattr(torch_mod, "compile", None)
            if not callable(compile_fn):
                raise InferenceRuntimeError(
                    "torch.compile is not available in this PyTorch build.",
                    stage="compile_unet",
                )
            if self._compiled_unet is None:
                tc0 = time.perf_counter()
                unet_src = self._uncompiled_unet if self._uncompiled_unet is not None else pipe.unet
                self._compiled_unet = compile_fn(unet_src, mode=config.compile_mode)
                compile_setup_ms = round((time.perf_counter() - tc0) * 1000.0, 3)
            pipe.unet = self._compiled_unet

        if self._device == "cuda":
            torch_mod.cuda.synchronize(0)
        setup_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ConditionPrepInfo(
            setup_ms=setup_ms,
            vae_switch_ms=vae_switch_ms,
            vae_active=self._vae_manager.active_vae,
            memory_format=mem_fmt_label,
            adapter_active=condition.adapter,
            scheduler_active=condition.scheduler,
            taesdxl_cold_load_ms=taesdxl_cold_ms,
            lightning_cold_load_ms=lightning_cold_ms,
            compile_setup_ms=compile_setup_ms,
        )

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        condition: SpeedupCondition,
        config: PreviewSpeedupConfig,
        stage_label: str,
    ) -> SpeedupStepResult:
        assert (
            self._pipe is not None
            and self._torch is not None
            and self._pil_image is not None
            and self._prompt_cache is not None
            and self._res_adapter is not None
        )
        torch_mod = self._torch
        pipe = self._pipe

        downscale_ms = 0.0
        upscale_ms = 0.0
        resize_method = "identity"
        work_rgb = rgb_bytes
        work_w, work_h = width, height

        if condition.use_preview_resolution:
            down = self._res_adapter.downscale_for_preview(rgb_bytes, width, height)
            work_rgb = down.rgb_bytes
            work_w, work_h = down.width, down.height
            downscale_ms = down.resize_ms
            resize_method = down.method

        pil_in = self._pil_image.frombytes("RGB", (work_w, work_h), work_rgb)
        generator = torch_mod.Generator(device=self._device).manual_seed(config.seed)

        base_kwargs: dict[str, Any] = {
            "image": pil_in,
            "strength": config.strength,
            "num_inference_steps": condition.num_inference_steps,
            "guidance_scale": condition.guidance_scale,
            "generator": generator,
        }
        cache_hit: bool | None = None

        def _invoke_pipe() -> Any:
            nonlocal cache_hit
            call_kwargs = dict(base_kwargs)
            if condition.use_prompt_cache:
                assert self._prompt_cache is not None
                before_hits = self._prompt_cache.stats()["hits"]
                embeds = self._prompt_cache.get_or_encode(
                    pipe,
                    prompt=config.prompt,
                    negative_prompt=(
                        config.negative_prompt if condition.negative_prompt_effective else ""
                    ),
                    guidance_scale=condition.guidance_scale,
                    do_cfg=condition.negative_prompt_effective,
                    model_id=config.model_id,
                    device=self._device,
                    dtype=config.dtype,
                    torch_dtype=self._torch_dtype,
                )
                cache_hit = self._prompt_cache.stats()["hits"] > before_hits
                call_kwargs.update(
                    prompt_kwargs_for_pipe(
                        embeds,
                        prompt=config.prompt,
                        negative_prompt=config.negative_prompt,
                        do_cfg=condition.negative_prompt_effective,
                    )
                )
            else:
                call_kwargs["prompt"] = config.prompt
                if condition.negative_prompt_effective:
                    call_kwargs["negative_prompt"] = config.negative_prompt

            if condition.use_torch_compile:
                compiler_mod = getattr(torch_mod, "compiler", None)
                mark_step = getattr(compiler_mod, "cudagraph_mark_step_begin", None)
                if callable(mark_step):
                    mark_step()

            with torch_mod.inference_mode():
                return pipe(**call_kwargs)

        try:
            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
                torch_mod.cuda.reset_peak_memory_stats(0)
                start_ev = torch_mod.cuda.Event(enable_timing=True)
                end_ev = torch_mod.cuda.Event(enable_timing=True)
                w0 = time.perf_counter()
                start_ev.record()
                res = _invoke_pipe()
                end_ev.record()
                torch_mod.cuda.synchronize(0)
                wall_ms = round((time.perf_counter() - w0) * 1000.0, 3)
                gpu_ms = round(float(start_ev.elapsed_time(end_ev)), 3)
                peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
                peak_res = int(torch_mod.cuda.max_memory_reserved(0))
                timing_method = "cuda_event"
            else:
                w0 = time.perf_counter()
                res = _invoke_pipe()
                wall_ms = round((time.perf_counter() - w0) * 1000.0, 3)
                gpu_ms = wall_ms
                peak_alloc = peak_res = 0
                timing_method = "perf_counter_cpu"
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                self._empty_cuda_cache()
                raise CudaOomError(
                    f"CUDA OOM during '{stage_label}' ({condition.condition_id}): {exc}",
                    stage=stage_label,
                    details={"condition_id": condition.condition_id, "resolution": f"{work_w}x{work_h}"},
                ) from exc
            raise InferenceRuntimeError(
                f"Inference failed during '{stage_label}' ({condition.condition_id}): {exc}",
                stage=stage_label,
                details={"condition_id": condition.condition_id},
            ) from exc

        out_img = res.images[0].convert("RGB")
        ow, oh = out_img.size
        out_rgb = out_img.tobytes()

        if condition.use_preview_resolution and (ow != width or oh != height):
            up = self._res_adapter.upscale_to_original(out_rgb, ow, oh, width, height)
            out_rgb = up.rgb_bytes
            upscale_ms = up.resize_ms
            if resize_method == "identity":
                resize_method = up.method
            ow, oh = up.width, up.height

        return SpeedupStepResult(
            rgb_bytes=out_rgb,
            width=ow,
            height=oh,
            infer_width=work_w,
            infer_height=work_h,
            gpu_inference_ms=gpu_ms,
            inference_wall_ms=wall_ms,
            downscale_ms=downscale_ms,
            upscale_ms=upscale_ms,
            resize_method=resize_method,
            peak_gpu_memory_bytes=peak_alloc,
            peak_gpu_memory_reserved_bytes=peak_res,
            timing_method=timing_method,
            prompt_cache_used=condition.use_prompt_cache,
            prompt_cache_hit=cache_hit,
        )

    def cleanup_after_condition(
        self, condition: SpeedupCondition, config: PreviewSpeedupConfig
    ) -> None:
        if self._pipe is None:
            return
        if condition.use_torch_compile and self._uncompiled_unet is not None and hasattr(self._pipe, "unet"):
            self._pipe.unet = self._uncompiled_unet
        if condition.use_channels_last:
            self._set_channels_last(False)
        if condition.adapter == "lightning":
            try:
                if hasattr(self._pipe, "set_adapters"):
                    self._pipe.set_adapters(["lcm"], adapter_weights=[1.0])
                if "lcm" in self._schedulers:
                    self._pipe.scheduler = self._schedulers["lcm"]
            except Exception:
                pass
        self._empty_cuda_cache()

    def prompt_cache_stats(self) -> dict[str, int]:
        return self._prompt_cache.stats() if self._prompt_cache is not None else {
            "hits": 0,
            "misses": 0,
            "entries": 0,
            "maxsize": 32,
            "fallbacks": 0,
        }

    def vae_manager_stats(self) -> dict[str, Any]:
        return self._vae_manager.stats() if self._vae_manager is not None else {
            "taesdxl_repo": DEFAULT_TAESDXL_REPO,
            "is_loaded": False,
            "active_vae": "full",
            "load_count": 0,
            "weights_reloaded": False,
            "load_wall_ms": None,
        }


def _build_run_id(config: PreviewSpeedupConfig) -> str:
    if config.run_id:
        return config.run_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = hashlib.sha256(
        f"{config.size}|{config.preview_res}|{config.seed}|{config.strength}|{config.repeats}".encode("utf-8")
    ).hexdigest()[:8]
    return f"preview-speedup-{stamp}-{short}"


def _build_reproduce_command(config: PreviewSpeedupConfig) -> str:
    cmd = [
        "python3",
        "experiments/benchmark_preview_speedup.py",
        "--output-dir",
        str(config.output_dir),
        "--size",
        str(config.size),
        "--preview-res",
        str(config.preview_res),
        "--strength",
        f"{config.strength:g}",
        "--seed",
        str(config.seed),
        "--model-id",
        config.model_id,
        "--lcm-lora-repo",
        config.lcm_lora_repo,
        "--taesdxl-repo",
        config.taesdxl_repo,
        "--dtype",
        config.dtype,
        "--repeats",
        str(config.repeats),
    ]
    if config.input_path is not None:
        cmd.extend(["--input", str(config.input_path)])
    if config.backend == "dry-run":
        cmd.append("--dry-run")
    else:
        cmd.extend(["--backend", "diffusers", "--device", config.device])
    if config.local_files_only:
        cmd.append("--local-files-only")
    if not config.include_lightning:
        cmd.append("--no-include-lightning")
    if config.include_compile:
        cmd.append("--include-compile")
    if not config.warmup:
        cmd.append("--no-warmup")
    return shlex.join(cmd)


def _format_opt_float(val: float | None, fmt: str = ".2f", none_text: str = "-") -> str:
    if val is None:
        return none_text
    return format(val, fmt)


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines = [f"# Issue #47 Preview Speedup Benchmark Summary (`{manifest['run_id']}`)", ""]
    if manifest["execution_mode"] == "dry_run":
        lines.extend(
            [
                "> **WARNING (DRY-RUN)**: Simulated CPU stub output. "
                "NOT real A100/H100 timing or image quality.",
                "",
            ]
        )

    cold = manifest["cold_loads"]
    tae_cold = cold.get("taesdxl_wall_ms")
    ltn_cold = cold.get("lightning_lora_wall_ms")
    lines.extend(
        [
            f"- **Execution Mode**: `{manifest['execution_mode']}` (real_gpu_verified=`{manifest['real_gpu_verified']}`)",
            f"- **GPU**: `{manifest['gpu']['device_name']}`",
            f"- **Resolution**: `{manifest['input']['width']}x{manifest['input']['height']}` "
            f"(preview-res target: `{manifest['parameters']['preview_res']}`)",
            f"- **Fixed Params**: `dtype={manifest['parameters']['dtype']}`, `seed={manifest['parameters']['seed']}`, "
            f"`strength={manifest['parameters']['strength']}`, `repeats={manifest['parameters']['repeats']}`",
            f"- **Cold Loads**: base SDXL=`{cold['base_sdxl']['wall_ms']}` ms | "
            f"LCM-LoRA=`{cold['lcm_lora']['wall_ms']}` ms | "
            f"TAESDXL=`{tae_cold if tae_cold is not None else 'n/a'}` ms | "
            f"Lightning LoRA=`{ltn_cold if ltn_cold is not None else 'n/a'}` ms",
            "",
            "## 1. Condition Comparison",
            "",
            "| Condition | Status | Steps (Eff) | CFG | Neg | VAE | Infer Res | Warmup (ms) | Median GPU (ms) | p95 GPU (ms) | Resize (ms) | Speedup | Peak VRAM (MiB) | Thin-Line | L1 vs Base | PSNR (dB) | Edge IoU |",
            "| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for rec in manifest["conditions"]:
        if rec["status"] != "ok":
            err = rec.get("error", {})
            lines.append(
                f"| `{rec['condition_id']}` | `failed ({err.get('error_code', 'ERR')})` | "
                f"{rec['num_inference_steps']} ({rec['effective_steps']}) | {rec['guidance_scale']} | "
                f"{'Yes' if rec['negative_prompt_effective'] else 'No'} | "
                f"{'taesdxl' if rec['use_taesdxl'] else 'full'} | - | - | - | - | - | - | - | - | - | - | - |"
            )
            continue
        st = rec["stats"]
        q = rec["quality_metrics"]
        w_ms = rec["warmup"]["gpu_inference_ms"] if rec.get("warmup") else None
        psnr_str = (
            "exact"
            if q.get("is_bit_exact_vs_baseline")
            else _format_opt_float(q.get("psnr_vs_baseline_db"), ".2f")
        )
        speedup_str = (
            f"{st['speedup_vs_baseline']:.2f}x"
            if st.get("speedup_vs_baseline") is not None
            else "-"
        )
        lines.append(
            f"| `{rec['condition_id']}` | `ok` | {rec['num_inference_steps']} ({rec['effective_steps']}) | "
            f"{rec['guidance_scale']} | {'Yes' if rec['negative_prompt_effective'] else 'No'} | "
            f"{rec['vae_active']} | `{rec['infer_resolution']}` | "
            f"{_format_opt_float(w_ms, '.2f')} | {st['median_gpu_ms']:.2f} | {st['p95_gpu_ms']:.2f} | "
            f"{st['median_resize_ms']:.2f} | {speedup_str} | {st['peak_gpu_memory_mib']:.2f} | "
            f"{q['thin_line_recall']:.3f} | {_format_opt_float(q.get('l1_diff_vs_baseline'), '.4f')} | "
            f"{psnr_str} | {_format_opt_float(q.get('edge_iou_vs_baseline'), '.3f')} |"
        )

    # Compile details if present
    compiled_recs = [
        r for r in manifest["conditions"] if r["condition_id"] == "lcm_6step_taesdxl_compiled"
    ]
    if compiled_recs and compiled_recs[0].get("compile_timings"):
        ct = compiled_recs[0]["compile_timings"]
        lines.extend(
            [
                "",
                "## 2. `torch.compile` Cold Compile Breakdown",
                "",
                f"- `compile_setup_ms`: `{ct.get('compile_setup_ms')}` ms",
                f"- `compile_warmup_passes_ms`: `{ct.get('warmup_passes_gpu_ms')}`",
                f"- `compile_total_cold_ms`: `{ct.get('compile_total_cold_ms')}` ms",
            ]
        )

    # 7-frame stroke-history replay
    replay = manifest["stroke_history_replay"]
    lines.extend(["", "## 3. 7-Frame Stroke-History Replay (Small-Edit Verification)", ""])
    if replay.get("status") == "ok":
        lines.extend(
            [
                f"- **Selected Fastest CFG Candidate**: `{replay['selected_condition_id']}`",
                f"- **Frames Executed**: `{replay['frames_executed']}/{replay['total_frames']}` "
                f"(skipped=`{replay['frames_skipped']}`, small edits skipped=`{replay['small_incremental_strokes_skipped']}`)",
                f"- **Small Edits Verified (Frames 6 & 7 reflected)**: `{replay['small_edits_verified']}`",
                f"- **Median Frame GPU (ms)**: `{replay['median_frame_gpu_ms']:.3f}` | "
                f"**p95 Frame GPU (ms)**: `{replay['p95_frame_gpu_ms']:.3f}`",
                "",
                "| Frame | Step ID | Small Edit | Input CosSim vs Prev | GPU (ms) | Output L1 Delta vs Prev |",
                "| ---: | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for fr in replay["frames"]:
            lines.append(
                f"| {fr['frame_index']} | `{fr['step_id']}` | "
                f"{'Yes' if fr['is_small_incremental_edit'] else 'No'} | "
                f"{_format_opt_float(fr['input_cosine_similarity_vs_prev'], '.6f')} | "
                f"{fr['gpu_inference_ms']:.2f} | "
                f"{_format_opt_float(fr['output_l1_delta_vs_prev'], '.6f')} |"
            )
    else:
        lines.append(f"- Status: `{replay.get('status')}` ({replay.get('notes', '')})")

    # Failures section if any
    failed = [r for r in manifest["conditions"] if r["status"] != "ok"]
    if failed:
        lines.extend(["", "## 4. Failed / Unavailable Conditions", ""])
        for rec in failed:
            err = rec.get("error", {})
            lines.append(
                f"- `{rec['condition_id']}`: `{err.get('error_code', 'ERROR')}` at `{err.get('stage', '?')}` — {err.get('message', '')}"
            )

    lines.extend(
        [
            "",
            "## Reproduce Command",
            "",
            "```sh",
            manifest["reproduce_command"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_preview_speedup_benchmark(
    config: PreviewSpeedupConfig,
    *,
    backend: PreviewSpeedupBackend | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    run_id = _build_run_id(config)
    run_dir = config.output_dir if config.flat_output else (config.output_dir / run_id)
    resolved_backend = "dry-run" if config.backend == "dry-run" else "diffusers"

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": 47,
        "status": "running",
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "execution_mode": "dry_run" if resolved_backend == "dry-run" else "gpu_diffusers",
        "real_gpu_verified": False,
        "disclaimer": None,
        "reproduce_command": _build_reproduce_command(config),
        "input": {"width": config.size, "height": config.size},
        "parameters": {
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt,
            "strength": config.strength,
            "seed": config.seed,
            "dtype": config.dtype,
            "size": config.size,
            "preview_res": config.preview_res,
            "repeats": config.repeats,
            "warmup_enabled": config.warmup,
            "include_lightning": config.include_lightning,
            "include_compile": config.include_compile,
            "compile_mode": config.compile_mode,
            "compile_warmup_passes": config.compile_warmup_passes,
        },
        "model": {
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_revision": None,
            "lcm_lora_repo": config.lcm_lora_repo,
            "taesdxl_repo": config.taesdxl_repo,
            "lightning_lora_repo": config.lightning_lora_repo,
            "lightning_lora_weight": config.lightning_lora_weight,
            "dtype": config.dtype,
        },
        "gpu": None,
        "environment": _collect_environment_info(),
        "cold_loads": {
            "base_sdxl": None,
            "lcm_lora": None,
            "taesdxl_wall_ms": None,
            "lightning_lora_wall_ms": None,
        },
        "conditions": [],
        "stroke_history_replay": {},
        "prompt_cache_stats": {},
        "vae_manager_stats": {},
        "summary_ranking": {},
        "artifacts": {},
        "overall": {},
        "error": None,
    }

    overall_peak = 0
    try:
        validate_speedup_config(config)
        selected_conditions = resolve_selected_conditions(config)

        # 1. Prepare deterministic 7-frame stroke history & static baseline sketch
        raw_frames = render_stroke_history_frames(size=config.size, max_frame=7)
        rgb_frames: list[dict[str, Any]] = []
        for fr in raw_frames:
            rgba = RgbaImage(width=config.size, height=config.size, pixels=fr["pixels"])  # type: ignore[arg-type]
            rgb = composite_rgba_over_rgb(rgba, (255, 255, 255))
            padded, iw, ih, (pw, ph) = pad_rgb_to_multiple(rgb, config.size, config.size, multiple=8)
            rgb_frames.append(
                {
                    "frame_index": int(fr["frame_index"]),  # type: ignore[arg-type]
                    "step_id": str(fr["step_id"]),
                    "edit_revision": int(fr["edit_revision"]),  # type: ignore[arg-type]
                    "is_small_incremental_edit": bool(fr["is_small_incremental_edit"]),
                    "rgb": rgb,
                    "padded_rgb": padded,
                    "infer_w": iw,
                    "infer_h": ih,
                    "pad_w": pw,
                    "pad_h": ph,
                }
            )

        if config.input_path is not None:
            loaded_in = load_input_image(config.input_path)
            static_w, static_h = loaded_in.width, loaded_in.height
            static_rgb = composite_rgba_over_rgb(loaded_in, (255, 255, 255))
            static_padded, static_iw, static_ih, _ = pad_rgb_to_multiple(
                static_rgb, static_w, static_h, multiple=8
            )
            input_source = str(config.input_path)
        else:
            # Frame 6 is byte-identical to baseline_sketch_wooden_handle_metal_ornament.png
            static_fr = rgb_frames[5]
            static_w, static_h = config.size, config.size
            static_rgb = static_fr["rgb"]
            static_padded = static_fr["padded_rgb"]
            static_iw = static_fr["infer_w"]
            static_ih = static_fr["infer_h"]
            input_source = f"{DEFAULT_STROKE_HISTORY_SPEC}#frame6"

        manifest["input"] = {
            "source": input_source,
            "width": static_w,
            "height": static_h,
            "padded_width": static_iw,
            "padded_height": static_ih,
            "stroke_history_spec": str(DEFAULT_STROKE_HISTORY_SPEC),
        }

        # 2. Load backend models (strict A100/H100 policy check happens inside load_models)
        active_backend: PreviewSpeedupBackend
        if backend is not None:
            active_backend = backend
        elif resolved_backend == "dry-run":
            active_backend = DryRunPreviewSpeedupBackend()
        else:
            active_backend = DiffusersPreviewSpeedupBackend()

        load_info = active_backend.load_models(config)
        manifest["execution_mode"] = load_info.execution_mode
        manifest["real_gpu_verified"] = load_info.real_gpu_verified
        manifest["disclaimer"] = load_info.disclaimer
        manifest["gpu"] = load_info.gpu
        manifest["cold_loads"]["base_sdxl"] = load_info.cold_base_load
        manifest["cold_loads"]["lcm_lora"] = load_info.cold_lcm_lora_load
        manifest["model"]["resolved_revision"] = load_info.resolved_model_revision
        manifest["model"]["pipeline_class"] = load_info.pipeline_class
        manifest["model"]["tf32_enabled"] = load_info.tf32_enabled
        overall_peak = max(
            overall_peak, int(load_info.cold_base_load.get("gpu_memory_peak_bytes", 0))
        )

        run_dir.mkdir(parents=True, exist_ok=True)
        input_png_path = run_dir / "input_sketch.png"
        write_png_file(input_png_path, static_w, static_h, static_rgb, color_type=2)

        # 3. Evaluate all selected conditions (per-condition failures recorded gracefully!)
        contact_tiles: list[tuple[str, bytes | None, int, int]] = [
            ("INPUT SKETCH", static_rgb, static_w, static_h)
        ]
        baseline_rgb: bytes | None = None
        baseline_median_gpu_ms: float | None = None
        condition_outputs: dict[str, bytes] = {}
        failed_condition_ids: list[str] = []

        for cond in selected_conditions:
            effective_steps = int(cond.num_inference_steps * config.strength)
            cache_before = active_backend.prompt_cache_stats()
            cond_in_rgb = static_rgb if cond.use_preview_resolution else static_padded
            cond_in_w = static_w if cond.use_preview_resolution else static_iw
            cond_in_h = static_h if cond.use_preview_resolution else static_ih
            try:
                prep = active_backend.prepare_condition(cond, config)
                if prep.taesdxl_cold_load_ms is not None and manifest["cold_loads"]["taesdxl_wall_ms"] is None:
                    manifest["cold_loads"]["taesdxl_wall_ms"] = prep.taesdxl_cold_load_ms
                if prep.lightning_cold_load_ms is not None and manifest["cold_loads"]["lightning_lora_wall_ms"] is None:
                    manifest["cold_loads"]["lightning_lora_wall_ms"] = prep.lightning_cold_load_ms

                # Separate cold/warmup vs warm measurements
                warmup_rec: dict[str, Any] | None = None
                compile_timings: dict[str, Any] | None = None

                if cond.use_torch_compile:
                    compile_warmup_ms: list[float] = []
                    compile_wall_ms: list[float] = []
                    for pass_idx in range(1, config.compile_warmup_passes + 1):
                        tw0 = time.perf_counter()
                        w_step = active_backend.infer(
                            rgb_bytes=cond_in_rgb,
                            width=cond_in_w,
                            height=cond_in_h,
                            condition=cond,
                            config=config,
                            stage_label=f"{cond.condition_id}_compile_warmup_{pass_idx}",
                        )
                        overall_peak = max(overall_peak, w_step.peak_gpu_memory_bytes)
                        compile_warmup_ms.append(w_step.gpu_inference_ms)
                        compile_wall_ms.append(round((time.perf_counter() - tw0) * 1000.0, 3))
                    compile_total = round(
                        (prep.compile_setup_ms or 0.0) + sum(compile_wall_ms), 3
                    )
                    compile_timings = {
                        "compile_mode": config.compile_mode,
                        "compile_setup_ms": prep.compile_setup_ms,
                        "warmup_passes": config.compile_warmup_passes,
                        "warmup_passes_gpu_ms": compile_warmup_ms,
                        "warmup_passes_wall_ms": compile_wall_ms,
                        "compile_total_cold_ms": compile_total,
                    }
                    warmup_rec = {
                        "gpu_inference_ms": compile_warmup_ms[0],
                        "total_ms": compile_wall_ms[0],
                        "compile_warmup_passes": config.compile_warmup_passes,
                    }
                elif config.warmup:
                    tw0 = time.perf_counter()
                    w_step = active_backend.infer(
                        rgb_bytes=cond_in_rgb,
                        width=cond_in_w,
                        height=cond_in_h,
                        condition=cond,
                        config=config,
                        stage_label=f"{cond.condition_id}_warmup",
                    )
                    overall_peak = max(overall_peak, w_step.peak_gpu_memory_bytes)
                    warmup_rec = {
                        "gpu_inference_ms": w_step.gpu_inference_ms,
                        "inference_wall_ms": w_step.inference_wall_ms,
                        "downscale_ms": w_step.downscale_ms,
                        "upscale_ms": w_step.upscale_ms,
                        "total_ms": round((time.perf_counter() - tw0) * 1000.0, 3),
                        "peak_gpu_memory_bytes": w_step.peak_gpu_memory_bytes,
                        "peak_gpu_memory_mib": bytes_to_mib(w_step.peak_gpu_memory_bytes),
                        "prompt_cache_hit": w_step.prompt_cache_hit,
                        "timing_method": w_step.timing_method,
                    }

                iterations: list[dict[str, Any]] = []
                out_path = run_dir / f"{cond.condition_id}.png"
                last_rgb: bytes | None = None
                infer_res_str = f"{cond_in_w}x{cond_in_h}"
                resize_method_used = "identity"

                for rep in range(1, config.repeats + 1):
                    t_i0 = time.perf_counter()
                    step = active_backend.infer(
                        rgb_bytes=cond_in_rgb,
                        width=cond_in_w,
                        height=cond_in_h,
                        condition=cond,
                        config=config,
                        stage_label=f"{cond.condition_id}_repeat_{rep}",
                    )
                    cropped = crop_rgb(step.rgb_bytes, step.width, step.height, static_w, static_h)
                    total_ms = round((time.perf_counter() - t_i0) * 1000.0, 3)
                    overall_peak = max(overall_peak, step.peak_gpu_memory_bytes)
                    last_rgb = cropped
                    infer_res_str = f"{step.infer_width}x{step.infer_height}"
                    resize_method_used = step.resize_method
                    resize_ms = round(step.downscale_ms + step.upscale_ms, 3)
                    iterations.append(
                        {
                            "repeat_index": rep,
                            "gpu_inference_ms": step.gpu_inference_ms,
                            "inference_wall_ms": step.inference_wall_ms,
                            "downscale_ms": step.downscale_ms,
                            "upscale_ms": step.upscale_ms,
                            "resize_ms": resize_ms,
                            "gpu_plus_resize_ms": round(step.gpu_inference_ms + resize_ms, 3),
                            "total_ms": total_ms,
                            "peak_gpu_memory_bytes": step.peak_gpu_memory_bytes,
                            "peak_gpu_memory_mib": bytes_to_mib(step.peak_gpu_memory_bytes),
                            "peak_gpu_memory_reserved_bytes": step.peak_gpu_memory_reserved_bytes,
                            "prompt_cache_hit": step.prompt_cache_hit,
                            "timing_method": step.timing_method,
                        }
                    )

                assert last_rgb is not None
                write_png_file(out_path, static_w, static_h, last_rgb, color_type=2)
                condition_outputs[cond.condition_id] = last_rgb

                gpu_times = [it["gpu_inference_ms"] for it in iterations]
                resize_times = [it["resize_ms"] for it in iterations]
                gpu_plus_resize = [it["gpu_plus_resize_ms"] for it in iterations]
                median_gpu = round(compute_percentile(gpu_times, 50.0), 3)
                p95_gpu = round(compute_percentile(gpu_times, 95.0), 3)
                median_resize = round(compute_percentile(resize_times, 50.0), 3)
                median_gpu_plus_resize = round(compute_percentile(gpu_plus_resize, 50.0), 3)
                cond_peak = max(it["peak_gpu_memory_bytes"] for it in iterations)

                if cond.condition_id == BASELINE_CONDITION_ID:
                    baseline_rgb = last_rgb
                    baseline_median_gpu_ms = median_gpu

                cache_after = active_backend.prompt_cache_stats()
                contact_tiles.append((cond.short_label, last_rgb, static_w, static_h))

                manifest["conditions"].append(
                    {
                        "condition_id": cond.condition_id,
                        "short_label": cond.short_label,
                        "description": cond.description,
                        "status": "ok",
                        "adapter": cond.adapter,
                        "scheduler": cond.scheduler,
                        "num_inference_steps": cond.num_inference_steps,
                        "effective_steps": effective_steps,
                        "guidance_scale": cond.guidance_scale,
                        "negative_prompt_effective": cond.negative_prompt_effective,
                        "use_prompt_cache": cond.use_prompt_cache,
                        "use_taesdxl": cond.use_taesdxl,
                        "use_channels_last": cond.use_channels_last,
                        "use_preview_resolution": cond.use_preview_resolution,
                        "use_torch_compile": cond.use_torch_compile,
                        "vae_active": prep.vae_active,
                        "vae_switch_ms": prep.vae_switch_ms,
                        "memory_format": prep.memory_format,
                        "infer_resolution": infer_res_str,
                        "resize_method": resize_method_used,
                        "prep_setup_ms": prep.setup_ms,
                        "output_path": str(out_path),
                        "output_sha256": sha256_file(out_path),
                        "warmup": warmup_rec,
                        "compile_timings": compile_timings,
                        "iterations": iterations,
                        "prompt_cache_delta": {
                            "hits": cache_after["hits"] - cache_before["hits"],
                            "misses": cache_after["misses"] - cache_before["misses"],
                        },
                        "stats": {
                            "count": len(iterations),
                            "individual_gpu_ms": gpu_times,
                            "median_gpu_ms": median_gpu,
                            "p95_gpu_ms": p95_gpu,
                            "median_resize_ms": median_resize,
                            "median_gpu_plus_resize_ms": median_gpu_plus_resize,
                            "speedup_vs_baseline": None,  # Backfilled once baseline is known
                            "peak_gpu_memory_bytes": cond_peak,
                            "peak_gpu_memory_mib": bytes_to_mib(cond_peak),
                        },
                        "quality_metrics": None,  # Backfilled once baseline_rgb is resolved
                        "error": None,
                    }
                )
            except BaseException as exc:
                # Never swallow hard policy errors if one somehow slipped past load_models
                if isinstance(exc, EnvironmentPolicyError):
                    raise
                if isinstance(exc, BaselineError):
                    err_dict = exc.to_dict()
                else:
                    err_dict = {
                        "error_code": "CONDITION_FAILED",
                        "stage": f"condition_{cond.condition_id}",
                        "message": str(exc),
                        "exception_type": type(exc).__name__,
                    }
                failed_condition_ids.append(cond.condition_id)
                contact_tiles.append((cond.short_label, None, static_w, static_h))
                manifest["conditions"].append(
                    {
                        "condition_id": cond.condition_id,
                        "short_label": cond.short_label,
                        "description": cond.description,
                        "status": "failed",
                        "adapter": cond.adapter,
                        "scheduler": cond.scheduler,
                        "num_inference_steps": cond.num_inference_steps,
                        "effective_steps": effective_steps,
                        "guidance_scale": cond.guidance_scale,
                        "negative_prompt_effective": cond.negative_prompt_effective,
                        "use_prompt_cache": cond.use_prompt_cache,
                        "use_taesdxl": cond.use_taesdxl,
                        "use_channels_last": cond.use_channels_last,
                        "use_preview_resolution": cond.use_preview_resolution,
                        "use_torch_compile": cond.use_torch_compile,
                        "output_path": None,
                        "output_sha256": None,
                        "stats": None,
                        "quality_metrics": None,
                        "error": err_dict,
                    }
                )
            finally:
                try:
                    active_backend.cleanup_after_condition(cond, config)
                except Exception:
                    pass

        # 4. Backfill speedups & quality metrics against baseline_lcm_6step_cfg1p5
        for rec in manifest["conditions"]:
            if rec["status"] != "ok":
                continue
            cid = rec["condition_id"]
            if baseline_median_gpu_ms is not None and baseline_median_gpu_ms > 0.0:
                denom = max(1e-6, float(rec["stats"]["median_gpu_plus_resize_ms"]))
                rec["stats"]["speedup_vs_baseline"] = round(baseline_median_gpu_ms / denom, 3)
            rec["quality_metrics"] = compute_quality_metrics(
                sketch_rgb=static_rgb,
                candidate_rgb=condition_outputs[cid],
                baseline_rgb=baseline_rgb,
                width=static_w,
                height=static_h,
            )

        succeeded_recs = [r for r in manifest["conditions"] if r["status"] == "ok"]
        if not succeeded_recs:
            raise InferenceRuntimeError(
                "All benchmark conditions failed; no preview speedup results produced.",
                stage="run_conditions",
                details={"failed_conditions": failed_condition_ids},
            )

        # 5. Select fastest CFG-enabled candidate & run 7-frame stroke-history replay
        cfg_succeeded = [
            r for r in succeeded_recs if r["negative_prompt_effective"]
        ]
        if config.replay_condition_id is not None:
            matching = [r for r in succeeded_recs if r["condition_id"] == config.replay_condition_id]
            selected_replay_rec = matching[0] if matching else None
        elif cfg_succeeded:
            selected_replay_rec = min(
                cfg_succeeded,
                key=lambda r: (
                    r["stats"]["median_gpu_plus_resize_ms"],
                    r["stats"]["median_gpu_ms"],
                ),
            )
        else:
            selected_replay_rec = None

        replay_sheet_path: Path | None = None
        if selected_replay_rec is not None:
            replay_cond = CONDITIONS_BY_ID[selected_replay_rec["condition_id"]]
            active_backend.prepare_condition(replay_cond, config)

            stride_px = 4 if config.size >= 512 else 1
            frame_sims: list[float | None] = [None]
            for idx in range(1, len(rgb_frames)):
                frame_sims.append(
                    round(
                        cosine_similarity_rgb(
                            rgb_frames[idx - 1]["rgb"],
                            rgb_frames[idx]["rgb"],
                            sample_stride_px=stride_px,
                        ),
                        6,
                    )
                )

            replay_frames_out: list[dict[str, Any]] = []
            replay_in_tiles: list[tuple[str, bytes | None, int, int]] = []
            replay_out_tiles: list[tuple[str, bytes | None, int, int]] = []
            prev_out_rgb: bytes | None = None

            try:
                for idx, fr in enumerate(rgb_frames):
                    t_f0 = time.perf_counter()
                    fr_in_rgb = fr["rgb"] if replay_cond.use_preview_resolution else fr["padded_rgb"]
                    fr_in_w = config.size if replay_cond.use_preview_resolution else fr["infer_w"]
                    fr_in_h = config.size if replay_cond.use_preview_resolution else fr["infer_h"]
                    step = active_backend.infer(
                        rgb_bytes=fr_in_rgb,
                        width=fr_in_w,
                        height=fr_in_h,
                        condition=replay_cond,
                        config=config,
                        stage_label=f"replay_{replay_cond.condition_id}_frame_{fr['frame_index']}",
                    )
                    cropped = crop_rgb(
                        step.rgb_bytes, step.width, step.height, config.size, config.size
                    )
                    fr_path = run_dir / f"replay_frame_{fr['frame_index']:02d}.png"
                    write_png_file(fr_path, config.size, config.size, cropped, color_type=2)
                    total_ms = round((time.perf_counter() - t_f0) * 1000.0, 3)
                    overall_peak = max(overall_peak, step.peak_gpu_memory_bytes)

                    out_l1_delta: float | None = None
                    out_changed_px: int | None = None
                    if prev_out_rgb is not None:
                        step_bytes = 12 if config.size >= 512 else 3
                        sample_prev = prev_out_rgb[::step_bytes]
                        sample_curr = cropped[::step_bytes]
                        out_l1_delta = round(
                            sum(abs(a - b) for a, b in zip(sample_prev, sample_curr))
                            / (len(sample_curr) * 255.0),
                            6,
                        )
                        out_changed_px = sum(
                            1
                            for p in range(0, len(cropped), 3)
                            if cropped[p : p + 3] != prev_out_rgb[p : p + 3]
                        ) if config.size <= 256 else sum(
                            1 for a, b in zip(sample_prev, sample_curr) if a != b
                        )
                    prev_out_rgb = cropped

                    suffix = " SMALL" if fr["is_small_incremental_edit"] else ""
                    replay_in_tiles.append(
                        (f"IN F{fr['frame_index']}{suffix}", fr["rgb"], config.size, config.size)
                    )
                    replay_out_tiles.append(
                        (f"OUT F{fr['frame_index']}{suffix}", cropped, config.size, config.size)
                    )
                    replay_frames_out.append(
                        {
                            "frame_index": fr["frame_index"],
                            "step_id": fr["step_id"],
                            "edit_revision": fr["edit_revision"],
                            "is_small_incremental_edit": fr["is_small_incremental_edit"],
                            "input_cosine_similarity_vs_prev": frame_sims[idx],
                            "skipped": False,
                            "gpu_inference_ms": step.gpu_inference_ms,
                            "resize_ms": round(step.downscale_ms + step.upscale_ms, 3),
                            "total_ms": total_ms,
                            "output_l1_delta_vs_prev": out_l1_delta,
                            "output_changed_samples_vs_prev": out_changed_px,
                            "output_path": str(fr_path),
                            "output_sha256": sha256_file(fr_path),
                        }
                    )
            finally:
                active_backend.cleanup_after_condition(replay_cond, config)

            replay_gpu_ms = [f["gpu_inference_ms"] for f in replay_frames_out]
            small_frames = [f for f in replay_frames_out if f["is_small_incremental_edit"]]
            small_edits_verified = (
                len(replay_frames_out) == 7
                and len(small_frames) == 2
                and all(not f["skipped"] for f in small_frames)
                and all(
                    (f["output_l1_delta_vs_prev"] is not None and f["output_l1_delta_vs_prev"] > 0.0)
                    for f in small_frames
                )
            )

            rp_in_rgb, rp_w, rp_h = build_contact_sheet_rgb(replay_in_tiles, tile_size=192)
            rp_out_rgb, rp_w2, rp_h2 = build_contact_sheet_rgb(replay_out_tiles, tile_size=192)
            assert rp_w == rp_w2 and rp_h == rp_h2
            replay_sheet_path = run_dir / "contact_sheet_replay.png"
            write_png_file(replay_sheet_path, rp_w, rp_h * 2, rp_in_rgb + rp_out_rgb, color_type=2)

            manifest["stroke_history_replay"] = {
                "status": "ok",
                "dataset_id": "assetink-stroke-history-wood-metal-7frames",
                "selected_condition_id": replay_cond.condition_id,
                "negative_prompt_effective": replay_cond.negative_prompt_effective,
                "total_frames": len(rgb_frames),
                "frames_executed": len(replay_frames_out),
                "frames_skipped": 0,
                "small_incremental_strokes_skipped": 0,
                "small_edits_verified": small_edits_verified,
                "median_frame_gpu_ms": round(compute_percentile(replay_gpu_ms, 50.0), 3),
                "p95_frame_gpu_ms": round(compute_percentile(replay_gpu_ms, 95.0), 3),
                "frames": replay_frames_out,
            }
        else:
            manifest["stroke_history_replay"] = {
                "status": "skipped_no_cfg_candidate",
                "notes": "No CFG-enabled condition succeeded for 7-frame stroke-history replay.",
                "frames": [],
            }

        # 6. Write contact_sheet.png, summary.md, and manifest.json
        sheet_rgb, sheet_w, sheet_h = build_contact_sheet_rgb(contact_tiles, tile_size=224)
        contact_sheet_path = run_dir / "contact_sheet.png"
        write_png_file(contact_sheet_path, sheet_w, sheet_h, sheet_rgb, color_type=2)

        ranked_overall = sorted(
            succeeded_recs,
            key=lambda r: (
                r["stats"]["median_gpu_plus_resize_ms"],
                r["stats"]["median_gpu_ms"],
            ),
        )
        ranked_cfg = sorted(
            cfg_succeeded,
            key=lambda r: (
                r["stats"]["median_gpu_plus_resize_ms"],
                r["stats"]["median_gpu_ms"],
            ),
        )

        manifest["prompt_cache_stats"] = active_backend.prompt_cache_stats()
        manifest["vae_manager_stats"] = active_backend.vae_manager_stats()
        manifest["summary_ranking"] = {
            "fastest_overall_condition_id": ranked_overall[0]["condition_id"] if ranked_overall else None,
            "fastest_cfg_condition_id": ranked_cfg[0]["condition_id"] if ranked_cfg else None,
            "succeeded_count": len(succeeded_recs),
            "failed_count": len(failed_condition_ids),
            "failed_condition_ids": failed_condition_ids,
        }

        manifest["status"] = "ok"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
            "overall_peak_gpu_memory_bytes": overall_peak,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak),
        }

        summary_path = run_dir / "summary.md"
        summary_path.write_text(_render_summary_markdown(manifest), encoding="utf-8")

        manifest["artifacts"] = {
            "input_sketch_png": str(input_png_path),
            "contact_sheet_png": str(contact_sheet_path),
            "contact_sheet_replay_png": str(replay_sheet_path) if replay_sheet_path else None,
            "summary_md": str(summary_path),
        }
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return EXIT_OK, manifest, manifest_path

    except BaselineError as exc:
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = exc.to_dict()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
            "overall_peak_gpu_memory_bytes": overall_peak,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak),
        }
        manifest_path = None
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = run_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        except OSError:
            manifest_path = None
        return exc.exit_code, manifest, manifest_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Issue #47 reproducible A100 preview speedup benchmark CLI "
            "(PromptEmbedCache, TAESDXL, channels_last, 4-step LCM, 768px preview, "
            "SDXL-Lightning 4-step LoRA, torch.compile, and 7-frame stroke-history replay)."
        )
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for benchmark outputs")
    parser.add_argument("--run-id", default=None, help="Explicit run ID subdirectory name")
    parser.add_argument("--flat-output", action="store_true", help="Write directly into --output-dir")
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        default=None,
        help="Optional custom input sketch PNG (default: baseline Frame 6 sketch at --size)",
    )
    parser.add_argument("--size", type=int, default=1024, help="Square baseline resolution (default: 1024)")
    parser.add_argument(
        "--preview-res",
        type=int,
        default=DEFAULT_PREVIEW_RES,
        help="Target preview max-side resolution for res768 condition (default: 768)",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--strength", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--vae-id", default=None)
    parser.add_argument("--lcm-lora-repo", default=DEFAULT_LCM_LORA_REPO)
    parser.add_argument("--lcm-lora-revision", default=None)
    parser.add_argument("--taesdxl-repo", default=DEFAULT_TAESDXL_REPO)
    parser.add_argument("--taesdxl-revision", default=None)
    parser.add_argument("--lightning-lora-repo", default=DEFAULT_LIGHTNING_LORA_REPO)
    parser.add_argument("--lightning-lora-weight", default=DEFAULT_LIGHTNING_LORA_WEIGHT)
    parser.add_argument("--lightning-lora-revision", default=None)
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--backend", choices=("auto", "diffusers", "dry-run"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5, help="Warm timed repeats per condition (default: 5)")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--include-lightning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include sdxl_lightning_4step_taesdxl_cache condition (default: True)",
    )
    parser.add_argument(
        "--include-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include lcm_6step_taesdxl_compiled (torch.compile) condition (default: False)",
    )
    parser.add_argument("--compile-mode", default="reduce-overhead")
    parser.add_argument("--compile-warmup-passes", type=int, default=2)
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="Optional explicit subset of condition IDs to run",
    )
    parser.add_argument(
        "--replay-condition-id",
        default=None,
        help="Optional explicit condition ID for 7-frame replay (default: fastest CFG-enabled candidate)",
    )
    parser.add_argument(
        "--simulate-fail-condition",
        default=None,
        help="[dry-run only] Simulate a graceful per-condition failure on the specified condition ID",
    )
    parser.add_argument("--json-summary", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> PreviewSpeedupConfig:
    backend = "dry-run" if args.dry_run else args.backend
    if backend == "auto":
        backend = "diffusers"
    variant = (
        None
        if (args.variant is None or str(args.variant).lower() in ("", "none"))
        else args.variant
    )
    return PreviewSpeedupConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        flat_output=args.flat_output,
        input_path=args.input_path,
        size=args.size,
        preview_res=args.preview_res,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        strength=args.strength,
        seed=args.seed,
        model_id=args.model_id,
        model_revision=args.model_revision,
        variant=variant,
        vae_id=args.vae_id,
        lcm_lora_repo=args.lcm_lora_repo,
        lcm_lora_revision=args.lcm_lora_revision,
        taesdxl_repo=args.taesdxl_repo,
        taesdxl_revision=args.taesdxl_revision,
        lightning_lora_repo=args.lightning_lora_repo,
        lightning_lora_weight=args.lightning_lora_weight,
        lightning_lora_revision=args.lightning_lora_revision,
        dtype=args.dtype,
        device=args.device,
        backend=backend,
        local_files_only=args.local_files_only,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        include_lightning=args.include_lightning,
        include_compile=args.include_compile,
        compile_mode=args.compile_mode,
        compile_warmup_passes=args.compile_warmup_passes,
        conditions=tuple(args.conditions) if args.conditions else None,
        replay_condition_id=args.replay_condition_id,
        simulate_fail_condition=args.simulate_fail_condition,
        json_summary=args.json_summary,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
    except BaselineError as exc:
        print(
            json.dumps({"status": "failed", "error": exc.to_dict()}, ensure_ascii=False),
            file=sys.stderr,
        )
        return exc.exit_code

    exit_code, manifest, manifest_path = run_preview_speedup_benchmark(config)
    if exit_code != EXIT_OK:
        payload = {
            "status": manifest["status"],
            "run_id": manifest["run_id"],
            "manifest_path": str(manifest_path) if manifest_path else None,
            "error": manifest.get("error"),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return exit_code

    if config.json_summary:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        mode_tag = (
            "DRY-RUN (CPU stub)"
            if manifest["execution_mode"] == "dry_run"
            else "GPU (Diffusers)"
        )
        ranking = manifest["summary_ranking"]
        print(
            f"[{mode_tag}] Completed Issue #47 preview speedup benchmark "
            f"({ranking['succeeded_count']} ok, {ranking['failed_count']} failed; "
            f"fastest CFG={ranking['fastest_cfg_condition_id']}). Manifest: {manifest_path}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
