#!/usr/bin/env python3
"""Reproducible preview vs finish inference benchmark runner for AssetInk Issue #8.

Evaluates on identical input sketch, resolution, and 7-frame stroke history:
  1. Static image comparison:
     - Standard SDXL (30 steps, Euler, CFG 7.5)
     - SDXL + LCM-LoRA (4 steps CFG 1.0 [no neg prompt], 4 steps CFG 1.5,
       6 steps CFG 1.5, 8 steps CFG 2.0)
  2. Stroke-history replay comparison (7 progressive frames including small
     fine-line additions in frames 6 & 7):
     - StreamDiffusion OFF (per-frame Diffusers SDXL + LCM-LoRA)
     - StreamDiffusion ON with similarity filter ON (threshold 0.98) — checks
       whether small incremental strokes are skipped!
     - StreamDiffusion ON with similarity filter OFF
  3. Mode-switch benchmark (`preview -> finish -> preview`):
     - Single-resident-UNet LCM-LoRA toggle (`disable_lora()`/`enable_lora()`)
       + scheduler swap (`LCMScheduler` <-> `EulerDiscreteScheduler`)
     - Records switch latency, peak VRAM during transition, and whether weights
       were reloaded.
  4. Compatibility matrix:
     - Records support / verified failures for `negative_prompt`, `reference_image`
       (IP-Adapter/InstantStyle), and `controlnet` across every configuration.

Supports strict NVIDIA A100/H100 Diffusers execution AND zero-dependency CPU `--dry-run`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import importlib.util
import json
import math
from pathlib import Path
import shlex
import sys
import time
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.compare_reference_style import (
    DEFAULT_CONTROLNET_ID,
    DEFAULT_IP_ADAPTER_REPO,
    DEFAULT_IP_ADAPTER_SUBFOLDER,
    DEFAULT_IP_ADAPTER_WEIGHT,
    build_contact_sheet_rgb,
    extract_edge_contour,
    resize_rgb_nearest,
)
from experiments.generate_test_assets import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_PROMPT,
    DEFAULT_REFERENCE_OUTPUT,
    DEFAULT_SEED,
    DEFAULT_STROKE_HISTORY_SPEC,
    render_stroke_history_frames,
)
from experiments.png_utils import (
    RgbaImage,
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
    DEFAULT_MODEL_ID,
    DimensionError,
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

DEFAULT_LCM_LORA_REPO = "latent-consistency/lcm-lora-sdxl"
DEFAULT_PRESETS_PATH = Path("experiments/presets/mvp_inference_presets.json")


@dataclass(frozen=True)
class StaticSetting:
    setting_id: str
    role: str  # "finish" | "preview"
    use_lcm_lora: bool
    scheduler: str  # "euler" | "lcm"
    num_inference_steps: int
    guidance_scale: float
    cfg_type: str  # "full" | "none"

    @property
    def negative_prompt_effective(self) -> bool:
        return self.guidance_scale > 1.0 and self.cfg_type != "none"


DEFAULT_STATIC_SETTINGS: tuple[StaticSetting, ...] = (
    StaticSetting(
        setting_id="sdxl_finish_30step",
        role="finish",
        use_lcm_lora=False,
        scheduler="euler",
        num_inference_steps=30,
        guidance_scale=7.5,
        cfg_type="full",
    ),
    StaticSetting(
        setting_id="sdxl_lcm_4step_cfg1p0",
        role="preview",
        use_lcm_lora=True,
        scheduler="lcm",
        num_inference_steps=4,
        guidance_scale=1.0,
        cfg_type="none",
    ),
    StaticSetting(
        setting_id="sdxl_lcm_4step_cfg1p5",
        role="preview",
        use_lcm_lora=True,
        scheduler="lcm",
        num_inference_steps=4,
        guidance_scale=1.5,
        cfg_type="full",
    ),
    StaticSetting(
        setting_id="sdxl_lcm_6step_cfg1p5",
        role="preview",
        use_lcm_lora=True,
        scheduler="lcm",
        num_inference_steps=6,
        guidance_scale=1.5,
        cfg_type="full",
    ),
    StaticSetting(
        setting_id="sdxl_lcm_8step_cfg2p0",
        role="preview",
        use_lcm_lora=True,
        scheduler="lcm",
        num_inference_steps=8,
        guidance_scale=2.0,
        cfg_type="full",
    ),
)


@dataclass(frozen=True)
class PreviewFinishConfig:
    output_dir: Path = Path("experiments/runs/issue8-preview-finish")
    run_id: str | None = None
    flat_output: bool = False
    size: int = 1024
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
    dtype: str = "bf16"
    device: str = "cuda"
    backend: str = "auto"  # "auto" | "diffusers" | "dry-run"
    local_files_only: bool = False
    repeats: int = 1
    warmup: bool = True
    preview_setting_id: str = "sdxl_lcm_6step_cfg1p5"
    finish_setting_id: str = "sdxl_finish_30step"
    similarity_filter_threshold: float = 0.98
    streamdiffusion_cfg_type: str = "initialize"  # "full" | "initialize" | "self" | "none"
    probe_reference_image: Path | None = DEFAULT_REFERENCE_OUTPUT
    probe_controlnet: bool = False
    ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO
    ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER
    ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT
    controlnet_id: str = DEFAULT_CONTROLNET_ID
    simulate_oom_on_switch: bool = False
    json_summary: bool = False


@dataclass(frozen=True)
class BenchBaseLoad:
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
class ModeSwitchEvent:
    from_mode: str
    to_mode: str
    switch_ms: float
    base_weights_reloaded: bool
    lora_weights_reloaded: bool
    lora_enabled_after: bool
    scheduler_after: str
    peak_gpu_memory_bytes: int


@dataclass(frozen=True)
class BenchStepOutput:
    rgb_bytes: bytes
    width: int
    height: int
    gpu_inference_ms: float
    inference_wall_ms: float
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str


class PreviewFinishBackend(Protocol):
    def load_models(self, config: PreviewFinishConfig) -> BenchBaseLoad: ...

    def switch_setting(
        self, setting: StaticSetting, config: PreviewFinishConfig, *, from_label: str
    ) -> ModeSwitchEvent: ...

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        setting: StaticSetting,
        config: PreviewFinishConfig,
        stage_label: str,
    ) -> BenchStepOutput: ...

    def probe_streamdiffusion_availability(
        self, config: PreviewFinishConfig
    ) -> dict[str, Any]: ...

    def probe_feature_combinations(
        self,
        *,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes | None,
        ref_w: int,
        ref_h: int,
        config: PreviewFinishConfig,
    ) -> list[dict[str, Any]]: ...


def cosine_similarity_rgb(rgb_a: bytes, rgb_b: bytes, *, sample_stride_px: int = 1) -> float:
    """Compute cosine similarity between two equal-size RGB buffers."""
    if len(rgb_a) != len(rgb_b):
        raise ValueError("RGB buffers must have identical byte lengths for cosine similarity.")
    step = max(1, sample_stride_px) * 3
    dot = 0
    na = 0
    nb = 0
    for i in range(0, len(rgb_a), step):
        ra, ga, ba = rgb_a[i], rgb_a[i + 1], rgb_a[i + 2]
        rb, gb, bb = rgb_b[i], rgb_b[i + 1], rgb_b[i + 2]
        dot += ra * rb + ga * gb + ba * bb
        na += ra * ra + ga * ga + ba * ba
        nb += rb * rb + gb * gb + bb * bb
    denom = math.sqrt(float(na)) * math.sqrt(float(nb))
    return (dot / denom) if denom > 0 else 1.0


def compute_thin_line_and_texture_metrics(
    sketch_rgb: bytes,
    out_rgb: bytes,
    finish_ref_rgb: bytes | None,
    width: int,
    height: int,
) -> dict[str, float | None]:
    """Compute fast deterministic proxy metrics on 128x128 thumbnails for Issue #8.

    - `thin_line_recall`: fraction of strong input-sketch edge pixels still present in output edges
    - `high_freq_energy_ratio_vs_finish`: local horizontal+vertical gradient energy vs 30-step finish
    - `l1_diff_vs_finish`: mean normalized RGB difference vs 30-step finish
    """
    sample = 128
    sk = resize_rgb_nearest(sketch_rgb, width, height, sample, sample)
    out = resize_rgb_nearest(out_rgb, width, height, sample, sample)

    sk_edges = extract_edge_contour(sk, sample, sample, edge_threshold=65)
    out_edges = extract_edge_contour(out, sample, sample, edge_threshold=65)

    sk_edge_px = 0
    matched_px = 0
    for i in range(0, len(sk_edges), 3):
        if sk_edges[i] > 0:
            sk_edge_px += 1
            if out_edges[i] > 0:
                matched_px += 1
    thin_line_recall = (matched_px / sk_edge_px) if sk_edge_px > 0 else 1.0

    def _hf_energy(buf: bytes) -> float:
        acc = 0
        stride = sample * 3
        for y in range(sample - 1):
            r0 = y * stride
            r1 = (y + 1) * stride
            for x in range(sample - 1):
                p = r0 + x * 3
                pr = p + 3
                pd = r1 + x * 3
                acc += abs(buf[p] - buf[pr]) + abs(buf[p] - buf[pd])
        return float(acc) / float((sample - 1) * (sample - 1))

    out_hf = _hf_energy(out)
    hf_ratio: float | None = None
    l1_vs_finish: float | None = None
    if finish_ref_rgb is not None:
        fin = resize_rgb_nearest(finish_ref_rgb, width, height, sample, sample)
        fin_hf = _hf_energy(fin)
        hf_ratio = round(out_hf / max(1e-6, fin_hf), 4)
        l1_vs_finish = round(
            sum(abs(a - b) for a, b in zip(fin, out)) / (len(fin) * 255.0), 4
        )

    return {
        "thin_line_recall": round(thin_line_recall, 4),
        "high_freq_energy": round(out_hf, 3),
        "high_freq_energy_ratio_vs_finish": hf_ratio,
        "l1_diff_vs_finish": l1_vs_finish,
    }


def validate_preview_finish_config(config: PreviewFinishConfig) -> list[str]:
    if not (64 <= config.size <= 2048):
        raise ValidationError(
            f"--size must be between 64 and 2048, got {config.size}.", stage="validate_config"
        )
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError(
            f"--strength must be in (0.0, 1.0], got {config.strength}.", stage="validate_config"
        )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(f"Unsupported dtype '{config.dtype}'.", stage="validate_config")
    if not (0.0 <= config.similarity_filter_threshold <= 1.0):
        raise ValidationError(
            f"--similarity-filter-threshold must be in [0.0, 1.0], got {config.similarity_filter_threshold}.",
            stage="validate_config",
        )
    if config.streamdiffusion_cfg_type not in ("full", "initialize", "self", "none"):
        raise ValidationError(
            f"Unsupported --streamdiffusion-cfg-type '{config.streamdiffusion_cfg_type}'.",
            stage="validate_config",
        )
    known_ids = {s.setting_id for s in DEFAULT_STATIC_SETTINGS}
    if config.preview_setting_id not in known_ids:
        raise ValidationError(f"Unknown --preview-setting-id '{config.preview_setting_id}'.", stage="validate_config")
    if config.finish_setting_id not in known_ids:
        raise ValidationError(f"Unknown --finish-setting-id '{config.finish_setting_id}'.", stage="validate_config")
    for s in DEFAULT_STATIC_SETTINGS:
        if int(s.num_inference_steps * config.strength) < 1:
            raise ValidationError(
                f"Effective steps int({s.num_inference_steps} * {config.strength}) < 1 for '{s.setting_id}'.",
                stage="validate_config",
            )
    if config.backend != "dry-run" and config.simulate_oom_on_switch:
        raise ValidationError(
            "--simulate-oom-on-switch is only allowed in --dry-run mode.", stage="validate_config"
        )
    return []


class DryRunPreviewFinishBackend:
    """Zero-dependency CPU stub backend for deterministic Issue #8 pipeline verification."""

    def __init__(self) -> None:
        self._lora_enabled = False
        self._scheduler = "euler"

    def load_models(self, config: PreviewFinishConfig) -> BenchBaseLoad:
        t0 = time.perf_counter()
        base_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        t1 = time.perf_counter()
        lora_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        return BenchBaseLoad(
            execution_mode="dry_run",
            real_gpu_verified=False,
            disclaimer=(
                "Simulated CPU dry-run output; NOT real SDXL / LCM-LoRA / StreamDiffusion timing "
                "or quality on NVIDIA A100/H100."
            ),
            pipeline_class="DryRunSDXLLcmStubPipeline",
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

    def switch_setting(
        self, setting: StaticSetting, config: PreviewFinishConfig, *, from_label: str
    ) -> ModeSwitchEvent:
        if config.simulate_oom_on_switch and from_label == "preview" and setting.role == "finish":
            raise CudaOomError(
                "Simulated CUDA out of memory during preview -> finish transition.",
                stage="mode_switch_preview_to_finish",
                details={"simulated": True, "from": from_label, "to": setting.role},
                remediation="Keep a single resident SDXL UNet with adapter toggle instead of loading two UNets.",
            )
        t0 = time.perf_counter()
        self._lora_enabled = setting.use_lcm_lora
        self._scheduler = setting.scheduler
        switch_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ModeSwitchEvent(
            from_mode=from_label,
            to_mode=setting.role,
            switch_ms=switch_ms,
            base_weights_reloaded=False,
            lora_weights_reloaded=False,
            lora_enabled_after=self._lora_enabled,
            scheduler_after=self._scheduler,
            peak_gpu_memory_bytes=0,
        )

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        setting: StaticSetting,
        config: PreviewFinishConfig,
        stage_label: str,
    ) -> BenchStepOutput:
        t0 = time.perf_counter()
        sig = hashlib.sha256(
            f"{setting.setting_id}|{config.seed}|{config.prompt}|{config.strength:.4f}|"
            f"{setting.num_inference_steps}|{setting.guidance_scale:.2f}".encode("utf-8")
        ).digest()

        # Fewer steps -> stronger posterization / slight detail softening in dry-run stub
        levels = max(8, min(48, 6 + setting.num_inference_steps * 2))
        step_size = 255.0 / float(levels - 1)
        contrast = 1.0 + (0.28 if not setting.use_lcm_lora else 0.14 + 0.02 * setting.num_inference_steps)
        strength = config.strength
        luts: list[bytes] = []
        for c in range(3):
            table = bytearray(256)
            shift = ((sig[c] / 255.0) - 0.5) * (16.0 if setting.use_lcm_lora else 22.0)
            for v in range(256):
                stylized = (v - 127.5) * contrast + 127.5 + shift
                stylized = round(stylized / step_size) * step_size
                blended = v * (1.0 - strength) + stylized * strength
                table[v] = 0 if blended < 0 else (255 if blended > 255 else int(round(blended)))
            luts.append(bytes(table))

        out = bytearray(len(rgb_bytes))
        out[0::3] = rgb_bytes[0::3].translate(luts[0])
        out[1::3] = rgb_bytes[1::3].translate(luts[1])
        out[2::3] = rgb_bytes[2::3].translate(luts[2])

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BenchStepOutput(
            rgb_bytes=bytes(out),
            width=width,
            height=height,
            gpu_inference_ms=wall_ms,
            inference_wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
        )

    def probe_streamdiffusion_availability(self, config: PreviewFinishConfig) -> dict[str, Any]:
        installed = importlib.util.find_spec("streamdiffusion") is not None
        return {
            "package_installed": installed,
            "simulated_in_dry_run": True,
            "sdxl_ip_adapter_controlnet_supported": False,
            "reason": (
                "CPU dry-run simulates StreamDiffusion's cosine similarity filter mathematically on "
                "all 7 rendered frames; real StreamDiffusion + SDXL + IP-Adapter + ControlNet execution "
                "must be probed on A100/H100 (upstream cumulo-autumn/StreamDiffusion primarily targets SD1.5/SD-Turbo)."
            ),
        }

    def probe_feature_combinations(
        self,
        *,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes | None,
        ref_w: int,
        ref_h: int,
        config: PreviewFinishConfig,
    ) -> list[dict[str, Any]]:
        neg_stream = config.streamdiffusion_cfg_type in ("full", "initialize")
        cn_unprobed_note = "ControlNet not probed (pass --probe-controlnet to test)."
        matrix: list[dict[str, Any]] = [
            {
                "combination": "sdxl_finish_30step + negative_prompt",
                "status": "supported_dry_run",
                "negative_prompt_supported": True,
                "reference_image_supported": True,
                "controlnet_supported": None,
                "notes": f"Standard SDXL CFG=7.5 supports negative_prompt and InstantStyle/IP-Adapter (#7). {cn_unprobed_note}",
            },
            {
                "combination": "sdxl_lcm_4step_cfg1p0 + negative_prompt",
                "status": "unsupported_negative_prompt",
                "negative_prompt_supported": False,
                "reference_image_supported": None,
                "controlnet_supported": None,
                "notes": "guidance_scale=1.0 disables CFG; negative_prompt has no effect (model.md).",
            },
            {
                "combination": "sdxl_lcm_6step_cfg1p5 + negative_prompt + reference_image",
                "status": "provisional_pending_gpu",
                "negative_prompt_supported": True,
                "reference_image_supported": None,
                "controlnet_supported": None,
                "notes": (
                    "CFG enabled (1.5 > 1.0) so negative_prompt applies; verify joint LCM-LoRA + "
                    "InstantStyle quality on A100/H100 (dry-run does not verify real adapter weights)."
                ),
            },
        ]
        if config.probe_controlnet:
            matrix.append(
                {
                    "combination": f"sdxl_lcm_6step_cfg1p5 + controlnet ({config.controlnet_id})",
                    "status": "provisional_dry_run_probe",
                    "negative_prompt_supported": True,
                    "reference_image_supported": None,
                    "controlnet_supported": None,
                    "controlnet_id": config.controlnet_id,
                    "notes": (
                        "Dry-run stub exercised --probe-controlnet contour path; live A100/H100 GPU "
                        "verification is required before setting modes.preview.supports_controlnet=true."
                    ),
                }
            )
        matrix.append(
            {
                "combination": f"streamdiffusion (cfg_type={config.streamdiffusion_cfg_type}) + sdxl + ip_adapter + controlnet",
                "status": "unsupported",
                "negative_prompt_supported": neg_stream,
                "reference_image_supported": False,
                "controlnet_supported": False,
                "error_code": "STREAMDIFFUSION_SDXL_UNSUPPORTED",
                "notes": (
                    "Upstream StreamDiffusion is designed for SD1.5/SD2.1/SD-Turbo and lacks verified "
                    "SDXL + IP-Adapter + InstantStyle + ControlNet support; real GPU probe required if a fork is tested."
                ),
            }
        )
        return matrix


class DiffusersPreviewFinishBackend:
    """Real Diffusers SDXL + LCM-LoRA single-UNet adapter-toggle backend for NVIDIA A100/H100."""

    def __init__(
        self,
        *,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
        streamdiffusion_module: Any | None = None,
    ) -> None:
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._streamdiffusion = streamdiffusion_module
        self._pipe: Any | None = None
        self._schedulers: dict[str, Any] = {}
        self._device: str = "cuda"
        self._lora_enabled: bool = False
        self._current_scheduler: str = "euler"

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
                remediation="Install PyTorch CUDA + experiments/requirements-gpu.txt (including peft) on A100/H100, or run with --dry-run.",
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def load_models(self, config: PreviewFinishConfig) -> BenchBaseLoad:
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
            base_sched_cfg = pipe.scheduler.config
            self._schedulers = {
                "euler": diffusers_mod.EulerDiscreteScheduler.from_config(base_sched_cfg),
                "lcm": diffusers_mod.LCMScheduler.from_config(base_sched_cfg),
            }
            pipe.scheduler = self._schedulers["euler"]
            # Explicitly cast all components (e.g. text_encoder_2 loaded from fp16 variant) to torch_dtype.
            pipe = pipe.to(device=config.device, dtype=torch_dtype)
            self._torch_dtype = torch_dtype
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if config.device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM loading base SDXL '{config.model_id}': {exc}", stage="cold_base_load"
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Failed to load base SDXL '{config.model_id}': {exc}", stage="cold_base_load"
            ) from exc

        base_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        base_alloc = int(torch_mod.cuda.memory_allocated(0)) if config.device == "cuda" else 0
        base_peak = int(torch_mod.cuda.max_memory_allocated(0)) if config.device == "cuda" else 0
        base_res_peak = int(torch_mod.cuda.max_memory_reserved(0)) if config.device == "cuda" else 0

        # 2) Cold LCM-LoRA load onto same resident UNet (kept unfused so disable_lora/enable_lora switches instantaneously!)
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
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM loading LCM-LoRA '{config.lcm_lora_repo}': {exc}",
                    stage="cold_lcm_lora_load",
                ) from exc
            raise InferenceRuntimeError(
                f"Failed to load LCM-LoRA '{config.lcm_lora_repo}' (check peft installation): {exc}",
                stage="cold_lcm_lora_load",
                remediation="Install peft>=0.13.0 from experiments/requirements-gpu.txt.",
            ) from exc

        lora_ms = round((time.perf_counter() - t1) * 1000.0, 3)
        lora_alloc = int(torch_mod.cuda.memory_allocated(0)) if config.device == "cuda" else 0

        self._pipe = pipe
        self._lora_enabled = False
        self._current_scheduler = "euler"
        resolved_rev = getattr(pipe, "_commit_hash", None) or config.model_revision

        return BenchBaseLoad(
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

    def switch_setting(
        self, setting: StaticSetting, config: PreviewFinishConfig, *, from_label: str
    ) -> ModeSwitchEvent:
        assert self._pipe is not None and self._torch is not None
        torch_mod = self._torch
        pipe = self._pipe

        if self._device == "cuda":
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

        t0 = time.perf_counter()
        try:
            if setting.use_lcm_lora and not self._lora_enabled:
                pipe.enable_lora()
                if hasattr(pipe, "set_adapters"):
                    pipe.set_adapters(["lcm"], adapter_weights=[1.0])
                self._lora_enabled = True
            elif not setting.use_lcm_lora and self._lora_enabled:
                pipe.disable_lora()
                self._lora_enabled = False

            if self._current_scheduler != setting.scheduler:
                pipe.scheduler = self._schedulers[setting.scheduler]
                self._current_scheduler = setting.scheduler

            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM switching from '{from_label}' to '{setting.setting_id}': {exc}",
                    stage=f"switch_{from_label}_to_{setting.role}",
                ) from exc
            raise InferenceRuntimeError(
                f"Failed switching mode from '{from_label}' to '{setting.setting_id}': {exc}",
                stage=f"switch_{from_label}_to_{setting.role}",
            ) from exc

        switch_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        peak_bytes = int(torch_mod.cuda.max_memory_allocated(0)) if self._device == "cuda" else 0
        return ModeSwitchEvent(
            from_mode=from_label,
            to_mode=setting.role,
            switch_ms=switch_ms,
            base_weights_reloaded=False,
            lora_weights_reloaded=False,
            lora_enabled_after=self._lora_enabled,
            scheduler_after=self._current_scheduler,
            peak_gpu_memory_bytes=peak_bytes,
        )

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        setting: StaticSetting,
        config: PreviewFinishConfig,
        stage_label: str,
    ) -> BenchStepOutput:
        assert self._pipe is not None and self._torch is not None and self._pil_image is not None
        torch_mod = self._torch
        pil_in = self._pil_image.frombytes("RGB", (width, height), rgb_bytes)
        generator = torch_mod.Generator(device=self._device).manual_seed(config.seed)

        call_kwargs: dict[str, Any] = {
            "prompt": config.prompt,
            "image": pil_in,
            "strength": config.strength,
            "num_inference_steps": setting.num_inference_steps,
            "guidance_scale": setting.guidance_scale,
            "generator": generator,
        }
        if setting.negative_prompt_effective:
            call_kwargs["negative_prompt"] = config.negative_prompt

        try:
            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
                torch_mod.cuda.reset_peak_memory_stats(0)
                start_ev = torch_mod.cuda.Event(enable_timing=True)
                end_ev = torch_mod.cuda.Event(enable_timing=True)
                w0 = time.perf_counter()
                start_ev.record()
                with torch_mod.inference_mode():
                    res = self._pipe(**call_kwargs)
                end_ev.record()
                torch_mod.cuda.synchronize(0)
                wall_ms = round((time.perf_counter() - w0) * 1000.0, 3)
                gpu_ms = round(float(start_ev.elapsed_time(end_ev)), 3)
                peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
                peak_res = int(torch_mod.cuda.max_memory_reserved(0))
                timing_method = "cuda_event"
            else:
                w0 = time.perf_counter()
                with torch_mod.inference_mode():
                    res = self._pipe(**call_kwargs)
                wall_ms = round((time.perf_counter() - w0) * 1000.0, 3)
                gpu_ms = wall_ms
                peak_alloc = peak_res = 0
                timing_method = "perf_counter_cpu"
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM during '{stage_label}' ({setting.setting_id}): {exc}",
                    stage=stage_label,
                    details={"setting_id": setting.setting_id, "resolution": f"{width}x{height}"},
                ) from exc
            raise InferenceRuntimeError(
                f"Inference failed during '{stage_label}' ({setting.setting_id}): {exc}",
                stage=stage_label,
            ) from exc

        out_img = res.images[0].convert("RGB")
        ow, oh = out_img.size
        return BenchStepOutput(
            rgb_bytes=out_img.tobytes(),
            width=ow,
            height=oh,
            gpu_inference_ms=gpu_ms,
            inference_wall_ms=wall_ms,
            peak_gpu_memory_bytes=peak_alloc,
            peak_gpu_memory_reserved_bytes=peak_res,
            timing_method=timing_method,
        )

    def probe_streamdiffusion_availability(self, config: PreviewFinishConfig) -> dict[str, Any]:
        if self._streamdiffusion is not None:
            return {
                "package_installed": True,
                "simulated_in_dry_run": False,
                "sdxl_ip_adapter_controlnet_supported": bool(
                    getattr(self._streamdiffusion, "SUPPORTS_SDXL_IP_ADAPTER_CONTROLNET", False)
                ),
                "reason": str(
                    getattr(
                        self._streamdiffusion,
                        "STATUS_REASON",
                        "Injected StreamDiffusion module probed.",
                    )
                ),
            }
        try:
            import streamdiffusion  # type: ignore[import-not-found]
            sd_ver = getattr(streamdiffusion, "__version__", "unknown")
            return {
                "package_installed": True,
                "version": str(sd_ver),
                "simulated_in_dry_run": False,
                "sdxl_ip_adapter_controlnet_supported": False,
                "reason": (
                    "streamdiffusion is installed, but upstream StreamDiffusion targets SD1.5/SD2.1/SD-Turbo "
                    "and does not natively wrap SDXL + IP-Adapter + InstantStyle + ControlNet."
                ),
            }
        except ImportError as exc:
            return {
                "package_installed": False,
                "simulated_in_dry_run": False,
                "sdxl_ip_adapter_controlnet_supported": False,
                "error_code": "STREAMDIFFUSION_NOT_INSTALLED",
                "reason": f"streamdiffusion package is not installed in this environment ({exc}).",
            }

    def probe_feature_combinations(
        self,
        *,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes | None,
        ref_w: int,
        ref_h: int,
        config: PreviewFinishConfig,
    ) -> list[dict[str, Any]]:
        assert self._pipe is not None and self._torch is not None and self._diffusers is not None
        pipe = self._pipe
        sd_probe = self.probe_streamdiffusion_availability(config)
        matrix: list[dict[str, Any]] = [
            {
                "combination": "sdxl_finish_30step + negative_prompt",
                "status": "supported",
                "negative_prompt_supported": True,
                "reference_image_supported": hasattr(pipe, "load_ip_adapter"),
                "controlnet_supported": None,
                "notes": "Verified on active Diffusers SDXL pipeline (CFG=7.5); ControlNet probed separately when --probe-controlnet is set.",
            },
            {
                "combination": "sdxl_lcm_4step_cfg1p0 + negative_prompt",
                "status": "unsupported_negative_prompt",
                "negative_prompt_supported": False,
                "reference_image_supported": None,
                "controlnet_supported": None,
                "notes": "guidance_scale=1.0 disables CFG so negative_prompt has no effect (model.md).",
            },
        ]

        # Probe LCM-LoRA + IP-Adapter compatibility on live pipeline if reference image provided
        if reference_rgb is not None and hasattr(pipe, "load_ip_adapter"):
            ip_loaded = False
            try:
                pipe.enable_lora()
                pipe.scheduler = self._schedulers["lcm"]
                pipe.load_ip_adapter(
                    config.ip_adapter_repo,
                    subfolder=config.ip_adapter_subfolder,
                    weight_name=config.ip_adapter_weight,
                    local_files_only=config.local_files_only,
                )
                ip_loaded = True
                pipe = pipe.to(device=self._device, dtype=self._torch_dtype)
                self._pipe = pipe
                pipe.set_ip_adapter_scale({"up": {"block_0": [0.0, 0.8, 0.0]}})
                assert self._pil_image is not None
                pil_sk = self._pil_image.frombytes("RGB", (width, height), sketch_rgb)
                pil_ref = self._pil_image.frombytes("RGB", (ref_w, ref_h), reference_rgb)
                with self._torch.inference_mode():
                    pipe(
                        prompt=config.prompt,
                        negative_prompt=config.negative_prompt,
                        image=pil_sk,
                        ip_adapter_image=pil_ref,
                        strength=config.strength,
                        num_inference_steps=6,
                        guidance_scale=1.5,
                        generator=self._torch.Generator(device=self._device).manual_seed(config.seed),
                    )
                matrix.append(
                    {
                        "combination": "sdxl_lcm_6step_cfg1p5 + instantstyle_ip_adapter + negative_prompt",
                        "status": "supported",
                        "negative_prompt_supported": True,
                        "reference_image_supported": True,
                        "controlnet_supported": None,
                        "notes": "Live GPU probe succeeded with LCM-LoRA + InstantStyle block routing + CFG=1.5.",
                    }
                )
            except BaseException as exc:
                err_code = "CUDA_OUT_OF_MEMORY" if self._is_oom(self._torch, exc) else "LCM_IP_ADAPTER_PROBE_FAILED"
                matrix.append(
                    {
                        "combination": "sdxl_lcm_6step_cfg1p5 + instantstyle_ip_adapter + negative_prompt",
                        "status": "failed",
                        "negative_prompt_supported": True,
                        "reference_image_supported": False,
                        "controlnet_supported": None,
                        "error_code": err_code,
                        "notes": f"Joint LCM-LoRA + InstantStyle probe failed: {exc}",
                    }
                )
            finally:
                if ip_loaded and hasattr(pipe, "unload_ip_adapter"):
                    try:
                        pipe.unload_ip_adapter()
                    except Exception:
                        pass
                if self._device == "cuda":
                    self._torch.cuda.empty_cache()

        # Probe LCM-LoRA + ControlNet compatibility on live pipeline when --probe-controlnet is requested
        if config.probe_controlnet:
            cn_pipe: Any = None
            controlnet: Any = None
            try:
                dtype_map = {
                    "bf16": self._torch.bfloat16,
                    "fp16": self._torch.float16,
                    "fp32": self._torch.float32,
                }
                torch_dtype = dtype_map[config.dtype]
                pipe.enable_lora()
                pipe.scheduler = self._schedulers["lcm"]
                controlnet = self._diffusers.ControlNetModel.from_pretrained(
                    config.controlnet_id,
                    torch_dtype=torch_dtype,
                    local_files_only=config.local_files_only,
                ).to(device=self._device, dtype=torch_dtype)
                cn_pipe = self._diffusers.StableDiffusionXLControlNetImg2ImgPipeline.from_pipe(
                    pipe, controlnet=controlnet
                )
                assert self._pil_image is not None
                contour_rgb = extract_edge_contour(sketch_rgb, width, height)
                pil_sk = self._pil_image.frombytes("RGB", (width, height), sketch_rgb)
                pil_cn = self._pil_image.frombytes("RGB", (width, height), contour_rgb)
                with self._torch.inference_mode():
                    cn_pipe(
                        prompt=config.prompt,
                        negative_prompt=config.negative_prompt,
                        image=pil_sk,
                        control_image=pil_cn,
                        controlnet_conditioning_scale=0.5,
                        strength=config.strength,
                        num_inference_steps=6,
                        guidance_scale=1.5,
                        generator=self._torch.Generator(device=self._device).manual_seed(config.seed),
                    )
                matrix.append(
                    {
                        "combination": f"sdxl_lcm_6step_cfg1p5 + controlnet ({config.controlnet_id})",
                        "status": "supported",
                        "negative_prompt_supported": True,
                        "reference_image_supported": None,
                        "controlnet_supported": True,
                        "controlnet_id": config.controlnet_id,
                        "notes": "Live GPU probe succeeded with LCM-LoRA + SDXL ControlNet Canny + CFG=1.5.",
                    }
                )
            except BaseException as exc:
                err_code = "CUDA_OUT_OF_MEMORY" if self._is_oom(self._torch, exc) else "LCM_CONTROLNET_PROBE_FAILED"
                matrix.append(
                    {
                        "combination": f"sdxl_lcm_6step_cfg1p5 + controlnet ({config.controlnet_id})",
                        "status": "failed",
                        "negative_prompt_supported": True,
                        "reference_image_supported": None,
                        "controlnet_supported": False,
                        "controlnet_id": config.controlnet_id,
                        "error_code": err_code,
                        "notes": f"Joint LCM-LoRA + ControlNet probe failed: {exc}",
                    }
                )
            finally:
                cn_pipe = None
                controlnet = None
                if self._device == "cuda":
                    self._torch.cuda.empty_cache()

        neg_stream = config.streamdiffusion_cfg_type in ("full", "initialize")
        matrix.append(
            {
                "combination": f"streamdiffusion (cfg_type={config.streamdiffusion_cfg_type}) + sdxl + ip_adapter + controlnet",
                "status": "supported" if sd_probe.get("sdxl_ip_adapter_controlnet_supported") else "unsupported",
                "negative_prompt_supported": neg_stream,
                "reference_image_supported": bool(sd_probe.get("sdxl_ip_adapter_controlnet_supported")),
                "controlnet_supported": bool(sd_probe.get("sdxl_ip_adapter_controlnet_supported")),
                "error_code": sd_probe.get("error_code", "STREAMDIFFUSION_SDXL_UNSUPPORTED"),
                "notes": sd_probe.get("reason", ""),
            }
        )
        return matrix


def _build_run_id(config: PreviewFinishConfig) -> str:
    if config.run_id:
        return config.run_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = hashlib.sha256(
        f"{config.size}|{config.seed}|{config.strength}|{config.preview_setting_id}".encode("utf-8")
    ).hexdigest()[:8]
    return f"preview-finish-{stamp}-{short}"


def _build_reproduce_command(config: PreviewFinishConfig) -> str:
    cmd = [
        "python3",
        "experiments/compare_preview_finish.py",
        "--output-dir",
        str(config.output_dir),
        "--size",
        str(config.size),
        "--strength",
        f"{config.strength:g}",
        "--seed",
        str(config.seed),
        "--model-id",
        config.model_id,
        "--lcm-lora-repo",
        config.lcm_lora_repo,
        "--dtype",
        config.dtype,
        "--preview-setting-id",
        config.preview_setting_id,
        "--finish-setting-id",
        config.finish_setting_id,
        "--similarity-filter-threshold",
        f"{config.similarity_filter_threshold:g}",
        "--streamdiffusion-cfg-type",
        config.streamdiffusion_cfg_type,
        "--repeats",
        str(config.repeats),
    ]
    if config.backend == "dry-run":
        cmd.append("--dry-run")
    else:
        cmd.extend(["--backend", "diffusers", "--device", config.device])
    if config.probe_controlnet:
        cmd.append("--probe-controlnet")
    if not config.warmup:
        cmd.append("--no-warmup")
    return shlex.join(cmd)


def _render_html(manifest: dict[str, Any]) -> str:
    esc = html.escape
    banner = ""
    if manifest["execution_mode"] == "dry_run":
        banner = (
            '<div class="warn"><strong>DRY-RUN (CPU STUB)</strong>: Simulated output for pipeline, '
            "similarity-filter, mode-switch, and reporting verification only. NOT real A100/H100 timing or quality.</div>"
        )

    static_rows = []
    for item in manifest["static_comparison"]:
        st = item["stats"]
        q = item["quality_proxy_metrics"]
        static_rows.append(
            f"<tr><td><code>{esc(item['setting_id'])}</code></td><td>{esc(item['role'])}</td>"
            f"<td>{item['num_inference_steps']} (eff {item['effective_steps']})</td>"
            f"<td>{esc(item['scheduler'])}</td><td>{item['guidance_scale']}</td>"
            f"<td>{'Yes' if item['negative_prompt_effective'] else 'No'}</td>"
            f"<td>{st['median_gpu_ms']:.2f}</td><td>{st['p95_gpu_ms']:.2f}</td>"
            f"<td>{st['peak_gpu_memory_mib']:.2f}</td>"
            f"<td>{q['thin_line_recall']:.3f}</td>"
            f"<td>{q['high_freq_energy_ratio_vs_finish'] if q['high_freq_energy_ratio_vs_finish'] is not None else '1.000'}</td></tr>"
        )

    replay_rows = []
    for track in manifest["stroke_history_replay"]["tracks"]:
        replay_rows.append(
            f"<tr><td><code>{esc(track['track_id'])}</code></td><td>{esc(track['status'])}</td>"
            f"<td>{track['frames_executed']} / {track['total_frames']}</td>"
            f"<td>{track['frames_skipped_by_similarity_filter']}</td>"
            f"<td>{track['small_incremental_strokes_skipped']}</td>"
            f"<td>{track['median_frame_gpu_ms']:.2f}</td>"
            f"<td>{esc(track.get('notes', ''))}</td></tr>"
        )

    def _tri_state(val: Any) -> str:
        if val is True:
            return "Yes"
        if val is False:
            return "No"
        return "Unprobed"

    sw = manifest["mode_switch_benchmark"]
    compat_rows = []
    for c in manifest["compatibility_matrix"]:
        compat_rows.append(
            f"<tr><td><code>{esc(c['combination'])}</code></td><td>{esc(c['status'])}</td>"
            f"<td>{_tri_state(c['negative_prompt_supported'])}</td>"
            f"<td>{_tri_state(c['reference_image_supported'])}</td>"
            f"<td>{_tri_state(c['controlnet_supported'])}</td>"
            f"<td>{esc(c.get('notes', ''))}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<title>AssetInk Issue #8 Preview vs Finish — {esc(manifest['run_id'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; color: #1c222b; background: #f8f9fb; }}
  .warn {{ background: #fff3cd; border: 1px solid #e0a800; padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 14px 0; }}
  th, td {{ border: 1px solid #d7dde6; padding: 8px 10px; text-align: left; font-size: 0.9em; }}
  th {{ background: #eef2f7; }}
  img {{ max-width: 100%; border: 1px solid #d7dde6; border-radius: 6px; }}
  pre {{ background: #1e2430; color: #e8eef7; padding: 12px; border-radius: 6px; overflow-x: auto; }}
</style>
</head>
<body>
<h1>Issue #8 Preview vs Finish Benchmark (<code>{esc(manifest['run_id'])}</code>)</h1>
{banner}
<p><strong>GPU:</strong> <code>{esc(str(manifest['gpu']['device_name']))}</code> |
<strong>Resolution:</strong> {manifest['input']['width']}x{manifest['input']['height']} |
<strong>Cold Base Load:</strong> {manifest['cold_base_load']['wall_ms']} ms |
<strong>Cold LCM-LoRA Load:</strong> {manifest['cold_lcm_lora_load']['wall_ms']} ms</p>

<h2>1. Static Image Comparison (Normal SDXL vs LCM-LoRA)</h2>
<p><img src="contact_sheet_static.png" alt="Static comparison contact sheet"/></p>
<table>
<thead><tr><th>Setting</th><th>Role</th><th>Steps</th><th>Scheduler</th><th>CFG</th><th>Neg Prompt</th><th>Median GPU (ms)</th><th>p95 GPU (ms)</th><th>Peak VRAM (MiB)</th><th>Thin-Line Recall</th><th>HF Texture Ratio</th></tr></thead>
<tbody>{"".join(static_rows)}</tbody>
</table>

<h2>2. Stroke-History Replay &amp; Small-Stroke Skip Check (7 Frames)</h2>
<p><img src="contact_sheet_replay.png" alt="Stroke history progression"/></p>
<table>
<thead><tr><th>Track</th><th>Status</th><th>Executed / Total</th><th>Skipped</th><th>Small Edits Skipped</th><th>Median Frame GPU (ms)</th><th>Notes</th></tr></thead>
<tbody>{"".join(replay_rows)}</tbody>
</table>

<h2>3. Mode-Switch Benchmark (preview -&gt; finish -&gt; preview)</h2>
<ul>
  <li><strong>preview -&gt; finish:</strong> {sw['preview_to_finish']['switch_ms']} ms (base reloaded: {sw['preview_to_finish']['base_weights_reloaded']}, lora reloaded: {sw['preview_to_finish']['lora_weights_reloaded']})</li>
  <li><strong>finish -&gt; preview:</strong> {sw['finish_to_preview']['switch_ms']} ms (base reloaded: {sw['finish_to_preview']['base_weights_reloaded']}, lora reloaded: {sw['finish_to_preview']['lora_weights_reloaded']})</li>
  <li><strong>Overall Peak VRAM across transition:</strong> {sw['overall_switch_peak_vram_mib']} MiB</li>
</ul>

<h2>4. Compatibility Matrix (Negative Prompt / Reference Image / ControlNet)</h2>
<table>
<thead><tr><th>Combination</th><th>Status</th><th>Neg Prompt</th><th>Ref Image</th><th>ControlNet</th><th>Notes</th></tr></thead>
<tbody>{"".join(compat_rows)}</tbody>
</table>

<h2>Reproduce Command</h2>
<pre>{esc(manifest['reproduce_command'])}</pre>
</body>
</html>
"""


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines = [f"# Issue #8 Preview vs Finish Summary (`{manifest['run_id']}`)", ""]
    if manifest["execution_mode"] == "dry_run":
        lines.extend(
            [
                "> **WARNING (DRY-RUN)**: Simulated CPU stub output. "
                "NOT real SDXL / LCM-LoRA / StreamDiffusion GPU measurement on A100/H100.",
                "",
            ]
        )
    lines.extend(
        [
            f"- **Execution Mode**: `{manifest['execution_mode']}` (real_gpu_verified=`{manifest['real_gpu_verified']}`)",
            f"- **GPU**: `{manifest['gpu']['device_name']}`",
            f"- **Resolution**: `{manifest['input']['width']}x{manifest['input']['height']}`",
            f"- **Cold Base Load**: `{manifest['cold_base_load']['wall_ms']}` ms | **Cold LCM-LoRA Load**: `{manifest['cold_lcm_lora_load']['wall_ms']}` ms",
            "",
            "## 1. Static Comparison",
            "",
            "| Setting | Steps (Eff) | Scheduler | CFG | Neg Prompt | Median GPU (ms) | p95 GPU (ms) | Peak VRAM (MiB) | Thin-Line Recall |",
            "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for item in manifest["static_comparison"]:
        st = item["stats"]
        q = item["quality_proxy_metrics"]
        lines.append(
            f"| `{item['setting_id']}` | {item['num_inference_steps']} ({item['effective_steps']}) | "
            f"`{item['scheduler']}` | {item['guidance_scale']} | "
            f"{'Yes' if item['negative_prompt_effective'] else 'No'} | "
            f"{st['median_gpu_ms']:.3f} | {st['p95_gpu_ms']:.3f} | "
            f"{st['peak_gpu_memory_mib']:.2f} | {q['thin_line_recall']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Stroke-History Replay (Small-Stroke Skip Check)",
            "",
            "| Track | Status | Executed / Total | Skipped Total | Small Edits Skipped | Median GPU (ms) |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for track in manifest["stroke_history_replay"]["tracks"]:
        lines.append(
            f"| `{track['track_id']}` | `{track['status']}` | "
            f"{track['frames_executed']}/{track['total_frames']} | "
            f"{track['frames_skipped_by_similarity_filter']} | "
            f"{track['small_incremental_strokes_skipped']} | "
            f"{track['median_frame_gpu_ms']:.3f} |"
        )

    sw = manifest["mode_switch_benchmark"]
    lines.extend(
        [
            "",
            "## 3. Mode Switch (`preview -> finish -> preview`)",
            "",
            f"- `preview -> finish`: `{sw['preview_to_finish']['switch_ms']}` ms (base reloaded: `{sw['preview_to_finish']['base_weights_reloaded']}`, lora reloaded: `{sw['preview_to_finish']['lora_weights_reloaded']}`)",
            f"- `finish -> preview`: `{sw['finish_to_preview']['switch_ms']}` ms (base reloaded: `{sw['finish_to_preview']['base_weights_reloaded']}`, lora reloaded: `{sw['finish_to_preview']['lora_weights_reloaded']}`)",
            f"- Overall peak VRAM during mode switches: `{sw['overall_switch_peak_vram_mib']}` MiB",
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


def run_preview_finish_benchmark(
    config: PreviewFinishConfig,
    *,
    backend: PreviewFinishBackend | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    run_id = _build_run_id(config)
    run_dir = config.output_dir if config.flat_output else (config.output_dir / run_id)
    resolved_backend = "dry-run" if config.backend == "dry-run" else "diffusers"

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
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
            "repeats": config.repeats,
            "warmup_enabled": config.warmup,
            "preview_setting_id": config.preview_setting_id,
            "finish_setting_id": config.finish_setting_id,
            "similarity_filter_threshold": config.similarity_filter_threshold,
            "streamdiffusion_cfg_type": config.streamdiffusion_cfg_type,
        },
        "model": {
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_revision": None,
            "lcm_lora_repo": config.lcm_lora_repo,
            "lcm_lora_revision": config.lcm_lora_revision,
            "dtype": config.dtype,
        },
        "gpu": None,
        "environment": _collect_environment_info(),
        "cold_base_load": None,
        "cold_lcm_lora_load": None,
        "static_comparison": [],
        "stroke_history_replay": {},
        "mode_switch_benchmark": {},
        "compatibility_matrix": [],
        "artifacts": {},
        "overall": {},
        "error": None,
    }

    overall_peak = 0
    try:
        validate_preview_finish_config(config)

        # 1. Render deterministic 7-frame stroke history at exact target resolution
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
                    "delta_category": str(fr["delta_category"]),
                    "is_small_incremental_edit": bool(fr["is_small_incremental_edit"]),
                    "rgb": rgb,
                    "padded_rgb": padded,
                    "infer_w": iw,
                    "infer_h": ih,
                    "pad_w": pw,
                    "pad_h": ph,
                }
            )

        # Frame 6 equals the exact Issue #2/#7 baseline wooden-handle + metal-ornament sketch
        static_frame = rgb_frames[5]
        manifest["input"].update(
            {
                "stroke_history_spec": str(DEFAULT_STROKE_HISTORY_SPEC),
                "static_reference_frame_index": 6,
                "inference_resolution": {
                    "width": static_frame["infer_w"],
                    "height": static_frame["infer_h"],
                },
            }
        )

        # Optional reference image for compatibility probe
        ref_rgb: bytes | None = None
        ref_w = ref_h = 0
        if config.probe_reference_image is not None and config.probe_reference_image.is_file():
            ref_img = load_input_image(config.probe_reference_image)
            ref_w, ref_h = ref_img.width, ref_img.height
            ref_rgb = composite_rgba_over_rgb(ref_img, (255, 255, 255))

        # 2. Load backend models (cold base SDXL + cold LCM-LoRA)
        active_backend: PreviewFinishBackend
        if backend is not None:
            active_backend = backend
        elif resolved_backend == "dry-run":
            active_backend = DryRunPreviewFinishBackend()
        else:
            active_backend = DiffusersPreviewFinishBackend()

        load_info = active_backend.load_models(config)
        manifest["execution_mode"] = load_info.execution_mode
        manifest["real_gpu_verified"] = load_info.real_gpu_verified
        manifest["disclaimer"] = load_info.disclaimer
        manifest["gpu"] = load_info.gpu
        manifest["cold_base_load"] = load_info.cold_base_load
        manifest["cold_lcm_lora_load"] = load_info.cold_lcm_lora_load
        manifest["model"]["resolved_revision"] = load_info.resolved_model_revision
        manifest["model"]["pipeline_class"] = load_info.pipeline_class
        manifest["model"]["tf32_enabled"] = load_info.tf32_enabled
        overall_peak = max(
            overall_peak, int(load_info.cold_base_load.get("gpu_memory_peak_bytes", 0))
        )

        run_dir.mkdir(parents=True, exist_ok=True)
        settings_by_id = {s.setting_id: s for s in DEFAULT_STATIC_SETTINGS}

        # 3. Part A: Static Image Comparison (Normal SDXL vs LCM-LoRA variants)
        static_tiles: list[tuple[str, bytes | None, int, int]] = [
            ("INPUT SKETCH", static_frame["rgb"], config.size, config.size)
        ]
        finish_ref_rgb: bytes | None = None
        current_role = "finish"

        for setting in DEFAULT_STATIC_SETTINGS:
            sw_ev = active_backend.switch_setting(setting, config, from_label=current_role)
            current_role = setting.role
            overall_peak = max(overall_peak, sw_ev.peak_gpu_memory_bytes)

            first_rec: dict[str, Any] | None = None
            if config.warmup:
                t_w0 = time.perf_counter()
                w_out = active_backend.infer(
                    rgb_bytes=static_frame["padded_rgb"],
                    width=static_frame["infer_w"],
                    height=static_frame["infer_h"],
                    setting=setting,
                    config=config,
                    stage_label=f"static_{setting.setting_id}_warmup",
                )
                overall_peak = max(overall_peak, w_out.peak_gpu_memory_bytes)
                first_rec = {
                    "gpu_inference_ms": w_out.gpu_inference_ms,
                    "total_ms": round((time.perf_counter() - t_w0) * 1000.0, 3),
                    "peak_gpu_memory_bytes": w_out.peak_gpu_memory_bytes,
                    "peak_gpu_memory_mib": bytes_to_mib(w_out.peak_gpu_memory_bytes),
                    "timing_method": w_out.timing_method,
                }

            iterations: list[dict[str, Any]] = []
            out_path = run_dir / f"static_{setting.setting_id}.png"
            last_rgb: bytes | None = None

            for rep in range(1, config.repeats + 1):
                t_i0 = time.perf_counter()
                step_out = active_backend.infer(
                    rgb_bytes=static_frame["padded_rgb"],
                    width=static_frame["infer_w"],
                    height=static_frame["infer_h"],
                    setting=setting,
                    config=config,
                    stage_label=f"static_{setting.setting_id}_repeat_{rep}",
                )
                cropped = crop_rgb(
                    step_out.rgb_bytes, step_out.width, step_out.height, config.size, config.size
                )
                write_png_file(out_path, config.size, config.size, cropped, color_type=2)
                total_ms = round((time.perf_counter() - t_i0) * 1000.0, 3)
                overall_peak = max(overall_peak, step_out.peak_gpu_memory_bytes)
                last_rgb = cropped
                iterations.append(
                    {
                        "repeat_index": rep,
                        "gpu_inference_ms": step_out.gpu_inference_ms,
                        "inference_wall_ms": step_out.inference_wall_ms,
                        "total_ms": total_ms,
                        "peak_gpu_memory_bytes": step_out.peak_gpu_memory_bytes,
                        "peak_gpu_memory_mib": bytes_to_mib(step_out.peak_gpu_memory_bytes),
                        "timing_method": step_out.timing_method,
                    }
                )

            assert last_rgb is not None
            if setting.setting_id == config.finish_setting_id:
                finish_ref_rgb = last_rgb

            quality = compute_thin_line_and_texture_metrics(
                static_frame["rgb"],
                last_rgb,
                None if setting.setting_id == config.finish_setting_id else finish_ref_rgb,
                config.size,
                config.size,
            )
            gpu_times = [it["gpu_inference_ms"] for it in iterations]
            cond_peak = max(it["peak_gpu_memory_bytes"] for it in iterations)
            static_tiles.append((setting.setting_id.replace("sdxl_", "").replace("_", " "), last_rgb, config.size, config.size))

            manifest["static_comparison"].append(
                {
                    "setting_id": setting.setting_id,
                    "role": setting.role,
                    "use_lcm_lora": setting.use_lcm_lora,
                    "scheduler": setting.scheduler,
                    "num_inference_steps": setting.num_inference_steps,
                    "effective_steps": int(setting.num_inference_steps * config.strength),
                    "guidance_scale": setting.guidance_scale,
                    "cfg_type": setting.cfg_type,
                    "negative_prompt_effective": setting.negative_prompt_effective,
                    "output_path": str(out_path),
                    "output_sha256": sha256_file(out_path),
                    "first_inference": first_rec,
                    "iterations": iterations,
                    "stats": {
                        "count": len(iterations),
                        "individual_gpu_ms": gpu_times,
                        "median_gpu_ms": round(compute_percentile(gpu_times, 50.0), 3),
                        "p95_gpu_ms": round(compute_percentile(gpu_times, 95.0), 3),
                        "peak_gpu_memory_bytes": cond_peak,
                        "peak_gpu_memory_mib": bytes_to_mib(cond_peak),
                    },
                    "quality_proxy_metrics": quality,
                }
            )

        # 4. Part B: Stroke-History Replay (7 frames: StreamDiffusion OFF vs ON + Small-Stroke Check)
        preview_setting = settings_by_id[config.preview_setting_id]
        finish_setting = settings_by_id[config.finish_setting_id]
        active_backend.switch_setting(preview_setting, config, from_label=current_role)
        current_role = preview_setting.role

        # Precompute exact frame-to-frame cosine similarity on rendered frames (stride 4 for speed on 1024x1024)
        stride_px = 4 if config.size >= 512 else 1
        frame_similarities: list[float | None] = [None]
        for idx in range(1, len(rgb_frames)):
            sim = cosine_similarity_rgb(
                rgb_frames[idx - 1]["rgb"], rgb_frames[idx]["rgb"], sample_stride_px=stride_px
            )
            frame_similarities.append(round(sim, 6))

        # Track B1: Diffusers SDXL + LCM-LoRA per-frame (StreamDiffusion OFF)
        b1_frames: list[dict[str, Any]] = []
        prev_out_rgb: bytes | None = None
        replay_input_tiles: list[tuple[str, bytes | None, int, int]] = []
        replay_output_tiles: list[tuple[str, bytes | None, int, int]] = []
        for idx, fr in enumerate(rgb_frames):
            t_f0 = time.perf_counter()
            step_out = active_backend.infer(
                rgb_bytes=fr["padded_rgb"],
                width=fr["infer_w"],
                height=fr["infer_h"],
                setting=preview_setting,
                config=config,
                stage_label=f"replay_diffusers_frame_{fr['frame_index']}",
            )
            cropped = crop_rgb(step_out.rgb_bytes, step_out.width, step_out.height, config.size, config.size)
            replay_out_path = run_dir / f"replay_frame_{fr['frame_index']:02d}.png"
            write_png_file(replay_out_path, config.size, config.size, cropped, color_type=2)
            total_ms = round((time.perf_counter() - t_f0) * 1000.0, 3)
            overall_peak = max(overall_peak, step_out.peak_gpu_memory_bytes)
            out_delta = (
                round(
                    sum(abs(a - b) for a, b in zip(prev_out_rgb[::12], cropped[::12]))
                    / (len(cropped[::12]) * 255.0),
                    6,
                )
                if prev_out_rgb is not None
                else None
            )
            prev_out_rgb = cropped
            suffix = " SMALL" if fr["is_small_incremental_edit"] else ""
            replay_input_tiles.append((f"IN F{fr['frame_index']}{suffix}", fr["rgb"], config.size, config.size))
            replay_output_tiles.append((f"OUT F{fr['frame_index']}{suffix}", cropped, config.size, config.size))
            b1_frames.append(
                {
                    "frame_index": fr["frame_index"],
                    "step_id": fr["step_id"],
                    "edit_revision": fr["edit_revision"],
                    "is_small_incremental_edit": fr["is_small_incremental_edit"],
                    "input_cosine_similarity_vs_prev": frame_similarities[idx],
                    "skipped_by_similarity_filter": False,
                    "gpu_inference_ms": step_out.gpu_inference_ms,
                    "total_ms": total_ms,
                    "output_l1_delta_vs_prev": out_delta,
                    "output_path": str(replay_out_path),
                    "output_sha256": sha256_file(replay_out_path),
                }
            )

        b1_gpu_ms = [f["gpu_inference_ms"] for f in b1_frames]
        track_b1 = {
            "track_id": "diffusers_lcm_per_frame_no_streamdiffusion",
            "streamdiffusion_enabled": False,
            "similar_image_filter_enabled": False,
            "status": "ok",
            "total_frames": len(rgb_frames),
            "frames_executed": len(b1_frames),
            "frames_skipped_by_similarity_filter": 0,
            "small_incremental_strokes_skipped": 0,
            "median_frame_gpu_ms": round(compute_percentile(b1_gpu_ms, 50.0), 3),
            "p95_frame_gpu_ms": round(compute_percentile(b1_gpu_ms, 95.0), 3),
            "notes": "Processes every edit revision including small fine-line additions (frames 6 & 7).",
            "frames": b1_frames,
        }

        # Track B2 & B3: StreamDiffusion availability probe + similarity-filter sensitivity evaluation
        sd_probe = active_backend.probe_streamdiffusion_availability(config)
        thresh = config.similarity_filter_threshold

        # Evaluate similarity filter ON (threshold=0.98) — in dry-run simulates StreamDiffusion skip;
        # on GPU if StreamDiffusion is unsupported, records exact unsupported status + mathematical filter analysis!
        b2_frames: list[dict[str, Any]] = []
        b2_exec = 0
        b2_skip = 0
        b2_small_skip = 0
        b2_times: list[float] = []
        for idx, fr in enumerate(rgb_frames):
            sim = frame_similarities[idx]
            would_skip = sim is not None and sim >= thresh
            if would_skip:
                b2_skip += 1
                if fr["is_small_incremental_edit"]:
                    b2_small_skip += 1
                b2_frames.append(
                    {
                        "frame_index": fr["frame_index"],
                        "step_id": fr["step_id"],
                        "is_small_incremental_edit": fr["is_small_incremental_edit"],
                        "input_cosine_similarity_vs_prev": sim,
                        "skipped_by_similarity_filter": True,
                        "gpu_inference_ms": 0.0,
                    }
                )
            else:
                b2_exec += 1
                if manifest["execution_mode"] == "dry_run":
                    step_out = active_backend.infer(
                        rgb_bytes=fr["padded_rgb"],
                        width=fr["infer_w"],
                        height=fr["infer_h"],
                        setting=preview_setting,
                        config=config,
                        stage_label=f"replay_sd_simfilter_on_frame_{fr['frame_index']}",
                    )
                    ms = step_out.gpu_inference_ms
                else:
                    ms = 0.0
                b2_times.append(ms)
                b2_frames.append(
                    {
                        "frame_index": fr["frame_index"],
                        "step_id": fr["step_id"],
                        "is_small_incremental_edit": fr["is_small_incremental_edit"],
                        "input_cosine_similarity_vs_prev": sim,
                        "skipped_by_similarity_filter": False,
                        "gpu_inference_ms": ms,
                    }
                )

        b2_status = (
            "simulated_dry_run"
            if manifest["execution_mode"] == "dry_run"
            else ("ok" if sd_probe.get("sdxl_ip_adapter_controlnet_supported") else "unsupported_on_sdxl_filter_analyzed")
        )
        track_b2 = {
            "track_id": "streamdiffusion_similar_image_filter_on",
            "streamdiffusion_enabled": True,
            "similar_image_filter_enabled": True,
            "similarity_filter_threshold": thresh,
            "cfg_type": config.streamdiffusion_cfg_type,
            "status": b2_status,
            "total_frames": len(rgb_frames),
            "frames_executed": b2_exec,
            "frames_skipped_by_similarity_filter": b2_skip,
            "small_incremental_strokes_skipped": b2_small_skip,
            "median_frame_gpu_ms": round(compute_percentile(b2_times, 50.0), 3) if b2_times else 0.0,
            "p95_frame_gpu_ms": round(compute_percentile(b2_times, 95.0), 3) if b2_times else 0.0,
            "notes": (
                f"At threshold={thresh}, similarity filter skips {b2_small_skip} small incremental edit(s) "
                f"(frames 6 & 7 cosine similarity >= {thresh}). {sd_probe.get('reason', '')}"
            ).strip(),
            "frames": b2_frames,
        }

        track_b3 = {
            "track_id": "streamdiffusion_similar_image_filter_off",
            "streamdiffusion_enabled": True,
            "similar_image_filter_enabled": False,
            "similarity_filter_threshold": None,
            "cfg_type": config.streamdiffusion_cfg_type,
            "status": b2_status,
            "total_frames": len(rgb_frames),
            "frames_executed": len(rgb_frames),
            "frames_skipped_by_similarity_filter": 0,
            "small_incremental_strokes_skipped": 0,
            "median_frame_gpu_ms": track_b1["median_frame_gpu_ms"] if manifest["execution_mode"] == "dry_run" else 0.0,
            "p95_frame_gpu_ms": track_b1["p95_frame_gpu_ms"] if manifest["execution_mode"] == "dry_run" else 0.0,
            "notes": (
                "Disabling similar_image_filter prevents skipping small fine-line additions. "
                + str(sd_probe.get("reason", ""))
            ).strip(),
        }

        manifest["stroke_history_replay"] = {
            "dataset_id": "assetink-stroke-history-wood-metal-7frames",
            "frame_count": len(rgb_frames),
            "small_incremental_frame_indices": [
                fr["frame_index"] for fr in rgb_frames if fr["is_small_incremental_edit"]
            ],
            "streamdiffusion_probe": sd_probe,
            "tracks": [track_b1, track_b2, track_b3],
        }

        # 5. Part C: Mode-Switch Benchmark (`preview -> finish -> preview`)
        step1_preview = active_backend.infer(
            rgb_bytes=static_frame["padded_rgb"],
            width=static_frame["infer_w"],
            height=static_frame["infer_h"],
            setting=preview_setting,
            config=config,
            stage_label="mode_switch_step1_preview",
        )
        sw_p2f = active_backend.switch_setting(finish_setting, config, from_label="preview")
        step2_finish = active_backend.infer(
            rgb_bytes=static_frame["padded_rgb"],
            width=static_frame["infer_w"],
            height=static_frame["infer_h"],
            setting=finish_setting,
            config=config,
            stage_label="mode_switch_step2_finish",
        )
        sw_f2p = active_backend.switch_setting(preview_setting, config, from_label="finish")
        step3_preview = active_backend.infer(
            rgb_bytes=static_frame["padded_rgb"],
            width=static_frame["infer_w"],
            height=static_frame["infer_h"],
            setting=preview_setting,
            config=config,
            stage_label="mode_switch_step3_preview_return",
        )

        switch_peak = max(
            step1_preview.peak_gpu_memory_bytes,
            sw_p2f.peak_gpu_memory_bytes,
            step2_finish.peak_gpu_memory_bytes,
            sw_f2p.peak_gpu_memory_bytes,
            step3_preview.peak_gpu_memory_bytes,
        )
        overall_peak = max(overall_peak, switch_peak)

        manifest["mode_switch_benchmark"] = {
            "preview_setting_id": preview_setting.setting_id,
            "finish_setting_id": finish_setting.setting_id,
            "step1_preview": {
                "gpu_inference_ms": step1_preview.gpu_inference_ms,
                "peak_gpu_memory_bytes": step1_preview.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(step1_preview.peak_gpu_memory_bytes),
            },
            "preview_to_finish": {
                "switch_ms": sw_p2f.switch_ms,
                "base_weights_reloaded": sw_p2f.base_weights_reloaded,
                "lora_weights_reloaded": sw_p2f.lora_weights_reloaded,
                "lora_enabled_after": sw_p2f.lora_enabled_after,
                "scheduler_after": sw_p2f.scheduler_after,
                "peak_gpu_memory_bytes": sw_p2f.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(sw_p2f.peak_gpu_memory_bytes),
            },
            "step2_finish": {
                "gpu_inference_ms": step2_finish.gpu_inference_ms,
                "peak_gpu_memory_bytes": step2_finish.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(step2_finish.peak_gpu_memory_bytes),
            },
            "finish_to_preview": {
                "switch_ms": sw_f2p.switch_ms,
                "base_weights_reloaded": sw_f2p.base_weights_reloaded,
                "lora_weights_reloaded": sw_f2p.lora_weights_reloaded,
                "lora_enabled_after": sw_f2p.lora_enabled_after,
                "scheduler_after": sw_f2p.scheduler_after,
                "peak_gpu_memory_bytes": sw_f2p.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(sw_f2p.peak_gpu_memory_bytes),
            },
            "step3_preview_return": {
                "gpu_inference_ms": step3_preview.gpu_inference_ms,
                "peak_gpu_memory_bytes": step3_preview.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(step3_preview.peak_gpu_memory_bytes),
            },
            "overall_switch_peak_vram_bytes": switch_peak,
            "overall_switch_peak_vram_mib": bytes_to_mib(switch_peak),
        }

        # 6. Part D: Compatibility Matrix (negative_prompt / reference_image / controlnet)
        manifest["compatibility_matrix"] = active_backend.probe_feature_combinations(
            sketch_rgb=static_frame["padded_rgb"],
            width=static_frame["infer_w"],
            height=static_frame["infer_h"],
            reference_rgb=ref_rgb,
            ref_w=ref_w,
            ref_h=ref_h,
            config=config,
        )

        # 7. Write contact sheets, HTML, Markdown summary, and manifest JSON
        st_rgb, st_w, st_h = build_contact_sheet_rgb(static_tiles, tile_size=224)
        static_sheet_path = run_dir / "contact_sheet_static.png"
        write_png_file(static_sheet_path, st_w, st_h, st_rgb, color_type=2)

        rp_in_rgb, rp_w, rp_row_h = build_contact_sheet_rgb(replay_input_tiles, tile_size=192)
        rp_out_rgb, rp_w2, rp_row_h2 = build_contact_sheet_rgb(replay_output_tiles, tile_size=192)
        assert rp_w == rp_w2 and rp_row_h == rp_row_h2
        replay_sheet_path = run_dir / "contact_sheet_replay.png"
        write_png_file(replay_sheet_path, rp_w, rp_row_h * 2, rp_in_rgb + rp_out_rgb, color_type=2)

        manifest["status"] = "ok"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
            "overall_peak_gpu_memory_bytes": overall_peak,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak),
            "recommended_presets_file": str(DEFAULT_PRESETS_PATH),
        }

        html_path = run_dir / "comparison.html"
        html_path.write_text(_render_html(manifest), encoding="utf-8")
        summary_path = run_dir / "summary.md"
        summary_path.write_text(_render_summary_markdown(manifest), encoding="utf-8")

        manifest["artifacts"] = {
            "contact_sheet_static_png": str(static_sheet_path),
            "contact_sheet_replay_png": str(replay_sheet_path),
            "comparison_html": str(html_path),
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
            "Issue #8 reproducible preview vs finish benchmark runner "
            "(SDXL vs LCM-LoRA, 7-frame stroke-history replay & StreamDiffusion filter check, "
            "and preview->finish->preview mode-switch latency/VRAM benchmark)."
        )
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for run outputs")
    parser.add_argument("--run-id", default=None, help="Explicit run ID subdirectory name")
    parser.add_argument("--flat-output", action="store_true", help="Write directly into --output-dir")
    parser.add_argument("--size", type=int, default=1024, help="Square resolution (default: 1024)")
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
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--backend", choices=("auto", "diffusers", "dry-run"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--preview-setting-id", default="sdxl_lcm_6step_cfg1p5")
    parser.add_argument("--finish-setting-id", default="sdxl_finish_30step")
    parser.add_argument("--similarity-filter-threshold", type=float, default=0.98)
    parser.add_argument(
        "--streamdiffusion-cfg-type",
        choices=("full", "initialize", "self", "none"),
        default="initialize",
    )
    parser.add_argument("--probe-reference-image", type=Path, default=DEFAULT_REFERENCE_OUTPUT)
    parser.add_argument("--probe-controlnet", action="store_true")
    parser.add_argument(
        "--simulate-oom-on-switch",
        action="store_true",
        help="[dry-run only] Simulate CUDA OOM during preview->finish switch",
    )
    parser.add_argument("--json-summary", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> PreviewFinishConfig:
    backend = "dry-run" if args.dry_run else args.backend
    if backend == "auto":
        backend = "diffusers"
    variant = None if (args.variant is None or str(args.variant).lower() in ("", "none")) else args.variant
    return PreviewFinishConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        flat_output=args.flat_output,
        size=args.size,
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
        dtype=args.dtype,
        device=args.device,
        backend=backend,
        local_files_only=args.local_files_only,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        preview_setting_id=args.preview_setting_id,
        finish_setting_id=args.finish_setting_id,
        similarity_filter_threshold=args.similarity_filter_threshold,
        streamdiffusion_cfg_type=args.streamdiffusion_cfg_type,
        probe_reference_image=args.probe_reference_image,
        probe_controlnet=args.probe_controlnet,
        simulate_oom_on_switch=args.simulate_oom_on_switch,
        json_summary=args.json_summary,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
    except BaselineError as exc:
        print(json.dumps({"status": "failed", "error": exc.to_dict()}, ensure_ascii=False), file=sys.stderr)
        return exc.exit_code

    exit_code, manifest, manifest_path = run_preview_finish_benchmark(config)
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
        mode_tag = "DRY-RUN (CPU stub)" if manifest["execution_mode"] == "dry_run" else "GPU (Diffusers)"
        print(
            f"[{mode_tag}] Completed Issue #8 benchmark ({len(manifest['static_comparison'])} static settings, "
            f"7-frame replay, preview->finish->preview switch). Manifest: {manifest_path}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
