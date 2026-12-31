#!/usr/bin/env python3
"""Reproducible SDXL img2img baseline CLI for AssetInk Issue #2.

Features:
- Input sketch + prompt + negative_prompt + strength sweep + seed + exact dimension preservation
- Separate measurement of cold model load, cold first inference, and warm inference repeats
  (using torch.cuda.Event + torch.cuda.synchronize on CUDA and torch.cuda.max_memory_allocated)
- Structured run manifest JSON + summary Markdown linking all parameters, versions, timings,
  peak VRAM, and output files
- Strict NVIDIA A100/H100 GPU policy enforcement on CUDA (per AGENTS.md)
- Structured non-zero diagnostics for invalid images, dimension errors, GPU policy errors,
  and CUDA OOM (never silently succeeding)
- Zero-dependency CPU `--dry-run` mode so the CLI, manifest, dimension preservation,
  alpha handling, strength sweep, and error paths can be verified deterministically without GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys
import time
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.generate_test_assets import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_PROMPT,
    DEFAULT_SEED,
)
from experiments.hf_revision import resolve_hf_commit_hash
from experiments.png_utils import (
    PngFormatError,
    RgbaImage,
    apply_alpha_to_rgb,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
    read_png_file,
    sha256_file,
    write_png_file,
)

DEFAULT_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
DEFAULT_STRENGTHS = (0.35, 0.55, 0.75)
VALID_SCHEDULERS = (
    "euler",
    "euler_a",
    "dpmpp_2m",
    "dpmpp_2m_karras",
    "ddim",
    "lcm",
)
VALID_DTYPES = ("bf16", "fp16", "fp32")
VALID_ALPHA_MODES = ("opaque", "preserve")
ALLOWED_GPU_SUBSTRINGS = ("A100", "H100")

# Distinct process exit codes for deterministic error handling
EXIT_OK = 0
EXIT_VALIDATION_ERROR = 2
EXIT_INVALID_IMAGE = 3
EXIT_DIMENSION_ERROR = 4
EXIT_ENV_POLICY_ERROR = 5
EXIT_CUDA_OOM = 6
EXIT_RUNTIME_ERROR = 7


class BaselineError(Exception):
    """Structured error carrying error code, exit code, failing stage, and remediation."""

    error_code: str = "BASELINE_ERROR"
    exit_code: int = EXIT_RUNTIME_ERROR

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        details: dict[str, Any] | None = None,
        remediation: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.details = details or {}
        self.remediation = remediation

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "exit_code": self.exit_code,
            "stage": self.stage,
            "message": self.message,
            "details": self.details,
            "remediation": self.remediation,
        }


class ValidationError(BaselineError):
    error_code = "VALIDATION_ERROR"
    exit_code = EXIT_VALIDATION_ERROR


class InvalidImageError(BaselineError):
    error_code = "INVALID_IMAGE"
    exit_code = EXIT_INVALID_IMAGE


class DimensionError(BaselineError):
    error_code = "INVALID_DIMENSIONS"
    exit_code = EXIT_DIMENSION_ERROR


class EnvironmentPolicyError(BaselineError):
    error_code = "ENVIRONMENT_OR_GPU_POLICY_ERROR"
    exit_code = EXIT_ENV_POLICY_ERROR


class CudaOomError(BaselineError):
    error_code = "CUDA_OUT_OF_MEMORY"
    exit_code = EXIT_CUDA_OOM


class InferenceRuntimeError(BaselineError):
    error_code = "INFERENCE_RUNTIME_ERROR"
    exit_code = EXIT_RUNTIME_ERROR


@dataclass(frozen=True)
class RunConfig:
    input_path: Path
    output_dir: Path
    run_id: str | None = None
    flat_output: bool = False
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    strengths: tuple[float, ...] = DEFAULT_STRENGTHS
    seed: int = DEFAULT_SEED
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    scheduler: str = "euler"
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    vae_id: str | None = None
    dtype: str = "bf16"
    device: str = "cuda"
    backend: str = "auto"  # "auto" | "diffusers" | "dry-run"
    local_files_only: bool = False
    repeats: int = 1
    warmup: bool = True
    alpha_mode: str = "opaque"  # "opaque" | "preserve"
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    min_dimension: int = 64
    max_dimension: int = 2048
    strict_multiple_of_8: bool = False
    simulate_oom: bool = False
    simulate_oom_at_strength: float | None = None
    json_summary: bool = False


@dataclass(frozen=True)
class LoadedModelInfo:
    execution_mode: str  # "gpu_diffusers" | "dry_run"
    real_gpu_verified: bool
    disclaimer: str | None
    pipeline_class: str
    resolved_revision: str | None
    tf32_enabled: bool
    gpu: dict[str, Any]
    cold_model_load: dict[str, Any]


@dataclass(frozen=True)
class InferenceStepResult:
    rgb_bytes: bytes
    width: int
    height: int
    gpu_inference_ms: float
    inference_wall_ms: float
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str


class InferenceBackend(Protocol):
    """Abstract backend interface implemented by DryRunSDXLBackend and DiffusersSDXLBackend."""

    def load(self, config: RunConfig) -> LoadedModelInfo: ...

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        prompt: str,
        negative_prompt: str,
        strength: float,
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        stage_label: str,
    ) -> InferenceStepResult: ...


def check_allowed_gpu_name(device_name: str) -> str:
    """Validate that the active CUDA GPU matches AssetInk A100/H100 policy (AGENTS.md)."""
    upper = device_name.upper()
    for token in ALLOWED_GPU_SUBSTRINGS:
        if token in upper:
            return token
    raise EnvironmentPolicyError(
        (
            f"Detected GPU '{device_name}' is not permitted for AssetInk image generation. "
            "Only NVIDIA A100 or H100 may be used (see AGENTS.md)."
        ),
        stage="gpu_policy_check",
        details={"detected_gpu": device_name, "allowed_gpus": ["NVIDIA A100", "NVIDIA H100"]},
        remediation=(
            "Provision an a2-highgpu-1g (A100) or a3-highgpu-1g (H100) GCE VM per "
            "experiments/gpu_plan.md, or use --dry-run on CPU-only machines."
        ),
    )


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (matching numpy.percentile default)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def bytes_to_mib(num_bytes: int) -> float:
    return round(num_bytes / (1024.0 * 1024.0), 2)


def _query_nvidia_driver_version() -> str | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def _collect_git_info(cwd: Path | None = None) -> dict[str, Any]:
    repo_cwd = cwd or Path.cwd()

    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=repo_cwd,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": bool(status) if status is not None else None,
    }


def _collect_library_versions() -> dict[str, str | None]:
    packages = (
        "torch",
        "diffusers",
        "transformers",
        "accelerate",
        "safetensors",
        "huggingface-hub",
        "Pillow",
        "numpy",
    )
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _collect_environment_info() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "libraries": _collect_library_versions(),
        "git": _collect_git_info(),
    }


def load_input_image(path: Path) -> RgbaImage:
    """Load input image into 8-bit straight-alpha RgbaImage with strict diagnostics."""
    if not path.exists():
        raise InvalidImageError(
            f"Input image file does not exist: '{path}'.",
            stage="load_input_image",
            details={"input_path": str(path)},
            remediation="Verify the --input path or generate the baseline sketch via experiments/generate_test_assets.py.",
        )
    if not path.is_file():
        raise InvalidImageError(
            f"Input path is not a regular file: '{path}'.",
            stage="load_input_image",
            details={"input_path": str(path)},
            remediation="Pass a readable image file path to --input.",
        )

    # Try pure-Python PNG decoder first if file looks like PNG (fast, strict CRC validation)
    try:
        header = path.read_bytes()[:8]
    except OSError as exc:
        raise InvalidImageError(
            f"Cannot read input image '{path}': {exc}",
            stage="load_input_image",
            details={"input_path": str(path), "os_error": str(exc)},
            remediation="Check file permissions and ensure the file is readable.",
        ) from exc

    if header == b"\x89PNG\r\n\x1a\n":
        try:
            return read_png_file(path)
        except PngFormatError as exc:
            # Fall back to Pillow only if the PNG uses a feature unsupported by our pure-Python
            # decoder (e.g., 16-bit or interlaced), NOT if corrupted.
            if "not supported by pure-Python decoder" not in str(exc):
                raise InvalidImageError(
                    f"Corrupted or invalid PNG image '{path}': {exc}",
                    stage="load_input_image",
                    details={"input_path": str(path), "reason": str(exc)},
                    remediation="Re-export the sketch as a valid 8-bit RGBA or RGB PNG.",
                ) from exc

    # Non-PNG or unsupported PNG variant: try Pillow if available
    try:
        from PIL import Image, UnidentifiedImageError  # type: ignore[import-not-found]
    except ImportError as exc:
        raise InvalidImageError(
            f"File '{path}' is not a valid 8-bit non-interlaced PNG, and Pillow is not installed.",
            stage="load_input_image",
            details={"input_path": str(path)},
            remediation="Provide a valid 8-bit PNG image, or install Pillow from experiments/requirements-gpu.txt.",
        ) from exc

    try:
        with Image.open(path) as img:
            img.load()
            has_alpha = img.mode in ("RGBA", "LA", "PA") or (
                img.mode == "P" and "transparency" in img.info
            )
            rgba = img.convert("RGBA")
            w, h = rgba.size
            return RgbaImage(
                width=w,
                height=h,
                pixels=rgba.tobytes(),
                source_color_type=6 if has_alpha else 2,
            )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            f"Unable to decode image '{path}': {exc}",
            stage="load_input_image",
            details={"input_path": str(path), "reason": str(exc)},
            remediation="Provide an uncorrupted PNG/JPEG/WebP image file.",
        ) from exc


def validate_dimensions(image: RgbaImage, config: RunConfig) -> tuple[int, int]:
    """Validate input image dimensions and return exact `(width, height)`."""
    w, h = image.width, image.height
    if w < config.min_dimension or h < config.min_dimension:
        raise DimensionError(
            (
                f"Input image dimensions {w}x{h} are smaller than minimum allowed "
                f"{config.min_dimension}x{config.min_dimension}."
            ),
            stage="validate_dimensions",
            details={
                "width": w,
                "height": h,
                "min_dimension": config.min_dimension,
                "max_dimension": config.max_dimension,
            },
            remediation=f"Use a sketch at least {config.min_dimension}x{config.min_dimension} (SDXL native: 1024x1024).",
        )
    if w > config.max_dimension or h > config.max_dimension:
        raise DimensionError(
            (
                f"Input image dimensions {w}x{h} exceed maximum allowed "
                f"{config.max_dimension}x{config.max_dimension}."
            ),
            stage="validate_dimensions",
            details={
                "width": w,
                "height": h,
                "min_dimension": config.min_dimension,
                "max_dimension": config.max_dimension,
            },
            remediation=(
                f"Resize input within {config.max_dimension}x{config.max_dimension} "
                "or pass a higher --max-dimension if VRAM permits."
            ),
        )
    if config.strict_multiple_of_8 and (w % 8 != 0 or h % 8 != 0):
        raise DimensionError(
            f"Input dimensions {w}x{h} are not multiples of 8 (--strict-multiple-of-8 enabled).",
            stage="validate_dimensions",
            details={"width": w, "height": h, "multiple_required": 8},
            remediation="Use dimensions divisible by 8 (e.g. 512x512 or 1024x1024) or omit --strict-multiple-of-8 to auto pad-and-crop.",
        )
    return w, h


def validate_config(config: RunConfig) -> list[str]:
    """Validate CLI parameters before loading models; returns non-fatal warnings."""
    if not config.prompt.strip():
        raise ValidationError(
            "--prompt must be a non-empty string.",
            stage="validate_config",
            remediation="Pass a descriptive text prompt via --prompt.",
        )
    if not config.strengths:
        raise ValidationError(
            "At least one strength value must be provided via --strengths.",
            stage="validate_config",
            remediation="Pass one or more strengths in (0.0, 1.0], e.g. --strengths 0.35 0.55 0.75.",
        )
    if config.num_inference_steps < 1:
        raise ValidationError(
            f"--num-inference-steps must be >= 1, got {config.num_inference_steps}.",
            stage="validate_config",
            remediation="Use e.g. --num-inference-steps 30 for standard SDXL baseline.",
        )
    if config.repeats < 1:
        raise ValidationError(
            f"--repeats must be >= 1, got {config.repeats}.",
            stage="validate_config",
            remediation="Use --repeats 1 for quick runs or --repeats 3 for latency statistics.",
        )
    if config.guidance_scale < 0.0:
        raise ValidationError(
            f"--guidance-scale must be >= 0.0, got {config.guidance_scale}.",
            stage="validate_config",
            remediation="Use --guidance-scale 7.5 for standard SDXL with CFG enabled.",
        )
    if config.scheduler not in VALID_SCHEDULERS:
        raise ValidationError(
            f"Unsupported scheduler '{config.scheduler}'. Choices: {', '.join(VALID_SCHEDULERS)}.",
            stage="validate_config",
        )
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported dtype '{config.dtype}'. Choices: {', '.join(VALID_DTYPES)}.",
            stage="validate_config",
        )
    if config.alpha_mode not in VALID_ALPHA_MODES:
        raise ValidationError(
            f"Unsupported alpha mode '{config.alpha_mode}'. Choices: {', '.join(VALID_ALPHA_MODES)}.",
            stage="validate_config",
        )
    if config.min_dimension < 8 or config.max_dimension < config.min_dimension:
        raise ValidationError(
            f"Invalid dimension bounds: min={config.min_dimension}, max={config.max_dimension}.",
            stage="validate_config",
        )
    for ch in config.background_rgb:
        if not 0 <= ch <= 255:
            raise ValidationError(
                f"Background RGB values must be in 0..255, got {config.background_rgb}.",
                stage="validate_config",
            )

    seen_strengths: set[str] = set()
    for s in config.strengths:
        if not (0.0 < s <= 1.0):
            raise ValidationError(
                f"Strength must be in (0.0, 1.0], got {s}.",
                stage="validate_config",
                details={"invalid_strength": s},
                remediation="Specify values strictly greater than 0.0 and at most 1.0 (e.g. 0.35 0.55 0.75).",
            )
        slug = _format_strength_slug(s)
        if slug in seen_strengths:
            raise ValidationError(
                f"Duplicate strength value in --strengths: {s}.",
                stage="validate_config",
                details={"duplicate_strength": s},
                remediation="Pass distinct strength values in --strengths (e.g. 0.35 0.55 0.75).",
            )
        seen_strengths.add(slug)
        effective_steps = int(config.num_inference_steps * s)
        if effective_steps < 1:
            raise ValidationError(
                (
                    f"Effective denoising steps int({config.num_inference_steps} * {s}) == 0. "
                    "Diffusers SDXL img2img requires at least 1 effective step."
                ),
                stage="validate_config",
                details={
                    "num_inference_steps": config.num_inference_steps,
                    "strength": s,
                    "effective_steps": effective_steps,
                },
                remediation="Increase --num-inference-steps or increase --strengths so int(steps * strength) >= 1.",
            )

    if config.backend != "dry-run" and (
        config.simulate_oom or config.simulate_oom_at_strength is not None
    ):
        raise ValidationError(
            "--simulate-oom and --simulate-oom-at-strength are only permitted in --dry-run mode.",
            stage="validate_config",
            remediation="Pass --dry-run when testing simulated OOM diagnostics.",
        )

    warnings: list[str] = []
    if config.guidance_scale <= 1.0 and config.negative_prompt.strip():
        warnings.append(
            "guidance_scale <= 1.0 disables classifier-free guidance (CFG); "
            "negative_prompt will not take effect in standard SDXL (see model.md)."
        )
    return warnings


class DryRunSDXLBackend:
    """Zero-dependency deterministic mock backend for CPU-only verification.

    Uses fast C-level bytes.translate LUT transforms derived from strength, seed,
    and prompt hash so different strengths yield visibly & cryptographically
    distinct valid PNG images while preserving exact dimensions.
    """

    def __init__(self) -> None:
        self._config: RunConfig | None = None

    def load(self, config: RunConfig) -> LoadedModelInfo:
        t0 = time.perf_counter()
        self._config = config
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return LoadedModelInfo(
            execution_mode="dry_run",
            real_gpu_verified=False,
            disclaimer=(
                "Simulated CPU dry-run output; NOT real SDXL inference on NVIDIA A100/H100. "
                "Do not report dry-run timings or image quality as GPU measurements."
            ),
            pipeline_class="DryRunSDXLStubPipeline",
            resolved_revision=config.model_revision or "dry-run-stub",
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
            cold_model_load={
                "wall_ms": wall_ms,
                "gpu_memory_allocated_bytes": 0,
                "gpu_memory_peak_bytes": 0,
                "gpu_memory_reserved_peak_bytes": 0,
            },
        )

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        prompt: str,
        negative_prompt: str,
        strength: float,
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        stage_label: str,
    ) -> InferenceStepResult:
        assert self._config is not None
        if self._config.simulate_oom:
            raise CudaOomError(
                f"Simulated CUDA out of memory during '{stage_label}' at {width}x{height} (strength={strength}).",
                stage=stage_label,
                details={
                    "simulated": True,
                    "resolution": f"{width}x{height}",
                    "strength": strength,
                    "dtype": self._config.dtype,
                    "gpu_memory_allocated_bytes": 0,
                    "gpu_memory_peak_bytes": 0,
                },
                remediation=(
                    "Use --dtype bf16 on A100/H100, reduce resolution, confirm no other GPU "
                    "processes are holding VRAM via nvidia-smi, or switch from A100 40GB to H100 80GB."
                ),
            )
        if (
            self._config.simulate_oom_at_strength is not None
            and stage_label.startswith("warm_inference")
            and math.isclose(strength, self._config.simulate_oom_at_strength, rel_tol=0.0, abs_tol=1e-6)
        ):
            raise CudaOomError(
                (
                    f"Simulated CUDA out of memory during '{stage_label}' at strength={strength} "
                    f"({width}x{height})."
                ),
                stage=stage_label,
                details={
                    "simulated": True,
                    "resolution": f"{width}x{height}",
                    "strength": strength,
                    "dtype": self._config.dtype,
                    "gpu_memory_allocated_bytes": 0,
                    "gpu_memory_peak_bytes": 0,
                },
                remediation=(
                    "Use --dtype bf16 on A100/H100, reduce resolution, or inspect VRAM usage "
                    "with nvidia-smi."
                ),
            )

        t0 = time.perf_counter()
        sig = hashlib.sha256(
            f"{seed}|{prompt}|{negative_prompt}|{strength:.6f}|{num_inference_steps}|{guidance_scale:.3f}".encode(
                "utf-8"
            )
        ).digest()

        # Strength-proportional deterministic stylization LUT per RGB channel
        # Higher strength pushes contrast, warmth/coolness shift, and posterization further from input.
        levels = max(6, int(round(48 - strength * 34)))
        step_size = 255.0 / float(levels - 1)
        shifts = [
            ((sig[c] / 255.0) - 0.5) * 42.0 * strength for c in range(3)
        ]
        contrast = 1.0 + 0.45 * strength

        luts: list[bytes] = []
        for c in range(3):
            table = bytearray(256)
            shift = shifts[c]
            for v in range(256):
                # Blend original pixel with stylized tone-mapped pixel by `strength`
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
        return InferenceStepResult(
            rgb_bytes=bytes(out),
            width=width,
            height=height,
            gpu_inference_ms=wall_ms,
            inference_wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
        )


class DiffusersSDXLBackend:
    """Real Diffusers StableDiffusionXLImg2ImgPipeline backend for NVIDIA A100/H100.

    Dependencies (`torch`, `diffusers`, `PIL`) are imported lazily inside `load()`
    or injected in unit tests so CPU-only environments can import and test this module.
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
        self._dtype_name: str = "bf16"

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
                    "Install PyTorch CUDA wheel and experiments/requirements-gpu.txt on an A100/H100 VM "
                    "(see experiments/README.md), or run with --dry-run on CPU."
                ),
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom_exception(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            return True
        return False

    def _snapshot_cuda_memory(self, torch_mod: Any) -> dict[str, int]:
        if self._device != "cuda":
            return {"allocated_bytes": 0, "reserved_bytes": 0, "peak_allocated_bytes": 0}
        try:
            return {
                "allocated_bytes": int(torch_mod.cuda.memory_allocated(0)),
                "reserved_bytes": int(torch_mod.cuda.memory_reserved(0)),
                "peak_allocated_bytes": int(torch_mod.cuda.max_memory_allocated(0)),
                "peak_reserved_bytes": int(torch_mod.cuda.max_memory_reserved(0)),
            }
        except Exception:
            return {}

    def _build_scheduler(self, diffusers_mod: Any, pipe: Any, scheduler_name: str) -> Any:
        cfg = pipe.scheduler.config
        if scheduler_name == "euler":
            return diffusers_mod.EulerDiscreteScheduler.from_config(cfg)
        if scheduler_name == "euler_a":
            return diffusers_mod.EulerAncestralDiscreteScheduler.from_config(cfg)
        if scheduler_name == "dpmpp_2m":
            return diffusers_mod.DPMSolverMultistepScheduler.from_config(cfg)
        if scheduler_name == "dpmpp_2m_karras":
            return diffusers_mod.DPMSolverMultistepScheduler.from_config(
                cfg, use_karras_sigmas=True
            )
        if scheduler_name == "ddim":
            return diffusers_mod.DDIMScheduler.from_config(cfg)
        if scheduler_name == "lcm":
            return diffusers_mod.LCMScheduler.from_config(cfg)
        raise ValidationError(f"Unsupported scheduler '{scheduler_name}'.", stage="configure_scheduler")

    def load(self, config: RunConfig) -> LoadedModelInfo:
        torch_mod, diffusers_mod, pil_mod = self._import_deps()
        self._torch = torch_mod
        self._diffusers = diffusers_mod
        self._pil_image = pil_mod
        self._device = config.device
        self._dtype_name = config.dtype

        if config.device == "cuda":
            if not torch_mod.cuda.is_available():
                raise EnvironmentPolicyError(
                    "CUDA is not available on this host, so --device cuda cannot run.",
                    stage="cuda_check",
                    details={"cuda_available": False},
                    remediation=(
                        "Run on an NVIDIA A100/H100 VM (experiments/gpu_plan.md) with CUDA drivers "
                        "installed, or verify CLI plumbing on CPU with --dry-run."
                    ),
                )
            device_name = str(torch_mod.cuda.get_device_name(0))
            matched_policy = check_allowed_gpu_name(device_name)
            props = torch_mod.cuda.get_device_properties(0)
            total_mem = int(getattr(props, "total_memory", 0))
            driver_ver = _query_nvidia_driver_version()
            cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
            cudnn_mod = getattr(getattr(torch_mod, "backends", None), "cudnn", None)
            cudnn_ver = cudnn_mod.version() if (cudnn_mod and hasattr(cudnn_mod, "version")) else None

            # Enable TF32 matmul on A100/H100 for fast, accurate FP32 internal ops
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
                "gpu_policy_matched": matched_policy,
                "total_memory_bytes": total_mem,
                "driver_version": driver_ver,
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

        load_start = time.perf_counter()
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
            pipe.scheduler = self._build_scheduler(diffusers_mod, pipe, config.scheduler)
            # Explicitly cast all components (e.g. text_encoder_2 loaded from fp16 variant) to torch_dtype.
            pipe = pipe.to(device=config.device, dtype=torch_dtype)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom_exception(torch_mod, exc):
                mem = self._snapshot_cuda_memory(torch_mod)
                if config.device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA out of memory while loading SDXL model '{config.model_id}': {exc}",
                    stage="cold_model_load",
                    details={"model_id": config.model_id, "dtype": config.dtype, **mem},
                    remediation=(
                        "Check nvidia-smi for competing processes, ensure --dtype bf16 or fp16 "
                        "(not fp32), and confirm running on A100 40GB or H100 80GB."
                    ),
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Failed to load SDXL pipeline '{config.model_id}': {exc}",
                stage="cold_model_load",
                details={"model_id": config.model_id, "revision": config.model_revision},
                remediation="Verify Hugging Face network/cache access, model ID, revision, and variant flags.",
            ) from exc

        load_wall_ms = round((time.perf_counter() - load_start) * 1000.0, 3)
        self._pipe = pipe

        if config.device == "cuda":
            load_alloc = int(torch_mod.cuda.memory_allocated(0))
            load_peak = int(torch_mod.cuda.max_memory_allocated(0))
            load_reserved_peak = int(torch_mod.cuda.max_memory_reserved(0))
        else:
            load_alloc = load_peak = load_reserved_peak = 0

        resolved_revision = resolve_hf_commit_hash(
            config.model_id,
            requested_revision=config.model_revision,
            pipe=pipe,
        )
        return LoadedModelInfo(
            execution_mode="gpu_diffusers",
            real_gpu_verified=real_gpu_verified,
            disclaimer=disclaimer,
            pipeline_class=type(pipe).__name__,
            resolved_revision=str(resolved_revision) if resolved_revision else None,
            tf32_enabled=tf32_enabled,
            gpu=gpu_info,
            cold_model_load={
                "wall_ms": load_wall_ms,
                "gpu_memory_allocated_bytes": load_alloc,
                "gpu_memory_peak_bytes": load_peak,
                "gpu_memory_reserved_peak_bytes": load_reserved_peak,
            },
        )

    def infer(
        self,
        *,
        rgb_bytes: bytes,
        width: int,
        height: int,
        prompt: str,
        negative_prompt: str,
        strength: float,
        seed: int,
        num_inference_steps: int,
        guidance_scale: float,
        stage_label: str,
    ) -> InferenceStepResult:
        assert self._pipe is not None and self._torch is not None and self._pil_image is not None
        torch_mod = self._torch
        pil_input = self._pil_image.frombytes("RGB", (width, height), rgb_bytes)
        generator = torch_mod.Generator(device=self._device).manual_seed(seed)

        try:
            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
                torch_mod.cuda.reset_peak_memory_stats(0)
                start_event = torch_mod.cuda.Event(enable_timing=True)
                end_event = torch_mod.cuda.Event(enable_timing=True)
                wall_start = time.perf_counter()
                start_event.record()
                with torch_mod.inference_mode():
                    output = self._pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=pil_input,
                        strength=strength,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                    )
                end_event.record()
                torch_mod.cuda.synchronize(0)
                wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 3)
                gpu_ms = round(float(start_event.elapsed_time(end_event)), 3)
                peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
                peak_reserved = int(torch_mod.cuda.max_memory_reserved(0))
                timing_method = "cuda_event"
            else:
                wall_start = time.perf_counter()
                with torch_mod.inference_mode():
                    output = self._pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=pil_input,
                        strength=strength,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        generator=generator,
                    )
                wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 3)
                gpu_ms = wall_ms
                peak_alloc = 0
                peak_reserved = 0
                timing_method = "perf_counter_cpu"
        except BaseException as exc:
            if self._is_oom_exception(torch_mod, exc):
                mem = self._snapshot_cuda_memory(torch_mod)
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA out of memory during '{stage_label}' at {width}x{height} (strength={strength}): {exc}",
                    stage=stage_label,
                    details={
                        "resolution": f"{width}x{height}",
                        "strength": strength,
                        "dtype": self._dtype_name,
                        **mem,
                    },
                    remediation=(
                        "Switch to --dtype bf16, reduce resolution, confirm no other process uses GPU "
                        "memory via nvidia-smi, or run on H100 80GB (a3-highgpu-1g)."
                    ),
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"SDXL inference failed during '{stage_label}': {exc}",
                stage=stage_label,
                details={"resolution": f"{width}x{height}", "strength": strength},
            ) from exc

        out_img = output.images[0].convert("RGB")
        out_w, out_h = out_img.size
        return InferenceStepResult(
            rgb_bytes=out_img.tobytes(),
            width=out_w,
            height=out_h,
            gpu_inference_ms=gpu_ms,
            inference_wall_ms=wall_ms,
            peak_gpu_memory_bytes=peak_alloc,
            peak_gpu_memory_reserved_bytes=peak_reserved,
            timing_method=timing_method,
        )


def _format_strength_slug(strength: float) -> str:
    formatted = f"{strength:.4f}".rstrip("0")
    if formatted.endswith("."):
        formatted += "00"
    elif len(formatted.split(".")[1]) == 1:
        formatted += "0"
    return formatted.replace(".", "p")


def _build_run_id(config: RunConfig) -> str:
    if config.run_id:
        return config.run_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_hash = hashlib.sha256(
        f"{config.input_path}|{config.prompt}|{config.seed}|{config.strengths}".encode("utf-8")
    ).hexdigest()[:8]
    return f"run-{stamp}-{short_hash}"


def _build_reproduce_command(config: RunConfig) -> str:
    cmd = [
        "python3",
        "experiments/sdxl_baseline.py",
        "--input",
        str(config.input_path),
        "--output-dir",
        str(config.output_dir),
        "--prompt",
        config.prompt,
        "--negative-prompt",
        config.negative_prompt,
        "--strengths",
        *[f"{s:g}" for s in config.strengths],
        "--seed",
        str(config.seed),
        "--num-inference-steps",
        str(config.num_inference_steps),
        "--guidance-scale",
        f"{config.guidance_scale:g}",
        "--scheduler",
        config.scheduler,
        "--model-id",
        config.model_id,
        "--dtype",
        config.dtype,
        "--alpha-mode",
        config.alpha_mode,
        "--repeats",
        str(config.repeats),
    ]
    if config.model_revision:
        cmd.extend(["--model-revision", config.model_revision])
    if config.variant is not None:
        cmd.extend(["--variant", config.variant])
    if config.vae_id:
        cmd.extend(["--vae-id", config.vae_id])
    if config.backend == "dry-run":
        cmd.append("--dry-run")
    else:
        cmd.extend(["--backend", "diffusers", "--device", config.device])
    if not config.warmup:
        cmd.append("--no-warmup")
    if config.local_files_only:
        cmd.append("--local-files-only")
    if config.background_rgb != (255, 255, 255):
        cmd.extend(["--background-rgb", ",".join(str(c) for c in config.background_rgb)])
    if config.strict_multiple_of_8:
        cmd.append("--strict-multiple-of-8")
    return shlex.join(cmd)


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines: list[str] = [f"# SDXL Baseline Run Summary (`{manifest['run_id']}`)", ""]
    if manifest.get("execution_mode") == "dry_run":
        lines.extend(
            [
                "> **WARNING (DRY-RUN)**: Simulated CPU stub output. "
                "NOT real SDXL GPU inference on NVIDIA A100/H100.",
                "",
            ]
        )

    gpu = manifest.get("gpu") or {}
    model = manifest.get("model") or {}
    inp = manifest.get("input") or {}
    cold = manifest.get("cold_model_load") or {}
    first = manifest.get("first_inference")
    overall = manifest.get("overall") or {}

    lines.extend(
        [
            f"- **Status**: `{manifest['status']}`",
            f"- **Execution Mode**: `{manifest.get('execution_mode')}` "
            f"(real_gpu_verified=`{manifest.get('real_gpu_verified')}`)",
            f"- **GPU**: `{gpu.get('device_name')}` (driver={gpu.get('driver_version')}, "
            f"CUDA={gpu.get('cuda_version')})",
            f"- **Model**: `{model.get('model_id')}` (revision=`{model.get('resolved_revision')}`, "
            f"dtype=`{model.get('dtype')}`, scheduler=`{manifest['parameters']['scheduler']}`)",
            f"- **Input**: `{inp.get('path')}` ({inp.get('width')}x{inp.get('height')}, "
            f"infer={inp.get('inference_resolution', {}).get('width')}x"
            f"{inp.get('inference_resolution', {}).get('height')}, alpha_mode=`{inp.get('alpha_mode')}`)",
            f"- **Cold Model Load**: `{cold.get('wall_ms')}` ms "
            f"(peak VRAM: `{bytes_to_mib(int(cold.get('gpu_memory_peak_bytes', 0)))}` MiB)",
        ]
    )
    if first:
        lines.append(
            f"- **First Inference (Cold Warmup)**: GPU `{first['gpu_inference_ms']}` ms / "
            f"total `{first['total_ms']}` ms (peak VRAM: `{bytes_to_mib(first['peak_gpu_memory_bytes'])}` MiB)"
        )
    lines.extend(
        [
            f"- **Overall Peak GPU Memory**: `{overall.get('overall_peak_gpu_memory_mib', 0.0)}` MiB",
            "",
            "## Strength Sweep Results (Warm Inference)",
            "",
            "| Strength | Effective Steps | Repeats | Median GPU (ms) | p95 GPU (ms) | Peak VRAM (MiB) | Output Dimensions | Output File |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for item in manifest.get("results", []):
        st = item["stats"]
        res = item["output_resolution"]
        lines.append(
            f"| {item['strength']:.2f} | {item['effective_steps']} | {st['count']} | "
            f"{st['median_gpu_ms']:.3f} | {st['p95_gpu_ms']:.3f} | "
            f"{st['peak_gpu_memory_mib']:.2f} | {res['width']}x{res['height']} | "
            f"`{Path(item['output_path']).name}` |"
        )
    if manifest.get("error"):
        err = manifest["error"]
        lines.extend(
            [
                "",
                "## Error",
                "",
                f"- **Code**: `{err['error_code']}` (exit `{err['exit_code']}`)",
                f"- **Stage**: `{err['stage']}`",
                f"- **Message**: {err['message']}",
            ]
        )
        if err.get("remediation"):
            lines.append(f"- **Remediation**: {err['remediation']}")
    lines.extend(["", "## Reproduce Command", "", "```sh", manifest["reproduce_command"], "```", ""])
    return "\n".join(lines)


def _write_manifest_safely(run_dir: Path, manifest: dict[str, Any]) -> Path | None:
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        summary_path = run_dir / "summary.md"
        summary_path.write_text(_render_summary_markdown(manifest), encoding="utf-8")
        return manifest_path
    except OSError:
        return None


def run_baseline(
    config: RunConfig,
    *,
    backend: InferenceBackend | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    """Execute the SDXL baseline sweep and write manifest.json + outputs.

    Returns `(exit_code, manifest_dict, manifest_path)`. Never swallows errors silently.
    """
    started_at = datetime.now(timezone.utc).isoformat()
    run_wall_start = time.perf_counter()
    run_id = _build_run_id(config)
    run_dir = config.output_dir if config.flat_output else (config.output_dir / run_id)

    resolved_backend_name = "dry-run" if config.backend == "dry-run" else "diffusers"
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "running",
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "execution_mode": "dry_run" if resolved_backend_name == "dry-run" else "gpu_diffusers",
        "real_gpu_verified": False,
        "disclaimer": None,
        "reproduce_command": _build_reproduce_command(config),
        "input": {
            "path": str(config.input_path),
            "alpha_mode": config.alpha_mode,
            "background_rgb": list(config.background_rgb),
        },
        "parameters": {
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt,
            "strengths": list(config.strengths),
            "seed": config.seed,
            "num_inference_steps": config.num_inference_steps,
            "guidance_scale": config.guidance_scale,
            "scheduler": config.scheduler,
            "repeats": config.repeats,
            "warmup_enabled": config.warmup,
            "batch_size": 1,
        },
        "model": {
            "model_id": config.model_id,
            "requested_revision": config.model_revision,
            "resolved_revision": None,
            "variant": config.variant,
            "vae_id": config.vae_id,
            "dtype": config.dtype,
            "pipeline_class": None,
            "tf32_enabled": False,
        },
        "gpu": None,
        "environment": _collect_environment_info(),
        "warnings": [],
        "cold_model_load": None,
        "first_inference": None,
        "results": [],
        "overall": {
            "total_wall_ms": 0.0,
            "completed_strengths": 0,
            "failed_count": 0,
            "oom_count": 0,
            "overall_peak_gpu_memory_bytes": 0,
            "overall_peak_gpu_memory_mib": 0.0,
        },
        "error": None,
    }

    overall_peak_bytes = 0
    failed_count = 0
    oom_count = 0

    try:
        warnings = validate_config(config)
        manifest["warnings"] = warnings

        # 1. Load & validate input sketch
        t_pre0 = time.perf_counter()
        input_img = load_input_image(config.input_path)
        orig_w, orig_h = validate_dimensions(input_img, config)
        rgb_input = composite_rgba_over_rgb(input_img, config.background_rgb)
        padded_rgb, infer_w, infer_h, (pad_w, pad_h) = pad_rgb_to_multiple(
            rgb_input, orig_w, orig_h, multiple=8
        )
        base_preprocess_ms = round((time.perf_counter() - t_pre0) * 1000.0, 3)

        manifest["input"].update(
            {
                "sha256": sha256_file(config.input_path),
                "width": orig_w,
                "height": orig_h,
                "source_color_type": input_img.source_color_type,
                "has_alpha": input_img.has_alpha,
                "inference_resolution": {"width": infer_w, "height": infer_h},
                "padding_applied": {"right": pad_w, "bottom": pad_h},
                "initial_preprocess_ms": base_preprocess_ms,
            }
        )

        # 2. Initialize & load backend (cold model load timing)
        active_backend: InferenceBackend
        if backend is not None:
            active_backend = backend
        elif resolved_backend_name == "dry-run":
            active_backend = DryRunSDXLBackend()
        else:
            active_backend = DiffusersSDXLBackend()

        load_info = active_backend.load(config)
        manifest["execution_mode"] = load_info.execution_mode
        manifest["real_gpu_verified"] = load_info.real_gpu_verified
        manifest["disclaimer"] = load_info.disclaimer
        manifest["gpu"] = load_info.gpu
        manifest["cold_model_load"] = load_info.cold_model_load
        manifest["model"].update(
            {
                "resolved_revision": load_info.resolved_revision,
                "pipeline_class": load_info.pipeline_class,
                "tf32_enabled": load_info.tf32_enabled,
            }
        )
        overall_peak_bytes = max(
            overall_peak_bytes, int(load_info.cold_model_load.get("gpu_memory_peak_bytes", 0))
        )

        run_dir.mkdir(parents=True, exist_ok=True)

        # 3. Cold first inference (warmup pass measured separately from warm repeats)
        if config.warmup:
            first_strength = config.strengths[0]
            t_w0 = time.perf_counter()
            step_res = active_backend.infer(
                rgb_bytes=padded_rgb,
                width=infer_w,
                height=infer_h,
                prompt=config.prompt,
                negative_prompt=config.negative_prompt,
                strength=first_strength,
                seed=config.seed,
                num_inference_steps=config.num_inference_steps,
                guidance_scale=config.guidance_scale,
                stage_label="first_inference_warmup",
            )
            t_post0 = time.perf_counter()
            _ = crop_rgb(step_res.rgb_bytes, step_res.width, step_res.height, orig_w, orig_h)
            post_ms = round((time.perf_counter() - t_post0) * 1000.0, 3)
            total_ms = round((time.perf_counter() - t_w0) * 1000.0, 3)
            overall_peak_bytes = max(overall_peak_bytes, step_res.peak_gpu_memory_bytes)
            manifest["first_inference"] = {
                "strength": first_strength,
                "effective_steps": int(config.num_inference_steps * first_strength),
                "preprocess_ms": base_preprocess_ms,
                "gpu_inference_ms": step_res.gpu_inference_ms,
                "inference_wall_ms": step_res.inference_wall_ms,
                "postprocess_encode_ms": post_ms,
                "total_ms": total_ms,
                "peak_gpu_memory_bytes": step_res.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(step_res.peak_gpu_memory_bytes),
                "peak_gpu_memory_reserved_bytes": step_res.peak_gpu_memory_reserved_bytes,
                "timing_method": step_res.timing_method,
            }

        # 4. Warm inference sweep across strengths
        for strength in config.strengths:
            effective_steps = int(config.num_inference_steps * strength)
            iterations: list[dict[str, Any]] = []
            last_output_path: Path | None = None
            last_output_color_type = 6 if config.alpha_mode == "preserve" else 2
            slug = _format_strength_slug(strength)
            out_path = run_dir / f"output_strength_{slug}.png"

            for repeat_idx in range(1, config.repeats + 1):
                t_iter0 = time.perf_counter()
                t_p0 = time.perf_counter()
                iter_rgb = composite_rgba_over_rgb(input_img, config.background_rgb)
                iter_padded, i_w, i_h, _ = pad_rgb_to_multiple(iter_rgb, orig_w, orig_h, multiple=8)
                pre_ms = round((time.perf_counter() - t_p0) * 1000.0, 3)

                step_res = active_backend.infer(
                    rgb_bytes=iter_padded,
                    width=i_w,
                    height=i_h,
                    prompt=config.prompt,
                    negative_prompt=config.negative_prompt,
                    strength=strength,
                    seed=config.seed,
                    num_inference_steps=config.num_inference_steps,
                    guidance_scale=config.guidance_scale,
                    stage_label=f"warm_inference_strength_{strength:g}_repeat_{repeat_idx}",
                )

                t_post0 = time.perf_counter()
                if step_res.width < orig_w or step_res.height < orig_h:
                    raise DimensionError(
                        (
                            f"Backend returned smaller dimensions {step_res.width}x{step_res.height} "
                            f"than input {orig_w}x{orig_h}."
                        ),
                        stage="verify_output_dimensions",
                        details={
                            "expected_width": orig_w,
                            "expected_height": orig_h,
                            "actual_width": step_res.width,
                            "actual_height": step_res.height,
                        },
                    )
                cropped_rgb = crop_rgb(
                    step_res.rgb_bytes, step_res.width, step_res.height, orig_w, orig_h
                )
                if config.alpha_mode == "preserve":
                    out_pixels = apply_alpha_to_rgb(cropped_rgb, input_img)
                    out_color_type = 6
                else:
                    out_pixels = cropped_rgb
                    out_color_type = 2

                write_png_file(out_path, orig_w, orig_h, out_pixels, color_type=out_color_type)
                post_ms = round((time.perf_counter() - t_post0) * 1000.0, 3)
                total_ms = round((time.perf_counter() - t_iter0) * 1000.0, 3)

                overall_peak_bytes = max(overall_peak_bytes, step_res.peak_gpu_memory_bytes)
                last_output_path = out_path
                last_output_color_type = out_color_type

                iterations.append(
                    {
                        "repeat_index": repeat_idx,
                        "preprocess_ms": pre_ms,
                        "gpu_inference_ms": step_res.gpu_inference_ms,
                        "inference_wall_ms": step_res.inference_wall_ms,
                        "postprocess_encode_ms": post_ms,
                        "total_ms": total_ms,
                        "peak_gpu_memory_bytes": step_res.peak_gpu_memory_bytes,
                        "peak_gpu_memory_mib": bytes_to_mib(step_res.peak_gpu_memory_bytes),
                        "peak_gpu_memory_reserved_bytes": step_res.peak_gpu_memory_reserved_bytes,
                        "timing_method": step_res.timing_method,
                    }
                )

            assert last_output_path is not None
            # Verify written output PNG matches exact input dimensions
            verified_out = read_png_file(last_output_path)
            if (verified_out.width, verified_out.height) != (orig_w, orig_h):
                raise DimensionError(
                    (
                        f"Saved PNG dimensions {verified_out.width}x{verified_out.height} "
                        f"do not match input {orig_w}x{orig_h}."
                    ),
                    stage="verify_saved_png",
                )

            gpu_times = [it["gpu_inference_ms"] for it in iterations]
            total_times = [it["total_ms"] for it in iterations]
            cond_peak = max(it["peak_gpu_memory_bytes"] for it in iterations)

            manifest["results"].append(
                {
                    "strength": strength,
                    "effective_steps": effective_steps,
                    "seed": config.seed,
                    "output_path": str(last_output_path),
                    "output_sha256": sha256_file(last_output_path),
                    "output_resolution": {"width": verified_out.width, "height": verified_out.height},
                    "output_color_type": last_output_color_type,
                    "iterations": iterations,
                    "stats": {
                        "count": len(iterations),
                        "failed_count": 0,
                        "oom_count": 0,
                        "individual_gpu_ms": gpu_times,
                        "median_gpu_ms": round(compute_percentile(gpu_times, 50.0), 3),
                        "p95_gpu_ms": round(compute_percentile(gpu_times, 95.0), 3),
                        "individual_total_ms": total_times,
                        "median_total_ms": round(compute_percentile(total_times, 50.0), 3),
                        "p95_total_ms": round(compute_percentile(total_times, 95.0), 3),
                        "peak_gpu_memory_bytes": cond_peak,
                        "peak_gpu_memory_mib": bytes_to_mib(cond_peak),
                    },
                }
            )

        manifest["status"] = "ok"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - run_wall_start) * 1000.0, 3),
            "completed_strengths": len(manifest["results"]),
            "failed_count": 0,
            "oom_count": 0,
            "overall_peak_gpu_memory_bytes": overall_peak_bytes,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak_bytes),
        }
        manifest_path = _write_manifest_safely(run_dir, manifest)
        return EXIT_OK, manifest, manifest_path

    except BaselineError as exc:
        failed_count += 1
        if isinstance(exc, CudaOomError):
            oom_count += 1
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = exc.to_dict()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - run_wall_start) * 1000.0, 3),
            "completed_strengths": len(manifest["results"]),
            "failed_count": failed_count,
            "oom_count": oom_count,
            "overall_peak_gpu_memory_bytes": overall_peak_bytes,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak_bytes),
        }
        manifest_path = _write_manifest_safely(run_dir, manifest)
        return exc.exit_code, manifest, manifest_path
    except Exception as exc:  # pragma: no cover - defensive fallback
        failed_count += 1
        wrapped = InferenceRuntimeError(
            f"Unexpected error: {exc}",
            stage="unexpected",
            details={"exception_type": type(exc).__name__},
        )
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = wrapped.to_dict()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - run_wall_start) * 1000.0, 3),
            "completed_strengths": len(manifest["results"]),
            "failed_count": failed_count,
            "oom_count": oom_count,
            "overall_peak_gpu_memory_bytes": overall_peak_bytes,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak_bytes),
        }
        manifest_path = _write_manifest_safely(run_dir, manifest)
        return wrapped.exit_code, manifest, manifest_path


def _parse_strength_tokens(tokens: list[str]) -> tuple[float, ...]:
    values: list[float] = []
    for tok in tokens:
        for part in tok.split(","):
            stripped = part.strip()
            if not stripped:
                continue
            try:
                values.append(float(stripped))
            except ValueError as exc:
                raise ValidationError(
                    f"Invalid strength value '{stripped}': must be a float in (0.0, 1.0].",
                    stage="parse_args",
                ) from exc
    return tuple(values)


def _parse_rgb_triplet(raw: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValidationError(
            f"--background-rgb expects three comma-separated ints (e.g. 255,255,255), got '{raw}'.",
            stage="parse_args",
        )
    try:
        r, g, b = (int(p) for p in parts)
    except ValueError as exc:
        raise ValidationError(
            f"--background-rgb contains non-integer values: '{raw}'.",
            stage="parse_args",
        ) from exc
    return (r, g, b)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible SDXL img2img baseline runner for AssetInk Issue #2. "
            "Supports NVIDIA A100/H100 Diffusers execution and zero-dependency CPU --dry-run."
        )
    )
    parser.add_argument("--input", required=True, type=Path, help="Input sketch image path")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for run outputs")
    parser.add_argument("--run-id", default=None, help="Explicit run ID subdirectory name")
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write manifest.json and output PNGs directly into --output-dir instead of a run-id subdir",
    )
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Positive text prompt")
    parser.add_argument(
        "--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, help="Negative text prompt"
    )
    parser.add_argument(
        "--strengths",
        nargs="+",
        default=["0.35", "0.55", "0.75"],
        help="Strength sweep values in (0.0, 1.0] (space or comma separated)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument(
        "--num-inference-steps",
        type=int,
        default=30,
        help="Total scheduler steps before strength scaling (default: 30)",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=7.5,
        help="Classifier-free guidance scale (default: 7.5; <= 1.0 disables negative prompt)",
    )
    parser.add_argument(
        "--scheduler",
        choices=VALID_SCHEDULERS,
        default="euler",
        help="Diffusers noise scheduler (default: euler)",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Hugging Face model ID or local path (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--model-revision",
        default=None,
        help="Optional Hugging Face model commit SHA / revision for strict pinning",
    )
    parser.add_argument(
        "--variant",
        default="fp16",
        help="Model weights variant (default: fp16; pass 'none' to omit)",
    )
    parser.add_argument(
        "--vae-id",
        default=None,
        help="Optional override VAE model ID (e.g. madebyollin/sdxl-vae-fp16-fix for fp16)",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Model precision (default: bf16, recommended on A100/H100)",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution device for diffusers backend (default: cuda)",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "diffusers", "dry-run"),
        default="auto",
        help="Inference backend (default: auto -> diffusers unless --dry-run is set)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency deterministic CPU stub backend (never reports real GPU verification)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load Hugging Face weights strictly from local cache without network access",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Number of timed warm repeats per strength (default: 1; use >=3 on GPU for p95)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help="Skip separate cold first-inference warmup pass before timed strength sweep",
    )
    parser.add_argument(
        "--alpha-mode",
        choices=VALID_ALPHA_MODES,
        default="opaque",
        help="Output alpha handling: opaque (RGB on background) or preserve (reapply input straight alpha)",
    )
    parser.add_argument(
        "--background-rgb",
        default="255,255,255",
        help="R,G,B background used to composite transparent input before SDXL (default: 255,255,255)",
    )
    parser.add_argument("--min-dimension", type=int, default=64, help="Minimum allowed image edge")
    parser.add_argument("--max-dimension", type=int, default=2048, help="Maximum allowed image edge")
    parser.add_argument(
        "--strict-multiple-of-8",
        action="store_true",
        help="Reject images whose width or height is not divisible by 8 instead of pad-and-crop",
    )
    parser.add_argument(
        "--simulate-oom",
        action="store_true",
        help="[dry-run only] Simulate a CUDA OutOfMemoryError to verify error diagnostics & exit code 6",
    )
    parser.add_argument(
        "--simulate-oom-at-strength",
        type=float,
        default=None,
        help="[dry-run only] Simulate CUDA OOM when reaching the specified strength value",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print structured manifest JSON to stdout on completion",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> RunConfig:
    backend = "dry-run" if args.dry_run else args.backend
    if backend == "auto":
        backend = "diffusers"
    variant = None if (args.variant is None or str(args.variant).lower() in ("", "none")) else args.variant
    return RunConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        run_id=args.run_id,
        flat_output=args.flat_output,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        strengths=_parse_strength_tokens(args.strengths),
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        scheduler=args.scheduler,
        model_id=args.model_id,
        model_revision=args.model_revision,
        variant=variant,
        vae_id=args.vae_id,
        dtype=args.dtype,
        device=args.device,
        backend=backend,
        local_files_only=args.local_files_only,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        alpha_mode=args.alpha_mode,
        background_rgb=_parse_rgb_triplet(args.background_rgb),
        min_dimension=args.min_dimension,
        max_dimension=args.max_dimension,
        strict_multiple_of_8=args.strict_multiple_of_8,
        simulate_oom=args.simulate_oom,
        simulate_oom_at_strength=args.simulate_oom_at_strength,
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

    exit_code, manifest, manifest_path = run_baseline(config)
    if exit_code != EXIT_OK:
        err = manifest["error"]
        payload = {
            "status": "failed",
            "run_id": manifest["run_id"],
            "manifest_path": str(manifest_path) if manifest_path else None,
            "error": err,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return exit_code

    if config.json_summary:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        mode_tag = "DRY-RUN (CPU stub)" if manifest["execution_mode"] == "dry_run" else "GPU (Diffusers)"
        print(
            f"[{mode_tag}] Completed {manifest['overall']['completed_strengths']} strengths "
            f"(overall peak VRAM={manifest['overall']['overall_peak_gpu_memory_mib']} MiB). "
            f"Manifest: {manifest_path}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
