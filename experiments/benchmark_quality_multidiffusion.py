#!/usr/bin/env python3
"""Benchmark runner for AssetInk Issues #48 (Latent MultiDiffusion) & #49 (Finish Quality).

Supports `--track multidiffusion`, `--track finish-quality`, or `--track all`:

1. Track `multidiffusion` (Issue #48):
   Compares current 2-pass `#11` pixel-space feathered compositing (`pixel_compositing`)
   against fused-noise Latent-Space MultiDiffusion (`latent_multidiffusion`) on a
   deterministic `1024x1024` adjacent wooden-handle + metallic-guard sketch:
   - `distinct_color` normal + wood<->metal prompt swap
   - `same_color` (identical neutral base color across both halves) normal + prompt swap
   - `lasso_metal_only` outside-region invariance check
   Records interior L1 swap diffs, cross-seam discontinuity & gradient metrics,
   outside-lasso / alpha / transparent-background changed pixel counts (must be 0),
   warm median & p95 GPU ms, peak VRAM MiB, and saves `contact_sheet_multidiffusion.png`,
   `manifest.json`, and `summary.md`.

2. Track `finish-quality` (Issue #49):
   On `1024x1024` `baseline_sketch_wooden_handle_metal_ornament.png` +
   `reference_style_paper_cutout_teacup.png` (`seed=42`, `strength=0.55`, `bf16`,
   `--repeats 3`), compares:
   a. Schedulers (`text_only`): `euler_30step`, `dpmpp_2m_karras_20step`,
      `dpmpp_2m_karras_25step`, `dpmpp_2m_karras_30step`, `euler_a_25step`
   b. InstantStyle modes (`euler_30step` + ref image): `instantstyle_style_only`,
      `instantstyle_style_and_layout`, `instantstyle_content_sub`
   c. Optional `--with-controlnet-sweep` (`euler_30step` + InstantStyle `style_only`):
      `cn_0p25` vs `cn_0p50` (with shared Sobel contour, compared against CN OFF)
   Saves `contact_sheet_finish_quality.png`, `manifest.json`, and `summary.md`.

Hardware & dtype guarantees:
- Enforces strict NVIDIA A100/H100 policy (`check_allowed_gpu_name`) on CUDA.
- Casts `pipe = pipe.to(device=device, dtype=torch_dtype)` after base load, after
  `load_ip_adapter()`, and on ControlNet + content-subtracted embeds so A100 `bf16`
  with `variant="fp16"` never triggers `c10::Half != c10::BFloat16`.
- Includes zero-dependency CPU `--dry-run` mode for CI/local verification.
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
import threading
import time
from typing import Any, Protocol, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.compare_reference_style import (
    DEFAULT_CONTROLNET_ID,
    DEFAULT_IP_ADAPTER_REPO,
    DEFAULT_IP_ADAPTER_SUBFOLDER,
    DEFAULT_IP_ADAPTER_WEIGHT,
    compute_pixel_proxy_metrics,
    extract_edge_contour,
    resize_rgb_nearest,
)
from experiments.generate_test_assets import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_OUTPUT as DEFAULT_SKETCH_PATH,
    DEFAULT_REFERENCE_CONTENT_PROMPT,
    DEFAULT_REFERENCE_OUTPUT,
    DEFAULT_SEED,
    DEFAULT_STYLE_PROMPT,
)
from experiments.png_utils import (
    RgbaImage as ExpRgbaImage,
    apply_alpha_to_rgb,
    composite_rgba_over_rgb as exp_composite_rgba_over_rgb,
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
    EXIT_DIMENSION_ERROR,
    EXIT_ENV_POLICY_ERROR,
    EXIT_INVALID_IMAGE,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_VALIDATION_ERROR,
    EnvironmentPolicyError,
    InferenceRuntimeError,
    VALID_DTYPES,
    VALID_SCHEDULERS,
    ValidationError,
    _collect_environment_info,
    _query_nvidia_driver_version,
    bytes_to_mib,
    check_allowed_gpu_name,
    compute_percentile,
    load_input_image,
)
from server.inference.base import (
    compose_output_rgba,
    composite_rgba_over_rgb as server_composite_rgba_over_rgb,
)
from server.inference.latent_multidiffusion import (
    AdjacentWoodMetalFixture,
    LatentRegionSpec,
    build_normalized_latent_masks,
    compose_region_prompt,
    evaluate_wood_metal_outputs,
    render_adjacent_wood_metal_1024,
    run_latent_multidiffusion_img2img,
)
from server.inference.regional import composite_regional_rgb
from server.png_codec import RgbaImage as ServerRgbaImage

VALID_TRACKS = ("multidiffusion", "finish-quality", "all")

# Full 5x7 uppercase bitmap font for dependency-free multi-row contact sheets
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
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


@dataclass(frozen=True)
class FinishQualityCondition:
    """Single condition evaluated in Issue #49 Track `finish-quality`."""

    name: str
    group: str  # "scheduler" | "instantstyle" | "controlnet"
    label: str
    scheduler: str
    steps: int
    instantstyle_mode: str | None = None  # None | "style_only" | "style_and_layout" | "content_sub"
    controlnet_scale: float | None = None


def build_finish_quality_conditions(
    *,
    with_controlnet_sweep: bool = False,
    controlnet_scales: Sequence[float] = (0.25, 0.50),
) -> tuple[FinishQualityCondition, ...]:
    """Construct the ordered Issue #49 finish-quality comparison matrix."""
    conds: list[FinishQualityCondition] = [
        # Group (a): Schedulers (text_only)
        FinishQualityCondition("euler_30step", "scheduler", "EULER 30", "euler", 30),
        FinishQualityCondition(
            "dpmpp_2m_karras_20step", "scheduler", "DPM2M K 20", "dpmpp_2m_karras", 20
        ),
        FinishQualityCondition(
            "dpmpp_2m_karras_25step", "scheduler", "DPM2M K 25", "dpmpp_2m_karras", 25
        ),
        FinishQualityCondition(
            "dpmpp_2m_karras_30step", "scheduler", "DPM2M K 30", "dpmpp_2m_karras", 30
        ),
        FinishQualityCondition("euler_a_25step", "scheduler", "EULER A 25", "euler_a", 25),
        # Group (b): InstantStyle modes (euler_30step + reference image)
        FinishQualityCondition(
            "instantstyle_style_only",
            "instantstyle",
            "IS STYLE ONLY",
            "euler",
            30,
            instantstyle_mode="style_only",
        ),
        FinishQualityCondition(
            "instantstyle_style_and_layout",
            "instantstyle",
            "IS STYLE+LAY",
            "euler",
            30,
            instantstyle_mode="style_and_layout",
        ),
        FinishQualityCondition(
            "instantstyle_content_sub",
            "instantstyle",
            "IS CONT SUB",
            "euler",
            30,
            instantstyle_mode="content_sub",
        ),
    ]
    if with_controlnet_sweep:
        for sc in controlnet_scales:
            slug = f"{sc:.2f}".replace(".", "p")
            conds.append(
                FinishQualityCondition(
                    f"cn_{slug}",
                    "controlnet",
                    f"CN {sc:.2f}",
                    "euler",
                    30,
                    instantstyle_mode="style_only",
                    controlnet_scale=float(sc),
                )
            )
    return tuple(conds)


@dataclass(frozen=True)
class QualityBenchmarkConfig:
    track: str = "all"  # "multidiffusion" | "finish-quality" | "all"
    output_dir: Path = Path("experiments/runs/quality-multidiffusion")
    run_id: str | None = None
    flat_output: bool = False
    backend: str = "auto"  # "auto" | "diffusers" | "dry-run"
    device: str = "cuda"
    dtype: str = "bf16"
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    vae_id: str | None = None
    local_files_only: bool = False
    # Shared locked generation controls
    seed: int = DEFAULT_SEED
    strength: float = 0.55
    guidance_scale: float = 7.5
    num_inference_steps: int = 30
    scheduler: str = "euler"
    repeats: int = 3
    warmup: bool = True
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    # Track 1 (Issue #48 MultiDiffusion) controls
    multidiffusion_size: int = 1024
    pixel_feather_radius: int = 1
    latent_feather_px: int = 1
    # Track 2 (Issue #49 Finish Quality) controls
    input_path: Path = DEFAULT_SKETCH_PATH
    reference_image_path: Path = DEFAULT_REFERENCE_OUTPUT
    prompt: str = DEFAULT_STYLE_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO
    ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER
    ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT
    ip_adapter_revision: str | None = None
    instantstyle_scale: float = 0.8
    instantstyle_layout_scale: float = 0.4
    instantstyle_content_prompt: str = DEFAULT_REFERENCE_CONTENT_PROMPT
    instantstyle_content_weight: float = 0.5
    with_controlnet_sweep: bool = False
    controlnet_id: str = DEFAULT_CONTROLNET_ID
    controlnet_revision: str | None = None
    controlnet_scales: tuple[float, ...] = (0.25, 0.50)
    json_summary: bool = False


@dataclass(frozen=True)
class BenchmarkLoadResult:
    execution_mode: str
    real_gpu_verified: bool
    disclaimer: str | None
    pipeline_class: str
    resolved_model_revision: str | None
    tf32_enabled: bool
    gpu: dict[str, Any]
    base_model_load: dict[str, Any]


@dataclass(frozen=True)
class MultiDiffusionStepOutput:
    rgba: ServerRgbaImage
    rgb_preview: bytes
    gpu_ms: float
    wall_ms: float
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str
    extra: dict[str, Any]


@dataclass(frozen=True)
class FinishQualityStepOutput:
    rgb_bytes: bytes
    width: int
    height: int
    gpu_ms: float
    wall_ms: float
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str
    adapter_config: dict[str, Any]


class QualityBenchmarkBackend(Protocol):
    def load_base(self, config: QualityBenchmarkConfig) -> BenchmarkLoadResult: ...

    def run_pixel_compositing(
        self,
        *,
        fixture: AdjacentWoodMetalFixture,
        wood_prompt: str,
        metal_prompt: str,
        region_mask_weights: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> MultiDiffusionStepOutput: ...

    def run_latent_multidiffusion(
        self,
        *,
        fixture: AdjacentWoodMetalFixture,
        wood_prompt: str,
        metal_prompt: str,
        region_mask_weights: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> MultiDiffusionStepOutput: ...

    def run_finish_condition(
        self,
        *,
        condition: FinishQualityCondition,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes,
        ref_width: int,
        ref_height: int,
        contour_rgb: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> FinishQualityStepOutput: ...

    def cleanup_finish_adapters(self) -> None: ...


def _draw_bitmap_text(
    buf: bytearray,
    canvas_w: int,
    canvas_h: int,
    x0: int,
    y0: int,
    text: str,
    color: tuple[int, int, int],
    scale: int = 2,
) -> None:
    r, g, b = color
    cursor_x = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row_bits in enumerate(glyph):
            for gx, bit in enumerate(row_bits):
                if bit != "1":
                    continue
                for sy in range(scale):
                    py = y0 + gy * scale + sy
                    if not (0 <= py < canvas_h):
                        continue
                    row_base = py * canvas_w * 3
                    for sx in range(scale):
                        px = cursor_x + gx * scale + sx
                        if 0 <= px < canvas_w:
                            idx = row_base + px * 3
                            buf[idx] = r
                            buf[idx + 1] = g
                            buf[idx + 2] = b
        cursor_x += 6 * scale


def build_grid_contact_sheet_rgb(
    rows: list[list[tuple[str, bytes | None, int, int]]],
    *,
    tile_size: int = 256,
    header_h: int = 30,
    gap: int = 8,
) -> tuple[bytes, int, int]:
    """Assemble a multi-row labeled RGB contact sheet with zero third-party dependencies."""
    num_rows = max(1, len(rows))
    max_cols = max((len(r) for r in rows), default=1)
    sheet_w = max_cols * tile_size + (max_cols + 1) * gap
    row_h = tile_size + header_h
    sheet_h = num_rows * row_h + (num_rows + 1) * gap
    buf = bytearray(sheet_w * sheet_h * 3)

    # Neutral dark slate background
    bg_pixel = bytes((28, 31, 38))
    buf[:] = bg_pixel * (sheet_w * sheet_h)

    for r_idx, row in enumerate(rows):
        ty = gap + r_idx * (row_h + gap)
        for c_idx, (label, rgb, w, h) in enumerate(row):
            tx = gap + c_idx * (tile_size + gap)
            is_failed = rgb is None
            hdr_col = bytes((145, 42, 42) if is_failed else (46, 54, 68))
            hdr_row_bytes = hdr_col * tile_size
            for y in range(ty, ty + header_h):
                row_start = (y * sheet_w + tx) * 3
                buf[row_start : row_start + tile_size * 3] = hdr_row_bytes
            _draw_bitmap_text(
                buf, sheet_w, sheet_h, tx + 8, ty + 8, label[:18], (240, 244, 248), scale=2
            )

            img_y = ty + header_h
            if rgb is None:
                fail_row = bytes((72, 30, 34)) * tile_size
                for y in range(img_y, img_y + tile_size):
                    row_start = (y * sheet_w + tx) * 3
                    buf[row_start : row_start + tile_size * 3] = fail_row
                _draw_bitmap_text(
                    buf,
                    sheet_w,
                    sheet_h,
                    tx + 48,
                    img_y + tile_size // 2 - 7,
                    "FAILED",
                    (255, 196, 196),
                    scale=2,
                )
            else:
                thumb = resize_rgb_nearest(rgb, w, h, tile_size, tile_size)
                stride = tile_size * 3
                for y in range(tile_size):
                    dst_start = ((img_y + y) * sheet_w + tx) * 3
                    src_start = y * stride
                    buf[dst_start : dst_start + stride] = thumb[src_start : src_start + stride]

    return bytes(buf), sheet_w, sheet_h


def crop_seam_patch_rgb(
    rgb_bytes: bytes,
    width: int,
    height: int,
    *,
    seam_x: int,
    center_y: int,
    patch_size: int = 256,
) -> tuple[bytes, int, int]:
    """Extract a centered square crop around `(seam_x, center_y)` for seam visual inspection."""
    side = max(16, min(patch_size, width, height))
    x0 = max(0, min(width - side, seam_x - side // 2))
    y0 = max(0, min(height - side, center_y - side // 2))
    out = bytearray(side * side * 3)
    src_stride = width * 3
    dst_stride = side * 3
    for dy in range(side):
        src_off = (y0 + dy) * src_stride + x0 * 3
        dst_off = dy * dst_stride
        out[dst_off : dst_off + dst_stride] = rgb_bytes[src_off : src_off + dst_stride]
    return bytes(out), side, side


def validate_benchmark_config(config: QualityBenchmarkConfig) -> list[str]:
    if config.track not in VALID_TRACKS:
        raise ValidationError(
            f"Unsupported --track '{config.track}'. Choices: {', '.join(VALID_TRACKS)}.",
            stage="validate_config",
        )
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported --dtype '{config.dtype}'. Choices: {', '.join(VALID_DTYPES)}.",
            stage="validate_config",
        )
    if config.scheduler not in VALID_SCHEDULERS:
        raise ValidationError(
            f"Unsupported --scheduler '{config.scheduler}'. Choices: {', '.join(VALID_SCHEDULERS)}.",
            stage="validate_config",
        )
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError(
            f"--strength must be in (0.0, 1.0], got {config.strength}.",
            stage="validate_config",
        )
    if config.num_inference_steps < 1 or int(config.num_inference_steps * config.strength) < 1:
        raise ValidationError(
            f"Effective steps int({config.num_inference_steps} * {config.strength}) must be >= 1.",
            stage="validate_config",
        )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if config.multidiffusion_size < 32 or config.multidiffusion_size > 2048:
        raise ValidationError(
            f"--multidiffusion-size must be in [32, 2048], got {config.multidiffusion_size}.",
            stage="validate_config",
        )
    if config.pixel_feather_radius < 0 or config.latent_feather_px < 0:
        raise ValidationError(
            "Feather radii (--pixel-feather-radius, --latent-feather-px) must be >= 0.",
            stage="validate_config",
        )
    for sc in config.controlnet_scales:
        if not (0.0 <= sc <= 2.0):
            raise ValidationError(
                f"ControlNet scale must be in [0.0, 2.0], got {sc}.",
                stage="validate_config",
            )
    warnings: list[str] = []
    if config.guidance_scale <= 1.0 and config.negative_prompt.strip():
        warnings.append(
            "guidance_scale <= 1.0 disables CFG; negative_prompt will not take effect."
        )
    return warnings


def _deterministic_prompt_lut(
    prompt: str,
    *,
    seed: int,
    strength: float,
    tag: str,
    tint_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[bytes]:
    sig = hashlib.sha256(f"{tag}|{seed}|{strength:.4f}|{prompt}".encode("utf-8")).digest()
    prompt_lower = prompt.lower()
    # Provide meaningful visual cues for wood vs metal in dry-run contact sheets
    wood_bias = (26.0, 8.0, -24.0) if "wood" in prompt_lower else (0.0, 0.0, 0.0)
    metal_bias = (-12.0, 6.0, 28.0) if ("metal" in prompt_lower or "steel" in prompt_lower) else (0.0, 0.0, 0.0)

    levels = max(8, int(round(36 - strength * 22)))
    step_size = 255.0 / float(levels - 1)
    contrast = 1.0 + 0.30 * strength
    luts: list[bytes] = []
    for c in range(3):
        table = bytearray(256)
        jitter = ((sig[c] / 255.0) - 0.5) * 18.0
        bias = (wood_bias[c] + metal_bias[c] + tint_rgb[c] + jitter) * strength
        for v in range(256):
            stylized = (v - 127.5) * contrast + 127.5 + bias
            stylized = round(stylized / step_size) * step_size
            val = v * (1.0 - strength) + stylized * strength
            table[v] = 0 if val < 0 else (255 if val > 255 else int(round(val)))
        luts.append(bytes(table))
    return luts


def _apply_rgb_lut(rgb_bytes: bytes, luts: list[bytes]) -> bytes:
    out = bytearray(len(rgb_bytes))
    out[0::3] = rgb_bytes[0::3].translate(luts[0])
    out[1::3] = rgb_bytes[1::3].translate(luts[1])
    out[2::3] = rgb_bytes[2::3].translate(luts[2])
    return bytes(out)


class DryRunQualityBenchmarkBackend:
    """Zero-dependency CPU stub exercising both tracks, masks, invariants, and reports."""

    def load_base(self, config: QualityBenchmarkConfig) -> BenchmarkLoadResult:
        t0 = time.perf_counter()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return BenchmarkLoadResult(
            execution_mode="dry_run",
            real_gpu_verified=False,
            disclaimer=(
                "Simulated CPU dry-run output; NOT real SDXL / MultiDiffusion / InstantStyle / "
                "ControlNet inference on NVIDIA A100/H100. Final adoption MUST use real A100/H100 runs."
            ),
            pipeline_class="DryRunSDXLQualityStubPipeline",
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
            base_model_load={
                "wall_ms": wall_ms,
                "gpu_memory_allocated_bytes": 0,
                "gpu_memory_peak_bytes": 0,
                "gpu_memory_reserved_peak_bytes": 0,
            },
        )

    def run_pixel_compositing(
        self,
        *,
        fixture: AdjacentWoodMetalFixture,
        wood_prompt: str,
        metal_prompt: str,
        region_mask_weights: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> MultiDiffusionStepOutput:
        t0 = time.perf_counter()
        rgb_in = server_composite_rgba_over_rgb(fixture.image, config.background_rgb)
        full_wood = compose_region_prompt(fixture.global_prompt, wood_prompt)
        full_metal = compose_region_prompt(fixture.global_prompt, metal_prompt)

        wood_rgb = _apply_rgb_lut(
            rgb_in,
            _deterministic_prompt_lut(
                full_wood, seed=config.seed, strength=config.strength, tag="pixel_wood"
            ),
        )
        metal_rgb = _apply_rgb_lut(
            rgb_in,
            _deterministic_prompt_lut(
                full_metal, seed=config.seed, strength=config.strength, tag="pixel_metal"
            ),
        )
        comp_rgb = composite_regional_rgb(
            fixture.width,
            fixture.height,
            [
                (fixture.mat_wood_mask, wood_rgb),
                (fixture.mat_metal_mask, metal_rgb),
            ],
            fallback_rgb=rgb_in,
            feather_radius=config.pixel_feather_radius,
        )
        out_rgba = compose_output_rgba(fixture.image, comp_rgb, region_mask_weights)
        preview_rgb = server_composite_rgba_over_rgb(out_rgba, config.background_rgb)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        eff_steps = int(config.num_inference_steps * config.strength)
        return MultiDiffusionStepOutput(
            rgba=out_rgba,
            rgb_preview=preview_rgb,
            gpu_ms=wall_ms,
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
            extra={
                "method": "pixel_compositing",
                "regional_pass_count": 2,
                "vae_encode_count": 2,
                "vae_decode_count": 2,
                "unet_forward_count": eff_steps * 2,
                "scheduler_step_count": eff_steps * 2,
                "pixel_feather_radius": config.pixel_feather_radius,
            },
        )

    def run_latent_multidiffusion(
        self,
        *,
        fixture: AdjacentWoodMetalFixture,
        wood_prompt: str,
        metal_prompt: str,
        region_mask_weights: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> MultiDiffusionStepOutput:
        t0 = time.perf_counter()
        rgb_in = server_composite_rgba_over_rgb(fixture.image, config.background_rgb)
        regions = [
            LatentRegionSpec("mat_wood", wood_prompt, fixture.mat_wood_mask),
            LatentRegionSpec("mat_metal", metal_prompt, fixture.mat_metal_mask),
        ]
        mask_grid = build_normalized_latent_masks(
            regions,
            fixture.width,
            fixture.height,
            latent_feather_px=config.latent_feather_px,
        )
        full_wood = compose_region_prompt(fixture.global_prompt, wood_prompt)
        full_metal = compose_region_prompt(fixture.global_prompt, metal_prompt)
        wood_rgb = _apply_rgb_lut(
            rgb_in,
            _deterministic_prompt_lut(
                full_wood, seed=config.seed, strength=config.strength, tag="latent_wood"
            ),
        )
        metal_rgb = _apply_rgb_lut(
            rgb_in,
            _deterministic_prompt_lut(
                full_metal, seed=config.seed, strength=config.strength, tag="latent_metal"
            ),
        )

        # Blend via bilinearly interpolated normalized latent-grid weights (simulates smooth latent fusion)
        w, h = fixture.width, fixture.height
        lat_w, lat_h = mask_grid.latent_width, mask_grid.latent_height
        w0_grid = mask_grid.weights[0]
        out_rgb = bytearray(w * h * 3)
        x_coords = [
            (
                min(lat_w - 1, max(0, int(math.floor((x + 0.5) / 8.0 - 0.5)))),
                min(lat_w - 1, max(0, int(math.floor((x + 0.5) / 8.0 - 0.5)) + 1)),
                max(0.0, min(1.0, ((x + 0.5) / 8.0 - 0.5) - math.floor((x + 0.5) / 8.0 - 0.5))),
            )
            for x in range(w)
        ]
        for y in range(h):
            fy = (y + 0.5) / 8.0 - 0.5
            ly0 = min(lat_h - 1, max(0, int(math.floor(fy))))
            ly1 = min(lat_h - 1, ly0 + 1)
            ty = max(0.0, min(1.0, fy - math.floor(fy)))
            inv_ty = 1.0 - ty
            row0 = ly0 * lat_w
            row1 = ly1 * lat_w
            dst_row = y * w * 3
            for x, (lx0, lx1, tx) in enumerate(x_coords):
                w00 = w0_grid[row0 + lx0]
                w01 = w0_grid[row0 + lx1]
                w10 = w0_grid[row1 + lx0]
                w11 = w0_grid[row1 + lx1]
                ww = (w00 * (1.0 - tx) + w01 * tx) * inv_ty + (w10 * (1.0 - tx) + w11 * tx) * ty
                wm = 1.0 - ww
                off = dst_row + x * 3
                out_rgb[off] = int(wood_rgb[off] * ww + metal_rgb[off] * wm + 0.5)
                out_rgb[off + 1] = int(wood_rgb[off + 1] * ww + metal_rgb[off + 1] * wm + 0.5)
                out_rgb[off + 2] = int(wood_rgb[off + 2] * ww + metal_rgb[off + 2] * wm + 0.5)

        out_rgba = compose_output_rgba(fixture.image, bytes(out_rgb), region_mask_weights)
        preview_rgb = server_composite_rgba_over_rgb(out_rgba, config.background_rgb)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        eff_steps = int(config.num_inference_steps * config.strength)
        return MultiDiffusionStepOutput(
            rgba=out_rgba,
            rgb_preview=preview_rgb,
            gpu_ms=wall_ms,
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
            extra={
                "method": "latent_multidiffusion",
                "latent_width": lat_w,
                "latent_height": lat_h,
                "latent_feather_px": config.latent_feather_px,
                "vae_encode_count": 1,
                "vae_decode_count": 1,
                "unet_forward_count": eff_steps * 2,
                "scheduler_step_count": eff_steps,
            },
        )

    def run_finish_condition(
        self,
        *,
        condition: FinishQualityCondition,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes,
        ref_width: int,
        ref_height: int,
        contour_rgb: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> FinishQualityStepOutput:
        t0 = time.perf_counter()
        # Sample mean reference tint for InstantStyle conditions
        tint = (0.0, 0.0, 0.0)
        if condition.instantstyle_mode is not None:
            step = max(3, (len(reference_rgb) // 4096) * 3)
            sums = [0, 0, 0]
            cnt = 0
            for i in range(0, len(reference_rgb), step):
                sums[0] += reference_rgb[i]
                sums[1] += reference_rgb[i + 1]
                sums[2] += reference_rgb[i + 2]
                cnt += 1
            mean_ref = [s / max(1, cnt) for s in sums]
            scale_factor = (
                0.28
                if condition.instantstyle_mode == "style_only"
                else (0.36 if condition.instantstyle_mode == "style_and_layout" else 0.22)
            )
            tint = tuple((m - 127.5) * scale_factor for m in mean_ref)  # type: ignore[assignment]

        luts = _deterministic_prompt_lut(
            config.prompt,
            seed=config.seed,
            strength=config.strength,
            tag=f"{condition.name}|{condition.scheduler}|{condition.steps}|{condition.instantstyle_mode}|{condition.controlnet_scale}",
            tint_rgb=tint,
        )
        out = bytearray(_apply_rgb_lut(sketch_rgb, luts))
        if condition.controlnet_scale is not None and contour_rgb is not None and condition.controlnet_scale > 0.0:
            darken = max(0.45, 1.0 - 0.55 * condition.controlnet_scale)
            for i in range(0, len(out), 3):
                if contour_rgb[i] >= 120:
                    out[i] = int(out[i] * darken)
                    out[i + 1] = int(out[i + 1] * darken)
                    out[i + 2] = int(out[i + 2] * darken)

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        adapter_cfg = _describe_finish_adapter_config(condition, config)
        return FinishQualityStepOutput(
            rgb_bytes=bytes(out),
            width=width,
            height=height,
            gpu_ms=wall_ms,
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
            adapter_config=adapter_cfg,
        )

    def cleanup_finish_adapters(self) -> None:
        return None


def _describe_finish_adapter_config(
    condition: FinishQualityCondition,
    config: QualityBenchmarkConfig,
) -> dict[str, Any]:
    if condition.instantstyle_mode is None:
        return {"method": "text_only", "ip_adapter_enabled": False, "controlnet_scale": None}

    if condition.instantstyle_mode == "style_and_layout":
        scale_spec: dict[str, Any] = {
            "down": {"block_2": [0.0, config.instantstyle_layout_scale]},
            "up": {"block_0": [0.0, config.instantstyle_scale, 0.0]},
        }
    else:
        scale_spec = {"up": {"block_0": [0.0, config.instantstyle_scale, 0.0]}}

    return {
        "method": "instantstyle",
        "ip_adapter_enabled": True,
        "instantstyle_mode": condition.instantstyle_mode,
        "ip_adapter_repo": config.ip_adapter_repo,
        "ip_adapter_subfolder": config.ip_adapter_subfolder,
        "ip_adapter_weight": config.ip_adapter_weight,
        "scale_spec": scale_spec,
        "content_subtraction_enabled": condition.instantstyle_mode == "content_sub",
        "content_prompt": (
            config.instantstyle_content_prompt if condition.instantstyle_mode == "content_sub" else None
        ),
        "content_weight": (
            config.instantstyle_content_weight if condition.instantstyle_mode == "content_sub" else None
        ),
        "controlnet_id": config.controlnet_id if condition.controlnet_scale is not None else None,
        "controlnet_scale": condition.controlnet_scale,
    }


class DiffusersQualityBenchmarkBackend:
    """Real Diffusers SDXL backend for NVIDIA A100/H100 (Issues #48 & #49).

    Enforces:
    - Strict NVIDIA A100/H100 GPU policy via `check_allowed_gpu_name`.
    - Explicit `pipe = pipe.to(device=device, dtype=torch_dtype)` after base load,
      after `load_ip_adapter()`, and on ControlNet + content-subtracted embeds so
      A100 `bf16` + `variant="fp16"` never triggers `c10::Half != c10::BFloat16`.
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
        self._cn_pipe: Any | None = None
        self._controlnet: Any | None = None
        self._base_sched_config: Any | None = None
        self._device: str = "cuda"
        self._torch_dtype: Any = None
        self._ip_adapter_loaded_on_pipe: bool = False
        self._ip_adapter_loaded_on_cn: bool = False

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

    @staticmethod
    def _build_scheduler(diffusers_mod: Any, base_config: Any, scheduler_name: str) -> Any:
        if scheduler_name == "euler":
            return diffusers_mod.EulerDiscreteScheduler.from_config(base_config)
        if scheduler_name == "euler_a":
            return diffusers_mod.EulerAncestralDiscreteScheduler.from_config(base_config)
        if scheduler_name == "dpmpp_2m":
            return diffusers_mod.DPMSolverMultistepScheduler.from_config(base_config)
        if scheduler_name == "dpmpp_2m_karras":
            return diffusers_mod.DPMSolverMultistepScheduler.from_config(
                base_config, use_karras_sigmas=True
            )
        if scheduler_name == "ddim":
            return diffusers_mod.DDIMScheduler.from_config(base_config)
        if scheduler_name == "lcm":
            return diffusers_mod.LCMScheduler.from_config(base_config)
        raise ValidationError(f"Unsupported scheduler '{scheduler_name}'.", stage="build_scheduler")

    def load_base(self, config: QualityBenchmarkConfig) -> BenchmarkLoadResult:
        torch_mod, diffusers_mod, pil_mod = self._import_deps()
        self._torch = torch_mod
        self._diffusers = diffusers_mod
        self._pil_image = pil_mod
        self._device = config.device

        if config.device == "cuda":
            if not torch_mod.cuda.is_available():
                raise EnvironmentPolicyError(
                    "CUDA is not available on this host, so --device cuda cannot run.",
                    stage="cuda_check",
                    remediation="Run on an NVIDIA A100/H100 VM or pass --dry-run.",
                )
            device_name = str(torch_mod.cuda.get_device_name(0))
            matched = check_allowed_gpu_name(device_name)
            props = torch_mod.cuda.get_device_properties(0)
            total_mem = int(getattr(props, "total_memory", 0))
            driver_ver = _query_nvidia_driver_version()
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
        self._torch_dtype = torch_dtype

        if config.device == "cuda":
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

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
                config.model_id,
                **load_kwargs,
            )
            self._base_sched_config = pipe.scheduler.config
            pipe.scheduler = self._build_scheduler(
                diffusers_mod, self._base_sched_config, config.scheduler
            )
            # CRITICAL: cast all components (including fp16-variant text_encoder_2) to (device, torch_dtype)
            pipe = pipe.to(device=config.device, dtype=torch_dtype)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
            if config.device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if config.device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA out of memory loading SDXL pipeline '{config.model_id}': {exc}",
                    stage="base_model_load",
                    details={"model_id": config.model_id, "dtype": config.dtype},
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Failed to load base SDXL pipeline '{config.model_id}': {exc}",
                stage="base_model_load",
            ) from exc

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._pipe = pipe
        self._ip_adapter_loaded_on_pipe = False

        if config.device == "cuda":
            alloc = int(torch_mod.cuda.memory_allocated(0))
            peak = int(torch_mod.cuda.max_memory_allocated(0))
            res_peak = int(torch_mod.cuda.max_memory_reserved(0))
        else:
            alloc = peak = res_peak = 0

        resolved_rev = getattr(pipe, "_commit_hash", None) or config.model_revision
        return BenchmarkLoadResult(
            execution_mode="gpu_diffusers",
            real_gpu_verified=real_gpu_verified,
            disclaimer=disclaimer,
            pipeline_class=type(pipe).__name__,
            resolved_model_revision=str(resolved_rev) if resolved_rev else None,
            tf32_enabled=tf32_enabled,
            gpu=gpu_info,
            base_model_load={
                "wall_ms": wall_ms,
                "gpu_memory_allocated_bytes": alloc,
                "gpu_memory_peak_bytes": peak,
                "gpu_memory_reserved_peak_bytes": res_peak,
            },
        )

    def _ensure_no_ip_adapter_on_base(self) -> None:
        if self._pipe is not None and self._ip_adapter_loaded_on_pipe:
            if hasattr(self._pipe, "unload_ip_adapter"):
                self._pipe.unload_ip_adapter()
            self._ip_adapter_loaded_on_pipe = False
            if self._device == "cuda" and self._torch is not None:
                self._torch.cuda.empty_cache()

    def run_pixel_compositing(
        self,
        *,
        fixture: AdjacentWoodMetalFixture,
        wood_prompt: str,
        metal_prompt: str,
        region_mask_weights: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> MultiDiffusionStepOutput:
        assert (
            self._pipe is not None
            and self._torch is not None
            and self._diffusers is not None
            and self._pil_image is not None
        )
        torch_mod = self._torch
        pipe = self._pipe
        self._ensure_no_ip_adapter_on_base()
        pipe.scheduler = self._build_scheduler(
            self._diffusers, self._base_sched_config, config.scheduler
        )

        rgb_in = server_composite_rgba_over_rgb(fixture.image, config.background_rgb)
        padded_rgb, pad_w, pad_h, _ = pad_rgb_to_multiple(rgb_in, fixture.width, fixture.height, 8)
        pil_input = self._pil_image.frombytes("RGB", (pad_w, pad_h), padded_rgb)

        prompts = [
            (fixture.mat_wood_mask, compose_region_prompt(fixture.global_prompt, wood_prompt)),
            (fixture.mat_metal_mask, compose_region_prompt(fixture.global_prompt, metal_prompt)),
        ]
        effective_neg = fixture.negative_prompt.strip() if config.guidance_scale > 1.0 else None

        t_wall0 = time.perf_counter()
        total_gpu_ms = 0.0
        peak_alloc = 0
        peak_res = 0
        timing_method = "cuda_event" if self._device == "cuda" else "perf_counter_cpu"
        regional_passes: list[tuple[bytes, bytes]] = []

        try:
            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
                torch_mod.cuda.reset_peak_memory_stats(0)

            for mask_w, prompt_text in prompts:
                generator = torch_mod.Generator(device=self._device).manual_seed(config.seed)
                call_kwargs: dict[str, Any] = {
                    "prompt": prompt_text,
                    "negative_prompt": effective_neg,
                    "image": pil_input,
                    "strength": config.strength,
                    "num_inference_steps": config.num_inference_steps,
                    "guidance_scale": config.guidance_scale,
                    "generator": generator,
                }
                if self._device == "cuda":
                    ev_s = torch_mod.cuda.Event(enable_timing=True)
                    ev_e = torch_mod.cuda.Event(enable_timing=True)
                    ev_s.record()
                    with torch_mod.inference_mode():
                        res = pipe(**call_kwargs)
                    ev_e.record()
                    torch_mod.cuda.synchronize(0)
                    total_gpu_ms += float(ev_s.elapsed_time(ev_e))
                else:
                    t_p0 = time.perf_counter()
                    with torch_mod.inference_mode():
                        res = pipe(**call_kwargs)
                    total_gpu_ms += (time.perf_counter() - t_p0) * 1000.0

                out_pil = res.images[0].convert("RGB")
                out_w, out_h = out_pil.size
                cropped = crop_rgb(out_pil.tobytes(), out_w, out_h, fixture.width, fixture.height)
                regional_passes.append((mask_w, cropped))

            if self._device == "cuda":
                peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
                peak_res = int(torch_mod.cuda.max_memory_reserved(0))
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM in pixel_compositing ({stage_label}): {exc}",
                    stage=stage_label,
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"pixel_compositing failed ({stage_label}): {exc}",
                stage=stage_label,
            ) from exc

        comp_rgb = composite_regional_rgb(
            fixture.width,
            fixture.height,
            regional_passes,
            fallback_rgb=rgb_in,
            feather_radius=config.pixel_feather_radius,
        )
        out_rgba = compose_output_rgba(fixture.image, comp_rgb, region_mask_weights)
        preview_rgb = server_composite_rgba_over_rgb(out_rgba, config.background_rgb)
        wall_ms = round((time.perf_counter() - t_wall0) * 1000.0, 3)
        eff_steps = int(config.num_inference_steps * config.strength)
        return MultiDiffusionStepOutput(
            rgba=out_rgba,
            rgb_preview=preview_rgb,
            gpu_ms=round(total_gpu_ms, 3),
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=peak_alloc,
            peak_gpu_memory_reserved_bytes=peak_res,
            timing_method=timing_method,
            extra={
                "method": "pixel_compositing",
                "regional_pass_count": 2,
                "vae_encode_count": 2,
                "vae_decode_count": 2,
                "unet_forward_count": eff_steps * 2,
                "scheduler_step_count": eff_steps * 2,
                "pixel_feather_radius": config.pixel_feather_radius,
            },
        )

    def run_latent_multidiffusion(
        self,
        *,
        fixture: AdjacentWoodMetalFixture,
        wood_prompt: str,
        metal_prompt: str,
        region_mask_weights: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> MultiDiffusionStepOutput:
        assert (
            self._pipe is not None
            and self._torch is not None
            and self._diffusers is not None
            and self._pil_image is not None
        )
        torch_mod = self._torch
        pipe = self._pipe
        self._ensure_no_ip_adapter_on_base()
        pipe.scheduler = self._build_scheduler(
            self._diffusers, self._base_sched_config, config.scheduler
        )

        rgb_in = server_composite_rgba_over_rgb(fixture.image, config.background_rgb)
        regions = [
            LatentRegionSpec("mat_wood", wood_prompt, fixture.mat_wood_mask),
            LatentRegionSpec("mat_metal", metal_prompt, fixture.mat_metal_mask),
        ]

        t_wall0 = time.perf_counter()
        try:
            md_res = run_latent_multidiffusion_img2img(
                pipe,
                rgb_bytes=rgb_in,
                width=fixture.width,
                height=fixture.height,
                regions=regions,
                global_prompt=fixture.global_prompt,
                negative_prompt=fixture.negative_prompt,
                strength=config.strength,
                num_inference_steps=config.num_inference_steps,
                guidance_scale=config.guidance_scale,
                seed=config.seed,
                latent_feather_px=config.latent_feather_px,
                device=self._device,
                torch_dtype=self._torch_dtype,
                cancel_event=threading.Event(),
                torch_module=torch_mod,
                pil_image_module=self._pil_image,
            )
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM in latent_multidiffusion ({stage_label}): {exc}",
                    stage=stage_label,
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"latent_multidiffusion failed ({stage_label}): {exc}",
                stage=stage_label,
            ) from exc

        out_rgba = compose_output_rgba(fixture.image, md_res.rgb_bytes, region_mask_weights)
        preview_rgb = server_composite_rgba_over_rgb(out_rgba, config.background_rgb)
        wall_ms = round((time.perf_counter() - t_wall0) * 1000.0, 3)
        return MultiDiffusionStepOutput(
            rgba=out_rgba,
            rgb_preview=preview_rgb,
            gpu_ms=md_res.gpu_ms,
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=md_res.peak_vram_allocated_bytes,
            peak_gpu_memory_reserved_bytes=md_res.peak_vram_reserved_bytes,
            timing_method=md_res.timing_method,
            extra={
                "method": "latent_multidiffusion",
                "latent_width": md_res.latent_width,
                "latent_height": md_res.latent_height,
                "latent_feather_px": md_res.latent_feather_px,
                "vae_encode_count": md_res.vae_encode_count,
                "vae_decode_count": md_res.vae_decode_count,
                "unet_forward_count": md_res.unet_forward_count,
                "scheduler_step_count": md_res.scheduler_step_count,
            },
        )

    def _build_content_subtracted_embeds(
        self,
        pipe: Any,
        ref_pil: Any,
        config: QualityBenchmarkConfig,
    ) -> list[Any]:
        """Compute InstantStyle CLIP content-subtracted embeds explicitly cast to `(device, torch_dtype)`."""
        torch_mod = self._torch
        assert torch_mod is not None
        if not hasattr(pipe, "prepare_ip_adapter_image_embeds"):
            raise InferenceRuntimeError(
                "Pipeline does not expose prepare_ip_adapter_image_embeds for content subtraction.",
                stage="instantstyle_content_sub",
            )
        do_cfg = config.guidance_scale > 1.0
        embeds = pipe.prepare_ip_adapter_image_embeds(
            ip_adapter_image=ref_pil,
            ip_adapter_image_embeds=None,
            device=self._device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=do_cfg,
        )
        tokens = pipe.tokenizer_2(
            config.instantstyle_content_prompt,
            padding="max_length",
            max_length=pipe.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self._device)
        text_out = pipe.text_encoder_2(**tokens)
        content_vec = text_out.text_embeds if hasattr(text_out, "text_embeds") else text_out[0]
        content_vec = content_vec.to(device=self._device, dtype=self._torch_dtype)
        img_embed = embeds[0].to(device=self._device, dtype=self._torch_dtype)

        if img_embed.shape[-1] != content_vec.shape[-1]:
            raise InferenceRuntimeError(
                (
                    f"Content subtraction dim mismatch: image_embed={img_embed.shape[-1]} "
                    f"!= text_encoder_2={content_vec.shape[-1]}."
                ),
                stage="instantstyle_content_sub",
            )

        adjusted = img_embed.clone().to(device=self._device, dtype=self._torch_dtype)
        sub_vec = (
            content_vec.unsqueeze(1) if len(adjusted.shape) == 3 else content_vec
        ) * config.instantstyle_content_weight
        sub_vec = sub_vec.to(device=self._device, dtype=self._torch_dtype)

        if do_cfg and adjusted.shape[0] >= 2:
            half = adjusted.shape[0] // 2
            adjusted[half:] = adjusted[half:] - sub_vec
        else:
            adjusted = adjusted - sub_vec

        adjusted = adjusted.to(device=self._device, dtype=self._torch_dtype)
        return [adjusted]

    def _ensure_ip_adapter_loaded(
        self,
        pipe: Any,
        config: QualityBenchmarkConfig,
        *,
        is_cn_pipe: bool,
    ) -> Any:
        already = self._ip_adapter_loaded_on_cn if is_cn_pipe else self._ip_adapter_loaded_on_pipe
        if not already:
            ip_kwargs: dict[str, Any] = {
                "subfolder": config.ip_adapter_subfolder,
                "weight_name": config.ip_adapter_weight,
                "local_files_only": config.local_files_only,
            }
            if config.ip_adapter_revision:
                ip_kwargs["revision"] = config.ip_adapter_revision
            pipe.load_ip_adapter(config.ip_adapter_repo, **ip_kwargs)
            # CRITICAL: re-cast entire pipeline after load_ip_adapter() so A100 bf16 never hits fp16 mismatch
            pipe = pipe.to(device=self._device, dtype=self._torch_dtype)
            if is_cn_pipe:
                self._cn_pipe = pipe
                self._ip_adapter_loaded_on_cn = True
            else:
                self._pipe = pipe
                self._ip_adapter_loaded_on_pipe = True
        return pipe

    def _ensure_controlnet_pipe(self, config: QualityBenchmarkConfig) -> Any:
        assert self._pipe is not None and self._diffusers is not None and self._torch is not None
        if self._cn_pipe is not None:
            return self._cn_pipe

        # Unload IP-Adapter from base pipe first so from_pipe constructs a clean ControlNet pipeline
        self._ensure_no_ip_adapter_on_base()

        cn_kwargs: dict[str, Any] = {
            "torch_dtype": self._torch_dtype,
            "local_files_only": config.local_files_only,
        }
        if config.controlnet_revision:
            cn_kwargs["revision"] = config.controlnet_revision
        controlnet = self._diffusers.ControlNetModel.from_pretrained(
            config.controlnet_id, **cn_kwargs
        ).to(device=self._device, dtype=self._torch_dtype)
        self._controlnet = controlnet

        cn_pipe = self._diffusers.StableDiffusionXLControlNetImg2ImgPipeline.from_pipe(
            self._pipe,
            controlnet=controlnet,
        )
        cn_pipe = cn_pipe.to(device=self._device, dtype=self._torch_dtype)
        if hasattr(cn_pipe, "set_progress_bar_config"):
            cn_pipe.set_progress_bar_config(disable=True)
        self._cn_pipe = cn_pipe
        self._ip_adapter_loaded_on_cn = False
        return cn_pipe

    def cleanup_finish_adapters(self) -> None:
        if self._cn_pipe is not None:
            if self._ip_adapter_loaded_on_cn and hasattr(self._cn_pipe, "unload_ip_adapter"):
                self._cn_pipe.unload_ip_adapter()
            self._ip_adapter_loaded_on_cn = False
            self._cn_pipe = None
        self._controlnet = None
        self._ensure_no_ip_adapter_on_base()
        gc.collect()
        if self._device == "cuda" and self._torch is not None and hasattr(self._torch.cuda, "empty_cache"):
            self._torch.cuda.empty_cache()

    def run_finish_condition(
        self,
        *,
        condition: FinishQualityCondition,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes,
        ref_width: int,
        ref_height: int,
        contour_rgb: bytes | None,
        config: QualityBenchmarkConfig,
        stage_label: str,
    ) -> FinishQualityStepOutput:
        assert (
            self._pipe is not None
            and self._torch is not None
            and self._diffusers is not None
            and self._pil_image is not None
        )
        torch_mod = self._torch
        adapter_cfg = _describe_finish_adapter_config(condition, config)

        try:
            if condition.controlnet_scale is not None:
                active_pipe = self._ensure_controlnet_pipe(config)
                active_pipe = self._ensure_ip_adapter_loaded(active_pipe, config, is_cn_pipe=True)
                active_pipe.set_ip_adapter_scale(adapter_cfg["scale_spec"])
            elif condition.instantstyle_mode is not None:
                active_pipe = self._ensure_ip_adapter_loaded(self._pipe, config, is_cn_pipe=False)
                active_pipe.set_ip_adapter_scale(adapter_cfg["scale_spec"])
            else:
                self._ensure_no_ip_adapter_on_base()
                active_pipe = self._pipe

            active_pipe.scheduler = self._build_scheduler(
                self._diffusers, self._base_sched_config, condition.scheduler
            )

            pil_sketch = self._pil_image.frombytes("RGB", (width, height), sketch_rgb)
            pil_ref = self._pil_image.frombytes("RGB", (ref_width, ref_height), reference_rgb)
            generator = torch_mod.Generator(device=self._device).manual_seed(config.seed)
            effective_neg = config.negative_prompt.strip() if config.guidance_scale > 1.0 else None

            call_kwargs: dict[str, Any] = {
                "prompt": config.prompt,
                "negative_prompt": effective_neg,
                "image": pil_sketch,
                "strength": config.strength,
                "num_inference_steps": condition.steps,
                "guidance_scale": config.guidance_scale,
                "generator": generator,
            }

            if condition.controlnet_scale is not None:
                assert contour_rgb is not None
                call_kwargs["control_image"] = self._pil_image.frombytes(
                    "RGB", (width, height), contour_rgb
                )
                call_kwargs["controlnet_conditioning_scale"] = condition.controlnet_scale

            if condition.instantstyle_mode == "content_sub":
                with torch_mod.inference_mode():
                    call_kwargs["ip_adapter_image_embeds"] = self._build_content_subtracted_embeds(
                        active_pipe, pil_ref, config
                    )
            elif condition.instantstyle_mode is not None:
                call_kwargs["ip_adapter_image"] = pil_ref

            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
                torch_mod.cuda.reset_peak_memory_stats(0)
                ev_s = torch_mod.cuda.Event(enable_timing=True)
                ev_e = torch_mod.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                ev_s.record()
                with torch_mod.inference_mode():
                    result = active_pipe(**call_kwargs)
                ev_e.record()
                torch_mod.cuda.synchronize(0)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                gpu_ms = round(float(ev_s.elapsed_time(ev_e)), 3)
                peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
                peak_res = int(torch_mod.cuda.max_memory_reserved(0))
                timing_method = "cuda_event"
            else:
                t0 = time.perf_counter()
                with torch_mod.inference_mode():
                    result = active_pipe(**call_kwargs)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                gpu_ms = wall_ms
                peak_alloc = peak_res = 0
                timing_method = "perf_counter_cpu"
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA OOM in finish condition '{condition.name}' ({stage_label}): {exc}",
                    stage=stage_label,
                    details={"condition": condition.name},
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Finish condition '{condition.name}' failed ({stage_label}): {exc}",
                stage=stage_label,
                details={"condition": condition.name},
            ) from exc

        out_pil = result.images[0].convert("RGB")
        out_w, out_h = out_pil.size
        return FinishQualityStepOutput(
            rgb_bytes=out_pil.tobytes(),
            width=out_w,
            height=out_h,
            gpu_ms=gpu_ms,
            wall_ms=wall_ms,
            peak_gpu_memory_bytes=peak_alloc,
            peak_gpu_memory_reserved_bytes=peak_res,
            timing_method=timing_method,
            adapter_config=adapter_cfg,
        )


def _run_multidiffusion_track(
    config: QualityBenchmarkConfig,
    backend: QualityBenchmarkBackend,
    run_dir: Path,
) -> tuple[dict[str, Any], int]:
    """Execute Issue #48 Track `multidiffusion`: pixel compositing vs latent MultiDiffusion."""
    fx_distinct = render_adjacent_wood_metal_1024(same_color=False, size=config.multidiffusion_size)
    fx_same = render_adjacent_wood_metal_1024(same_color=True, size=config.multidiffusion_size)

    in_distinct_rgb = server_composite_rgba_over_rgb(fx_distinct.image, config.background_rgb)
    in_same_rgb = server_composite_rgba_over_rgb(fx_same.image, config.background_rgb)

    in_distinct_path = run_dir / "md_input_distinct.png"
    in_same_path = run_dir / "md_input_same_color.png"
    write_png_file(in_distinct_path, fx_distinct.width, fx_distinct.height, fx_distinct.image.pixels, color_type=6)
    write_png_file(in_same_path, fx_same.width, fx_same.height, fx_same.image.pixels, color_type=6)

    methods: list[tuple[str, Any]] = [
        ("pixel_compositing", backend.run_pixel_compositing),
        ("latent_multidiffusion", backend.run_latent_multidiffusion),
    ]

    method_results: dict[str, dict[str, Any]] = {}
    previews: dict[str, dict[str, bytes]] = {}
    track_peak = 0

    for method_name, runner in methods:
        # 1. Warmup + timed repeats on distinct_color normal
        first_rec: dict[str, Any] | None = None
        if config.warmup:
            w_out = runner(
                fixture=fx_distinct,
                wood_prompt=fx_distinct.wood_prompt,
                metal_prompt=fx_distinct.metal_prompt,
                region_mask_weights=None,
                config=config,
                stage_label=f"{method_name}_warmup",
            )
            track_peak = max(track_peak, w_out.peak_gpu_memory_bytes)
            first_rec = {
                "gpu_ms": w_out.gpu_ms,
                "wall_ms": w_out.wall_ms,
                "peak_gpu_memory_bytes": w_out.peak_gpu_memory_bytes,
                "peak_gpu_memory_mib": bytes_to_mib(w_out.peak_gpu_memory_bytes),
            }

        iterations: list[dict[str, Any]] = []
        distinct_normal: MultiDiffusionStepOutput | None = None
        for rep in range(1, config.repeats + 1):
            step = runner(
                fixture=fx_distinct,
                wood_prompt=fx_distinct.wood_prompt,
                metal_prompt=fx_distinct.metal_prompt,
                region_mask_weights=None,
                config=config,
                stage_label=f"{method_name}_distinct_normal_rep_{rep}",
            )
            track_peak = max(track_peak, step.peak_gpu_memory_bytes)
            distinct_normal = step
            iterations.append(
                {
                    "repeat_index": rep,
                    "gpu_ms": step.gpu_ms,
                    "wall_ms": step.wall_ms,
                    "peak_gpu_memory_bytes": step.peak_gpu_memory_bytes,
                    "peak_gpu_memory_mib": bytes_to_mib(step.peak_gpu_memory_bytes),
                    "timing_method": step.timing_method,
                }
            )
        assert distinct_normal is not None

        # 2. distinct_color wood<->metal prompt swap
        distinct_swapped = runner(
            fixture=fx_distinct,
            wood_prompt=fx_distinct.metal_prompt,
            metal_prompt=fx_distinct.wood_prompt,
            region_mask_weights=None,
            config=config,
            stage_label=f"{method_name}_distinct_swapped",
        )
        track_peak = max(track_peak, distinct_swapped.peak_gpu_memory_bytes)

        # 3. same_color normal + wood<->metal prompt swap
        same_normal = runner(
            fixture=fx_same,
            wood_prompt=fx_same.wood_prompt,
            metal_prompt=fx_same.metal_prompt,
            region_mask_weights=None,
            config=config,
            stage_label=f"{method_name}_same_color_normal",
        )
        track_peak = max(track_peak, same_normal.peak_gpu_memory_bytes)

        same_swapped = runner(
            fixture=fx_same,
            wood_prompt=fx_same.metal_prompt,
            metal_prompt=fx_same.wood_prompt,
            region_mask_weights=None,
            config=config,
            stage_label=f"{method_name}_same_color_swapped",
        )
        track_peak = max(track_peak, same_swapped.peak_gpu_memory_bytes)

        # 4. lasso_metal_only outside-region invariance check
        lasso_out = runner(
            fixture=fx_distinct,
            wood_prompt=fx_distinct.wood_prompt,
            metal_prompt=fx_distinct.metal_prompt,
            region_mask_weights=fx_distinct.lasso_metal_only_mask,
            config=config,
            stage_label=f"{method_name}_lasso_metal_only",
        )
        track_peak = max(track_peak, lasso_out.peak_gpu_memory_bytes)

        # Save RGBA outputs (preserving exact straight alpha)
        prefix = "md_pixel" if method_name == "pixel_compositing" else "md_latent"
        paths = {
            "distinct_normal": run_dir / f"{prefix}_distinct_normal.png",
            "distinct_swapped": run_dir / f"{prefix}_distinct_swapped.png",
            "same_color_normal": run_dir / f"{prefix}_same_color_normal.png",
            "same_color_swapped": run_dir / f"{prefix}_same_color_swapped.png",
            "lasso_metal_only": run_dir / f"{prefix}_lasso_metal_only.png",
        }
        write_png_file(paths["distinct_normal"], fx_distinct.width, fx_distinct.height, distinct_normal.rgba.pixels, color_type=6)
        write_png_file(paths["distinct_swapped"], fx_distinct.width, fx_distinct.height, distinct_swapped.rgba.pixels, color_type=6)
        write_png_file(paths["same_color_normal"], fx_same.width, fx_same.height, same_normal.rgba.pixels, color_type=6)
        write_png_file(paths["same_color_swapped"], fx_same.width, fx_same.height, same_swapped.rgba.pixels, color_type=6)
        write_png_file(paths["lasso_metal_only"], fx_distinct.width, fx_distinct.height, lasso_out.rgba.pixels, color_type=6)

        distinct_eval = evaluate_wood_metal_outputs(
            fx_distinct,
            out_normal=distinct_normal.rgba,
            out_swapped=distinct_swapped.rgba,
            out_lasso=lasso_out.rgba,
        )
        same_eval = evaluate_wood_metal_outputs(
            fx_same,
            out_normal=same_normal.rgba,
            out_swapped=same_swapped.rgba,
            out_lasso=None,
        )

        gpu_times = [it["gpu_ms"] for it in iterations]
        wall_times = [it["wall_ms"] for it in iterations]
        method_peak = max(
            max(it["peak_gpu_memory_bytes"] for it in iterations),
            distinct_swapped.peak_gpu_memory_bytes,
            same_normal.peak_gpu_memory_bytes,
            same_swapped.peak_gpu_memory_bytes,
            lasso_out.peak_gpu_memory_bytes,
        )

        method_results[method_name] = {
            "status": "ok",
            "execution_details": distinct_normal.extra,
            "first_inference": first_rec,
            "iterations": iterations,
            "stats": {
                "count": len(iterations),
                "individual_gpu_ms": gpu_times,
                "median_gpu_ms": round(compute_percentile(gpu_times, 50.0), 3),
                "p95_gpu_ms": round(compute_percentile(gpu_times, 95.0), 3),
                "individual_wall_ms": wall_times,
                "median_wall_ms": round(compute_percentile(wall_times, 50.0), 3),
                "p95_wall_ms": round(compute_percentile(wall_times, 95.0), 3),
                "peak_gpu_memory_bytes": method_peak,
                "peak_gpu_memory_mib": bytes_to_mib(method_peak),
            },
            "distinct_color_evaluation": distinct_eval,
            "same_color_evaluation": same_eval,
            "invariants": {
                "outside_lasso_changed_pixels": distinct_eval["outside_lasso_changed_pixels"],
                "alpha_mismatched_pixels": (
                    distinct_eval["alpha_mismatched_pixels"] + same_eval["alpha_mismatched_pixels"]
                ),
                "transparent_bg_changed_pixels": (
                    distinct_eval["transparent_bg_changed_pixels"]
                    + same_eval["transparent_bg_changed_pixels"]
                ),
                "all_invariants_passed": (
                    distinct_eval["outside_lasso_changed_pixels"] == 0
                    and distinct_eval["alpha_mismatched_pixels"] == 0
                    and same_eval["alpha_mismatched_pixels"] == 0
                    and distinct_eval["transparent_bg_changed_pixels"] == 0
                    and same_eval["transparent_bg_changed_pixels"] == 0
                ),
            },
            "outputs": {k: str(v) for k, v in paths.items()},
            "output_sha256": {k: sha256_file(v) for k, v in paths.items()},
        }
        previews[method_name] = {
            "distinct_normal": distinct_normal.rgb_preview,
            "distinct_swapped": distinct_swapped.rgb_preview,
            "same_color_normal": same_normal.rgb_preview,
            "same_color_swapped": same_swapped.rgb_preview,
            "lasso_metal_only": lasso_out.rgb_preview,
        }

    # Build multi-row contact sheet with zoomed seam crops for direct visual inspection
    w, h = fx_distinct.width, fx_distinct.height
    seam_patch_sz = max(32, min(256, w // 2))
    px_dist_seam, sc_w, sc_h = crop_seam_patch_rgb(
        previews["pixel_compositing"]["distinct_normal"],
        w,
        h,
        seam_x=fx_distinct.seam_x,
        center_y=h // 2,
        patch_size=seam_patch_sz,
    )
    lt_dist_seam, _, _ = crop_seam_patch_rgb(
        previews["latent_multidiffusion"]["distinct_normal"],
        w,
        h,
        seam_x=fx_distinct.seam_x,
        center_y=h // 2,
        patch_size=seam_patch_sz,
    )
    px_same_seam, _, _ = crop_seam_patch_rgb(
        previews["pixel_compositing"]["same_color_normal"],
        w,
        h,
        seam_x=fx_same.seam_x,
        center_y=h // 2,
        patch_size=seam_patch_sz,
    )
    lt_same_seam, _, _ = crop_seam_patch_rgb(
        previews["latent_multidiffusion"]["same_color_normal"],
        w,
        h,
        seam_x=fx_same.seam_x,
        center_y=h // 2,
        patch_size=seam_patch_sz,
    )
    contact_rows: list[list[tuple[str, bytes | None, int, int]]] = [
        [
            ("IN DISTINCT", in_distinct_rgb, w, h),
            ("PIXEL NORMAL", previews["pixel_compositing"]["distinct_normal"], w, h),
            ("PIXEL SWAP", previews["pixel_compositing"]["distinct_swapped"], w, h),
            ("LATENT NORMAL", previews["latent_multidiffusion"]["distinct_normal"], w, h),
            ("LATENT SWAP", previews["latent_multidiffusion"]["distinct_swapped"], w, h),
            ("SEAM DIST LAT", lt_dist_seam, sc_w, sc_h),
        ],
        [
            ("IN SAME COLOR", in_same_rgb, w, h),
            ("PIXEL SAME", previews["pixel_compositing"]["same_color_normal"], w, h),
            ("PIXEL SAME SWAP", previews["pixel_compositing"]["same_color_swapped"], w, h),
            ("LATENT SAME", previews["latent_multidiffusion"]["same_color_normal"], w, h),
            ("LATENT SAME SWAP", previews["latent_multidiffusion"]["same_color_swapped"], w, h),
            ("SEAM SAME LAT", lt_same_seam, sc_w, sc_h),
        ],
        [
            ("SEAM DIST PX", px_dist_seam, sc_w, sc_h),
            ("SEAM DIST LAT", lt_dist_seam, sc_w, sc_h),
            ("SEAM SAME PX", px_same_seam, sc_w, sc_h),
            ("SEAM SAME LAT", lt_same_seam, sc_w, sc_h),
            ("PIXEL LASSO", previews["pixel_compositing"]["lasso_metal_only"], w, h),
            ("LATENT LASSO", previews["latent_multidiffusion"]["lasso_metal_only"], w, h),
        ],
    ]
    sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(contact_rows, tile_size=256)
    sheet_path = run_dir / "contact_sheet_multidiffusion.png"
    write_png_file(sheet_path, sheet_w, sheet_h, sheet_rgb, color_type=2)

    px_med = method_results["pixel_compositing"]["stats"]["median_gpu_ms"]
    lt_med = method_results["latent_multidiffusion"]["stats"]["median_gpu_ms"]
    speedup = round(px_med / lt_med, 4) if lt_med > 1e-6 else 0.0

    track_record = {
        "status": "ok",
        "fixture": {
            "width": w,
            "height": h,
            "seam_x": fx_distinct.seam_x,
            "seam_y_range": list(fx_distinct.seam_y_range),
            "input_distinct_path": str(in_distinct_path),
            "input_same_color_path": str(in_same_path),
            "global_prompt": fx_distinct.global_prompt,
            "negative_prompt": fx_distinct.negative_prompt,
            "wood_prompt": fx_distinct.wood_prompt,
            "metal_prompt": fx_distinct.metal_prompt,
        },
        "parameters": {
            "seed": config.seed,
            "strength": config.strength,
            "num_inference_steps": config.num_inference_steps,
            "effective_steps": int(config.num_inference_steps * config.strength),
            "guidance_scale": config.guidance_scale,
            "scheduler": config.scheduler,
            "pixel_feather_radius": config.pixel_feather_radius,
            "latent_feather_px": config.latent_feather_px,
            "repeats": config.repeats,
        },
        "methods": method_results,
        "comparison": {
            "latent_vs_pixel_gpu_speedup": speedup,
            "pixel_median_gpu_ms": px_med,
            "latent_median_gpu_ms": lt_med,
            "all_invariants_passed": (
                method_results["pixel_compositing"]["invariants"]["all_invariants_passed"]
                and method_results["latent_multidiffusion"]["invariants"]["all_invariants_passed"]
            ),
        },
        "contact_sheet_png": str(sheet_path),
    }
    return track_record, track_peak


def _run_finish_quality_track(
    config: QualityBenchmarkConfig,
    backend: QualityBenchmarkBackend,
    run_dir: Path,
) -> tuple[dict[str, Any], int, int, int, int | None]:
    """Execute Issue #49 Track `finish-quality`: schedulers, InstantStyle modes, optional ControlNet."""
    sketch_img: ExpRgbaImage = load_input_image(config.input_path)
    orig_w, orig_h = sketch_img.width, sketch_img.height
    if orig_w < 64 or orig_h < 64 or orig_w > 2048 or orig_h > 2048:
        raise DimensionError(
            f"Sketch dimensions {orig_w}x{orig_h} out of allowed [64, 2048].",
            stage="finish_quality_validate_sketch",
        )
    ref_img: ExpRgbaImage = load_input_image(config.reference_image_path)
    ref_w, ref_h = ref_img.width, ref_img.height
    if ref_w < 64 or ref_h < 64 or ref_w > 2048 or ref_h > 2048:
        raise DimensionError(
            f"Reference dimensions {ref_w}x{ref_h} out of allowed [64, 2048].",
            stage="finish_quality_validate_reference",
        )

    sketch_rgb = exp_composite_rgba_over_rgb(sketch_img, config.background_rgb)
    padded_sketch, infer_w, infer_h, (pad_w, pad_h) = pad_rgb_to_multiple(
        sketch_rgb, orig_w, orig_h, multiple=8
    )
    ref_rgb = exp_composite_rgba_over_rgb(ref_img, config.background_rgb)

    in_sketch_path = run_dir / "fq_input_sketch.png"
    in_ref_path = run_dir / "fq_reference_style.png"
    write_png_file(in_sketch_path, orig_w, orig_h, sketch_rgb, color_type=2)
    write_png_file(in_ref_path, ref_w, ref_h, ref_rgb, color_type=2)

    contour_orig: bytes | None = None
    contour_padded: bytes | None = None
    contour_path: Path | None = None
    contour_sha256: str | None = None
    if config.with_controlnet_sweep:
        contour_orig = extract_edge_contour(sketch_rgb, orig_w, orig_h)
        contour_padded, _, _, _ = pad_rgb_to_multiple(contour_orig, orig_w, orig_h, multiple=8)
        contour_path = run_dir / "fq_shared_contour.png"
        write_png_file(contour_path, orig_w, orig_h, contour_orig, color_type=2)
        contour_sha256 = sha256_file(contour_path)

    conditions = build_finish_quality_conditions(
        with_controlnet_sweep=config.with_controlnet_sweep,
        controlnet_scales=config.controlnet_scales,
    )

    results: list[dict[str, Any]] = []
    preview_map: dict[str, bytes | None] = {}
    track_peak = 0
    failed_count = 0
    oom_count = 0
    first_err_exit: int | None = None

    try:
        for cond in conditions:
            try:
                first_rec: dict[str, Any] | None = None
                if config.warmup:
                    t_w0 = time.perf_counter()
                    w_out = backend.run_finish_condition(
                        condition=cond,
                        sketch_rgb=padded_sketch,
                        width=infer_w,
                        height=infer_h,
                        reference_rgb=ref_rgb,
                        ref_width=ref_w,
                        ref_height=ref_h,
                        contour_rgb=contour_padded,
                        config=config,
                        stage_label=f"fq_{cond.name}_warmup",
                    )
                    track_peak = max(track_peak, w_out.peak_gpu_memory_bytes)
                    first_rec = {
                        "gpu_ms": w_out.gpu_ms,
                        "wall_ms": w_out.wall_ms,
                        "total_ms": round((time.perf_counter() - t_w0) * 1000.0, 3),
                        "peak_gpu_memory_bytes": w_out.peak_gpu_memory_bytes,
                        "peak_gpu_memory_mib": bytes_to_mib(w_out.peak_gpu_memory_bytes),
                    }

                iterations: list[dict[str, Any]] = []
                out_path = run_dir / f"fq_{cond.name}.png"
                last_cropped: bytes | None = None
                last_adapter_cfg: dict[str, Any] = {}

                for rep in range(1, config.repeats + 1):
                    t_i0 = time.perf_counter()
                    step = backend.run_finish_condition(
                        condition=cond,
                        sketch_rgb=padded_sketch,
                        width=infer_w,
                        height=infer_h,
                        reference_rgb=ref_rgb,
                        ref_width=ref_w,
                        ref_height=ref_h,
                        contour_rgb=contour_padded,
                        config=config,
                        stage_label=f"fq_{cond.name}_rep_{rep}",
                    )
                    cropped = crop_rgb(step.rgb_bytes, step.width, step.height, orig_w, orig_h)
                    write_png_file(out_path, orig_w, orig_h, cropped, color_type=2)
                    total_ms = round((time.perf_counter() - t_i0) * 1000.0, 3)
                    track_peak = max(track_peak, step.peak_gpu_memory_bytes)
                    last_cropped = cropped
                    last_adapter_cfg = step.adapter_config
                    iterations.append(
                        {
                            "repeat_index": rep,
                            "gpu_ms": step.gpu_ms,
                            "wall_ms": step.wall_ms,
                            "total_ms": total_ms,
                            "peak_gpu_memory_bytes": step.peak_gpu_memory_bytes,
                            "peak_gpu_memory_mib": bytes_to_mib(step.peak_gpu_memory_bytes),
                            "peak_gpu_memory_reserved_bytes": step.peak_gpu_memory_reserved_bytes,
                            "timing_method": step.timing_method,
                        }
                    )

                assert last_cropped is not None
                verified = read_png_file(out_path)
                if (verified.width, verified.height) != (orig_w, orig_h):
                    raise DimensionError(
                        f"Output PNG for '{cond.name}' has {verified.width}x{verified.height} != {orig_w}x{orig_h}.",
                        stage=f"fq_{cond.name}_verify",
                    )

                gpu_times = [it["gpu_ms"] for it in iterations]
                total_times = [it["total_ms"] for it in iterations]
                cond_peak = max(it["peak_gpu_memory_bytes"] for it in iterations)
                proxy = compute_pixel_proxy_metrics(
                    sketch_rgb, ref_rgb, ref_w, ref_h, last_cropped, orig_w, orig_h
                )
                preview_map[cond.name] = last_cropped

                results.append(
                    {
                        "condition": cond.name,
                        "group": cond.group,
                        "status": "ok",
                        "scheduler": cond.scheduler,
                        "num_inference_steps": cond.steps,
                        "effective_steps": int(cond.steps * config.strength),
                        "instantstyle_mode": cond.instantstyle_mode,
                        "controlnet_scale": cond.controlnet_scale,
                        "adapter_config": last_adapter_cfg,
                        "output_path": str(out_path),
                        "output_sha256": sha256_file(out_path),
                        "output_resolution": {"width": verified.width, "height": verified.height},
                        "first_inference": first_rec,
                        "iterations": iterations,
                        "stats": {
                            "count": len(iterations),
                            "individual_gpu_ms": gpu_times,
                            "median_gpu_ms": round(compute_percentile(gpu_times, 50.0), 3),
                            "p95_gpu_ms": round(compute_percentile(gpu_times, 95.0), 3),
                            "individual_total_ms": total_times,
                            "median_total_ms": round(compute_percentile(total_times, 50.0), 3),
                            "p95_total_ms": round(compute_percentile(total_times, 95.0), 3),
                            "peak_gpu_memory_bytes": cond_peak,
                            "peak_gpu_memory_mib": bytes_to_mib(cond_peak),
                        },
                        "pixel_proxy_metrics": proxy,
                        "error": None,
                    }
                )
            except BaselineError as exc:
                failed_count += 1
                if isinstance(exc, CudaOomError):
                    oom_count += 1
                if first_err_exit is None:
                    first_err_exit = exc.exit_code
                preview_map[cond.name] = None
                results.append(
                    {
                        "condition": cond.name,
                        "group": cond.group,
                        "status": "failed",
                        "scheduler": cond.scheduler,
                        "num_inference_steps": cond.steps,
                        "effective_steps": int(cond.steps * config.strength),
                        "instantstyle_mode": cond.instantstyle_mode,
                        "controlnet_scale": cond.controlnet_scale,
                        "adapter_config": _describe_finish_adapter_config(cond, config),
                        "output_path": None,
                        "output_sha256": None,
                        "output_resolution": None,
                        "first_inference": None,
                        "iterations": [],
                        "stats": {"count": 0},
                        "pixel_proxy_metrics": None,
                        "error": exc.to_dict(),
                    }
                )
    finally:
        backend.cleanup_finish_adapters()

    # Build multi-row contact sheet grouped by (a) schedulers and (b) InstantStyle + (c) ControlNet
    row_sched: list[tuple[str, bytes | None, int, int]] = [("INPUT SKETCH", sketch_rgb, orig_w, orig_h)]
    row_style: list[tuple[str, bytes | None, int, int]] = [("REF STYLE", ref_rgb, ref_w, ref_h)]
    row_cn: list[tuple[str, bytes | None, int, int]] = []

    for cond in conditions:
        tile = (cond.label, preview_map.get(cond.name), orig_w, orig_h)
        if cond.group == "scheduler":
            row_sched.append(tile)
        elif cond.group == "instantstyle":
            row_style.append(tile)
        else:
            row_cn.append(tile)

    contact_rows: list[list[tuple[str, bytes | None, int, int]]] = [row_sched, row_style]
    if config.with_controlnet_sweep and row_cn:
        cn_row: list[tuple[str, bytes | None, int, int]] = [
            ("SHARED CONTOUR", contour_orig, orig_w, orig_h),
            ("CN OFF (IS ONLY)", preview_map.get("instantstyle_style_only"), orig_w, orig_h),
            *row_cn,
        ]
        contact_rows.append(cn_row)

    sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(contact_rows, tile_size=256)
    sheet_path = run_dir / "contact_sheet_finish_quality.png"
    write_png_file(sheet_path, sheet_w, sheet_h, sheet_rgb, color_type=2)

    completed_ok = sum(1 for r in results if r["status"] == "ok")
    track_status = (
        "ok" if failed_count == 0 else ("partial_failure" if completed_ok > 0 else "failed")
    )
    track_record = {
        "status": track_status,
        "input": {
            "sketch_path": str(config.input_path),
            "sketch_sha256": sha256_file(config.input_path),
            "sketch_copy_path": str(in_sketch_path),
            "width": orig_w,
            "height": orig_h,
            "inference_resolution": {"width": infer_w, "height": infer_h},
            "padding_applied": {"right": pad_w, "bottom": pad_h},
            "reference_image_path": str(config.reference_image_path),
            "reference_sha256": sha256_file(config.reference_image_path),
            "reference_copy_path": str(in_ref_path),
            "reference_width": ref_w,
            "reference_height": ref_h,
            "shared_contour_path": str(contour_path) if contour_path else None,
            "shared_contour_sha256": contour_sha256,
        },
        "parameters": {
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt,
            "seed": config.seed,
            "strength": config.strength,
            "guidance_scale": config.guidance_scale,
            "repeats": config.repeats,
            "instantstyle_scale": config.instantstyle_scale,
            "instantstyle_layout_scale": config.instantstyle_layout_scale,
            "instantstyle_content_prompt": config.instantstyle_content_prompt,
            "instantstyle_content_weight": config.instantstyle_content_weight,
            "with_controlnet_sweep": config.with_controlnet_sweep,
            "controlnet_id": config.controlnet_id if config.with_controlnet_sweep else None,
            "controlnet_scales": list(config.controlnet_scales) if config.with_controlnet_sweep else [],
        },
        "results": results,
        "completed_conditions": completed_ok,
        "failed_count": failed_count,
        "oom_count": oom_count,
        "contact_sheet_png": str(sheet_path),
    }
    return track_record, track_peak, failed_count, oom_count, first_err_exit


def _build_run_id(config: QualityBenchmarkConfig) -> str:
    if config.run_id:
        return config.run_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_hash = hashlib.sha256(
        f"{config.track}|{config.seed}|{config.strength}|{config.dtype}|{config.with_controlnet_sweep}".encode(
            "utf-8"
        )
    ).hexdigest()[:8]
    return f"quality-{config.track}-{stamp}-{short_hash}"


def _build_reproduce_command(config: QualityBenchmarkConfig) -> str:
    cmd = [
        "python3",
        "experiments/benchmark_quality_multidiffusion.py",
        "--track",
        config.track,
        "--output-dir",
        str(config.output_dir),
        "--dtype",
        config.dtype,
        "--seed",
        str(config.seed),
        "--strength",
        f"{config.strength:g}",
        "--guidance-scale",
        f"{config.guidance_scale:g}",
        "--num-inference-steps",
        str(config.num_inference_steps),
        "--scheduler",
        config.scheduler,
        "--repeats",
        str(config.repeats),
        "--multidiffusion-size",
        str(config.multidiffusion_size),
        "--pixel-feather-radius",
        str(config.pixel_feather_radius),
        "--latent-feather-px",
        str(config.latent_feather_px),
    ]
    if config.with_controlnet_sweep:
        cmd.append("--with-controlnet-sweep")
        cmd.extend(["--controlnet-scales", *(f"{s:g}" for s in config.controlnet_scales)])
    if config.local_files_only:
        cmd.append("--local-files-only")
    if config.backend == "dry-run":
        cmd.append("--dry-run")
    else:
        cmd.extend(["--backend", "diffusers", "--device", config.device])
    if not config.warmup:
        cmd.append("--no-warmup")
    return shlex.join(cmd)


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Quality & MultiDiffusion Benchmark Summary (`{manifest['run_id']}`)",
        "",
    ]
    if manifest["execution_mode"] == "dry_run":
        lines.extend(
            [
                "> **WARNING (DRY-RUN)**: Simulated CPU stub output. "
                "NOT real SDXL / MultiDiffusion / InstantStyle inference on NVIDIA A100/H100.",
                "",
            ]
        )

    gpu = manifest.get("gpu") or {}
    base = manifest.get("base_model_load") or {}
    lines.extend(
        [
            f"- **Status**: `{manifest['status']}`",
            f"- **Track**: `{manifest['track']}`",
            f"- **Execution Mode**: `{manifest['execution_mode']}` (real_gpu_verified=`{manifest['real_gpu_verified']}`)",
            f"- **GPU**: `{gpu.get('device_name')}` (driver={gpu.get('driver_version')}, CUDA={gpu.get('cuda_version')})",
            f"- **Model**: `{manifest['model']['model_id']}` (dtype=`{manifest['model']['dtype']}`, variant=`{manifest['model']['variant']}`)",
            f"- **Base Load**: `{base.get('wall_ms')}` ms (peak VRAM `{bytes_to_mib(int(base.get('gpu_memory_peak_bytes', 0)))}` MiB)",
            "",
        ]
    )

    md = manifest["tracks"].get("multidiffusion")
    if md is not None:
        lines.extend(
            [
                "## Track 1: Latent MultiDiffusion vs Pixel Compositing (Issue #48)",
                "",
                f"- **Fixture**: `{md['fixture']['width']}x{md['fixture']['height']}`, seam_x=`{md['fixture']['seam_x']}`",
                f"- **Contact Sheet**: `{Path(md['contact_sheet_png']).name}`",
                f"- **Latent vs Pixel GPU Speedup**: `{md['comparison']['latent_vs_pixel_gpu_speedup']:.3f}x`",
                "",
                "| Method | Warm Median GPU (ms) | Warm p95 GPU (ms) | Peak VRAM (MiB) | Distinct Wood/Metal Swap L1 | Same-Color Wood/Metal Swap L1 | Same-Color Seam L1 / Ratio | Outside-Lasso / Alpha Err |",
                "| --- | ---: | ---: | ---: | --- | --- | --- | --- |",
            ]
        )
        for mname in ("pixel_compositing", "latent_multidiffusion"):
            mrec = md["methods"][mname]
            st = mrec["stats"]
            de = mrec["distinct_color_evaluation"]
            se = mrec["same_color_evaluation"]
            sd = se["seam_discontinuity_normal"]
            inv = mrec["invariants"]
            lines.append(
                f"| `{mname}` | {st['median_gpu_ms']:.3f} | {st['p95_gpu_ms']:.3f} | "
                f"{st['peak_gpu_memory_mib']:.2f} | "
                f"{de['wood_interior_mean_l1_rgb_diff']:.1f} / {de['metal_interior_mean_l1_rgb_diff']:.1f} | "
                f"{se['wood_interior_mean_l1_rgb_diff']:.1f} / {se['metal_interior_mean_l1_rgb_diff']:.1f} | "
                f"{sd['cross_seam_mean_l1_rgb']:.1f} ({sd['seam_discontinuity_ratio']:.2f}x) | "
                f"{inv['outside_lasso_changed_pixels']} / {inv['alpha_mismatched_pixels']} |"
            )
        lines.append("")

    fq = manifest["tracks"].get("finish_quality")
    if fq is not None:
        lines.extend(
            [
                "## Track 2: Finish Quality Comparison (Issue #49)",
                "",
                f"- **Contact Sheet**: `{Path(fq['contact_sheet_png']).name}`",
                f"- **Locked Controls**: seed=`{fq['parameters']['seed']}`, strength=`{fq['parameters']['strength']}`, guidance=`{fq['parameters']['guidance_scale']}`, repeats=`{fq['parameters']['repeats']}`",
                "",
                "| Condition | Group | Scheduler | Steps | Status | Median GPU (ms) | p95 GPU (ms) | Peak VRAM (MiB) | Edge IoU (proxy) | Palette Cos (proxy) |",
                "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for item in fq["results"]:
            if item["status"] == "ok":
                st = item["stats"]
                px = item["pixel_proxy_metrics"]
                lines.append(
                    f"| `{item['condition']}` | {item['group']} | `{item['scheduler']}` | "
                    f"{item['num_inference_steps']} | ok | {st['median_gpu_ms']:.3f} | "
                    f"{st['p95_gpu_ms']:.3f} | {st['peak_gpu_memory_mib']:.2f} | "
                    f"{px['edge_iou_vs_sketch']:.3f} | {px['palette_cosine_vs_reference']:.3f} |"
                )
            else:
                err = item["error"]
                lines.append(
                    f"| `{item['condition']}` | {item['group']} | `{item['scheduler']}` | "
                    f"{item['num_inference_steps']} | failed (`{err['error_code']}`) | — | — | — | — | — |"
                )
        lines.append("")

    lines.extend(
        [
            "## Reproduce Command",
            "",
            "```sh",
            manifest["reproduce_command"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_quality_benchmark(
    config: QualityBenchmarkConfig,
    *,
    backend: QualityBenchmarkBackend | None = None,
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
        "track": config.track,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "execution_mode": "dry_run" if resolved_backend == "dry-run" else "gpu_diffusers",
        "real_gpu_verified": False,
        "disclaimer": None,
        "reproduce_command": _build_reproduce_command(config),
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
        "base_model_load": None,
        "tracks": {},
        "artifacts": {},
        "overall": {
            "total_wall_ms": 0.0,
            "failed_count": 0,
            "oom_count": 0,
            "overall_peak_gpu_memory_bytes": 0,
            "overall_peak_gpu_memory_mib": 0.0,
        },
        "error": None,
    }

    overall_peak = 0
    failed_count = 0
    oom_count = 0
    first_err_exit: int | None = None

    try:
        manifest["warnings"] = validate_benchmark_config(config)
        run_dir.mkdir(parents=True, exist_ok=True)

        active_backend: QualityBenchmarkBackend
        if backend is not None:
            active_backend = backend
        elif resolved_backend == "dry-run":
            active_backend = DryRunQualityBenchmarkBackend()
        else:
            active_backend = DiffusersQualityBenchmarkBackend()

        base_info = active_backend.load_base(config)
        manifest["execution_mode"] = base_info.execution_mode
        manifest["real_gpu_verified"] = base_info.real_gpu_verified
        manifest["disclaimer"] = base_info.disclaimer
        manifest["gpu"] = base_info.gpu
        manifest["base_model_load"] = base_info.base_model_load
        manifest["model"].update(
            {
                "resolved_revision": base_info.resolved_model_revision,
                "pipeline_class": base_info.pipeline_class,
                "tf32_enabled": base_info.tf32_enabled,
            }
        )
        overall_peak = max(
            overall_peak, int(base_info.base_model_load.get("gpu_memory_peak_bytes", 0))
        )

        artifacts: dict[str, str] = {}

        if config.track in ("multidiffusion", "all"):
            md_rec, md_peak = _run_multidiffusion_track(config, active_backend, run_dir)
            manifest["tracks"]["multidiffusion"] = md_rec
            artifacts["contact_sheet_multidiffusion_png"] = md_rec["contact_sheet_png"]
            overall_peak = max(overall_peak, md_peak)

        if config.track in ("finish-quality", "all"):
            fq_rec, fq_peak, fq_fail, fq_oom, fq_err_code = _run_finish_quality_track(
                config, active_backend, run_dir
            )
            manifest["tracks"]["finish_quality"] = fq_rec
            artifacts["contact_sheet_finish_quality_png"] = fq_rec["contact_sheet_png"]
            overall_peak = max(overall_peak, fq_peak)
            failed_count += fq_fail
            oom_count += fq_oom
            if first_err_exit is None and fq_err_code is not None:
                first_err_exit = fq_err_code

        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        if failed_count == 0:
            manifest["status"] = "ok"
            exit_code = EXIT_OK
        else:
            manifest["status"] = "partial_failure"
            exit_code = first_err_exit or EXIT_RUNTIME_ERROR

        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
            "failed_count": failed_count,
            "oom_count": oom_count,
            "overall_peak_gpu_memory_bytes": overall_peak,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak),
        }

        summary_path = run_dir / "summary.md"
        summary_path.write_text(_render_summary_markdown(manifest), encoding="utf-8")
        artifacts["summary_md"] = str(summary_path)

        manifest_path = run_dir / "manifest.json"
        artifacts["manifest_json"] = str(manifest_path)
        manifest["artifacts"] = artifacts
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return exit_code, manifest, manifest_path

    except BaselineError as exc:
        failed_count += 1
        if isinstance(exc, CudaOomError):
            oom_count += 1
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = exc.to_dict()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
            "failed_count": failed_count,
            "oom_count": oom_count,
            "overall_peak_gpu_memory_bytes": overall_peak,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak),
        }
        manifest_path: Path | None = None
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = run_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        except OSError:
            manifest_path = None
        return exc.exit_code, manifest, manifest_path


def _parse_rgb(raw: str) -> tuple[int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValidationError(f"Invalid --background-rgb '{raw}'.", stage="parse_args")
    try:
        vals = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValidationError(f"Non-integer --background-rgb '{raw}'.", stage="parse_args") from exc
    if any(not (0 <= v <= 255) for v in vals):
        raise ValidationError(f"Out-of-range --background-rgb '{raw}'.", stage="parse_args")
    return vals  # type: ignore[return-value]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark runner for AssetInk Issues #48 (Latent-Space MultiDiffusion) "
            "and #49 (Finish Quality Improvement: schedulers, InstantStyle, ControlNet)."
        )
    )
    parser.add_argument(
        "--track",
        choices=VALID_TRACKS,
        default="all",
        help="Benchmark track to run: multidiffusion (#48), finish-quality (#49), or all.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("experiments/runs/quality-multidiffusion"),
        help="Root output directory for benchmark artifacts.",
    )
    parser.add_argument("--run-id", default=None, help="Explicit run ID subdirectory name.")
    parser.add_argument("--flat-output", action="store_true", help="Write directly to --output-dir.")
    parser.add_argument("--backend", choices=("auto", "diffusers", "dry-run"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-dependency CPU stub.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--vae-id", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--strength", type=float, default=0.55)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--scheduler", choices=VALID_SCHEDULERS, default="euler")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--background-rgb", default="255,255,255")
    # Track 1 (MultiDiffusion) options
    parser.add_argument("--multidiffusion-size", type=int, default=1024)
    parser.add_argument("--pixel-feather-radius", type=int, default=1)
    parser.add_argument("--latent-feather-px", type=int, default=1)
    # Track 2 (Finish Quality) options
    parser.add_argument("--input", type=Path, default=DEFAULT_SKETCH_PATH)
    parser.add_argument("--reference-image", type=Path, default=DEFAULT_REFERENCE_OUTPUT)
    parser.add_argument("--prompt", default=DEFAULT_STYLE_PROMPT)
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--ip-adapter-repo", default=DEFAULT_IP_ADAPTER_REPO)
    parser.add_argument("--ip-adapter-subfolder", default=DEFAULT_IP_ADAPTER_SUBFOLDER)
    parser.add_argument("--ip-adapter-weight", default=DEFAULT_IP_ADAPTER_WEIGHT)
    parser.add_argument("--ip-adapter-revision", default=None)
    parser.add_argument("--instantstyle-scale", type=float, default=0.8)
    parser.add_argument("--instantstyle-layout-scale", type=float, default=0.4)
    parser.add_argument("--instantstyle-content-prompt", default=DEFAULT_REFERENCE_CONTENT_PROMPT)
    parser.add_argument("--instantstyle-content-weight", type=float, default=0.5)
    parser.add_argument(
        "--with-controlnet-sweep",
        action="store_true",
        help="Include Track 2c ControlNet scale sweep (cn_0p25 vs cn_0p50) with InstantStyle style_only.",
    )
    parser.add_argument("--controlnet-id", default=DEFAULT_CONTROLNET_ID)
    parser.add_argument("--controlnet-revision", default=None)
    parser.add_argument("--controlnet-scales", nargs="+", type=float, default=[0.25, 0.50])
    parser.add_argument("--json-summary", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> QualityBenchmarkConfig:
    backend = "dry-run" if args.dry_run else args.backend
    if backend == "auto":
        backend = "diffusers"
    variant = None if (args.variant is None or str(args.variant).lower() in ("", "none")) else args.variant
    return QualityBenchmarkConfig(
        track=args.track,
        output_dir=args.output_dir,
        run_id=args.run_id,
        flat_output=args.flat_output,
        backend=backend,
        device=args.device,
        dtype=args.dtype,
        model_id=args.model_id,
        model_revision=args.model_revision,
        variant=variant,
        vae_id=args.vae_id,
        local_files_only=args.local_files_only,
        seed=args.seed,
        strength=args.strength,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        scheduler=args.scheduler,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        background_rgb=_parse_rgb(args.background_rgb),
        multidiffusion_size=args.multidiffusion_size,
        pixel_feather_radius=args.pixel_feather_radius,
        latent_feather_px=args.latent_feather_px,
        input_path=args.input,
        reference_image_path=args.reference_image,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        ip_adapter_repo=args.ip_adapter_repo,
        ip_adapter_subfolder=args.ip_adapter_subfolder,
        ip_adapter_weight=args.ip_adapter_weight,
        ip_adapter_revision=args.ip_adapter_revision,
        instantstyle_scale=args.instantstyle_scale,
        instantstyle_layout_scale=args.instantstyle_layout_scale,
        instantstyle_content_prompt=args.instantstyle_content_prompt,
        instantstyle_content_weight=args.instantstyle_content_weight,
        with_controlnet_sweep=args.with_controlnet_sweep,
        controlnet_id=args.controlnet_id,
        controlnet_revision=args.controlnet_revision,
        controlnet_scales=tuple(args.controlnet_scales),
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

    exit_code, manifest, manifest_path = run_quality_benchmark(config)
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
            f"[{mode_tag}] Completed track '{manifest['track']}'. "
            f"Artifacts: {manifest['artifacts']}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
