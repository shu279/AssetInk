#!/usr/bin/env python3
"""Reproducible reference-image style comparison runner for AssetInk Issue #7.

Compares SDXL img2img stylization on the exact same baseline sketch, seed,
resolution, and strength across:
  1. text_only    : SDXL img2img with style described in text prompt only
  2. ip_adapter   : SDXL img2img + IP-Adapter (uniform scale across UNet blocks)
  3. instantstyle : SDXL img2img + InstantStyle (style-only UNet block routing,
                    optionally combined with layout block or CLIP content subtraction)

Optionally runs a separate `--with-controlnet` comparison track passing the exact
same deterministic contour map to all three conditions (per Issue #7).

Produces:
  - Per-condition output PNGs preserving exact input dimensions
  - Side-by-side `contact_sheet.png` (pure-Python stdlib, zero external deps)
  - Offline `comparison.html` + `summary.md` + `manifest.json` + `evaluation_rubric.json`
    (with adoption decision record + `#8` handoff template for both reference-image and
    text-only fallback paths)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import shlex
import sys
import time
from typing import Any, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.generate_test_assets import (
    DEFAULT_NEGATIVE_PROMPT,
    DEFAULT_OUTPUT as DEFAULT_SKETCH_PATH,
    DEFAULT_REFERENCE_CONTENT_PROMPT,
    DEFAULT_REFERENCE_OUTPUT,
    DEFAULT_SEED,
    DEFAULT_STYLE_PROMPT,
)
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
    InvalidImageError,
    VALID_ALPHA_MODES,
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

ALL_CONDITIONS = ("text_only", "ip_adapter", "instantstyle")
VALID_INSTANTSTYLE_MODES = (
    "style_only",
    "style_and_layout",
    "style_blocks_plus_content_sub",
)

DEFAULT_IP_ADAPTER_REPO = "h94/IP-Adapter"
DEFAULT_IP_ADAPTER_SUBFOLDER = "sdxl_models"
DEFAULT_IP_ADAPTER_WEIGHT = "ip-adapter_sdxl.bin"
DEFAULT_CONTROLNET_ID = "diffusers/controlnet-canny-sdxl-1.0"

# Minimal 5x7 uppercase bitmap font for dependency-free contact sheet headers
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
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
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
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


@dataclass(frozen=True)
class StyleComparisonConfig:
    input_path: Path = DEFAULT_SKETCH_PATH
    reference_image_path: Path = DEFAULT_REFERENCE_OUTPUT
    output_dir: Path = Path("experiments/runs/issue7-style")
    run_id: str | None = None
    flat_output: bool = False
    conditions: tuple[str, ...] = ALL_CONDITIONS
    prompt: str = DEFAULT_STYLE_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    strength: float = 0.55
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
    # IP-Adapter & InstantStyle configuration
    ip_adapter_repo: str = DEFAULT_IP_ADAPTER_REPO
    ip_adapter_subfolder: str = DEFAULT_IP_ADAPTER_SUBFOLDER
    ip_adapter_weight: str = DEFAULT_IP_ADAPTER_WEIGHT
    ip_adapter_revision: str | None = None
    ip_adapter_scale: float = 0.6
    instantstyle_mode: str = "style_only"
    instantstyle_scale: float = 0.8
    instantstyle_layout_scale: float = 0.4
    instantstyle_content_prompt: str = DEFAULT_REFERENCE_CONTENT_PROMPT
    instantstyle_content_weight: float = 0.5
    # Optional separate ControlNet comparison track
    with_controlnet: bool = False
    controlnet_id: str = DEFAULT_CONTROLNET_ID
    controlnet_revision: str | None = None
    controlnet_scale: float = 0.5
    contour_image_path: Path | None = None
    # Timing, image & failure options
    repeats: int = 1
    warmup: bool = True
    alpha_mode: str = "opaque"
    background_rgb: tuple[int, int, int] = (255, 255, 255)
    min_dimension: int = 64
    max_dimension: int = 2048
    strict_multiple_of_8: bool = False
    fail_fast: bool = False
    simulate_failure_condition: str | None = None
    simulate_failure_kind: str = "oom"  # "oom" | "runtime"
    json_summary: bool = False


@dataclass(frozen=True)
class BaseLoadResult:
    execution_mode: str
    real_gpu_verified: bool
    disclaimer: str | None
    pipeline_class: str
    resolved_model_revision: str | None
    resolved_controlnet_revision: str | None
    tf32_enabled: bool
    gpu: dict[str, Any]
    base_model_load: dict[str, Any]


@dataclass(frozen=True)
class ConditionPrepResult:
    adapter_load_ms: float
    adapter_memory_allocated_bytes: int
    adapter_config: dict[str, Any]


@dataclass(frozen=True)
class StyleStepResult:
    rgb_bytes: bytes
    width: int
    height: int
    gpu_inference_ms: float
    inference_wall_ms: float
    peak_gpu_memory_bytes: int
    peak_gpu_memory_reserved_bytes: int
    timing_method: str


class StyleComparisonBackend(Protocol):
    def load_base(self, config: StyleComparisonConfig) -> BaseLoadResult: ...

    def prepare_condition(
        self, condition: str, config: StyleComparisonConfig
    ) -> ConditionPrepResult: ...

    def infer(
        self,
        *,
        condition: str,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes,
        ref_width: int,
        ref_height: int,
        contour_rgb: bytes | None,
        config: StyleComparisonConfig,
        stage_label: str,
    ) -> StyleStepResult: ...


def build_instantstyle_scale_spec(config: StyleComparisonConfig) -> dict[str, Any]:
    """Construct the official Diffusers SDXL InstantStyle UNet block-scale dictionary."""
    if config.instantstyle_mode == "style_and_layout":
        return {
            "down": {"block_2": [0.0, config.instantstyle_layout_scale]},
            "up": {"block_0": [0.0, config.instantstyle_scale, 0.0]},
        }
    # Both `style_only` and `style_blocks_plus_content_sub` inject into SDXL style block up.0.1 only
    return {"up": {"block_0": [0.0, config.instantstyle_scale, 0.0]}}


def extract_edge_contour(
    rgb: bytes,
    width: int,
    height: int,
    *,
    edge_threshold: int = 85,
) -> bytes:
    """Deterministic pure-Python Sobel contour extractor producing an RGB edge map (0 or 255).

    Used to create a shared contour map passed identically to all three conditions
    in the `--with-controlnet` comparison track.
    """
    n = width * height
    gray = bytearray(n)
    # Integer Rec.601 luminance approximation
    for i in range(n):
        s = i * 3
        gray[i] = (77 * rgb[s] + 150 * rgb[s + 1] + 29 * rgb[s + 2]) >> 8

    out = bytearray(n * 3)
    thresh = edge_threshold
    for y in range(1, height - 1):
        r0 = (y - 1) * width
        r1 = y * width
        r2 = (y + 1) * width
        row_out = r1 * 3
        for x in range(1, width - 1):
            p00 = gray[r0 + x - 1]
            p01 = gray[r0 + x]
            p02 = gray[r0 + x + 1]
            p10 = gray[r1 + x - 1]
            p12 = gray[r1 + x + 1]
            p20 = gray[r2 + x - 1]
            p21 = gray[r2 + x]
            p22 = gray[r2 + x + 1]
            gx = -p00 + p02 - (p10 << 1) + (p12 << 1) - p20 + p22
            gy = -p00 - (p01 << 1) - p02 + p20 + (p21 << 1) + p22
            mag = (gx if gx >= 0 else -gx) + (gy if gy >= 0 else -gy)
            if mag >= thresh:
                d = row_out + x * 3
                val = 255 if mag >= thresh * 2 else min(255, mag)
                out[d] = val
                out[d + 1] = val
                out[d + 2] = val
    return bytes(out)


def resize_rgb_nearest(rgb: bytes, src_w: int, src_h: int, dst_w: int, dst_h: int) -> bytes:
    """Fast deterministic nearest-neighbor RGB resize (used for contact sheet preview tiles)."""
    if src_w == dst_w and src_h == dst_h:
        return rgb
    out = bytearray(dst_w * dst_h * 3)
    x_map = [min(src_w - 1, (x * src_w) // dst_w) * 3 for x in range(dst_w)]
    for y in range(dst_h):
        sy = min(src_h - 1, (y * src_h) // dst_h)
        src_row = sy * src_w * 3
        dst_row = y * dst_w * 3
        for x, sx3 in enumerate(x_map):
            s = src_row + sx3
            d = dst_row + x * 3
            out[d] = rgb[s]
            out[d + 1] = rgb[s + 1]
            out[d + 2] = rgb[s + 2]
    return bytes(out)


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


def build_contact_sheet_rgb(
    tiles: list[tuple[str, bytes | None, int, int]],
    *,
    tile_size: int = 256,
    header_h: int = 30,
    gap: int = 8,
) -> tuple[bytes, int, int]:
    """Assemble labeled side-by-side RGB contact sheet from `(label, rgb_or_none, w, h)` tiles."""
    count = max(1, len(tiles))
    sheet_w = count * tile_size + (count + 1) * gap
    sheet_h = tile_size + header_h + 2 * gap
    buf = bytearray(sheet_w * sheet_h * 3)
    # Dark neutral slate backdrop
    for i in range(0, len(buf), 3):
        buf[i] = 28
        buf[i + 1] = 31
        buf[i + 2] = 38

    for idx, (label, rgb, w, h) in enumerate(tiles):
        tx = gap + idx * (tile_size + gap)
        ty = gap
        # Header background
        is_failed = rgb is None
        hdr_col = (145, 42, 42) if is_failed else (46, 54, 68)
        for y in range(ty, ty + header_h):
            row_start = (y * sheet_w + tx) * 3
            for x in range(tile_size):
                p = row_start + x * 3
                buf[p] = hdr_col[0]
                buf[p + 1] = hdr_col[1]
                buf[p + 2] = hdr_col[2]
        _draw_bitmap_text(buf, sheet_w, sheet_h, tx + 8, ty + 8, label[:18], (240, 244, 248), scale=2)

        img_y = ty + header_h
        if rgb is None:
            # Red-tinted failure placeholder tile
            for y in range(img_y, img_y + tile_size):
                row_start = (y * sheet_w + tx) * 3
                for x in range(tile_size):
                    p = row_start + x * 3
                    buf[p] = 72
                    buf[p + 1] = 30
                    buf[p + 2] = 34
            _draw_bitmap_text(
                buf, sheet_w, sheet_h, tx + 48, img_y + tile_size // 2 - 7, "FAILED", (255, 196, 196), scale=2
            )
        else:
            thumb = resize_rgb_nearest(rgb, w, h, tile_size, tile_size)
            stride = tile_size * 3
            for y in range(tile_size):
                dst_start = ((img_y + y) * sheet_w + tx) * 3
                src_start = y * stride
                buf[dst_start : dst_start + stride] = thumb[src_start : src_start + stride]

    return bytes(buf), sheet_w, sheet_h


def compute_pixel_proxy_metrics(
    sketch_rgb: bytes,
    ref_rgb: bytes,
    ref_w: int,
    ref_h: int,
    out_rgb: bytes,
    width: int,
    height: int,
) -> dict[str, float]:
    """Compute fast deterministic pixel-level diagnostics on 128x128 thumbnails.

    NOTE: Automated proxies only assist sanity checking and NEVER replace human
    visual judgment of contour preservation, texture quality, and subject leakage.
    """
    sample = 128
    sk = resize_rgb_nearest(sketch_rgb, width, height, sample, sample)
    out = resize_rgb_nearest(out_rgb, width, height, sample, sample)
    ref = resize_rgb_nearest(ref_rgb, ref_w, ref_h, sample, sample)

    # 1. Mean normalized RGB L1 difference from input sketch
    total_abs = sum(abs(a - b) for a, b in zip(sk, out))
    l1_diff = total_abs / (len(sk) * 255.0)

    # 2. Edge IoU vs sketch contour
    sk_edges = extract_edge_contour(sk, sample, sample, edge_threshold=70)
    out_edges = extract_edge_contour(out, sample, sample, edge_threshold=70)
    inter = 0
    union = 0
    for i in range(0, len(sk_edges), 3):
        a = sk_edges[i] > 0
        b = out_edges[i] > 0
        if a and b:
            inter += 1
            union += 1
        elif a or b:
            union += 1
    edge_iou = (inter / union) if union > 0 else 1.0

    # 3. 8-bin-per-channel color histogram cosine similarity vs reference style image
    def _color_hist(buf: bytes) -> list[float]:
        bins = [0.0] * 24
        for i in range(0, len(buf), 3):
            bins[buf[i] >> 5] += 1.0
            bins[8 + (buf[i + 1] >> 5)] += 1.0
            bins[16 + (buf[i + 2] >> 5)] += 1.0
        return bins

    h_ref = _color_hist(ref)
    h_out = _color_hist(out)
    dot = sum(a * b for a, b in zip(h_ref, h_out))
    norm_ref = math.sqrt(sum(a * a for a in h_ref))
    norm_out = math.sqrt(sum(b * b for b in h_out))
    palette_cos = (dot / (norm_ref * norm_out)) if (norm_ref > 0 and norm_out > 0) else 0.0

    return {
        "edge_iou_vs_sketch": round(edge_iou, 4),
        "l1_diff_vs_sketch": round(l1_diff, 4),
        "palette_cosine_vs_reference": round(palette_cos, 4),
    }


def validate_style_config(config: StyleComparisonConfig) -> list[str]:
    if not config.prompt.strip():
        raise ValidationError("--prompt must be non-empty.", stage="validate_config")
    if not config.conditions:
        raise ValidationError("At least one condition must be specified.", stage="validate_config")
    for cond in config.conditions:
        if cond not in ALL_CONDITIONS:
            raise ValidationError(
                f"Unknown condition '{cond}'. Choices: {', '.join(ALL_CONDITIONS)}.",
                stage="validate_config",
            )
    if len(set(config.conditions)) != len(config.conditions):
        raise ValidationError("Duplicate entries in --conditions.", stage="validate_config")
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError(
            f"--strength must be in (0.0, 1.0], got {config.strength}.",
            stage="validate_config",
        )
    if config.num_inference_steps < 1 or int(config.num_inference_steps * config.strength) < 1:
        raise ValidationError(
            (
                f"Effective steps int({config.num_inference_steps} * {config.strength}) < 1. "
                "Increase --num-inference-steps or --strength."
            ),
            stage="validate_config",
        )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if config.scheduler not in VALID_SCHEDULERS:
        raise ValidationError(f"Unsupported scheduler '{config.scheduler}'.", stage="validate_config")
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(f"Unsupported dtype '{config.dtype}'.", stage="validate_config")
    if config.alpha_mode not in VALID_ALPHA_MODES:
        raise ValidationError(f"Unsupported alpha mode '{config.alpha_mode}'.", stage="validate_config")
    if config.instantstyle_mode not in VALID_INSTANTSTYLE_MODES:
        raise ValidationError(
            f"Unsupported --instantstyle-mode '{config.instantstyle_mode}'. "
            f"Choices: {', '.join(VALID_INSTANTSTYLE_MODES)}.",
            stage="validate_config",
        )
    for name, val in (
        ("--ip-adapter-scale", config.ip_adapter_scale),
        ("--instantstyle-scale", config.instantstyle_scale),
        ("--instantstyle-layout-scale", config.instantstyle_layout_scale),
        ("--controlnet-scale", config.controlnet_scale),
    ):
        if not (0.0 <= val <= 2.0):
            raise ValidationError(f"{name} must be in [0.0, 2.0], got {val}.", stage="validate_config")
    if config.backend != "dry-run" and config.simulate_failure_condition is not None:
        raise ValidationError(
            "--simulate-failure-condition is only allowed in --dry-run mode.",
            stage="validate_config",
        )
    if config.simulate_failure_condition is not None and config.simulate_failure_condition not in ALL_CONDITIONS:
        raise ValidationError(
            f"Invalid --simulate-failure-condition '{config.simulate_failure_condition}'.",
            stage="validate_config",
        )

    warnings: list[str] = []
    if config.guidance_scale <= 1.0 and config.negative_prompt.strip():
        warnings.append(
            "guidance_scale <= 1.0 disables CFG; negative_prompt will not take effect in standard SDXL."
        )
    return warnings


def _validate_image_dimensions(
    image: RgbaImage, *, label: str, min_dim: int, max_dim: int, strict_mult8: bool
) -> tuple[int, int]:
    w, h = image.width, image.height
    if w < min_dim or h < min_dim:
        raise DimensionError(
            f"{label} dimensions {w}x{h} are smaller than minimum {min_dim}x{min_dim}.",
            stage=f"validate_{label}_dimensions",
        )
    if w > max_dim or h > max_dim:
        raise DimensionError(
            f"{label} dimensions {w}x{h} exceed maximum {max_dim}x{max_dim}.",
            stage=f"validate_{label}_dimensions",
        )
    if strict_mult8 and (w % 8 != 0 or h % 8 != 0):
        raise DimensionError(
            f"{label} dimensions {w}x{h} are not multiples of 8 (--strict-multiple-of-8).",
            stage=f"validate_{label}_dimensions",
        )
    return w, h


class DryRunStyleComparisonBackend:
    """Zero-dependency CPU stub backend verifying multi-condition pipeline & reporting."""

    def load_base(self, config: StyleComparisonConfig) -> BaseLoadResult:
        t0 = time.perf_counter()
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        pipe_cls = (
            "DryRunSDXLControlNetStyleStubPipeline"
            if config.with_controlnet
            else "DryRunSDXLStyleStubPipeline"
        )
        return BaseLoadResult(
            execution_mode="dry_run",
            real_gpu_verified=False,
            disclaimer=(
                "Simulated CPU dry-run output; NOT real SDXL / IP-Adapter / InstantStyle inference "
                "on NVIDIA A100/H100. Adoption decision MUST wait for real A100/H100 visual evaluation."
            ),
            pipeline_class=pipe_cls,
            resolved_model_revision=config.model_revision or "dry-run-stub",
            resolved_controlnet_revision=(
                (config.controlnet_revision or "dry-run-controlnet-stub")
                if config.with_controlnet
                else None
            ),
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

    def prepare_condition(
        self, condition: str, config: StyleComparisonConfig
    ) -> ConditionPrepResult:
        t0 = time.perf_counter()
        adapter_cfg: dict[str, Any]
        if condition == "text_only":
            adapter_cfg = {"enabled": False, "method": "text_only"}
        elif condition == "ip_adapter":
            adapter_cfg = {
                "enabled": True,
                "method": "ip_adapter",
                "repo": config.ip_adapter_repo,
                "subfolder": config.ip_adapter_subfolder,
                "weight_name": config.ip_adapter_weight,
                "revision": config.ip_adapter_revision or "dry-run-stub",
                "scale": config.ip_adapter_scale,
            }
        else:
            adapter_cfg = {
                "enabled": True,
                "method": "instantstyle",
                "instantstyle_mode": config.instantstyle_mode,
                "repo": config.ip_adapter_repo,
                "subfolder": config.ip_adapter_subfolder,
                "weight_name": config.ip_adapter_weight,
                "revision": config.ip_adapter_revision or "dry-run-stub",
                "scale": config.instantstyle_scale,
                "scale_spec": build_instantstyle_scale_spec(config),
                "content_subtraction_enabled": config.instantstyle_mode == "style_blocks_plus_content_sub",
                "content_prompt": (
                    config.instantstyle_content_prompt
                    if config.instantstyle_mode == "style_blocks_plus_content_sub"
                    else None
                ),
                "content_weight": (
                    config.instantstyle_content_weight
                    if config.instantstyle_mode == "style_blocks_plus_content_sub"
                    else None
                ),
            }
        return ConditionPrepResult(
            adapter_load_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            adapter_memory_allocated_bytes=0,
            adapter_config=adapter_cfg,
        )

    def infer(
        self,
        *,
        condition: str,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes,
        ref_width: int,
        ref_height: int,
        contour_rgb: bytes | None,
        config: StyleComparisonConfig,
        stage_label: str,
    ) -> StyleStepResult:
        if config.simulate_failure_condition == condition:
            if config.simulate_failure_kind == "oom":
                raise CudaOomError(
                    f"Simulated CUDA out of memory in condition '{condition}' ({stage_label}).",
                    stage=stage_label,
                    details={"condition": condition, "simulated": True, "resolution": f"{width}x{height}"},
                    remediation="Reduce resolution, verify --dtype bf16, or switch from A100 40GB to H100 80GB.",
                )
            raise InferenceRuntimeError(
                f"Simulated runtime failure in condition '{condition}' ({stage_label}).",
                stage=stage_label,
                details={"condition": condition, "simulated": True},
                remediation="Inspect adapter weight/encoder compatibility and retry.",
            )

        t0 = time.perf_counter()
        # Compute mean RGB of reference image for deterministic color transfer LUT
        step = max(3, (len(reference_rgb) // 4096) * 3)
        ref_sums = [0, 0, 0]
        samples = 0
        for i in range(0, len(reference_rgb), step):
            ref_sums[0] += reference_rgb[i]
            ref_sums[1] += reference_rgb[i + 1]
            ref_sums[2] += reference_rgb[i + 2]
            samples += 1
        ref_mean = [s / max(1, samples) for s in ref_sums]

        sig = hashlib.sha256(
            f"{condition}|{config.seed}|{config.prompt}|{config.strength:.4f}|"
            f"{config.ip_adapter_scale:.3f}|{config.instantstyle_scale:.3f}|"
            f"{config.with_controlnet}|{config.controlnet_scale:.3f}".encode("utf-8")
        ).digest()

        # Build fast C-level LUT per channel tailored to condition
        strength = config.strength
        if condition == "text_only":
            tint_mix = 0.14 * strength
            contrast = 1.0 + 0.25 * strength
            levels = 24
        elif condition == "ip_adapter":
            tint_mix = min(0.65, 0.35 * config.ip_adapter_scale + 0.15 * strength)
            contrast = 1.0 + 0.35 * strength
            levels = 16
        else:  # instantstyle
            tint_mix = min(0.55, 0.28 * config.instantstyle_scale + 0.12 * strength)
            contrast = 1.0 + 0.30 * strength
            levels = 18

        step_size = 255.0 / float(levels - 1)
        luts: list[bytes] = []
        for c in range(3):
            table = bytearray(256)
            jitter = ((sig[c] / 255.0) - 0.5) * 14.0
            target_bias = (ref_mean[c] - 127.5) * tint_mix
            for v in range(256):
                stylized = (v - 127.5) * contrast + 127.5 + target_bias + jitter
                stylized = round(stylized / step_size) * step_size
                val = v * (1.0 - strength) + stylized * strength
                table[v] = 0 if val < 0 else (255 if val > 255 else int(round(val)))
            luts.append(bytes(table))

        out = bytearray(len(sketch_rgb))
        out[0::3] = sketch_rgb[0::3].translate(luts[0])
        out[1::3] = sketch_rgb[1::3].translate(luts[1])
        out[2::3] = sketch_rgb[2::3].translate(luts[2])

        # For ip_adapter dry-run stub only: blend faint resized reference image to simulate
        # spatial leakage contrast vs instantstyle (which keeps sketch layout clean).
        if condition == "ip_adapter" and config.ip_adapter_scale > 0.0:
            ref_resized = resize_rgb_nearest(reference_rgb, ref_width, ref_height, width, height)
            leak = min(0.24, 0.22 * config.ip_adapter_scale)
            keep = 1.0 - leak
            # Fast integer approximation on sampled stride
            for i in range(0, len(out), 3):
                out[i] = int(out[i] * keep + ref_resized[i] * leak)
                out[i + 1] = int(out[i + 1] * keep + ref_resized[i + 1] * leak)
                out[i + 2] = int(out[i + 2] * keep + ref_resized[i + 2] * leak)

        # If ControlNet contour track is active, reinforce shared contour pixels deterministically
        if config.with_controlnet and contour_rgb is not None and config.controlnet_scale > 0.0:
            darken = max(0.35, 1.0 - 0.55 * config.controlnet_scale)
            for i in range(0, len(out), 3):
                if contour_rgb[i] >= 120:
                    out[i] = int(out[i] * darken)
                    out[i + 1] = int(out[i + 1] * darken)
                    out[i + 2] = int(out[i + 2] * darken)

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return StyleStepResult(
            rgb_bytes=bytes(out),
            width=width,
            height=height,
            gpu_inference_ms=wall_ms,
            inference_wall_ms=wall_ms,
            peak_gpu_memory_bytes=0,
            peak_gpu_memory_reserved_bytes=0,
            timing_method="perf_counter_dry_run",
        )


class DiffusersStyleComparisonBackend:
    """Real Diffusers SDXL + IP-Adapter + InstantStyle (+ optional ControlNet) backend for A100/H100."""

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
        self._ip_adapter_loaded: bool = False
        self._active_gpu_name: str | None = None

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
                    "or use --dry-run on CPU."
                ),
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

    def _build_scheduler(self, diffusers_mod: Any, pipe: Any, scheduler_name: str) -> Any:
        cfg = pipe.scheduler.config
        mapping = {
            "euler": lambda: diffusers_mod.EulerDiscreteScheduler.from_config(cfg),
            "euler_a": lambda: diffusers_mod.EulerAncestralDiscreteScheduler.from_config(cfg),
            "dpmpp_2m": lambda: diffusers_mod.DPMSolverMultistepScheduler.from_config(cfg),
            "dpmpp_2m_karras": lambda: diffusers_mod.DPMSolverMultistepScheduler.from_config(
                cfg, use_karras_sigmas=True
            ),
            "ddim": lambda: diffusers_mod.DDIMScheduler.from_config(cfg),
            "lcm": lambda: diffusers_mod.LCMScheduler.from_config(cfg),
        }
        return mapping[scheduler_name]()

    def load_base(self, config: StyleComparisonConfig) -> BaseLoadResult:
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
                    remediation="Run on an NVIDIA A100/H100 VM (experiments/gpu_plan.md) or pass --dry-run.",
                )
            device_name = str(torch_mod.cuda.get_device_name(0))
            matched = check_allowed_gpu_name(device_name)
            self._active_gpu_name = device_name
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

        if config.device == "cuda":
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

        t0 = time.perf_counter()
        resolved_cn_rev: str | None = None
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

            if config.with_controlnet:
                cn_kwargs: dict[str, Any] = {
                    "torch_dtype": torch_dtype,
                    "local_files_only": config.local_files_only,
                }
                if config.controlnet_revision:
                    cn_kwargs["revision"] = config.controlnet_revision
                controlnet = diffusers_mod.ControlNetModel.from_pretrained(
                    config.controlnet_id, **cn_kwargs
                )
                resolved_cn_rev = getattr(controlnet, "_commit_hash", None) or config.controlnet_revision
                load_kwargs["controlnet"] = controlnet
                pipe = diffusers_mod.StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
                    config.model_id, **load_kwargs
                )
            else:
                pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained(
                    config.model_id, **load_kwargs
                )

            pipe.scheduler = self._build_scheduler(diffusers_mod, pipe, config.scheduler)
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
                    f"CUDA out of memory loading base pipeline '{config.model_id}': {exc}",
                    stage="base_model_load",
                    details={"model_id": config.model_id, "with_controlnet": config.with_controlnet},
                    remediation="Ensure --dtype bf16 and verify no competing GPU processes with nvidia-smi.",
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Failed to load base SDXL pipeline '{config.model_id}': {exc}",
                stage="base_model_load",
            ) from exc

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._pipe = pipe
        self._ip_adapter_loaded = False

        if config.device == "cuda":
            alloc = int(torch_mod.cuda.memory_allocated(0))
            peak = int(torch_mod.cuda.max_memory_allocated(0))
            res_peak = int(torch_mod.cuda.max_memory_reserved(0))
        else:
            alloc = peak = res_peak = 0

        resolved_rev = getattr(pipe, "_commit_hash", None) or config.model_revision
        return BaseLoadResult(
            execution_mode="gpu_diffusers",
            real_gpu_verified=real_gpu_verified,
            disclaimer=disclaimer,
            pipeline_class=type(pipe).__name__,
            resolved_model_revision=str(resolved_rev) if resolved_rev else None,
            resolved_controlnet_revision=str(resolved_cn_rev) if resolved_cn_rev else None,
            tf32_enabled=tf32_enabled,
            gpu=gpu_info,
            base_model_load={
                "wall_ms": wall_ms,
                "gpu_memory_allocated_bytes": alloc,
                "gpu_memory_peak_bytes": peak,
                "gpu_memory_reserved_peak_bytes": res_peak,
            },
        )

    def prepare_condition(
        self, condition: str, config: StyleComparisonConfig
    ) -> ConditionPrepResult:
        assert self._pipe is not None and self._torch is not None
        torch_mod = self._torch
        pipe = self._pipe

        # Ensure GPU model remains identical across all conditions
        if self._device == "cuda" and self._active_gpu_name is not None:
            current_gpu = str(torch_mod.cuda.get_device_name(0))
            if current_gpu != self._active_gpu_name:
                raise EnvironmentPolicyError(
                    f"GPU changed mid-comparison from '{self._active_gpu_name}' to '{current_gpu}'.",
                    stage=f"prepare_{condition}",
                )

        t0 = time.perf_counter()
        try:
            if condition == "text_only":
                if self._ip_adapter_loaded and hasattr(pipe, "unload_ip_adapter"):
                    pipe.unload_ip_adapter()
                    self._ip_adapter_loaded = False
                    if self._device == "cuda":
                        torch_mod.cuda.empty_cache()
                adapter_cfg: dict[str, Any] = {"enabled": False, "method": "text_only"}
            else:
                if not self._ip_adapter_loaded:
                    ip_kwargs: dict[str, Any] = {
                        "subfolder": config.ip_adapter_subfolder,
                        "weight_name": config.ip_adapter_weight,
                        "local_files_only": config.local_files_only,
                    }
                    if config.ip_adapter_revision:
                        ip_kwargs["revision"] = config.ip_adapter_revision
                    pipe.load_ip_adapter(config.ip_adapter_repo, **ip_kwargs)
                    pipe = pipe.to(device=self._device, dtype=self._torch_dtype)
                    self._pipe = pipe
                    self._ip_adapter_loaded = True

                if condition == "ip_adapter":
                    pipe.set_ip_adapter_scale(config.ip_adapter_scale)
                    adapter_cfg = {
                        "enabled": True,
                        "method": "ip_adapter",
                        "repo": config.ip_adapter_repo,
                        "subfolder": config.ip_adapter_subfolder,
                        "weight_name": config.ip_adapter_weight,
                        "revision": config.ip_adapter_revision,
                        "scale": config.ip_adapter_scale,
                    }
                else:  # instantstyle
                    scale_spec = build_instantstyle_scale_spec(config)
                    pipe.set_ip_adapter_scale(scale_spec)
                    adapter_cfg = {
                        "enabled": True,
                        "method": "instantstyle",
                        "instantstyle_mode": config.instantstyle_mode,
                        "repo": config.ip_adapter_repo,
                        "subfolder": config.ip_adapter_subfolder,
                        "weight_name": config.ip_adapter_weight,
                        "revision": config.ip_adapter_revision,
                        "scale": config.instantstyle_scale,
                        "scale_spec": scale_spec,
                        "content_subtraction_enabled": (
                            config.instantstyle_mode == "style_blocks_plus_content_sub"
                        ),
                        "content_prompt": (
                            config.instantstyle_content_prompt
                            if config.instantstyle_mode == "style_blocks_plus_content_sub"
                            else None
                        ),
                        "content_weight": (
                            config.instantstyle_content_weight
                            if config.instantstyle_mode == "style_blocks_plus_content_sub"
                            else None
                        ),
                    }
            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA out of memory preparing condition '{condition}': {exc}",
                    stage=f"prepare_{condition}",
                    details={"condition": condition},
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Failed to configure condition '{condition}': {exc}",
                stage=f"prepare_{condition}",
                details={"condition": condition},
            ) from exc

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        alloc = int(torch_mod.cuda.memory_allocated(0)) if self._device == "cuda" else 0
        return ConditionPrepResult(
            adapter_load_ms=wall_ms,
            adapter_memory_allocated_bytes=alloc,
            adapter_config=adapter_cfg,
        )

    def _build_content_subtracted_embeds(
        self, ref_pil: Any, config: StyleComparisonConfig
    ) -> list[Any]:
        """Compute InstantStyle image embeds minus CLIP text_encoder_2 content embedding."""
        pipe = self._pipe
        torch_mod = self._torch
        assert pipe is not None and torch_mod is not None
        if not hasattr(pipe, "prepare_ip_adapter_image_embeds"):
            raise InferenceRuntimeError(
                "Current Diffusers pipeline does not expose prepare_ip_adapter_image_embeds for content subtraction.",
                stage="instantstyle_content_subtraction",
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
        content_vec = text_out.text_embeds  # shape [1, 1280] for SDXL ViT-bigG
        img_embed = embeds[0]
        if img_embed.shape[-1] != content_vec.shape[-1]:
            raise InferenceRuntimeError(
                (
                    f"Content subtraction dimension mismatch: IP-Adapter image embed dim "
                    f"{img_embed.shape[-1]} != text_encoder_2 dim {content_vec.shape[-1]}. "
                    "Use standard ip-adapter_sdxl.bin (ViT-bigG) or switch to --instantstyle-mode style_only."
                ),
                stage="instantstyle_content_subtraction",
            )
        adjusted = img_embed.clone()
        # In Diffusers CFG layout, positive conditioning is the second half (or index -1)
        sub_vec = content_vec.to(dtype=adjusted.dtype).unsqueeze(1) * config.instantstyle_content_weight
        if do_cfg and adjusted.shape[0] >= 2:
            adjusted[adjusted.shape[0] // 2 :] = adjusted[adjusted.shape[0] // 2 :] - sub_vec
        else:
            adjusted = adjusted - sub_vec
        return [adjusted]

    def infer(
        self,
        *,
        condition: str,
        sketch_rgb: bytes,
        width: int,
        height: int,
        reference_rgb: bytes,
        ref_width: int,
        ref_height: int,
        contour_rgb: bytes | None,
        config: StyleComparisonConfig,
        stage_label: str,
    ) -> StyleStepResult:
        assert self._pipe is not None and self._torch is not None and self._pil_image is not None
        torch_mod = self._torch
        pil_sketch = self._pil_image.frombytes("RGB", (width, height), sketch_rgb)
        pil_ref = self._pil_image.frombytes("RGB", (ref_width, ref_height), reference_rgb)
        generator = torch_mod.Generator(device=self._device).manual_seed(config.seed)

        call_kwargs: dict[str, Any] = {
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt,
            "image": pil_sketch,
            "strength": config.strength,
            "num_inference_steps": config.num_inference_steps,
            "guidance_scale": config.guidance_scale,
            "generator": generator,
        }
        if config.with_controlnet:
            assert contour_rgb is not None
            call_kwargs["control_image"] = self._pil_image.frombytes("RGB", (width, height), contour_rgb)
            call_kwargs["controlnet_conditioning_scale"] = config.controlnet_scale

        try:
            if condition == "ip_adapter":
                call_kwargs["ip_adapter_image"] = pil_ref
            elif condition == "instantstyle":
                if config.instantstyle_mode == "style_blocks_plus_content_sub":
                    with torch_mod.inference_mode():
                        call_kwargs["ip_adapter_image_embeds"] = self._build_content_subtracted_embeds(
                            pil_ref, config
                        )
                else:
                    call_kwargs["ip_adapter_image"] = pil_ref

            if self._device == "cuda":
                torch_mod.cuda.synchronize(0)
                torch_mod.cuda.reset_peak_memory_stats(0)
                start_event = torch_mod.cuda.Event(enable_timing=True)
                end_event = torch_mod.cuda.Event(enable_timing=True)
                wall_start = time.perf_counter()
                start_event.record()
                with torch_mod.inference_mode():
                    result = self._pipe(**call_kwargs)
                end_event.record()
                torch_mod.cuda.synchronize(0)
                wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 3)
                gpu_ms = round(float(start_event.elapsed_time(end_event)), 3)
                peak_alloc = int(torch_mod.cuda.max_memory_allocated(0))
                peak_res = int(torch_mod.cuda.max_memory_reserved(0))
                timing_method = "cuda_event"
            else:
                wall_start = time.perf_counter()
                with torch_mod.inference_mode():
                    result = self._pipe(**call_kwargs)
                wall_ms = round((time.perf_counter() - wall_start) * 1000.0, 3)
                gpu_ms = wall_ms
                peak_alloc = peak_res = 0
                timing_method = "perf_counter_cpu"
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                if self._device == "cuda":
                    torch_mod.cuda.empty_cache()
                raise CudaOomError(
                    f"CUDA out of memory in condition '{condition}' ({stage_label}): {exc}",
                    stage=stage_label,
                    details={
                        "condition": condition,
                        "resolution": f"{width}x{height}",
                        "with_controlnet": config.with_controlnet,
                    },
                    remediation=(
                        "Use --dtype bf16, verify no other process uses GPU memory, reduce resolution, "
                        "or run on H100 80GB (a3-highgpu-1g)."
                    ),
                ) from exc
            if isinstance(exc, BaselineError):
                raise
            raise InferenceRuntimeError(
                f"Inference failed in condition '{condition}' ({stage_label}): {exc}",
                stage=stage_label,
                details={"condition": condition},
            ) from exc

        out_img = result.images[0].convert("RGB")
        out_w, out_h = out_img.size
        return StyleStepResult(
            rgb_bytes=out_img.tobytes(),
            width=out_w,
            height=out_h,
            gpu_inference_ms=gpu_ms,
            inference_wall_ms=wall_ms,
            peak_gpu_memory_bytes=peak_alloc,
            peak_gpu_memory_reserved_bytes=peak_res,
            timing_method=timing_method,
        )


def _build_run_id(config: StyleComparisonConfig) -> str:
    if config.run_id:
        return config.run_id
    track_slug = "controlnet" if config.with_controlnet else "img2img"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_hash = hashlib.sha256(
        f"{track_slug}|{config.input_path}|{config.reference_image_path}|{config.seed}|"
        f"{config.strength}|{config.conditions}".encode("utf-8")
    ).hexdigest()[:8]
    return f"style-{track_slug}-{stamp}-{short_hash}"


def _build_reproduce_command(config: StyleComparisonConfig) -> str:
    cmd = [
        "python3",
        "experiments/compare_reference_style.py",
        "--input",
        str(config.input_path),
        "--reference-image",
        str(config.reference_image_path),
        "--output-dir",
        str(config.output_dir),
        "--conditions",
        *config.conditions,
        "--prompt",
        config.prompt,
        "--negative-prompt",
        config.negative_prompt,
        "--strength",
        f"{config.strength:g}",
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
        "--ip-adapter-repo",
        config.ip_adapter_repo,
        "--ip-adapter-subfolder",
        config.ip_adapter_subfolder,
        "--ip-adapter-weight",
        config.ip_adapter_weight,
        "--ip-adapter-scale",
        f"{config.ip_adapter_scale:g}",
        "--instantstyle-mode",
        config.instantstyle_mode,
        "--instantstyle-scale",
        f"{config.instantstyle_scale:g}",
        "--alpha-mode",
        config.alpha_mode,
        "--repeats",
        str(config.repeats),
    ]
    if config.model_revision:
        cmd.extend(["--model-revision", config.model_revision])
    if config.variant is not None:
        cmd.extend(["--variant", config.variant])
    if config.ip_adapter_revision:
        cmd.extend(["--ip-adapter-revision", config.ip_adapter_revision])
    if config.instantstyle_mode == "style_and_layout":
        cmd.extend(["--instantstyle-layout-scale", f"{config.instantstyle_layout_scale:g}"])
    elif config.instantstyle_mode == "style_blocks_plus_content_sub":
        cmd.extend(
            [
                "--instantstyle-content-prompt",
                config.instantstyle_content_prompt,
                "--instantstyle-content-weight",
                f"{config.instantstyle_content_weight:g}",
            ]
        )
    if config.with_controlnet:
        cmd.extend(
            [
                "--with-controlnet",
                "--controlnet-id",
                config.controlnet_id,
                "--controlnet-scale",
                f"{config.controlnet_scale:g}",
            ]
        )
        if config.controlnet_revision:
            cmd.extend(["--controlnet-revision", config.controlnet_revision])
    if config.backend == "dry-run":
        cmd.append("--dry-run")
    else:
        cmd.extend(["--backend", "diffusers", "--device", config.device])
    if not config.warmup:
        cmd.append("--no-warmup")
    return shlex.join(cmd)


def _build_evaluation_rubric(manifest: dict[str, Any]) -> dict[str, Any]:
    """Build structured Issue #7 human evaluation rubric & Issue #8 handoff template."""
    per_condition: dict[str, Any] = {}
    for item in manifest["results"]:
        cond = item["condition"]
        per_condition[cond] = {
            "status": item["status"],
            "output_file": Path(item["output_path"]).name if item.get("output_path") else None,
            "human_visual_scores_1_to_5": {
                "contour_and_layout_preservation": None,
                "color_and_texture_transfer": None,
                "subject_leakage_suppression": None,
            },
            "subject_leakage_detected": None,
            "leakage_notes": "",
            "overall_notes": "",
        }

    failed_examples = [
        {
            "condition": item["condition"],
            "error_code": item["error"]["error_code"],
            "stage": item["error"]["stage"],
            "message": item["error"]["message"],
        }
        for item in manifest["results"]
        if item["status"] != "ok" and item.get("error")
    ]

    return {
        "schema_version": "1.0",
        "run_id": manifest["run_id"],
        "comparison_track": manifest["comparison_track"],
        "real_gpu_verified": manifest["real_gpu_verified"],
        "evaluation_criteria": {
            "contour_and_layout_preservation": "スケッチの輪郭と配置（木の柄と金属の飾りのシルエット・角度）がどれだけ残ったか（1: 崩壊 〜 5: 維持）",
            "color_and_texture_transfer": "参考画像の紙・布の質感と色調がどれだけ自然に移ったか（1: 未反映 〜 5: 自然に反映）",
            "subject_leakage_suppression": "参考画像の被写体（ティーカップ・受け皿・湯気・葉・太陽円）が混入していないか（1: 強く混入 〜 5: 混入なし）",
        },
        "condition_evaluations": per_condition,
        "failed_examples": failed_examples,
        "adoption_decision": {
            "status": (
                "pending_real_gpu_evaluation"
                if not manifest["real_gpu_verified"]
                else "ready_for_human_selection"
            ),
            "selected_method": None,  # "instantstyle" | "ip_adapter" | "text_only_fallback"
            "use_controlnet": manifest["comparison_track"] == "with_controlnet",
            "rationale": "",
            "fallback_rule": (
                "If neither IP-Adapter nor InstantStyle improves paper/fabric texture transfer without "
                "acceptable subject leakage on A100/H100, adopt text_only_fallback and pass text-only "
                "reproducible settings to Issue #8."
            ),
        },
        "issue_8_handoff_templates": {
            "reference_image_adopted": {
                "method": "instantstyle",
                "sketch_input": manifest["input"]["sketch_path"],
                "reference_image": manifest["input"]["reference_image_path"],
                "prompt": manifest["parameters"]["prompt"],
                "negative_prompt": manifest["parameters"]["negative_prompt"],
                "strength": manifest["parameters"]["strength"],
                "seed": manifest["parameters"]["seed"],
                "num_inference_steps": manifest["parameters"]["num_inference_steps"],
                "guidance_scale": manifest["parameters"]["guidance_scale"],
                "scheduler": manifest["parameters"]["scheduler"],
                "ip_adapter_repo": manifest["adapters"]["ip_adapter_repo"],
                "ip_adapter_subfolder": manifest["adapters"]["ip_adapter_subfolder"],
                "ip_adapter_weight": manifest["adapters"]["ip_adapter_weight"],
                "instantstyle_mode": manifest["adapters"]["instantstyle_mode"],
                "instantstyle_scale": manifest["adapters"]["instantstyle_scale"],
            },
            "text_only_fallback": {
                "method": "text_only",
                "sketch_input": manifest["input"]["sketch_path"],
                "reference_image": None,
                "prompt": manifest["parameters"]["prompt"],
                "negative_prompt": manifest["parameters"]["negative_prompt"],
                "strength": manifest["parameters"]["strength"],
                "seed": manifest["parameters"]["seed"],
                "num_inference_steps": manifest["parameters"]["num_inference_steps"],
                "guidance_scale": manifest["parameters"]["guidance_scale"],
                "scheduler": manifest["parameters"]["scheduler"],
            },
        },
    }


def _render_comparison_html(manifest: dict[str, Any], rubric: dict[str, Any]) -> str:
    esc = html.escape
    banner = ""
    if manifest["execution_mode"] == "dry_run":
        banner = (
            '<div class="banner-warn">'
            "<strong>DRY-RUN (CPU STUB)</strong>: Simulated output for pipeline &amp; report verification only. "
            "NOT real SDXL / IP-Adapter / InstantStyle output on NVIDIA A100/H100."
            "</div>"
        )

    cards: list[str] = [
        '<div class="card"><h3>Input Sketch</h3>'
        f'<img src="{esc(Path(manifest["input"]["sketch_copy_path"]).name)}" alt="Input Sketch"/>'
        f'<p>{manifest["input"]["width"]}x{manifest["input"]["height"]} (alpha={esc(manifest["input"]["alpha_mode"])})</p></div>',
        '<div class="card"><h3>Reference Style (Unrelated Subject)</h3>'
        f'<img src="{esc(Path(manifest["input"]["reference_copy_path"]).name)}" alt="Reference Style"/>'
        f'<p>{manifest["input"]["reference_width"]}x{manifest["input"]["reference_height"]}</p></div>',
    ]
    if manifest["input"].get("shared_contour_path"):
        cards.append(
            '<div class="card"><h3>Shared Contour (ControlNet)</h3>'
            f'<img src="{esc(Path(manifest["input"]["shared_contour_path"]).name)}" alt="Shared Contour"/>'
            f'<p>Passed identically to all conditions (scale={manifest["adapters"]["controlnet_scale"]})</p></div>'
        )

    table_rows: list[str] = []
    for item in manifest["results"]:
        cond = item["condition"]
        if item["status"] == "ok":
            fname = Path(item["output_path"]).name
            st = item["stats"]
            px = item["pixel_proxy_metrics"]
            cards.append(
                f'<div class="card"><h3>{esc(cond)}</h3>'
                f'<img src="{esc(fname)}" alt="{esc(cond)}"/>'
                f'<p>Warm median: {st["median_gpu_ms"]:.2f} ms | Peak VRAM: {st["peak_gpu_memory_mib"]:.1f} MiB</p>'
                f'<p class="muted">Proxy edge IoU={px["edge_iou_vs_sketch"]:.3f}, palette cos={px["palette_cosine_vs_reference"]:.3f}</p>'
                "</div>"
            )
            table_rows.append(
                f"<tr><td><code>{esc(cond)}</code></td><td>ok</td>"
                f"<td>{item['adapter_load_ms']:.2f}</td>"
                f"<td>{st['median_gpu_ms']:.2f}</td><td>{st['p95_gpu_ms']:.2f}</td>"
                f"<td>{st['peak_gpu_memory_mib']:.2f}</td>"
                f"<td>{px['edge_iou_vs_sketch']:.3f}</td>"
                f"<td>{px['palette_cosine_vs_reference']:.3f}</td></tr>"
            )
        else:
            err = item["error"]
            cards.append(
                f'<div class="card card-err"><h3>{esc(cond)} (FAILED)</h3>'
                f'<p><strong>{esc(err["error_code"])}</strong> @ <code>{esc(err["stage"])}</code></p>'
                f'<p>{esc(err["message"])}</p></div>'
            )
            table_rows.append(
                f"<tr><td><code>{esc(cond)}</code></td><td class='err'>failed ({esc(err['error_code'])})</td>"
                f"<td colspan='6'>{esc(err['message'])}</td></tr>"
            )

    gpu = manifest.get("gpu") or {}
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<title>AssetInk Issue #7 Style Comparison — {esc(manifest['run_id'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 24px; color: #1c222b; background: #f8f9fb; }}
  .banner-warn {{ background: #fff3cd; border: 1px solid #e0a800; padding: 12px 16px; border-radius: 6px; margin-bottom: 16px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin: 16px 0; }}
  .card {{ background: #fff; border: 1px solid #d7dde6; border-radius: 8px; padding: 12px; }}
  .card-err {{ border-color: #c92a2a; background: #fff5f5; }}
  .card img {{ width: 100%; height: auto; border: 1px solid #e4e8ef; background: #eee; }}
  .muted {{ color: #5b6574; font-size: 0.88em; }}
  table {{ border-collapse: collapse; width: 100%; background: #fff; margin: 16px 0; }}
  th, td {{ border: 1px solid #d7dde6; padding: 8px 10px; text-align: left; font-size: 0.92em; }}
  th {{ background: #eef2f7; }}
  .err {{ color: #c92a2a; font-weight: 600; }}
  pre {{ background: #1e2430; color: #e8eef7; padding: 12px; border-radius: 6px; overflow-x: auto; }}
</style>
</head>
<body>
<h1>Issue #7 Reference Style Comparison (<code>{esc(manifest['run_id'])}</code>)</h1>
{banner}
<p><strong>Track:</strong> <code>{esc(manifest['comparison_track'])}</code> |
<strong>GPU:</strong> <code>{esc(str(gpu.get('device_name')))}</code> |
<strong>Model:</strong> <code>{esc(manifest['model']['model_id'])}</code> (<code>{esc(manifest['model']['dtype'])}</code>) |
<strong>Seed:</strong> {manifest['parameters']['seed']} |
<strong>Strength:</strong> {manifest['parameters']['strength']} |
<strong>Steps:</strong> {manifest['parameters']['num_inference_steps']}</p>
<p><strong>Contact Sheet:</strong> <a href="contact_sheet.png">contact_sheet.png</a> |
<strong>Manifest:</strong> <a href="manifest.json">manifest.json</a> |
<strong>Rubric &amp; Adoption Decision:</strong> <a href="evaluation_rubric.json">evaluation_rubric.json</a></p>

<h2>Side-by-Side Comparison</h2>
<div class="grid">
{"".join(cards)}
</div>

<h2>Timing, VRAM &amp; Automated Proxy Diagnostics</h2>
<p class="muted">Proxy metrics are sanity checks only; judge contour/layout, color/texture, and subject leakage visually on A100/H100 outputs.</p>
<table>
<thead><tr><th>Condition</th><th>Status</th><th>Adapter Load (ms)</th><th>Warm Median GPU (ms)</th><th>Warm p95 GPU (ms)</th><th>Peak VRAM (MiB)</th><th>Edge IoU vs Sketch</th><th>Palette Cos vs Ref</th></tr></thead>
<tbody>{"".join(table_rows)}</tbody>
</table>

<h2>Human Evaluation Rubric (Issue #7)</h2>
<ul>
  <li><strong>Contour &amp; Layout:</strong> {esc(rubric['evaluation_criteria']['contour_and_layout_preservation'])}</li>
  <li><strong>Color &amp; Texture:</strong> {esc(rubric['evaluation_criteria']['color_and_texture_transfer'])}</li>
  <li><strong>Subject Leakage:</strong> {esc(rubric['evaluation_criteria']['subject_leakage_suppression'])}</li>
  <li><strong>Decision Status:</strong> <code>{esc(rubric['adoption_decision']['status'])}</code></li>
</ul>

<h2>Reproduce Command</h2>
<pre>{esc(manifest['reproduce_command'])}</pre>
</body>
</html>
"""


def _render_summary_markdown(manifest: dict[str, Any], rubric: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Issue #7 Style Comparison Summary (`{manifest['run_id']}`)",
        "",
    ]
    if manifest["execution_mode"] == "dry_run":
        lines.extend(
            [
                "> **WARNING (DRY-RUN)**: Simulated CPU stub output. "
                "NOT real SDXL / IP-Adapter / InstantStyle inference on NVIDIA A100/H100.",
                "",
            ]
        )

    gpu = manifest.get("gpu") or {}
    base = manifest.get("base_model_load") or {}
    lines.extend(
        [
            f"- **Status**: `{manifest['status']}`",
            f"- **Comparison Track**: `{manifest['comparison_track']}`",
            f"- **Execution Mode**: `{manifest['execution_mode']}` (real_gpu_verified=`{manifest['real_gpu_verified']}`)",
            f"- **GPU**: `{gpu.get('device_name')}` (driver={gpu.get('driver_version')}, CUDA={gpu.get('cuda_version')})",
            f"- **Base Model**: `{manifest['model']['model_id']}` (dtype=`{manifest['model']['dtype']}`, revision=`{manifest['model']['resolved_revision']}`)",
            f"- **Base Cold Load**: `{base.get('wall_ms')}` ms (peak VRAM `{bytes_to_mib(int(base.get('gpu_memory_peak_bytes', 0)))}` MiB)",
            f"- **Locked Controls**: seed=`{manifest['parameters']['seed']}`, strength=`{manifest['parameters']['strength']}`, steps=`{manifest['parameters']['num_inference_steps']}`, guidance=`{manifest['parameters']['guidance_scale']}`, scheduler=`{manifest['parameters']['scheduler']}`",
            f"- **Adapters**: IP-Adapter `{manifest['adapters']['ip_adapter_repo']}/{manifest['adapters']['ip_adapter_subfolder']}/{manifest['adapters']['ip_adapter_weight']}` (scale=`{manifest['adapters']['ip_adapter_scale']}`), InstantStyle mode=`{manifest['adapters']['instantstyle_mode']}` (scale=`{manifest['adapters']['instantstyle_scale']}`)",
            "",
            "## Condition Results",
            "",
            "| Condition | Status | Adapter Load (ms) | Warm Median GPU (ms) | Warm p95 GPU (ms) | Peak VRAM (MiB) | Edge IoU (proxy) | Palette Cos (proxy) | Output |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for item in manifest["results"]:
        cond = item["condition"]
        if item["status"] == "ok":
            st = item["stats"]
            px = item["pixel_proxy_metrics"]
            lines.append(
                f"| `{cond}` | ok | {item['adapter_load_ms']:.2f} | "
                f"{st['median_gpu_ms']:.3f} | {st['p95_gpu_ms']:.3f} | "
                f"{st['peak_gpu_memory_mib']:.2f} | {px['edge_iou_vs_sketch']:.3f} | "
                f"{px['palette_cosine_vs_reference']:.3f} | `{Path(item['output_path']).name}` |"
            )
        else:
            err = item["error"]
            lines.append(
                f"| `{cond}` | failed (`{err['error_code']}`) | — | — | — | — | — | — | `{err['message']}` |"
            )

    if rubric["failed_examples"]:
        lines.extend(["", "## Failed Examples", ""])
        for f in rubric["failed_examples"]:
            lines.append(
                f"- `{f['condition']}`: `{f['error_code']}` at `{f['stage']}` — {f['message']}"
            )

    lines.extend(
        [
            "",
            "## Adoption Decision & #8 Handoff",
            "",
            f"- **Decision Status**: `{rubric['adoption_decision']['status']}`",
            "- Fill `evaluation_rubric.json` after visually comparing `contact_sheet.png` and `comparison.html` from an A100/H100 run.",
            "- Both `reference_image_adopted` and `text_only_fallback` templates are included in `evaluation_rubric.json` for Issue #8 handoff.",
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


def run_style_comparison(
    config: StyleComparisonConfig,
    *,
    backend: StyleComparisonBackend | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()
    run_id = _build_run_id(config)
    run_dir = config.output_dir if config.flat_output else (config.output_dir / run_id)
    resolved_backend = "dry-run" if config.backend == "dry-run" else "diffusers"
    comparison_track = "with_controlnet" if config.with_controlnet else "img2img_only"

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "running",
        "run_id": run_id,
        "comparison_track": comparison_track,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "execution_mode": "dry_run" if resolved_backend == "dry-run" else "gpu_diffusers",
        "real_gpu_verified": False,
        "disclaimer": None,
        "reproduce_command": _build_reproduce_command(config),
        "input": {
            "sketch_path": str(config.input_path),
            "reference_image_path": str(config.reference_image_path),
            "alpha_mode": config.alpha_mode,
            "background_rgb": list(config.background_rgb),
        },
        "parameters": {
            "conditions": list(config.conditions),
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt,
            "strength": config.strength,
            "effective_steps": int(config.num_inference_steps * config.strength),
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
        "adapters": {
            "ip_adapter_repo": config.ip_adapter_repo,
            "ip_adapter_subfolder": config.ip_adapter_subfolder,
            "ip_adapter_weight": config.ip_adapter_weight,
            "ip_adapter_revision": config.ip_adapter_revision,
            "ip_adapter_scale": config.ip_adapter_scale,
            "instantstyle_mode": config.instantstyle_mode,
            "instantstyle_scale": config.instantstyle_scale,
            "instantstyle_layout_scale": config.instantstyle_layout_scale,
            "instantstyle_scale_spec": build_instantstyle_scale_spec(config),
            "instantstyle_content_prompt": (
                config.instantstyle_content_prompt
                if config.instantstyle_mode == "style_blocks_plus_content_sub"
                else None
            ),
            "instantstyle_content_weight": (
                config.instantstyle_content_weight
                if config.instantstyle_mode == "style_blocks_plus_content_sub"
                else None
            ),
            "with_controlnet": config.with_controlnet,
            "controlnet_id": config.controlnet_id if config.with_controlnet else None,
            "controlnet_revision": config.controlnet_revision if config.with_controlnet else None,
            "resolved_controlnet_revision": None,
            "controlnet_scale": config.controlnet_scale if config.with_controlnet else None,
        },
        "gpu": None,
        "environment": _collect_environment_info(),
        "warnings": [],
        "base_model_load": None,
        "results": [],
        "artifacts": {},
        "overall": {
            "total_wall_ms": 0.0,
            "completed_conditions": 0,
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
    first_failure_exit_code: int | None = None

    try:
        manifest["warnings"] = validate_style_config(config)

        # 1. Load and validate sketch + reference style image
        sketch_img = load_input_image(config.input_path)
        orig_w, orig_h = _validate_image_dimensions(
            sketch_img,
            label="sketch",
            min_dim=config.min_dimension,
            max_dim=config.max_dimension,
            strict_mult8=config.strict_multiple_of_8,
        )
        ref_img = load_input_image(config.reference_image_path)
        ref_w, ref_h = _validate_image_dimensions(
            ref_img,
            label="reference_image",
            min_dim=config.min_dimension,
            max_dim=config.max_dimension,
            strict_mult8=False,
        )

        sketch_rgb = composite_rgba_over_rgb(sketch_img, config.background_rgb)
        padded_sketch, infer_w, infer_h, (pad_w, pad_h) = pad_rgb_to_multiple(
            sketch_rgb, orig_w, orig_h, multiple=8
        )
        ref_rgb = composite_rgba_over_rgb(ref_img, config.background_rgb)

        run_dir.mkdir(parents=True, exist_ok=True)
        sketch_copy = run_dir / "input_sketch_preview.png"
        write_png_file(sketch_copy, orig_w, orig_h, sketch_rgb, color_type=2)
        ref_copy = run_dir / "reference_style.png"
        write_png_file(ref_copy, ref_w, ref_h, ref_rgb, color_type=2)

        contour_rgb_orig: bytes | None = None
        contour_rgb_padded: bytes | None = None
        shared_contour_path: Path | None = None
        shared_contour_sha256: str | None = None

        if config.with_controlnet:
            if config.contour_image_path is not None:
                cn_img = load_input_image(config.contour_image_path)
                if (cn_img.width, cn_img.height) != (orig_w, orig_h):
                    raise DimensionError(
                        (
                            f"Provided --contour-image dimensions {cn_img.width}x{cn_img.height} "
                            f"do not match sketch {orig_w}x{orig_h}."
                        ),
                        stage="load_contour_image",
                    )
                contour_rgb_orig = composite_rgba_over_rgb(cn_img, (0, 0, 0))
            else:
                contour_rgb_orig = extract_edge_contour(sketch_rgb, orig_w, orig_h)
            contour_rgb_padded, _, _, _ = pad_rgb_to_multiple(
                contour_rgb_orig, orig_w, orig_h, multiple=8
            )
            shared_contour_path = run_dir / "shared_contour.png"
            write_png_file(shared_contour_path, orig_w, orig_h, contour_rgb_orig, color_type=2)
            shared_contour_sha256 = sha256_file(shared_contour_path)

        manifest["input"].update(
            {
                "sketch_sha256": sha256_file(config.input_path),
                "width": orig_w,
                "height": orig_h,
                "inference_resolution": {"width": infer_w, "height": infer_h},
                "padding_applied": {"right": pad_w, "bottom": pad_h},
                "sketch_copy_path": str(sketch_copy),
                "reference_sha256": sha256_file(config.reference_image_path),
                "reference_width": ref_w,
                "reference_height": ref_h,
                "reference_copy_path": str(ref_copy),
                "shared_contour_path": str(shared_contour_path) if shared_contour_path else None,
                "shared_contour_sha256": shared_contour_sha256,
            }
        )

        # 2. Load base backend
        active_backend: StyleComparisonBackend
        if backend is not None:
            active_backend = backend
        elif resolved_backend == "dry-run":
            active_backend = DryRunStyleComparisonBackend()
        else:
            active_backend = DiffusersStyleComparisonBackend()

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
        manifest["adapters"]["resolved_controlnet_revision"] = base_info.resolved_controlnet_revision
        overall_peak = max(
            overall_peak, int(base_info.base_model_load.get("gpu_memory_peak_bytes", 0))
        )

        # 3. Execute each condition with identical sketch/seed/resolution/strength
        contact_tiles: list[tuple[str, bytes | None, int, int]] = [
            ("INPUT SKETCH", sketch_rgb, orig_w, orig_h),
            ("REFERENCE STYLE", ref_rgb, ref_w, ref_h),
        ]
        if config.with_controlnet and contour_rgb_orig is not None:
            contact_tiles.append(("SHARED CONTOUR", contour_rgb_orig, orig_w, orig_h))

        for condition in config.conditions:
            try:
                prep = active_backend.prepare_condition(condition, config)
                first_inf_rec: dict[str, Any] | None = None

                if config.warmup:
                    t_w0 = time.perf_counter()
                    w_step = active_backend.infer(
                        condition=condition,
                        sketch_rgb=padded_sketch,
                        width=infer_w,
                        height=infer_h,
                        reference_rgb=ref_rgb,
                        ref_width=ref_w,
                        ref_height=ref_h,
                        contour_rgb=contour_rgb_padded,
                        config=config,
                        stage_label=f"{condition}_first_inference_warmup",
                    )
                    overall_peak = max(overall_peak, w_step.peak_gpu_memory_bytes)
                    first_inf_rec = {
                        "gpu_inference_ms": w_step.gpu_inference_ms,
                        "inference_wall_ms": w_step.inference_wall_ms,
                        "total_ms": round((time.perf_counter() - t_w0) * 1000.0, 3),
                        "peak_gpu_memory_bytes": w_step.peak_gpu_memory_bytes,
                        "peak_gpu_memory_mib": bytes_to_mib(w_step.peak_gpu_memory_bytes),
                        "timing_method": w_step.timing_method,
                    }

                iterations: list[dict[str, Any]] = []
                out_path = run_dir / f"output_{condition}.png"
                last_cropped_rgb: bytes | None = None

                for rep in range(1, config.repeats + 1):
                    t_iter0 = time.perf_counter()
                    step = active_backend.infer(
                        condition=condition,
                        sketch_rgb=padded_sketch,
                        width=infer_w,
                        height=infer_h,
                        reference_rgb=ref_rgb,
                        ref_width=ref_w,
                        ref_height=ref_h,
                        contour_rgb=contour_rgb_padded,
                        config=config,
                        stage_label=f"{condition}_warm_repeat_{rep}",
                    )
                    if step.width < orig_w or step.height < orig_h:
                        raise DimensionError(
                            f"Condition '{condition}' returned smaller dimensions {step.width}x{step.height} than {orig_w}x{orig_h}.",
                            stage=f"{condition}_verify_dimensions",
                        )
                    cropped = crop_rgb(step.rgb_bytes, step.width, step.height, orig_w, orig_h)
                    if config.alpha_mode == "preserve":
                        out_pixels = apply_alpha_to_rgb(cropped, sketch_img)
                        out_color_type = 6
                    else:
                        out_pixels = cropped
                        out_color_type = 2
                    write_png_file(out_path, orig_w, orig_h, out_pixels, color_type=out_color_type)
                    total_ms = round((time.perf_counter() - t_iter0) * 1000.0, 3)
                    overall_peak = max(overall_peak, step.peak_gpu_memory_bytes)
                    last_cropped_rgb = cropped

                    iterations.append(
                        {
                            "repeat_index": rep,
                            "gpu_inference_ms": step.gpu_inference_ms,
                            "inference_wall_ms": step.inference_wall_ms,
                            "total_ms": total_ms,
                            "peak_gpu_memory_bytes": step.peak_gpu_memory_bytes,
                            "peak_gpu_memory_mib": bytes_to_mib(step.peak_gpu_memory_bytes),
                            "peak_gpu_memory_reserved_bytes": step.peak_gpu_memory_reserved_bytes,
                            "timing_method": step.timing_method,
                        }
                    )

                assert last_cropped_rgb is not None
                verified = read_png_file(out_path)
                if (verified.width, verified.height) != (orig_w, orig_h):
                    raise DimensionError(
                        f"Saved PNG for '{condition}' has {verified.width}x{verified.height} != {orig_w}x{orig_h}.",
                        stage=f"{condition}_verify_saved_png",
                    )

                gpu_times = [it["gpu_inference_ms"] for it in iterations]
                total_times = [it["total_ms"] for it in iterations]
                cond_peak = max(it["peak_gpu_memory_bytes"] for it in iterations)
                proxy = compute_pixel_proxy_metrics(
                    sketch_rgb, ref_rgb, ref_w, ref_h, last_cropped_rgb, orig_w, orig_h
                )
                contact_tiles.append((condition.replace("_", " "), last_cropped_rgb, orig_w, orig_h))

                manifest["results"].append(
                    {
                        "condition": condition,
                        "status": "ok",
                        "adapter_load_ms": prep.adapter_load_ms,
                        "adapter_memory_allocated_bytes": prep.adapter_memory_allocated_bytes,
                        "adapter_config": prep.adapter_config,
                        "shared_contour_sha256": shared_contour_sha256,
                        "output_path": str(out_path),
                        "output_sha256": sha256_file(out_path),
                        "output_resolution": {"width": verified.width, "height": verified.height},
                        "first_inference": first_inf_rec,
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
                        "pixel_proxy_metrics": proxy,
                        "error": None,
                    }
                )
            except BaselineError as exc:
                failed_count += 1
                is_oom = isinstance(exc, CudaOomError)
                if is_oom:
                    oom_count += 1
                if first_failure_exit_code is None:
                    first_failure_exit_code = exc.exit_code
                contact_tiles.append((condition.replace("_", " "), None, orig_w, orig_h))
                manifest["results"].append(
                    {
                        "condition": condition,
                        "status": "failed",
                        "adapter_load_ms": None,
                        "adapter_config": None,
                        "shared_contour_sha256": shared_contour_sha256,
                        "output_path": None,
                        "output_sha256": None,
                        "output_resolution": None,
                        "first_inference": None,
                        "iterations": [],
                        "stats": {"count": 0, "failed_count": 1, "oom_count": 1 if is_oom else 0},
                        "pixel_proxy_metrics": None,
                        "error": exc.to_dict(),
                    }
                )
                if config.fail_fast:
                    break

        # 4. Generate side-by-side contact sheet, HTML report, evaluation rubric, and manifest
        sheet_rgb, sheet_w, sheet_h = build_contact_sheet_rgb(contact_tiles, tile_size=256)
        sheet_path = run_dir / "contact_sheet.png"
        write_png_file(sheet_path, sheet_w, sheet_h, sheet_rgb, color_type=2)

        completed_ok = sum(1 for r in manifest["results"] if r["status"] == "ok")
        if failed_count == 0:
            manifest["status"] = "ok"
            exit_code = EXIT_OK
        elif completed_ok > 0:
            manifest["status"] = "partial_failure"
            exit_code = first_failure_exit_code or EXIT_RUNTIME_ERROR
        else:
            manifest["status"] = "failed"
            exit_code = first_failure_exit_code or EXIT_RUNTIME_ERROR

        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["overall"] = {
            "total_wall_ms": round((time.perf_counter() - wall_start) * 1000.0, 3),
            "completed_conditions": completed_ok,
            "failed_count": failed_count,
            "oom_count": oom_count,
            "overall_peak_gpu_memory_bytes": overall_peak,
            "overall_peak_gpu_memory_mib": bytes_to_mib(overall_peak),
        }

        rubric = _build_evaluation_rubric(manifest)
        rubric_path = run_dir / "evaluation_rubric.json"
        rubric_path.write_text(json.dumps(rubric, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        html_path = run_dir / "comparison.html"
        html_path.write_text(_render_comparison_html(manifest, rubric), encoding="utf-8")

        summary_path = run_dir / "summary.md"
        summary_path.write_text(_render_summary_markdown(manifest, rubric), encoding="utf-8")

        manifest["artifacts"] = {
            "contact_sheet_png": str(sheet_path),
            "comparison_html": str(html_path),
            "evaluation_rubric_json": str(rubric_path),
            "summary_md": str(summary_path),
        }
        manifest_path = run_dir / "manifest.json"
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
            "completed_conditions": 0,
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
            "Issue #7 reproducible reference-style comparison runner "
            "(text_only vs ip_adapter vs instantstyle, plus optional --with-controlnet track)."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_SKETCH_PATH, help="Baseline sketch PNG")
    parser.add_argument(
        "--reference-image",
        type=Path,
        default=DEFAULT_REFERENCE_OUTPUT,
        help="Reference style PNG (unrelated subject for leakage evaluation)",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory")
    parser.add_argument("--run-id", default=None, help="Explicit run ID subdirectory name")
    parser.add_argument("--flat-output", action="store_true", help="Write directly to --output-dir")
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(ALL_CONDITIONS),
        help=f"Conditions to run (default: {' '.join(ALL_CONDITIONS)})",
    )
    parser.add_argument("--prompt", default=DEFAULT_STYLE_PROMPT, help="Shared positive prompt")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT, help="Shared negative prompt")
    parser.add_argument("--strength", type=float, default=0.55, help="Shared img2img strength (default: 0.55)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Shared random seed")
    parser.add_argument("--num-inference-steps", type=int, default=30, help="Shared scheduler steps")
    parser.add_argument("--guidance-scale", type=float, default=7.5, help="Shared CFG scale")
    parser.add_argument("--scheduler", choices=VALID_SCHEDULERS, default="euler")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--vae-id", default=None)
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--backend", choices=("auto", "diffusers", "dry-run"), default="auto")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    # IP-Adapter / InstantStyle
    parser.add_argument("--ip-adapter-repo", default=DEFAULT_IP_ADAPTER_REPO)
    parser.add_argument("--ip-adapter-subfolder", default=DEFAULT_IP_ADAPTER_SUBFOLDER)
    parser.add_argument("--ip-adapter-weight", default=DEFAULT_IP_ADAPTER_WEIGHT)
    parser.add_argument("--ip-adapter-revision", default=None)
    parser.add_argument("--ip-adapter-scale", type=float, default=0.6)
    parser.add_argument(
        "--instantstyle-mode",
        choices=VALID_INSTANTSTYLE_MODES,
        default="style_only",
        help="InstantStyle routing mode (default: style_only -> up.block_0.1 only)",
    )
    parser.add_argument("--instantstyle-scale", type=float, default=0.8)
    parser.add_argument("--instantstyle-layout-scale", type=float, default=0.4)
    parser.add_argument("--instantstyle-content-prompt", default=DEFAULT_REFERENCE_CONTENT_PROMPT)
    parser.add_argument("--instantstyle-content-weight", type=float, default=0.5)
    # ControlNet track
    parser.add_argument(
        "--with-controlnet",
        action="store_true",
        help="Run separate ControlNet track passing the exact same contour image to every condition",
    )
    parser.add_argument("--controlnet-id", default=DEFAULT_CONTROLNET_ID)
    parser.add_argument("--controlnet-revision", default=None)
    parser.add_argument("--controlnet-scale", type=float, default=0.5)
    parser.add_argument("--contour-image", type=Path, default=None, help="Optional precomputed contour PNG")
    # Timing & error handling
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--alpha-mode", choices=VALID_ALPHA_MODES, default="opaque")
    parser.add_argument("--background-rgb", default="255,255,255")
    parser.add_argument("--min-dimension", type=int, default=64)
    parser.add_argument("--max-dimension", type=int, default=2048)
    parser.add_argument("--strict-multiple-of-8", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument(
        "--simulate-failure-condition",
        default=None,
        help="[dry-run only] Simulate failure for one condition to verify failure recording",
    )
    parser.add_argument(
        "--simulate-failure-kind",
        choices=("oom", "runtime"),
        default="oom",
        help="[dry-run only] Failure type for --simulate-failure-condition",
    )
    parser.add_argument("--json-summary", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> StyleComparisonConfig:
    backend = "dry-run" if args.dry_run else args.backend
    if backend == "auto":
        backend = "diffusers"
    variant = None if (args.variant is None or str(args.variant).lower() in ("", "none")) else args.variant
    conds: list[str] = []
    for tok in args.conditions:
        conds.extend(p.strip() for p in tok.split(",") if p.strip())
    return StyleComparisonConfig(
        input_path=args.input,
        reference_image_path=args.reference_image,
        output_dir=args.output_dir,
        run_id=args.run_id,
        flat_output=args.flat_output,
        conditions=tuple(conds),
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        strength=args.strength,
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
        ip_adapter_repo=args.ip_adapter_repo,
        ip_adapter_subfolder=args.ip_adapter_subfolder,
        ip_adapter_weight=args.ip_adapter_weight,
        ip_adapter_revision=args.ip_adapter_revision,
        ip_adapter_scale=args.ip_adapter_scale,
        instantstyle_mode=args.instantstyle_mode,
        instantstyle_scale=args.instantstyle_scale,
        instantstyle_layout_scale=args.instantstyle_layout_scale,
        instantstyle_content_prompt=args.instantstyle_content_prompt,
        instantstyle_content_weight=args.instantstyle_content_weight,
        with_controlnet=args.with_controlnet,
        controlnet_id=args.controlnet_id,
        controlnet_revision=args.controlnet_revision,
        controlnet_scale=args.controlnet_scale,
        contour_image_path=args.contour_image,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        alpha_mode=args.alpha_mode,
        background_rgb=_parse_rgb(args.background_rgb),
        min_dimension=args.min_dimension,
        max_dimension=args.max_dimension,
        strict_multiple_of_8=args.strict_multiple_of_8,
        fail_fast=args.fail_fast,
        simulate_failure_condition=args.simulate_failure_condition,
        simulate_failure_kind=args.simulate_failure_kind,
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

    exit_code, manifest, manifest_path = run_style_comparison(config)
    if exit_code != EXIT_OK:
        payload = {
            "status": manifest["status"],
            "run_id": manifest["run_id"],
            "manifest_path": str(manifest_path) if manifest_path else None,
            "error": manifest.get("error"),
            "failed_conditions": [
                {"condition": r["condition"], "error": r["error"]}
                for r in manifest.get("results", [])
                if r["status"] != "ok"
            ],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return exit_code

    if config.json_summary:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    else:
        mode_tag = "DRY-RUN (CPU stub)" if manifest["execution_mode"] == "dry_run" else "GPU (Diffusers)"
        print(
            f"[{mode_tag}] Completed track '{manifest['comparison_track']}' "
            f"({manifest['overall']['completed_conditions']} conditions). "
            f"Contact sheet: {manifest['artifacts'].get('contact_sheet_png')} | Manifest: {manifest_path}"
        )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
