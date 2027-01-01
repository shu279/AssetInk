#!/usr/bin/env python3
"""Controlled 3-way GPU-sharing & prompt-suggestion benchmark CLI (Issue #158).

Compares three scheduling policies on the same sketch, deterministic seed,
canvas resolution, and scripted prompt-input + drawing sequence:

  1. `no_suggestions`:
     Baseline image generation only (auto-preview + manual finish, no LLM).
  2. `normal_order`:
     FIFO single-GPU queue sharing SDXL and prompt suggestions without typing
     hold or suggestion priority.
  3. `input_priority`:
     Issue #158 proposed single-GPU arbitrator:
     - Holds new auto-preview dispatches while the user is typing (NEVER cancels
       an in-flight manual `finish` job).
     - Prioritizes the latest prompt-suggestion request once input settles.
     - Releases the hold on draw resume or idle timeout, coalescing held edits
       to the latest revision per layer and NEVER resuming user-disabled
       auto-preview.

Measures and separates COLD (trial 0) vs WARM (`--repeats`) latency:
  - Input confirmation -> 3 suggestion chips (median & p95 ms)
  - Drawing resume -> preview display (median & p95 ms)
  - Manual finish latency & cancellation count (must be 0)
  - Peak GPU VRAM allocated/reserved (`None` on CPU `--dry-run`, real CUDA
    measurements on NVIDIA A100/H100)
  - Failure count
  - Suggestion quality checks on identical scripted JP+EN inputs (exact count=3,
    duplicate count, contradiction count, language match rate, specificity)

Supports:
  - Zero-dependency CPU `--dry-run` / `--backend stub` (`real_gpu_verified=False`,
    `model_revision=None`, `auxiliary_model_revisions[*].revision=None`).
  - Real NVIDIA A100/H100 `--backend diffusers --device cuda` with resident SDXL
    + local Hugging Face causal LM (`Qwen/Qwen2.5-1.5B-Instruct` or
    `Qwen/Qwen2.5-3B-Instruct`, `bf16` or optional `4bit`/`8bit` quantization,
    offline-resolved HF commit SHAs, zero external LLM API calls).

Writes `manifest.json`, `summary.md`, `input_sketch.png`, per-condition preview
and finish PNGs, and `contact_sheet_gpu_sharing.png` strictly inside `--output-dir`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.benchmark_quality_multidiffusion import build_grid_contact_sheet_rgb
from experiments.hf_revision import resolve_hf_commit_hash
from experiments.png_utils import (
    RgbaImage as ExpRgbaImage,
    composite_rgba_over_rgb,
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
    compute_percentile,
)
from server.inference.base import (
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceEngineConfig,
    check_allowed_gpu_name,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.presets import load_inference_presets
from server.inference.prompt_suggester import (
    DEFAULT_LLM_MODEL_ID,
    VALID_ARBITRATOR_MODES,
    VALID_QUANTIZATION_MODES,
    GpuShareArbitrator,
    HeuristicLocalPromptSuggester,
    LocalTransformersPromptSuggester,
    LocalTransformersSuggesterConfig,
    PromptSuggestionRequest,
    PromptSuggestionResult,
    evaluate_suggestion_quality,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage as ServerRgbaImage
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
)

DEFAULT_OUTPUT_DIR = Path("experiments/runs/issue158-prompt-suggestions")
ALL_CONDITIONS: tuple[str, ...] = VALID_ARBITRATOR_MODES
REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ScriptedSuggestionStep:
    step_id: str
    description: str
    field_kind: str
    current_text: str
    material_name: str = ""
    global_style: str = ""
    previous_suggestions: tuple[str, ...] = ()
    user_language: str = "ja"


# Controlled JP + EN interactive script directly mirroring Issue #158's table & scenarios.
SCRIPTED_SUGGESTION_STEPS: tuple[ScriptedSuggestionStep, ...] = (
    ScriptedSuggestionStep(
        step_id="jp_mat_initial_bottle",
        description="Material name committed: 薬瓶 (empty text)",
        field_kind="material",
        current_text="",
        material_name="薬瓶",
        global_style="",
        previous_suggestions=(),
        user_language="ja",
    ),
    ScriptedSuggestionStep(
        step_id="jp_mat_tap_thick_glass",
        description="Tapped 厚手のガラス -> 3 non-duplicate follow-ups",
        field_kind="material",
        current_text="厚手のガラス",
        material_name="薬瓶",
        global_style="",
        previous_suggestions=("厚手のガラス", "コルクの栓", "手書きのラベル"),
        user_language="ja",
    ),
    ScriptedSuggestionStep(
        step_id="jp_mat_edit_frosted_glass",
        description="Manually edited to すりガラス -> frosted-consistent details",
        field_kind="material",
        current_text="すりガラス",
        material_name="薬瓶",
        global_style="",
        previous_suggestions=("底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"),
        user_language="ja",
    ),
    ScriptedSuggestionStep(
        step_id="jp_global_empty_open",
        description="Opened empty Global Prompt -> 3 distinct art styles",
        field_kind="global",
        current_text="",
        material_name="",
        global_style="",
        previous_suggestions=(),
        user_language="ja",
    ),
    ScriptedSuggestionStep(
        step_id="jp_global_tap_watercolor",
        description="Tapped 淡い水彩画 -> 3 deeper watercolor cues",
        field_kind="global",
        current_text="淡い水彩画",
        material_name="",
        global_style="",
        previous_suggestions=("淡い水彩画", "くっきりしたセル画", "写実的な油彩画"),
        user_language="ja",
    ),
    ScriptedSuggestionStep(
        step_id="en_mat_initial_bottle",
        description="EN material name committed: potion bottle (empty text)",
        field_kind="material",
        current_text="",
        material_name="potion bottle",
        global_style="",
        previous_suggestions=(),
        user_language="en",
    ),
    ScriptedSuggestionStep(
        step_id="en_mat_tap_thick_glass",
        description="EN tapped thick blown glass -> 3 follow-ups",
        field_kind="material",
        current_text="thick blown glass",
        material_name="potion bottle",
        global_style="",
        previous_suggestions=("thick blown glass", "tapered cork stopper", "handwritten parchment label"),
        user_language="en",
    ),
    ScriptedSuggestionStep(
        step_id="en_global_tap_watercolor",
        description="EN Global Prompt deepening: soft watercolor painting",
        field_kind="global",
        current_text="soft watercolor painting",
        material_name="",
        global_style="",
        previous_suggestions=("soft watercolor painting", "crisp cel-shaded animation", "painterly oil brushwork"),
        user_language="en",
    ),
)


@dataclass(frozen=True)
class PromptSuggestionBenchmarkConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    run_id: str | None = None
    backend: str = "auto"  # "auto" | "diffusers" | "stub" | "dry-run"
    device: str = "cuda"
    dtype: str = "bf16"
    size: int = 512
    seed: int = 42
    repeats: int = 3
    warmup: bool = True
    conditions: tuple[str, ...] = ALL_CONDITIONS
    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = None
    llm_backend: str = "auto"  # "auto" | "heuristic" | "transformers"
    llm_model_id: str = DEFAULT_LLM_MODEL_ID
    llm_model_revision: str | None = None
    llm_quantization: str = "none"
    hold_timeout_ms: float = 4000.0
    preview_steps: int = 6
    finish_steps: int = 25
    strength: float = 0.55
    local_files_only: bool = False
    json_summary: bool = False


def _parse_conditions_csv(raw: str) -> tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValidationError("--conditions must not be empty.", stage="validate_config")
    for p in parts:
        if p not in ALL_CONDITIONS:
            raise ValidationError(
                f"Unknown condition '{p}'. Expected subset of {ALL_CONDITIONS}.",
                stage="validate_config",
            )
    deduped: list[str] = []
    for p in parts:
        if p not in deduped:
            deduped.append(p)
    return tuple(deduped)


def validate_config(config: PromptSuggestionBenchmarkConfig) -> None:
    if config.backend not in ("auto", "diffusers", "stub", "dry-run"):
        raise ValidationError(f"Unsupported --backend '{config.backend}'.", stage="validate_config")
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported --dtype '{config.dtype}'. Expected one of {VALID_DTYPES}.",
            stage="validate_config",
        )
    if config.llm_backend not in ("auto", "heuristic", "transformers"):
        raise ValidationError(
            f"Unsupported --llm-backend '{config.llm_backend}'.",
            stage="validate_config",
        )
    if config.llm_quantization not in VALID_QUANTIZATION_MODES:
        raise ValidationError(
            f"Unsupported --llm-quantization '{config.llm_quantization}'. "
            f"Expected one of {VALID_QUANTIZATION_MODES}.",
            stage="validate_config",
        )
    if not (64 <= config.size <= 2048):
        raise ValidationError(
            f"--size must be in [64, 2048], got {config.size}.", stage="validate_config"
        )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if config.hold_timeout_ms <= 0:
        raise ValidationError("--hold-timeout-ms must be positive.", stage="validate_config")
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError("--strength must be in (0.0, 1.0].", stage="validate_config")
    if not config.conditions:
        raise ValidationError("At least one condition is required.", stage="validate_config")
    for c in config.conditions:
        if c not in ALL_CONDITIONS:
            raise ValidationError(f"Unknown condition '{c}'.", stage="validate_config")


def _resolve_effective_backends(config: PromptSuggestionBenchmarkConfig) -> tuple[str, str, str]:
    """Return `(image_backend, device, llm_backend)`."""
    if config.backend in ("dry-run", "stub"):
        img_backend = "stub"
        eff_device = "cpu"
    else:
        img_backend = "diffusers"
        eff_device = config.device

    if config.llm_backend == "auto":
        llm_backend = "heuristic" if img_backend == "stub" else "transformers"
    else:
        llm_backend = config.llm_backend
    return img_backend, eff_device, llm_backend


def _git_info() -> tuple[str, bool]:
    sha = "0" * 40
    dirty = False
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if len(out) == 40:
            sha = out
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return sha, dirty


def build_potion_bottle_sketch(size: int) -> tuple[ServerRgbaImage, bytes]:
    """Synthesize a deterministic RGBA potion bottle sketch with transparent background.

    Guarantees straight alpha with `(0, 0, 0, 0)` on transparent background pixels
    and crisp bottle glass body + cork stopper + parchment label regions.
    """
    rgba = bytearray(size * size * 4)
    cx = size * 0.5
    body_cy = size * 0.60
    body_rx = size * 0.27
    body_ry = size * 0.26

    neck_half_w = max(2.0, size * 0.085)
    neck_top = size * 0.24
    neck_bottom = size * 0.42

    cork_half_w = max(2.0, size * 0.072)
    cork_top = size * 0.13
    cork_bottom = size * 0.26

    label_top = size * 0.52
    label_bottom = size * 0.70
    label_half_w = size * 0.16

    for y in range(size):
        for x in range(size):
            dx = (x - cx) / max(1.0, body_rx)
            dy = (y - body_cy) / max(1.0, body_ry)
            in_body = (dx * dx + dy * dy) <= 1.0
            in_neck = abs(x - cx) <= neck_half_w and neck_top <= y <= neck_bottom
            in_cork = abs(x - cx) <= cork_half_w and cork_top <= y <= cork_bottom
            in_label = (
                in_body
                and abs(x - cx) <= label_half_w
                and label_top <= y <= label_bottom
            )

            idx = (y * size + x) * 4
            if in_cork:
                grain = int(((x * 7 + y * 3) % 19) - 9)
                rgba[idx] = max(0, min(255, 176 + grain))
                rgba[idx + 1] = max(0, min(255, 130 + grain))
                rgba[idx + 2] = max(0, min(255, 86 + grain))
                rgba[idx + 3] = 255
            elif in_label:
                stripe = 18 if (int(y - label_top) % max(4, size // 24) == 0) else 0
                rgba[idx] = 236 - stripe
                rgba[idx + 1] = 224 - stripe
                rgba[idx + 2] = 194 - stripe
                rgba[idx + 3] = 255
            elif in_body or in_neck:
                # Translucent teal glass silhouette with soft specular edge
                edge_boost = 35 if abs((x - cx) + body_rx * 0.45) < max(2.0, size * 0.04) else 0
                rgba[idx] = min(255, 92 + edge_boost)
                rgba[idx + 1] = min(255, 178 + edge_boost)
                rgba[idx + 2] = min(255, 198 + edge_boost)
                rgba[idx + 3] = 255
            # else: remains (0, 0, 0, 0)

    raw_bytes = bytes(rgba)
    return ServerRgbaImage(width=size, height=size, pixels=raw_bytes), raw_bytes


def _summarize_ms(samples: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in samples if isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        return {
            "count": 0,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
            "samples": [],
        }
    vals_sorted = sorted(vals)
    return {
        "count": len(vals_sorted),
        "median": round(float(compute_percentile(vals_sorted, 50.0)), 3),
        "p95": round(float(compute_percentile(vals_sorted, 95.0)), 3),
        "min": round(vals_sorted[0], 3),
        "max": round(vals_sorted[-1], 3),
        "samples": [round(v, 3) for v in vals],
    }


def _build_mask_from_sketch(sketch: ServerRgbaImage) -> tuple[ServerRgbaImage, bytes]:
    n = sketch.width * sketch.height
    weights = bytearray(n)
    mask_rgba = bytearray(n * 4)
    src = sketch.pixels
    for i in range(n):
        a = src[i * 4 + 3]
        if a > 0:
            weights[i] = 255
            off = i * 4
            mask_rgba[off] = 255
            mask_rgba[off + 1] = 255
            mask_rgba[off + 2] = 255
            mask_rgba[off + 3] = 255
    return ServerRgbaImage(width=sketch.width, height=sketch.height, pixels=bytes(mask_rgba)), bytes(weights)


def _build_generate_request(
    sketch: ServerRgbaImage,
    *,
    mask_image: ServerRgbaImage,
    mask_weights: bytes,
    request_id: str,
    mode: str,
    prompt_text: str,
    global_prompt: str,
    seed: int,
    steps: int,
    strength: float,
    layer_id: str,
    edit_revision: int,
) -> GenerateRequest:
    return GenerateRequest(
        request_id=request_id,
        layer_id=layer_id,
        edit_revision=edit_revision,
        mode=mode,
        image=sketch,
        global_prompt=global_prompt,
        negative_prompt="blurry, distorted, low quality",
        materials=(
            MaterialSpec(
                id="mat_bottle",
                name="薬瓶",
                prompt=prompt_text,
                color="#5CB2C6",
                palette_colors=("#5CB2C6", "#B08256", "#ECE0C2"),
                opacity=1.0,
                mask_image=mask_image,
                mask_weights=mask_weights,
            ),
        ),
        region_mask_image=None,
        region_mask_weights=None,
        reference_image=None,
        settings=GenerationSettings(
            steps=steps,
            strength=strength,
            guidance_scale=1.5 if mode == "preview" else 7.0,
            seed=seed,
        ),
    )


def _sample_cuda_peak_vram_mb(is_cuda: bool) -> tuple[float | None, float | None]:
    if not is_cuda:
        return None, None
    try:
        import torch  # type: ignore[import-not-found]

        if not torch.cuda.is_available():
            return None, None
        alloc = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        resv = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
        return round(alloc, 2), round(resv, 2)
    except Exception:
        return None, None


def _reset_cuda_peak_vram(is_cuda: bool) -> None:
    if not is_cuda:
        return
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def resolve_benchmark_auxiliary_revisions(
    *,
    image_backend: str,
    llm_backend: str,
    llm_model_id: str,
    llm_model_revision: str | None,
    llm_quantization: str,
    dtype: str,
    llm_suggester: Any = None,
    image_engine: Any = None,
    lcm_lora_repo: str | None = None,
    taesdxl_repo: str | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve HF commit SHAs offline for auxiliary models.

    Strictly returns `revision=None` and `loaded=False` on CPU `--dry-run` / stub
    so no GPU/HF provenance is fabricated.
    """
    is_gpu_img = image_backend == "diffusers"
    is_hf_llm = llm_backend == "transformers" and is_gpu_img

    llm_rev: str | None = None
    if is_hf_llm and llm_suggester is not None:
        llm_rev = getattr(llm_suggester, "resolved_model_revision", None) or resolve_hf_commit_hash(
            llm_model_id,
            requested_revision=llm_model_revision,
            pipe=getattr(llm_suggester, "_model", None),
            cache_dir=cache_dir,
        )

    lcm_loaded = bool(
        is_gpu_img and getattr(getattr(image_engine, "_metadata", None), "lcm_lora_loaded", False)
    )
    lcm_rev = (
        resolve_hf_commit_hash(lcm_lora_repo, cache_dir=cache_dir)
        if (is_gpu_img and lcm_lora_repo and lcm_loaded)
        else None
    )

    tiny_vae_mgr = getattr(image_engine, "_tiny_vae_mgr", None) if is_gpu_img else None
    tiny_vae_obj = getattr(tiny_vae_mgr, "tiny_vae", None) if tiny_vae_mgr is not None else None
    taesdxl_loaded = bool(is_gpu_img and getattr(image_engine, "_tiny_vae_loaded", False))
    taesdxl_rev = (
        resolve_hf_commit_hash(taesdxl_repo, pipe=tiny_vae_obj, cache_dir=cache_dir)
        if (is_gpu_img and taesdxl_repo and taesdxl_loaded)
        else None
    )

    return {
        "prompt_llm": {
            "repo_id": llm_model_id,
            "revision": str(llm_rev) if llm_rev else None,
            "loaded": bool(is_hf_llm),
            "quantization": llm_quantization,
            "dtype": dtype,
        },
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_loaded),
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(taesdxl_loaded),
        },
    }


def _run_condition_trial(
    *,
    condition: str,
    trial_index: int,
    is_cold: bool,
    sketch: ServerRgbaImage,
    image_engine: Any,
    suggester: Any,
    config: PromptSuggestionBenchmarkConfig,
    is_cuda: bool,
) -> dict[str, Any]:
    """Execute one controlled interactive draw+prompt-typing+resume trial on 1 GPU."""
    _reset_cuda_peak_vram(is_cuda)

    arb = GpuShareArbitrator(
        mode=condition,
        hold_timeout_ms=config.hold_timeout_ms,
        auto_preview_enabled=True,
        start_worker=True,
    )

    input_confirm_samples: list[float] = []
    draw_resume_samples: list[float] = []
    manual_finish_samples: list[float] = []
    step_outputs: list[dict[str, Any]] = []
    failures = 0
    last_preview_img: ServerRgbaImage | None = None
    last_finish_img: ServerRgbaImage | None = None

    finish_started = threading.Event()
    finish_release_gate = threading.Event()

    mask_image, mask_weights = _build_mask_from_sketch(sketch)

    try:
        # Phase 1: Start an in-flight manual finish job on layer_bottle.
        # Under ALL conditions (especially input_priority), typing must NEVER cancel it.
        finish_req = _build_generate_request(
            sketch,
            mask_image=mask_image,
            mask_weights=mask_weights,
            request_id=f"{condition}-t{trial_index}-finish-1",
            mode="finish",
            prompt_text="厚手のガラス、コルクの栓",
            global_prompt="淡い水彩画",
            seed=config.seed,
            steps=config.finish_steps,
            strength=config.strength,
            layer_id="layer_bottle",
            edit_revision=1,
        )

        def _run_finish() -> Any:
            finish_started.set()
            # Keep finish briefly active while typing & previews arrive so real contention is exercised.
            finish_release_gate.wait(timeout=0.05)
            return image_engine.generate(finish_req, cancel_event=threading.Event())

        t_finish_submit = time.perf_counter()
        finish_handle = arb.submit_manual_finish(
            _run_finish,
            task_id=finish_req.request_id,
            layer_id="layer_bottle",
            revision=1,
        )
        finish_started.wait(timeout=2.0)

        # Phase 2: User enters Material/Global Prompt input while manual finish is in flight.
        arb.begin_typing_hold(reason="prompt_input")

        # Background auto-preview ticks fire for layer_bottle (rev 2 -> rev 3) and layer_label (rev 1)
        # while the user is typing. Under normal_order these queue ahead of suggestions;
        # under input_priority these are held & coalesced to latest per layer.
        bg_preview_handles = []
        for idx, (lid, rev, p_text) in enumerate(
            (
                ("layer_bottle", 2, "厚手のガラス"),
                ("layer_bottle", 3, "厚手のガラス、底に小さな気泡"),
                ("layer_label", 1, "手書きのラベル"),
            )
        ):
            p_req = _build_generate_request(
                sketch,
                mask_image=mask_image,
                mask_weights=mask_weights,
                request_id=f"{condition}-t{trial_index}-bg-prev-{idx}",
                mode="preview",
                prompt_text=p_text,
                global_prompt="淡い水彩画",
                seed=config.seed + rev,
                steps=config.preview_steps,
                strength=config.strength,
                layer_id=lid,
                edit_revision=rev,
            )
            bg_preview_handles.append(
                arb.submit_auto_preview(
                    lambda r=p_req: image_engine.generate(r, cancel_event=threading.Event()),
                    task_id=p_req.request_id,
                    layer_id=lid,
                    revision=rev,
                )
            )

        # Release the in-flight manual finish gate now that previews & typing are active.
        finish_release_gate.set()

        # Phase 3: Run all scripted prompt suggestion steps (JP + EN material & global).
        for step_idx, step in enumerate(SCRIPTED_SUGGESTION_STEPS):
            s_req = PromptSuggestionRequest(
                field_kind=step.field_kind,
                current_text=step.current_text,
                material_name=step.material_name,
                global_style=step.global_style,
                previous_suggestions=step.previous_suggestions,
                user_language=step.user_language,
                request_id=f"{condition}-t{trial_index}-s{step_idx}",
            )
            t_confirm = time.perf_counter()
            s_handle = arb.submit_prompt_suggestion(
                lambda r=s_req: suggester.suggest(r),
                task_id=s_req.request_id,
            )
            try:
                res = s_handle.wait(timeout=30.0)
                if condition != "no_suggestions":
                    elapsed_ms = (time.perf_counter() - t_confirm) * 1000.0
                    input_confirm_samples.append(elapsed_ms)
                    assert isinstance(res, PromptSuggestionResult)
                    qual = evaluate_suggestion_quality(s_req, res.suggestions)
                    raw_cand_count = getattr(res, "raw_candidate_count", None)
                    if raw_cand_count is None:
                        raw_cand_count = len(res.suggestions)
                    raw_fb_reason = getattr(res, "fallback_reason", None)
                    fallback_reason = str(raw_fb_reason) if raw_fb_reason else None
                    step_outputs.append(
                        {
                            "step_id": step.step_id,
                            "description": step.description,
                            "field_kind": step.field_kind,
                            "material_name": step.material_name,
                            "current_text": step.current_text,
                            "suggestions": list(res.suggestions),
                            "language": res.language,
                            "backend": res.backend,
                            "fallback_used": bool(getattr(res, "fallback_used", False)),
                            "fallback_reason": fallback_reason,
                            "json_repaired": bool(getattr(res, "json_repaired", False)),
                            "raw_candidate_count": int(raw_cand_count),
                            "suggest_wall_ms": round(elapsed_ms, 3),
                            "model_latency_ms": round(res.latency_ms, 3),
                            "quality": qual,
                        }
                    )
            except Exception:
                failures += 1

        # Wait for in-flight manual finish result (must succeed with zero cancellations).
        try:
            finish_out = finish_handle.wait(timeout=60.0)
            manual_finish_samples.append((time.perf_counter() - t_finish_submit) * 1000.0)
            last_finish_img = finish_out.image
        except Exception:
            failures += 1

        # Phase 4: User returns to canvas and resumes drawing -> release typing hold and
        # measure draw_resume -> preview display latency!
        t_resume = time.perf_counter()
        arb.on_draw_resume()

        resume_req = _build_generate_request(
            sketch,
            mask_image=mask_image,
            mask_weights=mask_weights,
            request_id=f"{condition}-t{trial_index}-resume-preview",
            mode="preview",
            prompt_text="すりガラス、表面の細かな凹凸",
            global_prompt="淡い水彩画、紙の細かな繊維",
            seed=config.seed,
            steps=config.preview_steps,
            strength=config.strength,
            layer_id="layer_bottle",
            edit_revision=4,
        )
        resume_handle = arb.submit_auto_preview(
            lambda r=resume_req: image_engine.generate(r, cancel_event=threading.Event()),
            task_id=resume_req.request_id,
            layer_id="layer_bottle",
            revision=4,
        )
        try:
            resume_out = resume_handle.wait(timeout=60.0)
            draw_resume_samples.append((time.perf_counter() - t_resume) * 1000.0)
            last_preview_img = resume_out.image
        except Exception:
            failures += 1

        # Drain any background preview handles cleanly.
        for h in bg_preview_handles:
            try:
                out = h.wait(timeout=60.0)
                if last_preview_img is None and hasattr(out, "image"):
                    last_preview_img = out.image
            except Exception:
                failures += 1

        # Phase 5: Verify user-disabled auto-preview invariant (MUST NEVER resume on hold release).
        arb.set_auto_preview_enabled(False)
        arb.begin_typing_hold(reason="disabled_check")
        disabled_ran = False

        def _should_not_run() -> str:
            nonlocal disabled_ran
            disabled_ran = True
            return "ran"

        disabled_handle = arb.submit_auto_preview(
            _should_not_run,
            task_id=f"{condition}-t{trial_index}-disabled-check",
            layer_id="layer_bottle",
            revision=5,
        )
        arb.on_draw_resume()
        disabled_handle.wait(timeout=5.0)
        if disabled_ran:
            failures += 1

        stats = arb.get_stats()
        peak_alloc_mb, peak_resv_mb = _sample_cuda_peak_vram_mb(is_cuda)

        return {
            "condition": condition,
            "trial_index": trial_index,
            "is_cold": is_cold,
            "input_confirm_to_chips_ms": input_confirm_samples,
            "draw_resume_to_preview_ms": draw_resume_samples,
            "manual_finish_ms": manual_finish_samples,
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_resv_mb,
            "failure_count": failures + int(stats["failures"]),
            "manual_finish_cancelled_count": int(stats["manual_finish_cancelled"]),
            "auto_preview_coalesced_count": int(stats["auto_preview_coalesced"]),
            "auto_preview_skipped_disabled_count": int(stats["auto_preview_skipped_disabled"]),
            "prompt_suggestion_superseded_count": int(stats["prompt_suggestion_superseded"]),
            "disabled_auto_preview_respected": not disabled_ran,
            "step_outputs": step_outputs,
            "preview_image": last_preview_img,
            "finish_image": last_finish_img,
        }
    finally:
        arb.shutdown(wait=True)


def _aggregate_condition_trials(
    condition: str,
    trials: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    cold_trials = [t for t in trials if t["is_cold"]]
    warm_trials = [t for t in trials if not t["is_cold"]]

    def _agg_split(split: Sequence[dict[str, Any]]) -> dict[str, Any]:
        confirm_all: list[float] = []
        resume_all: list[float] = []
        finish_all: list[float] = []
        alloc_vals: list[float] = []
        resv_vals: list[float] = []
        for t in split:
            confirm_all.extend(t["input_confirm_to_chips_ms"])
            resume_all.extend(t["draw_resume_to_preview_ms"])
            finish_all.extend(t["manual_finish_ms"])
            if t["peak_vram_allocated_mb"] is not None:
                alloc_vals.append(float(t["peak_vram_allocated_mb"]))
            if t["peak_vram_reserved_mb"] is not None:
                resv_vals.append(float(t["peak_vram_reserved_mb"]))
        return {
            "trial_count": len(split),
            "input_confirm_to_chips_ms": _summarize_ms(confirm_all),
            "draw_resume_to_preview_ms": _summarize_ms(resume_all),
            "manual_finish_ms": _summarize_ms(finish_all),
            "peak_vram_allocated_mb": max(alloc_vals) if alloc_vals else None,
            "peak_vram_reserved_mb": max(resv_vals) if resv_vals else None,
            "failure_count": sum(int(t["failure_count"]) for t in split),
            "manual_finish_cancelled_count": sum(
                int(t["manual_finish_cancelled_count"]) for t in split
            ),
            "auto_preview_coalesced_count": sum(
                int(t["auto_preview_coalesced_count"]) for t in split
            ),
            "auto_preview_skipped_disabled_count": sum(
                int(t["auto_preview_skipped_disabled_count"]) for t in split
            ),
            "disabled_auto_preview_respected": all(
                bool(t["disabled_auto_preview_respected"]) for t in split
            ),
        }

    all_alloc = [
        float(t["peak_vram_allocated_mb"])
        for t in trials
        if t["peak_vram_allocated_mb"] is not None
    ]
    all_resv = [
        float(t["peak_vram_reserved_mb"])
        for t in trials
        if t["peak_vram_reserved_mb"] is not None
    ]

    return {
        "condition": condition,
        "cold": _agg_split(cold_trials),
        "warm": _agg_split(warm_trials),
        "peak_vram_allocated_mb": max(all_alloc) if all_alloc else None,
        "peak_vram_reserved_mb": max(all_resv) if all_resv else None,
        "failure_count": sum(int(t["failure_count"]) for t in trials),
        "manual_finish_cancelled_count": sum(
            int(t["manual_finish_cancelled_count"]) for t in trials
        ),
        "disabled_auto_preview_respected": all(
            bool(t["disabled_auto_preview_respected"]) for t in trials
        ),
    }


def _aggregate_quality_report(
    representative_steps: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    total = len(representative_steps)
    if total == 0:
        return {
            "total_steps": 0,
            "exact_count_3_rate": 0.0,
            "duplicate_count": 0,
            "contradiction_count": 0,
            "language_match_rate": 0.0,
            "empty_global_object_leak_count": 0,
            "fallback_count": 0,
            "fallback_rate": 0.0,
            "non_fallback_count": 0,
            "non_fallback_passed_count": 0,
            "non_fallback_pass_rate": 0.0,
            "non_fallback_conditional_pass_rate": None,
            "json_repaired_count": 0,
            "all_passed": False,
            "steps": [],
        }

    exact3 = sum(1 for s in representative_steps if s["quality"]["exact_count_3"])
    dups = sum(int(s["quality"]["duplicate_count"]) for s in representative_steps)
    contras = sum(int(s["quality"]["contradiction_count"]) for s in representative_steps)
    lang_ok = sum(1 for s in representative_steps if s["quality"]["language_match"])
    obj_leaks = sum(
        1 for s in representative_steps if s["quality"]["empty_global_object_leak"]
    )
    fallback_count = sum(
        1 for s in representative_steps if bool(s.get("fallback_used", False))
    )
    non_fallback_steps = [
        s for s in representative_steps if not bool(s.get("fallback_used", False))
    ]
    non_fallback_count = len(non_fallback_steps)
    non_fallback_passed_count = sum(
        1 for s in non_fallback_steps if bool(s["quality"]["passed"])
    )
    non_fallback_conditional_pass_rate = (
        round(non_fallback_passed_count / non_fallback_count, 4)
        if non_fallback_count > 0
        else None
    )
    json_repaired_count = sum(
        1 for s in representative_steps if bool(s.get("json_repaired", False))
    )
    all_passed = all(bool(s["quality"]["passed"]) for s in representative_steps)

    return {
        "total_steps": total,
        "exact_count_3_rate": round(exact3 / total, 4),
        "duplicate_count": dups,
        "contradiction_count": contras,
        "language_match_rate": round(lang_ok / total, 4),
        "empty_global_object_leak_count": obj_leaks,
        "fallback_count": fallback_count,
        "fallback_rate": round(fallback_count / total, 4),
        "non_fallback_count": non_fallback_count,
        "non_fallback_passed_count": non_fallback_passed_count,
        "non_fallback_pass_rate": round(non_fallback_passed_count / total, 4),
        "non_fallback_conditional_pass_rate": non_fallback_conditional_pass_rate,
        "json_repaired_count": json_repaired_count,
        "all_passed": all_passed,
        "steps": list(representative_steps),
    }


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    real_gpu = manifest["real_gpu_verified"]
    exec_mode = manifest["execution_mode"]
    gpu = manifest["gpu"]
    lines = [
        "# Issue #158 Prompt Suggestion & Single-GPU Sharing Benchmark Summary",
        "",
    ]
    if not real_gpu:
        lines.extend(
            [
                "> [!NOTE]",
                f"> Execution mode is `{exec_mode}` (`real_gpu_verified=False`). "
                "Timings reflect CPU stub + local offline suggester execution, NOT real NVIDIA A100/H100 GPU latency or VRAM.",
                "",
            ]
        )

    lines.extend(
        [
            "## Configuration & Provenance",
            "",
            f"- Issue: `#{manifest['issue']}`",
            f"- Timestamp (UTC): `{manifest['timestamp_utc']}`",
            f"- Git SHA: `{manifest['git_sha']}` (dirty=`{manifest['git_dirty']}`)",
            f"- Execution mode: `{exec_mode}` | `real_gpu_verified={real_gpu}`",
            f"- Device: `{gpu['device_name']}` (CUDA available=`{gpu['available']}`)",
            f"- Image model: `{manifest['config']['model_id']}` (`model_revision={manifest['model_revision']}`)",
            f"- Prompt LLM: `{manifest['config']['llm_model_id']}` "
            f"(backend=`{manifest['config']['llm_backend']}`, "
            f"revision=`{manifest['auxiliary_model_revisions']['prompt_llm']['revision']}`, "
            f"quantization=`{manifest['config']['llm_quantization']}`, dtype=`{manifest['config']['dtype']}`, "
            f"local_files_only=`{manifest['config'].get('local_files_only', False)}`)",
            f"- Canvas size: `{manifest['config']['size']}x{manifest['config']['size']}` | "
            f"Seed: `{manifest['config']['seed']}` | Warm repeats: `{manifest['config']['repeats']}`",
            "",
            "## 3-Way GPU-Sharing Comparison (Warm Trials)",
            "",
            "| Condition | Input Confirm -> 3 Chips Median / P95 (ms) | Draw Resume -> Preview Median / P95 (ms) | Manual Finish Cancelled | Coalesced Previews | Peak VRAM Alloc (MB) | Failures |",
            "| --- | --- | --- | ---: | ---: | --- | ---: |",
        ]
    )

    def _fmt_med_p95(block: dict[str, Any]) -> str:
        if block["count"] == 0 or block["median"] is None:
            return "N/A"
        return f"{block['median']:.2f} / {block['p95']:.2f}"

    for cid in manifest["config"]["conditions"]:
        c = manifest["conditions"][cid]
        w = c["warm"]
        vram_str = (
            f"{w['peak_vram_allocated_mb']:.1f}"
            if w["peak_vram_allocated_mb"] is not None
            else "N/A (CPU)"
        )
        lines.append(
            f"| `{cid}` | {_fmt_med_p95(w['input_confirm_to_chips_ms'])} | "
            f"{_fmt_med_p95(w['draw_resume_to_preview_ms'])} | "
            f"{w['manual_finish_cancelled_count']} | "
            f"{w['auto_preview_coalesced_count']} | "
            f"{vram_str} | {w['failure_count']} |"
        )

    lines.extend(["", "## Cold vs Warm Latency Split", ""])
    for cid in manifest["config"]["conditions"]:
        c = manifest["conditions"][cid]
        cold_c = _fmt_med_p95(c["cold"]["input_confirm_to_chips_ms"])
        warm_c = _fmt_med_p95(c["warm"]["input_confirm_to_chips_ms"])
        cold_r = _fmt_med_p95(c["cold"]["draw_resume_to_preview_ms"])
        warm_r = _fmt_med_p95(c["warm"]["draw_resume_to_preview_ms"])
        lines.append(
            f"- `{cid}`: chips cold=`{cold_c}` ms vs warm=`{warm_c}` ms | "
            f"draw-resume preview cold=`{cold_r}` ms vs warm=`{warm_r}` ms"
        )

    q = manifest["quality_report"]
    total_steps = int(q["total_steps"])
    passed_steps = sum(1 for s in q["steps"] if bool(s["quality"]["passed"]))
    fallback_count = int(q.get("fallback_count", 0))
    fallback_rate = float(q.get("fallback_rate", 0.0))
    non_fallback_count = int(q.get("non_fallback_count", total_steps - fallback_count))
    non_fallback_passed_count = int(q.get("non_fallback_passed_count", 0))
    non_fallback_pass_rate = float(q.get("non_fallback_pass_rate", 0.0))
    json_repaired_count = int(q.get("json_repaired_count", 0))
    if non_fallback_count > 0:
        within_non_fb = (
            f"{non_fallback_passed_count}/{non_fallback_count} "
            f"({(non_fallback_passed_count / non_fallback_count) * 100:.1f}%)"
        )
    else:
        within_non_fb = "0/0 (N/A)"

    lines.extend(
        [
            "",
            "## Suggestion Quality Checks (JP + EN Scripted Sequence)",
            "",
            f"- Total steps evaluated: `{total_steps}`",
            f"- Overall quality checks passed (incl. fallback): `{passed_steps}/{total_steps}` (`all_passed={q['all_passed']}`)",
            f"- Heuristic fallback rate: `{fallback_count}/{total_steps} ({fallback_rate * 100:.1f}%)`",
            f"- Non-fallback (real output) pass rate: `{non_fallback_passed_count}/{total_steps} ({non_fallback_pass_rate * 100:.1f}%)` "
            f"| non-fallback steps: `{non_fallback_count}/{total_steps}` | within non-fallback: `{within_non_fb}`",
            f"- JSON repaired steps: `{json_repaired_count}/{total_steps}`",
            f"- Exact 3-chip rate: `{q['exact_count_3_rate'] * 100:.1f}%`",
            f"- Duplicate count: `{q['duplicate_count']}`",
            f"- Contradiction count: `{q['contradiction_count']}`",
            f"- Language match rate: `{q['language_match_rate'] * 100:.1f}%`",
            f"- Empty global object leaks: `{q['empty_global_object_leak_count']}`",
            "",
            "| Step | Field | Material | Current Text | 3 Suggestions | Fallback Used | JSON Repaired | Quality |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for step in q["steps"]:
        chips = " / ".join(step["suggestions"]).replace("|", "\\|")
        fb_used = bool(step.get("fallback_used", False))
        fb_reason = step.get("fallback_reason")
        if fb_used:
            reason_clean = str(fb_reason).replace("|", "\\|") if fb_reason else None
            fb_cell = f"`yes` ({reason_clean})" if reason_clean else "`yes`"
        else:
            fb_cell = "`no`"
        repaired_cell = "`yes`" if bool(step.get("json_repaired", False)) else "`no`"
        passed = bool(step["quality"]["passed"])
        if fb_used:
            status = "PASS (fallback)" if passed else "FAIL (fallback)"
        else:
            status = "PASS" if passed else "FAIL"
        lines.append(
            f"| `{step['step_id']}` | `{step['field_kind']}` | `{step['material_name']}` | "
            f"`{step['current_text']}` | {chips} | {fb_cell} | {repaired_cell} | `{status}` |"
        )

    lines.extend(
        [
            "",
            "## Reproduce Command",
            "",
            "```sh",
            manifest["command_line"],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _build_reproduce_command(config: PromptSuggestionBenchmarkConfig) -> str:
    img_backend, eff_device, llm_backend = _resolve_effective_backends(config)
    cmd = [
        "python3",
        "experiments/benchmark_prompt_suggestions.py",
        "--output-dir",
        str(config.output_dir),
        "--size",
        str(config.size),
        "--seed",
        str(config.seed),
        "--repeats",
        str(config.repeats),
        "--conditions",
        ",".join(config.conditions),
    ]
    if img_backend == "stub":
        cmd.append("--dry-run")
    else:
        cmd.extend(
            [
                "--backend",
                img_backend,
                "--device",
                eff_device,
                "--dtype",
                config.dtype,
                "--llm-backend",
                llm_backend,
                "--llm-model-id",
                config.llm_model_id,
                "--llm-quantization",
                config.llm_quantization,
            ]
        )
    if not config.warmup:
        cmd.append("--no-warmup")
    if config.local_files_only:
        cmd.append("--local-files-only")
    if config.model_revision:
        cmd.extend(["--model-revision", config.model_revision])
    if config.llm_model_revision:
        cmd.extend(["--llm-model-revision", config.llm_model_revision])
    return shlex.join(cmd)


def run_prompt_suggestion_benchmark(
    config: PromptSuggestionBenchmarkConfig,
    *,
    command_line: str | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    """Run the controlled 3-way Issue #158 benchmark and emit JSON/MD/PNG artifacts."""
    validate_config(config)

    img_backend, eff_device, llm_backend = _resolve_effective_backends(config)
    is_dry_run = img_backend == "stub"
    is_cuda = (not is_dry_run) and eff_device.startswith("cuda")

    git_sha, git_dirty = _git_info()
    out_dir = Path(config.output_dir)
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    run_id = config.run_id or (
        f"issue158-{config.size}-s{config.seed}-"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    cmd_str = command_line or _build_reproduce_command(config)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": 158,
        "status": "running",
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "command_line": cmd_str,
        "execution_mode": "dry_run" if is_dry_run else "gpu_diffusers",
        "real_gpu_verified": False,
        "disclaimer": (
            "CPU dry-run stub benchmark — NOT real NVIDIA A100/H100 GPU latency or VRAM."
            if is_dry_run
            else None
        ),
        "config": {
            "backend": img_backend,
            "device": eff_device,
            "dtype": config.dtype,
            "size": config.size,
            "seed": config.seed,
            "repeats": config.repeats,
            "warmup": config.warmup,
            "conditions": list(config.conditions),
            "model_id": config.model_id,
            "requested_model_revision": config.model_revision,
            "llm_backend": llm_backend,
            "llm_model_id": config.llm_model_id,
            "requested_llm_model_revision": config.llm_model_revision,
            "llm_quantization": config.llm_quantization,
            "hold_timeout_ms": config.hold_timeout_ms,
            "preview_steps": config.preview_steps,
            "finish_steps": config.finish_steps,
            "strength": config.strength,
            "local_files_only": config.local_files_only,
        },
        "environment": _collect_environment_info(),
        "gpu": {
            "available": False,
            "device": "cpu-stub" if is_dry_run else eff_device,
            "device_name": "cpu-stub" if is_dry_run else "unknown",
            "policy_matched": None,
            "driver_version": None,
            "total_memory_mb": None,
        },
        "model_revision": None,
        "auxiliary_model_revisions": {},
        "timing_method": "perf_counter_stub" if is_dry_run else "cuda_event",
        "conditions": {},
        "quality_report": {},
        "comparison": {},
        "invariants": {},
        "artifacts": {},
        "error": None,
    }

    image_engine: Any = None
    suggester: Any = None

    try:
        # Strict CUDA availability & GPU policy check BEFORE touching models when diffusers/cuda requested.
        if not is_dry_run and is_cuda:
            try:
                import torch  # type: ignore[import-not-found]
            except ImportError as exc:
                raise InferenceRuntimeError(
                    f"PyTorch is required for --backend diffusers --device cuda: {exc}",
                    stage="gpu_check",
                ) from exc
            if not torch.cuda.is_available():
                raise EnvironmentPolicyError(
                    "CUDA was requested (--backend diffusers --device cuda), "
                    "but no CUDA GPU is available on this host. Pass --dry-run on CPU.",
                    stage="gpu_check",
                )
            gpu_name = str(torch.cuda.get_device_name(0))
            matched_policy = check_allowed_gpu_name(gpu_name)
            props = torch.cuda.get_device_properties(0)
            manifest["gpu"] = {
                "available": True,
                "device": eff_device,
                "device_name": gpu_name,
                "policy_matched": matched_policy,
                "driver_version": _query_nvidia_driver_version(),
                "total_memory_mb": round(props.total_memory / (1024.0 * 1024.0), 2),
            }

        # Load image engine (Stub on dry-run, Diffusers on GPU)
        presets = load_inference_presets()
        eng_cfg = InferenceEngineConfig(
            backend=img_backend,
            model_id=config.model_id,
            model_revision=config.model_revision,
            dtype=config.dtype,
            device=eff_device,
            local_files_only=config.local_files_only,
        )
        image_engine = (
            StubInferenceEngine(eng_cfg)
            if img_backend == "stub"
            else DiffusersInferenceEngine(eng_cfg)
        )
        img_meta = image_engine.load()

        # Load local prompt suggester (Heuristic on dry-run, LocalTransformers on GPU)
        if llm_backend == "heuristic":
            suggester = HeuristicLocalPromptSuggester()
            suggester.load()
        else:
            llm_cfg = LocalTransformersSuggesterConfig(
                model_id=config.llm_model_id,
                model_revision=config.llm_model_revision,
                device=eff_device,
                dtype=config.dtype,
                quantization=config.llm_quantization,
                local_files_only=config.local_files_only,
                enforce_gpu_policy=is_cuda,
            )
            suggester = LocalTransformersPromptSuggester(llm_cfg)
            suggester.load()

        # Resolve HF provenance honestly: strictly None on CPU dry-run, resolved SHA on CUDA.
        if is_dry_run:
            resolved_model_rev = None
        else:
            resolved_model_rev = img_meta.model_revision or resolve_hf_commit_hash(
                img_meta.model_id,
                requested_revision=config.model_revision,
                pipe=getattr(image_engine, "_pipe", None),
            )
        manifest["model_revision"] = resolved_model_rev

        lcm_lora_repo = presets.preview.lcm_lora_repo if presets.preview.lcm_lora_enabled else None
        taesdxl_repo = eng_cfg.preview_tiny_vae_repo if eng_cfg.use_preview_tiny_vae else None
        manifest["auxiliary_model_revisions"] = resolve_benchmark_auxiliary_revisions(
            image_backend=img_backend,
            llm_backend=llm_backend,
            llm_model_id=config.llm_model_id,
            llm_model_revision=config.llm_model_revision,
            llm_quantization=config.llm_quantization,
            dtype=config.dtype,
            llm_suggester=suggester,
            image_engine=image_engine,
            lcm_lora_repo=lcm_lora_repo,
            taesdxl_repo=taesdxl_repo,
        )
        manifest["real_gpu_verified"] = bool(is_cuda and img_meta.gpu_available)

        out_dir.mkdir(parents=True, exist_ok=True)

        # Build shared deterministic potion-bottle sketch fixture
        sketch_img, sketch_rgba = build_potion_bottle_sketch(config.size)
        input_png_path = out_dir / "input_sketch.png"
        write_png_file(input_png_path, config.size, config.size, sketch_rgba, color_type=6)

        # Trial 0 is the dedicated cold warmup trial when warmup is enabled;
        # --no-warmup skips trial 0 (cold.trial_count == 0) and records all
        # 1..repeats trials under warm.
        trial_specs: list[tuple[int, bool]] = []
        if config.warmup:
            trial_specs.append((0, True))
        for rep in range(1, config.repeats + 1):
            trial_specs.append((rep, False))

        representative_steps: list[dict[str, Any]] = []
        condition_preview_rgb: dict[str, bytes] = {}
        condition_finish_rgb: dict[str, bytes] = {}
        artifact_pngs: dict[str, dict[str, str]] = {
            "input_sketch_png": {
                "path": "input_sketch.png",
                "sha256": sha256_file(input_png_path),
            }
        }

        for cond in config.conditions:
            cond_trials: list[dict[str, Any]] = []
            last_preview: ServerRgbaImage | None = None
            last_finish: ServerRgbaImage | None = None

            for trial_idx, is_cold in trial_specs:
                t_rec = _run_condition_trial(
                    condition=cond,
                    trial_index=trial_idx,
                    is_cold=is_cold,
                    sketch=sketch_img,
                    image_engine=image_engine,
                    suggester=suggester,
                    config=config,
                    is_cuda=is_cuda,
                )
                cond_trials.append(t_rec)
                if t_rec["preview_image"] is not None:
                    last_preview = t_rec["preview_image"]
                if t_rec["finish_image"] is not None:
                    last_finish = t_rec["finish_image"]
                if t_rec["step_outputs"] and (
                    cond == "input_priority" or not representative_steps
                ):
                    if not is_cold or trial_idx == trial_specs[-1][0]:
                        representative_steps = t_rec["step_outputs"]

            manifest["conditions"][cond] = _aggregate_condition_trials(cond, cond_trials)

            # Save condition preview & finish RGBA PNGs
            prev_img = last_preview or sketch_img
            fin_img = last_finish or sketch_img
            prev_name = f"preview_{cond}.png"
            fin_name = f"finish_{cond}.png"
            prev_path = out_dir / prev_name
            fin_path = out_dir / fin_name
            write_png_file(prev_path, prev_img.width, prev_img.height, prev_img.pixels, color_type=6)
            write_png_file(fin_path, fin_img.width, fin_img.height, fin_img.pixels, color_type=6)
            artifact_pngs[f"preview_{cond}_png"] = {
                "path": prev_name,
                "sha256": sha256_file(prev_path),
            }
            artifact_pngs[f"finish_{cond}_png"] = {
                "path": fin_name,
                "sha256": sha256_file(fin_path),
            }

            condition_preview_rgb[cond] = composite_rgba_over_rgb(
                ExpRgbaImage(width=prev_img.width, height=prev_img.height, pixels=prev_img.pixels),
                background_rgb=(245, 245, 248),
            )
            condition_finish_rgb[cond] = composite_rgba_over_rgb(
                ExpRgbaImage(width=fin_img.width, height=fin_img.height, pixels=fin_img.pixels),
                background_rgb=(245, 245, 248),
            )

        # Build contact sheet comparing Input + Preview & Finish across all executed conditions
        input_rgb = composite_rgba_over_rgb(
            ExpRgbaImage(width=config.size, height=config.size, pixels=sketch_rgba),
            background_rgb=(245, 245, 248),
        )
        tile_size = min(192, max(64, config.size))
        preview_row: list[tuple[str, bytes | None, int, int]] = [
            ("INPUT", input_rgb, config.size, config.size)
        ]
        finish_row: list[tuple[str, bytes | None, int, int]] = [
            ("INPUT", input_rgb, config.size, config.size)
        ]
        short_labels = {
            "no_suggestions": "NO SUGG",
            "normal_order": "NORMAL",
            "input_priority": "PRIORITY",
        }
        for cond in config.conditions:
            lbl = short_labels.get(cond, cond.upper()[:10])
            preview_row.append((f"{lbl} PREV", condition_preview_rgb[cond], config.size, config.size))
            finish_row.append((f"{lbl} FIN", condition_finish_rgb[cond], config.size, config.size))

        sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(
            [preview_row, finish_row], tile_size=tile_size
        )
        sheet_path = out_dir / "contact_sheet_gpu_sharing.png"
        write_png_file(sheet_path, sheet_w, sheet_h, sheet_rgb, color_type=2)
        artifact_pngs["contact_sheet_png"] = {
            "path": "contact_sheet_gpu_sharing.png",
            "sha256": sha256_file(sheet_path),
            "width": sheet_w,
            "height": sheet_h,
        }

        # Evaluate quality report & pairwise comparison deltas
        quality_report = _aggregate_quality_report(representative_steps)
        manifest["quality_report"] = quality_report

        comparison: dict[str, Any] = {}
        if "normal_order" in manifest["conditions"] and "input_priority" in manifest["conditions"]:
            norm_w = manifest["conditions"]["normal_order"]["warm"]
            prio_w = manifest["conditions"]["input_priority"]["warm"]
            norm_chip = norm_w["input_confirm_to_chips_ms"]["median"]
            prio_chip = prio_w["input_confirm_to_chips_ms"]["median"]
            norm_res = norm_w["draw_resume_to_preview_ms"]["median"]
            prio_res = prio_w["draw_resume_to_preview_ms"]["median"]
            comparison["input_priority_vs_normal_order"] = {
                "chips_median_delta_ms": (
                    round(prio_chip - norm_chip, 3)
                    if (prio_chip is not None and norm_chip is not None)
                    else None
                ),
                "draw_resume_median_delta_ms": (
                    round(prio_res - norm_res, 3)
                    if (prio_res is not None and norm_res is not None)
                    else None
                ),
                "coalesced_previews_in_input_priority": prio_w["auto_preview_coalesced_count"],
            }
        manifest["comparison"] = comparison

        total_failures = sum(
            int(manifest["conditions"][c]["failure_count"]) for c in config.conditions
        )
        total_finish_cancelled = sum(
            int(manifest["conditions"][c]["manual_finish_cancelled_count"])
            for c in config.conditions
        )
        all_disabled_respected = all(
            bool(manifest["conditions"][c]["disabled_auto_preview_respected"])
            for c in config.conditions
        )
        quality_required = any(c != "no_suggestions" for c in config.conditions)
        quality_ok = (not quality_required) or bool(quality_report["all_passed"])

        manifest["invariants"] = {
            "total_failure_count": total_failures,
            "manual_finish_cancelled_count": total_finish_cancelled,
            "all_disabled_auto_preview_respected": all_disabled_respected,
            "quality_checks_passed": quality_ok,
            "all_invariants_passed": (
                total_failures == 0
                and total_finish_cancelled == 0
                and all_disabled_respected
                and quality_ok
            ),
        }

        manifest["status"] = "ok"
        manifest_path = out_dir / "manifest.json"
        summary_path = out_dir / "summary.md"
        manifest["artifacts"] = {
            "output_dir": str(out_dir),
            "manifest_json": "manifest.json",
            "summary_md": "summary.md",
            **artifact_pngs,
        }

        summary_path.write_text(_render_summary_markdown(manifest), encoding="utf-8")
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return EXIT_OK, manifest, manifest_path

    except BaselineError as exc:
        manifest["status"] = "failed"
        manifest["error"] = exc.to_dict()
        return exc.exit_code, manifest, _write_error_manifest(out_dir, manifest)
    except GpuPolicyError as exc:
        err = EnvironmentPolicyError(str(exc), stage="gpu_policy")
        manifest["status"] = "failed"
        manifest["error"] = err.to_dict()
        return EXIT_ENV_POLICY_ERROR, manifest, _write_error_manifest(out_dir, manifest)
    except GpuOutOfMemoryError as exc:
        err = CudaOomError(str(exc), stage="cuda_oom", details=exc.details)
        manifest["status"] = "failed"
        manifest["error"] = err.to_dict()
        return EXIT_CUDA_OOM, manifest, _write_error_manifest(out_dir, manifest)
    except (EngineLoadError, EngineRuntimeError) as exc:
        err = InferenceRuntimeError(str(exc), stage="inference_runtime")
        manifest["status"] = "failed"
        manifest["error"] = err.to_dict()
        return EXIT_RUNTIME_ERROR, manifest, _write_error_manifest(out_dir, manifest)
    except BaseException as exc:
        err = InferenceRuntimeError(f"Unexpected benchmark failure: {exc}", stage="unexpected")
        manifest["status"] = "failed"
        manifest["error"] = err.to_dict()
        return EXIT_RUNTIME_ERROR, manifest, _write_error_manifest(out_dir, manifest)
    finally:
        if suggester is not None:
            try:
                suggester.unload()
            except Exception:
                pass


def _write_error_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path | None:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "manifest.json"
        path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return path
    except Exception:
        return None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Issue #158 3-way GPU-sharing & local prompt suggestion benchmark CLI "
            "(compares no_suggestions, normal_order, and input_priority on identical workload)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for manifest.json, summary.md, and PNG artifacts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--run-id", default=None, help="Optional custom run identifier")
    parser.add_argument(
        "--backend",
        choices=("auto", "diffusers", "stub", "dry-run"),
        default="auto",
        help="Image generation backend (default: auto; use --dry-run on CPU)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency CPU stub + offline heuristic suggester (real_gpu_verified=False)",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Target device for diffusers/transformers backends (default: cuda)",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Floating-point precision for GPU models (default: bf16)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=512,
        help="Square canvas resolution in pixels (default: 512)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of warm benchmark trials per condition (default: 3)",
    )
    parser.add_argument(
        "--no-warmup",
        action="store_true",
        help=(
            "Skip dedicated cold warmup trial 0 "
            "(records all --repeats trials under warm with cold trial_count=0)"
        ),
    )
    parser.add_argument(
        "--conditions",
        default=",".join(ALL_CONDITIONS),
        help=f"Comma-separated conditions to compare (default: {','.join(ALL_CONDITIONS)})",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="SDXL model ID")
    parser.add_argument("--model-revision", default=None, help="Optional SDXL HF revision/SHA")
    parser.add_argument(
        "--llm-backend",
        choices=("auto", "heuristic", "transformers"),
        default="auto",
        help="Local prompt suggester backend (default: auto -> heuristic on dry-run, transformers on GPU)",
    )
    parser.add_argument(
        "--llm-model-id",
        default=DEFAULT_LLM_MODEL_ID,
        help=f"Local HF causal LM ID for suggestions (default: {DEFAULT_LLM_MODEL_ID})",
    )
    parser.add_argument(
        "--llm-model-revision",
        default=None,
        help="Optional local LLM HF revision/SHA",
    )
    parser.add_argument(
        "--llm-quantization",
        choices=VALID_QUANTIZATION_MODES,
        default="none",
        help="Optional local LLM quantization mode (default: none)",
    )
    parser.add_argument(
        "--hold-timeout-ms",
        type=float,
        default=4000.0,
        help="Idle hold auto-release timeout in ms for input_priority (default: 4000.0)",
    )
    parser.add_argument(
        "--preview-steps",
        type=int,
        default=6,
        help="Auto-preview denoising steps (default: 6)",
    )
    parser.add_argument(
        "--finish-steps",
        type=int,
        default=25,
        help="Manual finish denoising steps (default: 25)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.55,
        help="Img2img strength (default: 0.55)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load Hugging Face models strictly from local cache without network access",
    )
    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print compact JSON run summary to stdout",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        conditions = _parse_conditions_csv(args.conditions)
    except ValidationError as exc:
        print(f"ERROR [{exc.error_code}]: {exc.message}", file=sys.stderr)
        return exc.exit_code

    backend = "dry-run" if args.dry_run else args.backend
    device = "cpu" if backend in ("dry-run", "stub") else args.device

    config = PromptSuggestionBenchmarkConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        backend=backend,
        device=device,
        dtype=args.dtype,
        size=args.size,
        seed=args.seed,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        conditions=conditions,
        model_id=args.model_id,
        model_revision=args.model_revision,
        llm_backend=args.llm_backend,
        llm_model_id=args.llm_model_id,
        llm_model_revision=args.llm_model_revision,
        llm_quantization=args.llm_quantization,
        hold_timeout_ms=args.hold_timeout_ms,
        preview_steps=args.preview_steps,
        finish_steps=args.finish_steps,
        strength=args.strength,
        local_files_only=args.local_files_only,
        json_summary=args.json_summary,
    )

    exit_code, manifest, manifest_path = run_prompt_suggestion_benchmark(config)
    if config.json_summary:
        print(
            json.dumps(
                {
                    "status": manifest["status"],
                    "execution_mode": manifest["execution_mode"],
                    "real_gpu_verified": manifest["real_gpu_verified"],
                    "manifest_path": str(manifest_path) if manifest_path else None,
                    "invariants": manifest.get("invariants"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif exit_code == EXIT_OK:
        print(
            f"Completed Issue #158 prompt suggestion benchmark "
            f"({manifest['execution_mode']}, real_gpu_verified={manifest['real_gpu_verified']})"
        )
        print(f"Manifest: {manifest_path}")
        print(f"Summary:  {Path(config.output_dir) / 'summary.md'}")
        print(f"Sheet:    {Path(config.output_dir) / 'contact_sheet_gpu_sharing.png'}")
    else:
        err = manifest.get("error") or {}
        print(
            f"ERROR [{err.get('error_code', 'FAILED')}]: {err.get('message', 'unknown error')}",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
