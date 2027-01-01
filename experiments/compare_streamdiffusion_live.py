#!/usr/bin/env python3
"""Reproducible Issue #108 A/B/C live-preview & StreamDiffusion comparison CLI.

Compares three preview update strategies on identical progressive stroke histories
(`wood_metal`, `floral_lace`, `potion_bottle` — including thin incremental strokes
and eraser strokes), identical seed, `bf16` precision, and separate `512x512` and
`1024x1024` runs (>= 3 warm replays per history plus cold warmup split):

  - Condition A (`A_poll_5s`): 5-second interval polling baseline.
  - Condition B (`B_low_latency_sdxl`): continuous latest-frame dispatch during
    active strokes using standard Diffusers SDXL + LCM-LoRA + TAESDXL + cached
    prompt embeddings, followed by immediate high-detail `pen_up_final` preview
    (full SDXL `AutoencoderKL` VAE, higher steps, latest `edit_revision`).
  - Condition C (`C_stream_batch`): identical latest-frame dispatch feeding
    `SdxlStreamBatchEngine` (multi-timestep batched SDXL UNet with explicit
    `added_cond_kwargs = {"text_embeds": ..., "time_ids": ...}` on CUDA/bf16,
    cached prompt + `added_cond_kwargs`, TAESDXL, `similarity_skip=False`),
    followed by the same high-detail `pen_up_final` preview.

Also runs:
  - Thin-stroke & eraser retention diff check (`similarity_skip=False` vs
    `similarity_skip=True` control probe at threshold 0.98).
  - Cross-layer / cross-project (`#93`) & lifecycle (`stop`, `disconnect`,
    `manual_finish`) reset isolation check (`cross_layer_leak_count == 0`).
  - Conditioning compatibility matrix & optional external `streamdiffusion` probe.

Supports BOTH zero-dependency CPU `--dry-run` / `--backend stub`
(`real_gpu_verified=false`) AND real NVIDIA A100/H100 `--backend diffusers
--device cuda` (`check_allowed_gpu_name`, `bf16`, `torch.cuda.Event`,
`torch.cuda.max_memory_allocated`).

Writes `manifest.json`, `summary.md`, `contact_sheet.png`, per-resolution
`contact_sheet_<size>.png`, and individual PNG outputs under `--output-dir`
(gitignored under `experiments/runs/`, never committed to Git).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time
from typing import Any, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.benchmark_quality_multidiffusion import build_grid_contact_sheet_rgb
from experiments.hf_revision import resolve_hf_commit_hash
from experiments.png_utils import sha256_file, write_png_file
from experiments.sdxl_baseline import (
    BaselineError,
    CudaOomError,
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
)
from server.inference.base import (
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
)
from server.inference.stream_preview import (
    ALL_REPLAY_CONDITIONS,
    CONDITION_A_POLL_5S,
    CONDITION_B_LOW_LATENCY_SDXL,
    CONDITION_C_STREAM_BATCH,
    DEFAULT_LCM_LORA_REPO,
    DEFAULT_SDXL_MODEL_ID,
    DEFAULT_STREAM_T_INDEX_LIST,
    DEFAULT_TAESDXL_REPO,
    STREAM_CONDITIONING_COMPATIBILITY_MATRIX,
    VALID_CFG_TYPES,
    LatestFrameReplayRunner,
    ReplaySchedulerConfig,
    ReplayTrialMetrics,
    SdxlStreamBatchConfig,
    SdxlStreamBatchEngine,
    StreamConditioningRequest,
    StreamFrameInput,
    StrokeHistorySequence,
    build_stroke_history,
    check_stream_conditioning_support,
    compute_rgb_region_diff,
    probe_external_streamdiffusion,
)

DEFAULT_HISTORIES: tuple[str, ...] = ("wood_metal", "floral_lace", "potion_bottle")
DEFAULT_SIZES: tuple[int, ...] = (512, 1024)
DEFAULT_OUTPUT_DIR = Path("experiments/runs/issue108-stream-live")


@dataclass(frozen=True)
class StreamLiveBenchmarkConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    run_id: str | None = None
    backend: str = "auto"  # "auto" | "diffusers" | "stub" | "dry-run"
    device: str = "cuda"
    dtype: str = "bf16"
    sizes: tuple[int, ...] = DEFAULT_SIZES
    histories: tuple[str, ...] = DEFAULT_HISTORIES
    repeats: int = 3
    warmup: bool = True
    seed: int = 42
    strength: float = 0.55
    preview_steps: int = 6
    pen_up_steps: int = 8
    guidance_scale: float = 1.5
    t_index_list: tuple[int, ...] = DEFAULT_STREAM_T_INDEX_LIST
    cfg_type: str = "initialize"
    model_id: str = DEFAULT_SDXL_MODEL_ID
    model_revision: str | None = None
    variant: str | None = "fp16"
    lcm_lora_repo: str = DEFAULT_LCM_LORA_REPO
    lcm_lora_revision: str | None = None
    taesdxl_repo: str = DEFAULT_TAESDXL_REPO
    use_taesdxl: bool = True
    local_files_only: bool = False
    stroke_interval_ms: float = 180.0
    poll_interval_ms: float = 5000.0
    transport_overhead_ms: float = 40.0
    similarity_threshold: float = 0.98
    probe_external_streamdiffusion: bool = True
    json_summary: bool = False


def _parse_int_csv(raw: str, *, flag: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValidationError(f"{flag} must not be empty.", stage="validate_config")
    out: list[int] = []
    for p in parts:
        try:
            out.append(int(p))
        except ValueError as exc:
            raise ValidationError(
                f"Invalid integer '{p}' in {flag}.", stage="validate_config"
            ) from exc
    return tuple(out)


def _parse_str_csv(raw: str, *, flag: str) -> tuple[str, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValidationError(f"{flag} must not be empty.", stage="validate_config")
    return tuple(parts)


def validate_stream_live_config(config: StreamLiveBenchmarkConfig) -> None:
    if config.backend not in ("auto", "diffusers", "stub", "dry-run"):
        raise ValidationError(
            f"Unsupported --backend '{config.backend}'.", stage="validate_config"
        )
    if config.dtype not in VALID_DTYPES:
        raise ValidationError(
            f"Unsupported --dtype '{config.dtype}' (expected one of {VALID_DTYPES}).",
            stage="validate_config",
        )
    if config.cfg_type not in VALID_CFG_TYPES:
        raise ValidationError(
            f"Unsupported --cfg-type '{config.cfg_type}' (expected one of {VALID_CFG_TYPES}).",
            stage="validate_config",
        )
    if not config.sizes:
        raise ValidationError("At least one resolution in --sizes is required.", stage="validate_config")
    for sz in config.sizes:
        if not (64 <= sz <= 2048):
            raise ValidationError(
                f"Resolution {sz} out of supported range [64, 2048].", stage="validate_config"
            )
    if config.repeats < 1:
        raise ValidationError("--repeats must be >= 1.", stage="validate_config")
    if not (0.0 < config.strength <= 1.0):
        raise ValidationError(
            f"--strength must be in (0.0, 1.0], got {config.strength}.", stage="validate_config"
        )
    if int(config.preview_steps * config.strength) < 1:
        raise ValidationError(
            f"Effective preview steps int({config.preview_steps} * {config.strength}) < 1.",
            stage="validate_config",
        )
    if int(config.pen_up_steps * config.strength) < 1:
        raise ValidationError(
            f"Effective pen-up steps int({config.pen_up_steps} * {config.strength}) < 1.",
            stage="validate_config",
        )
    for h_id in config.histories:
        if h_id not in DEFAULT_HISTORIES:
            raise ValidationError(
                f"Unknown history '{h_id}' (expected subset of {DEFAULT_HISTORIES}).",
                stage="validate_config",
            )
    if not config.t_index_list:
        raise ValidationError("--t-index-list must not be empty.", stage="validate_config")
    for i, idx in enumerate(config.t_index_list):
        if not (0 <= idx < 50):
            raise ValidationError(
                f"t_index_list entry {idx} must be in [0, 49].", stage="validate_config"
            )
        if i > 0 and idx <= config.t_index_list[i - 1]:
            raise ValidationError(
                f"--t-index-list must be strictly increasing, got {config.t_index_list}.",
                stage="validate_config",
            )


def _resolve_effective_backend(config: StreamLiveBenchmarkConfig) -> tuple[str, str]:
    if config.backend in ("dry-run", "stub"):
        return "stub", "cpu"
    if config.backend == "diffusers":
        return "diffusers", config.device
    # "auto": prefer diffusers on cuda if torch+cuda available, else fail loudly unless --dry-run
    return "diffusers", config.device


def resolve_stream_model_revision(
    *,
    backend: str,
    real_gpu_verified: bool,
    model_id: str,
    requested_revision: str | None = None,
    load_info: dict[str, Any] | None = None,
    engine: Any = None,
    cache_dir: str | Path | None = None,
) -> str | None:
    """Resolve base SDXL commit SHA on real Diffusers/CUDA runs (strictly None on CPU stub/dry-run)."""
    if backend != "diffusers" or not real_gpu_verified:
        return None
    if isinstance(load_info, dict):
        from_info = load_info.get("model_revision")
        if isinstance(from_info, str) and from_info.strip():
            return from_info.strip()
    pipe = getattr(engine, "_pipe", None) if engine is not None else None
    rev = resolve_hf_commit_hash(
        model_id,
        requested_revision=requested_revision,
        pipe=pipe,
        cache_dir=cache_dir,
    )
    return str(rev) if rev else None


def resolve_stream_auxiliary_revisions(
    *,
    backend: str,
    real_gpu_verified: bool,
    lcm_lora_repo: str | None,
    lcm_lora_revision: str | None = None,
    lcm_lora_loaded: bool = False,
    taesdxl_repo: str | None = None,
    taesdxl_loaded: bool = False,
    taesdxl_vae: Any = None,
    cache_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve auxiliary HF commit SHAs (`lcm_lora_sdxl`, `taesdxl`) on real Diffusers/CUDA runs.

    Stays strictly `None` (`loaded=False`) on CPU `--dry-run` / `--backend stub`, and keeps
    `revision=None` for any auxiliary model not loaded in the run.
    """
    is_real_diffusers = backend == "diffusers" and bool(real_gpu_verified)
    lcm_rev = (
        resolve_hf_commit_hash(
            lcm_lora_repo,
            requested_revision=lcm_lora_revision,
            cache_dir=cache_dir,
        )
        if (is_real_diffusers and lcm_lora_repo and lcm_lora_loaded)
        else None
    )
    taesdxl_rev = (
        resolve_hf_commit_hash(
            taesdxl_repo,
            pipe=taesdxl_vae,
            cache_dir=cache_dir,
        )
        if (is_real_diffusers and taesdxl_repo and taesdxl_loaded)
        else None
    )
    return {
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_lora_loaded) if is_real_diffusers else False,
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(taesdxl_loaded) if is_real_diffusers else False,
        },
    }


def _build_run_id(config: StreamLiveBenchmarkConfig) -> str:
    if config.run_id:
        return config.run_id
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sizes_tag = "-".join(str(s) for s in config.sizes)
    digest = hashlib.sha256(
        f"{sizes_tag}|{config.seed}|{config.strength}|{config.cfg_type}|{config.t_index_list}".encode("utf-8")
    ).hexdigest()[:8]
    return f"issue108-stream-{sizes_tag}-{stamp}-{digest}"


def _build_reproduce_command(config: StreamLiveBenchmarkConfig) -> str:
    eff_backend, eff_device = _resolve_effective_backend(config)
    cmd = [
        "python3",
        "experiments/compare_streamdiffusion_live.py",
        "--output-dir",
        str(config.output_dir),
        "--sizes",
        ",".join(str(s) for s in config.sizes),
        "--histories",
        ",".join(config.histories),
        "--repeats",
        str(config.repeats),
        "--seed",
        str(config.seed),
        "--strength",
        f"{config.strength:g}",
        "--preview-steps",
        str(config.preview_steps),
        "--pen-up-steps",
        str(config.pen_up_steps),
        "--guidance-scale",
        f"{config.guidance_scale:g}",
        "--t-index-list",
        ",".join(str(i) for i in config.t_index_list),
        "--cfg-type",
        config.cfg_type,
        "--dtype",
        config.dtype,
    ]
    if eff_backend == "stub":
        cmd.append("--dry-run")
    else:
        cmd.extend(["--backend", "diffusers", "--device", eff_device])
    if not config.use_taesdxl:
        cmd.append("--no-taesdxl")
    if not config.warmup:
        cmd.append("--no-warmup")
    if config.local_files_only:
        cmd.append("--local-files-only")
    return shlex.join(cmd)


def _evaluate_thin_stroke_and_eraser_retention(
    engine: SdxlStreamBatchEngine,
    histories: Sequence[StrokeHistorySequence],
    *,
    seed: int,
    strength: float,
    similarity_threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, dict[int, bytes]]]:
    """Verify thin strokes & erasers are NEVER skipped when `similarity_skip=False`.

    Also computes the cosine similarity control check showing whether an upstream
    `similarity_skip=True` filter (`threshold=0.98`) would have silently dropped them.
    """
    records: list[dict[str, Any]] = []
    captured_frames: dict[str, dict[int, bytes]] = {}

    for hist in histories:
        engine.reset_stream_state(reason=f"retention_check:{hist.history_id}")
        hist_caps: dict[int, bytes] = {}
        prev_in_rgb: bytes | None = None
        prev_out_rgb: bytes | None = None

        for fr in hist.frames:
            frame_in = StreamFrameInput(
                rgb_bytes=fr.rgb_bytes,
                width=hist.width,
                height=hist.height,
                prompt=hist.prompt,
                negative_prompt=hist.negative_prompt,
                project_id=hist.project_id,
                layer_id=hist.layer_id,
                edit_revision=fr.edit_revision,
                settings_version=1,
                seed=seed,
                strength=strength,
                timestamp_ms=fr.timestamp_ms,
                is_pen_up=fr.is_pen_up,
                stroke_kind=fr.stroke_kind,
            )
            # Flush so emitted output corresponds to the EXACT edit_revision being inspected
            out = engine.flush_latest_frame(frame_in)
            assert out.rgb_bytes is not None
            hist_caps[fr.frame_index] = out.rgb_bytes

            if prev_in_rgb is not None and prev_out_rgb is not None and (
                fr.is_small_incremental_edit or fr.is_eraser_stroke
            ):
                diff = compute_rgb_region_diff(
                    prev_in_rgb, fr.rgb_bytes, prev_out_rgb, out.rgb_bytes
                )
                would_skip_with_sim_filter = (
                    diff["input_cosine_similarity"] >= similarity_threshold
                )
                records.append(
                    {
                        "history_id": hist.history_id,
                        "resolution": f"{hist.width}x{hist.height}",
                        "frame_index": fr.frame_index,
                        "step_id": fr.step_id,
                        "stroke_kind": fr.stroke_kind,
                        "is_eraser_stroke": fr.is_eraser_stroke,
                        "skipped_under_default_similarity_skip_false": out.skipped,
                        "would_be_skipped_by_similarity_filter_0p98": would_skip_with_sim_filter,
                        "emitted_edit_revision": out.emitted_edit_revision,
                        "expected_edit_revision": fr.edit_revision,
                        "exact_revision_matched": out.emitted_edit_revision == fr.edit_revision,
                        **diff,
                    }
                )
            prev_in_rgb = fr.rgb_bytes
            prev_out_rgb = out.rgb_bytes

        captured_frames[hist.history_id] = hist_caps

    return records, captured_frames


def _evaluate_isolation_checks(
    engine: SdxlStreamBatchEngine,
    histories: Sequence[StrokeHistorySequence],
    *,
    seed: int,
    strength: float,
) -> dict[str, Any]:
    """Verify 0 cross-layer / cross-project (#93) / lifecycle reset leaks."""
    events: list[dict[str, Any]] = []
    leaks = 0

    for idx, hist in enumerate(histories):
        # Test explicit lifecycle reset triggers between contexts
        if idx == 1:
            rec = engine.reset_stream_state(reason="stop")
            events.append({"event": "reset_stop", "epoch": rec.epoch, "cleared_slots": rec.cleared_slots})
        elif idx == 2:
            rec = engine.reset_stream_state(reason="disconnect", clear_prompt_cache=True)
            events.append({
                "event": "reset_disconnect",
                "epoch": rec.epoch,
                "cleared_slots": rec.cleared_slots,
                "cleared_prompt_cache": rec.cleared_prompt_cache,
            })

        fr0 = hist.frames[0]
        fr1 = hist.frames[-1]
        for fr in (fr0, fr1):
            out = engine.process_frame(
                StreamFrameInput(
                    rgb_bytes=fr.rgb_bytes,
                    width=hist.width,
                    height=hist.height,
                    prompt=hist.prompt,
                    negative_prompt=hist.negative_prompt,
                    project_id=hist.project_id,
                    layer_id=hist.layer_id,
                    edit_revision=fr.edit_revision,
                    settings_version=1,
                    seed=seed,
                    strength=strength,
                )
            )
            leaked = (out.project_id != hist.project_id) or (out.layer_id != hist.layer_id)
            if leaked:
                leaks += 1
            events.append(
                {
                    "history_id": hist.history_id,
                    "expected_project_id": hist.project_id,
                    "expected_layer_id": hist.layer_id,
                    "emitted_project_id": out.project_id,
                    "emitted_layer_id": out.layer_id,
                    "emitted_edit_revision": out.emitted_edit_revision,
                    "stream_epoch": out.stream_epoch,
                    "leaked": leaked,
                }
            )

    fin_rec = engine.reset_stream_state(reason="manual_finish")
    events.append({"event": "reset_manual_finish", "epoch": fin_rec.epoch, "cleared_slots": fin_rec.cleared_slots})

    return {
        "cross_layer_or_project_leak_count": leaks,
        "passed": leaks == 0,
        "events": events,
    }


def _evaluate_conditioning_matrix_checks(
    guidance_scale: float,
    cfg_type: str,
) -> list[dict[str, Any]]:
    """Run live `check_stream_conditioning_support` evaluations for Issue #108 §3."""
    cases: list[tuple[str, StreamConditioningRequest]] = [
        (
            "single_material_no_ref",
            StreamConditioningRequest(
                material_count=1,
                has_negative_prompt=True,
                guidance_scale=guidance_scale,
                cfg_type=cfg_type,
            ),
        ),
        (
            "single_material_cfg1p0_neg_prompt",
            StreamConditioningRequest(
                material_count=1,
                has_negative_prompt=True,
                guidance_scale=1.0,
                cfg_type="none",
            ),
        ),
        (
            "multi_material_regional",
            StreamConditioningRequest(
                material_count=3,
                has_material_masks=True,
                has_negative_prompt=True,
                guidance_scale=guidance_scale,
                cfg_type=cfg_type,
            ),
        ),
        (
            "global_reference_image",
            StreamConditioningRequest(
                material_count=1,
                has_global_reference_image=True,
                guidance_scale=guidance_scale,
                cfg_type=cfg_type,
            ),
        ),
        (
            "per_material_reference_image",
            StreamConditioningRequest(
                material_count=2,
                has_material_masks=True,
                has_per_material_reference_image=True,
                guidance_scale=guidance_scale,
                cfg_type=cfg_type,
            ),
        ),
        (
            "lasso_region_mask",
            StreamConditioningRequest(
                material_count=1,
                has_region_mask=True,
                guidance_scale=guidance_scale,
                cfg_type=cfg_type,
            ),
        ),
        (
            "controlnet_enabled",
            StreamConditioningRequest(
                material_count=1,
                has_controlnet=True,
                guidance_scale=guidance_scale,
                cfg_type=cfg_type,
            ),
        ),
    ]
    return [
        {"case_id": case_id, **check_stream_conditioning_support(req).to_dict()}
        for case_id, req in cases
    ]


def _build_adoption_assessment(
    resolutions_report: dict[str, Any],
    *,
    real_gpu_verified: bool,
) -> dict[str, Any]:
    """Produce structured Issue #108 A-vs-B and B-vs-C adoption assessment."""
    per_res: dict[str, Any] = {}
    for size_key, res_data in resolutions_report.items():
        conds = res_data["conditions"]
        a_warm = conds[CONDITION_A_POLL_5S]["warm_trials"]
        b_warm = conds[CONDITION_B_LOW_LATENCY_SDXL]["warm_trials"]
        c_warm = conds[CONDITION_C_STREAM_BATCH]["warm_trials"]
        if a_warm.get("trial_count", 0) == 0:
            a_warm = conds[CONDITION_A_POLL_5S]["all_trials"]
            b_warm = conds[CONDITION_B_LOW_LATENCY_SDXL]["all_trials"]
            c_warm = conds[CONDITION_C_STREAM_BATCH]["all_trials"]

        a_e2d = float(a_warm["edit_to_display_ms"]["median"])
        b_e2d = float(b_warm["edit_to_display_ms"]["median"])
        c_e2d = float(c_warm["edit_to_display_ms"]["median"])
        b_gpu = float(b_warm["gpu_ms"]["median"])
        c_gpu = float(c_warm["gpu_ms"]["median"])
        b_s2d = float(b_warm["send_to_display_ms"]["median"])
        c_s2d = float(c_warm["send_to_display_ms"]["median"])
        b_pen = float(b_warm["pen_up_to_final_ms"]["median"])
        c_pen = float(c_warm["pen_up_to_final_ms"]["median"])
        b_fps = float(b_warm["displayed_fps"]["median"])
        c_fps = float(c_warm["displayed_fps"]["median"])

        b_vs_a_e2d_reduction_ms = round(a_e2d - b_e2d, 3)
        c_vs_b_gpu_speedup = round(b_gpu / max(1e-6, c_gpu), 3) if c_gpu > 0 else 1.0
        c_vs_b_s2d_delta_ms = round(c_s2d - b_s2d, 3)
        c_vs_b_e2d_delta_ms = round(c_e2d - b_e2d, 3)
        c_vs_b_pen_up_delta_ms = round(c_pen - b_pen, 3)

        if not real_gpu_verified:
            verdict = "provisional_cpu_dry_run_only"
            rationale = (
                "CPU stub dry-run verifies pipeline contracts and invariants only; "
                "run --backend diffusers --device cuda on NVIDIA A100/H100 for adoption verdict."
            )
        else:
            c_beats_b_speed = (c_gpu < b_gpu * 0.90) or (c_s2d < b_s2d * 0.90)
            pen_up_preserved = c_pen <= b_pen * 1.10 + 25.0
            invariants_ok = (
                int(c_warm["final_frame_missing_count"]) == 0
                and int(c_warm["cross_layer_leak_count"]) == 0
            )
            if c_beats_b_speed and pen_up_preserved and invariants_ok:
                verdict = "adopt_condition_c_for_single_material_with_b_fallback"
                rationale = (
                    f"Condition C reduced median GPU frame latency from {b_gpu:.1f} ms to "
                    f"{c_gpu:.1f} ms ({c_vs_b_gpu_speedup:.2f}x) and raised displayed FPS from "
                    f"{b_fps:.2f} to {c_fps:.2f} while keeping pen_up_to_final_ms at {c_pen:.1f} ms "
                    f"(vs B {b_pen:.1f} ms) with 0 missing finals and 0 leaks. Keep B fallback for "
                    "multi-material/reference/lasso requests."
                )
            else:
                verdict = "adopt_condition_b_low_latency_sdxl"
                rationale = (
                    f"Condition B already cuts edit_to_display_ms by {b_vs_a_e2d_reduction_ms:.1f} ms vs A "
                    f"while Condition C GPU delta ({b_gpu:.1f} ms -> {c_gpu:.1f} ms, {c_vs_b_gpu_speedup:.2f}x) "
                    "is too small to justify extra Stream Batch pipeline lag or complexity."
                )

        per_res[size_key] = {
            "verdict": verdict,
            "rationale": rationale,
            "a_median_edit_to_display_ms": a_e2d,
            "b_median_edit_to_display_ms": b_e2d,
            "c_median_edit_to_display_ms": c_e2d,
            "b_vs_a_edit_to_display_reduction_ms": b_vs_a_e2d_reduction_ms,
            "b_median_gpu_ms": b_gpu,
            "c_median_gpu_ms": c_gpu,
            "c_vs_b_gpu_speedup": c_vs_b_gpu_speedup,
            "c_vs_b_send_to_display_delta_ms": c_vs_b_s2d_delta_ms,
            "c_vs_b_edit_to_display_delta_ms": c_vs_b_e2d_delta_ms,
            "c_vs_b_pen_up_to_final_delta_ms": c_vs_b_pen_up_delta_ms,
            "b_median_displayed_fps": b_fps,
            "c_median_displayed_fps": c_fps,
        }

    return {
        "real_gpu_verified": real_gpu_verified,
        "per_resolution": per_res,
    }


def _render_summary_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        f"# Issue #108 Live Preview & StreamDiffusion A/B/C Comparison (`{manifest['run_id']}`)",
        "",
    ]
    if not manifest["real_gpu_verified"]:
        lines.extend(
            [
                "> **WARNING (DRY-RUN / CPU STUB)**: Simulated CPU stub output (`real_gpu_verified=false`). "
                "NOT real NVIDIA A100/H100 SDXL / LCM-LoRA / StreamDiffusion timing or image quality.",
                "",
            ]
        )

    gpu = manifest.get("gpu") or {}
    cold = manifest.get("cold_load") or {}
    aux_revs = manifest.get("auxiliary_model_revisions") or {}
    lcm_aux = aux_revs.get("lcm_lora_sdxl") or {}
    tae_aux = aux_revs.get("taesdxl") or {}
    artifacts = manifest.get("artifacts") or {}
    lines.extend(
        [
            f"- **Execution Mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
            f"- **Model**: `{manifest.get('model_id', manifest['parameters']['model_id'])}` (`revision={manifest.get('model_revision')}`)",
            f"- **Auxiliary Models**: `lcm_lora_sdxl` (`{lcm_aux.get('repo_id')}`, `revision={lcm_aux.get('revision')}`, `loaded={lcm_aux.get('loaded')}`), "
            f"`taesdxl` (`{tae_aux.get('repo_id')}`, `revision={tae_aux.get('revision')}`, `loaded={tae_aux.get('loaded')}`)",
            f"- **GPU**: `{gpu.get('device_name', 'unknown')}` | **Dtype**: `{manifest['parameters']['dtype']}`",
            f"- **Cold Load**: total `{cold.get('cold_total_load_ms', 0.0)}` ms "
            f"(base `{cold.get('cold_base_load_ms', 0.0)}` ms, LCM-LoRA `{cold.get('cold_lcm_lora_load_ms', 0.0)}` ms, "
            f"TAESDXL `{cold.get('cold_taesdxl_load_ms', 0.0)}` ms)",
            f"- **StreamDiffusion Config**: `t_index_list={manifest['parameters']['t_index_list']}`, "
            f"`cfg_type={manifest['parameters']['cfg_type']}`, `similarity_skip=False`, "
            f"`taesdxl_loaded={cold.get('taesdxl_loaded', False)}`",
            f"- **Saved PNG Artifacts**: `{artifacts.get('png_count', 0)}`",
            f"- **Invariants**: `final_frame_missing_count={manifest['invariants']['final_frame_missing_count']}`, "
            f"`cross_layer_leak_count={manifest['invariants']['cross_layer_leak_count']}`, "
            f"`stale_rollback_count={manifest['invariants']['stale_rollback_count']}`",
            "",
        ]
    )

    for size_key, res_data in manifest["resolutions"].items():
        lines.extend(
            [
                f"## Resolution `{size_key}x{size_key}` (Warm Trials Median / p95)",
                "",
                "| Condition | Edit->Send med/p95 (ms) | Edit->Disp med/p95 (ms) | Send->Disp med/p95 (ms) | PenUp->Final med/p95 (ms) | Staleness med/p95 (ms) | GPU med/p95 (ms) | FPS med | Dropped med | Peak VRAM (MiB) | Missing Final | Leaks |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cond_id in ALL_REPLAY_CONDITIONS:
            c_block = res_data["conditions"][cond_id]
            w = c_block["warm_trials"]
            if w.get("trial_count", 0) == 0:
                w = c_block["all_trials"]
            lines.append(
                f"| `{cond_id}` | "
                f"{w['edit_to_send_ms']['median']:.1f} / {w['edit_to_send_ms']['p95']:.1f} | "
                f"{w['edit_to_display_ms']['median']:.1f} / {w['edit_to_display_ms']['p95']:.1f} | "
                f"{w['send_to_display_ms']['median']:.1f} / {w['send_to_display_ms']['p95']:.1f} | "
                f"{w['pen_up_to_final_ms']['median']:.1f} / {w['pen_up_to_final_ms']['p95']:.1f} | "
                f"{w['frame_staleness_ms']['median']:.1f} / {w['frame_staleness_ms']['p95']:.1f} | "
                f"{w['gpu_ms']['median']:.1f} / {w['gpu_ms']['p95']:.1f} | "
                f"{w['displayed_fps']['median']:.2f} | "
                f"{w['dropped_frames']['median']:.1f} | "
                f"{w['peak_vram_mib']:.1f} | "
                f"{w['final_frame_missing_count']} | "
                f"{w['cross_layer_leak_count']} |"
            )

        lines.extend(["", f"### Cold vs Warm Split (`{size_key}x{size_key}`)", ""])
        for cond_id in ALL_REPLAY_CONDITIONS:
            c_block = res_data["conditions"][cond_id]
            cold_t = c_block["cold_trials"]
            warm_t = c_block["warm_trials"]
            if cold_t.get("trial_count", 0) > 0 and warm_t.get("trial_count", 0) > 0:
                lines.append(
                    f"- `{cond_id}`: cold GPU median `{cold_t['gpu_ms']['median']:.1f}` ms "
                    f"(pen-up `{cold_t['pen_up_to_final_ms']['median']:.1f}` ms) vs "
                    f"warm GPU median `{warm_t['gpu_ms']['median']:.1f}` ms "
                    f"(pen-up `{warm_t['pen_up_to_final_ms']['median']:.1f}` ms)"
                )
            elif cold_t.get("trial_count", 0) > 0:
                lines.append(
                    f"- `{cond_id}`: cold GPU median `{cold_t['gpu_ms']['median']:.1f}` ms "
                    f"(pen-up `{cold_t['pen_up_to_final_ms']['median']:.1f}` ms); warm trials: n/a"
                )

        assess = manifest["adoption_assessment"]["per_resolution"][size_key]
        lines.extend(
            [
                "",
                f"**Assessment (`{size_key}x{size_key}`)**: `{assess['verdict']}` — {assess['rationale']}",
                "",
            ]
        )

    lines.extend(
        [
            "## Thin-Stroke & Eraser Retention Check (`similarity_skip=False` vs `0.98` filter)",
            "",
            "| Resolution | History | Frame | Kind | CosSim | Skipped (default) | Would Skip @0.98 | Changed-Region L1 | Retained |",
            "| --- | --- | ---: | --- | ---: | --- | --- | ---: | --- |",
        ]
    )
    for rec in manifest["thin_stroke_and_eraser_retention"]:
        lines.append(
            f"| `{rec['resolution']}` | `{rec['history_id']}` | {rec['frame_index']} | "
            f"`{rec['stroke_kind']}` | {rec['input_cosine_similarity']:.6f} | "
            f"{rec['skipped_under_default_similarity_skip_false']} | "
            f"{rec['would_be_skipped_by_similarity_filter_0p98']} | "
            f"{rec['output_changed_region_l1']:.5f} | {rec['output_retained_change']} |"
        )

    lines.extend(
        [
            "",
            "## Conditioning Compatibility Matrix (Condition C -> B Fallback)",
            "",
            "| Feature | Condition C (Stream Batch) | Condition B (SDXL) | Pen-Up Final | Fallback Behavior |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in manifest["compatibility_matrix"]:
        lines.append(
            f"| `{row['feature']}` | `{row['condition_c_stream_batch']}` | "
            f"`{row['condition_b_low_latency_sdxl']}` | `{row['pen_up_final_high_detail']}` | "
            f"{row['fallback_behavior']} |"
        )

    ext = manifest["external_streamdiffusion_probe"]
    lines.extend(
        [
            "",
            "## External `streamdiffusion` Probe",
            "",
            f"- `package_installed`: `{ext.get('package_installed')}`",
            f"- `compatible_with_sdxl`: `{ext.get('compatible_with_sdxl')}`",
            f"- `fallback_engine`: `{ext.get('fallback_engine')}`",
            f"- `error_code`: `{ext.get('error_code')}`",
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


def run_streamdiffusion_live_benchmark(
    config: StreamLiveBenchmarkConfig,
    *,
    engine: SdxlStreamBatchEngine | None = None,
    scheduler_config: ReplaySchedulerConfig | None = None,
) -> tuple[int, dict[str, Any], Path | None]:
    """Run the full Issue #108 A/B/C comparison across resolutions & stroke histories."""
    started_at = datetime.now(timezone.utc).isoformat()
    wall_t0 = time.perf_counter()
    run_id = _build_run_id(config)
    out_dir = config.output_dir

    eff_backend, eff_device = _resolve_effective_backend(config)

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": 108,
        "status": "running",
        "run_id": run_id,
        "started_at_utc": started_at,
        "finished_at_utc": None,
        "execution_mode": "dry_run" if eff_backend == "stub" else "gpu_diffusers",
        "real_gpu_verified": False,
        "model_id": config.model_id,
        "model_revision": None,
        "auxiliary_model_revisions": resolve_stream_auxiliary_revisions(
            backend=eff_backend,
            real_gpu_verified=False,
            lcm_lora_repo=config.lcm_lora_repo,
            lcm_lora_revision=config.lcm_lora_revision,
            lcm_lora_loaded=False,
            taesdxl_repo=config.taesdxl_repo,
            taesdxl_loaded=False,
        ),
        "disclaimer": None,
        "reproduce_command": _build_reproduce_command(config),
        "parameters": {
            "backend": eff_backend,
            "device": eff_device,
            "dtype": config.dtype,
            "sizes": list(config.sizes),
            "histories": list(config.histories),
            "repeats": config.repeats,
            "warmup_enabled": config.warmup,
            "seed": config.seed,
            "strength": config.strength,
            "preview_steps": config.preview_steps,
            "pen_up_steps": config.pen_up_steps,
            "guidance_scale": config.guidance_scale,
            "t_index_list": list(config.t_index_list),
            "cfg_type": config.cfg_type,
            "similarity_skip": False,
            "similarity_threshold_control_probe": config.similarity_threshold,
            "use_taesdxl": config.use_taesdxl,
            "stroke_interval_ms": config.stroke_interval_ms,
            "poll_interval_ms": config.poll_interval_ms,
            "transport_overhead_ms": config.transport_overhead_ms,
            "model_id": config.model_id,
            "model_revision": None,
            "lcm_lora_repo": config.lcm_lora_repo,
            "lcm_lora_revision": None,
            "taesdxl_repo": config.taesdxl_repo,
            "taesdxl_revision": None,
        },
        "environment": _collect_environment_info(),
        "gpu": None,
        "cold_load": None,
        "external_streamdiffusion_probe": None,
        "compatibility_matrix": list(STREAM_CONDITIONING_COMPATIBILITY_MATRIX),
        "compatibility_case_checks": [],
        "resolutions": {},
        "thin_stroke_and_eraser_retention": [],
        "isolation_verification": {},
        "adoption_assessment": {},
        "invariants": {},
        "artifacts": {},
        "error": None,
    }

    try:
        validate_stream_live_config(config)

        if engine is None:
            eng_cfg = SdxlStreamBatchConfig(
                backend=eff_backend,
                device=eff_device,
                dtype=config.dtype,
                model_id=config.model_id,
                model_revision=config.model_revision,
                variant=config.variant,
                lcm_lora_repo=config.lcm_lora_repo,
                lcm_lora_revision=config.lcm_lora_revision,
                taesdxl_repo=config.taesdxl_repo,
                use_taesdxl=config.use_taesdxl,
                local_files_only=config.local_files_only,
                t_index_list=config.t_index_list,
                strength=config.strength,
                guidance_scale=config.guidance_scale,
                cfg_type=config.cfg_type,
                seed=config.seed,
                similarity_skip=False,
                similarity_threshold=config.similarity_threshold,
                condition_b_steps=config.preview_steps,
                condition_b_guidance_scale=config.guidance_scale,
                pen_up_steps=config.pen_up_steps,
                pen_up_guidance_scale=config.guidance_scale,
                pen_up_strength=config.strength,
            )
            active_engine = SdxlStreamBatchEngine(eng_cfg)
        else:
            active_engine = engine

        load_info = active_engine.load()
        gpu_info = dict(load_info.get("gpu") or {})
        if gpu_info.get("available"):
            gpu_info["driver_version"] = _query_nvidia_driver_version()
        manifest["execution_mode"] = str(load_info.get("execution_mode", manifest["execution_mode"]))
        manifest["real_gpu_verified"] = bool(load_info.get("real_gpu_verified", False))
        manifest["disclaimer"] = load_info.get("disclaimer")
        manifest["gpu"] = gpu_info
        manifest["cold_load"] = {
            k: v
            for k, v in load_info.items()
            if k.startswith("cold_") or k in ("taesdxl_loaded", "t_index_list", "lcm_sub_timesteps")
        }

        pipe_obj = getattr(active_engine, "_pipe", None)
        tiny_vae_mgr = getattr(active_engine, "_tiny_vae_mgr", None)
        tiny_vae_obj = getattr(tiny_vae_mgr, "tiny_vae", None) if tiny_vae_mgr is not None else None
        if "lcm_lora_loaded" in load_info:
            lcm_lora_loaded = bool(load_info["lcm_lora_loaded"])
        else:
            lcm_lora_loaded = bool(
                manifest["real_gpu_verified"]
                and config.lcm_lora_repo
                and (
                    (pipe_obj is not None and hasattr(pipe_obj, "load_lora_weights"))
                    or (pipe_obj is None and load_info.get("cold_lcm_lora_load_ms") is not None)
                )
            )
        taesdxl_loaded = bool(load_info.get("taesdxl_loaded", False))

        resolved_model_revision = resolve_stream_model_revision(
            backend=eff_backend,
            real_gpu_verified=manifest["real_gpu_verified"],
            model_id=config.model_id,
            requested_revision=config.model_revision,
            load_info=load_info,
            engine=active_engine,
        )
        auxiliary_model_revisions = resolve_stream_auxiliary_revisions(
            backend=eff_backend,
            real_gpu_verified=manifest["real_gpu_verified"],
            lcm_lora_repo=config.lcm_lora_repo,
            lcm_lora_revision=config.lcm_lora_revision,
            lcm_lora_loaded=lcm_lora_loaded,
            taesdxl_repo=config.taesdxl_repo,
            taesdxl_loaded=taesdxl_loaded,
            taesdxl_vae=tiny_vae_obj,
        )
        manifest["model_id"] = config.model_id
        manifest["model_revision"] = resolved_model_revision
        manifest["auxiliary_model_revisions"] = auxiliary_model_revisions
        manifest["parameters"]["model_revision"] = resolved_model_revision
        manifest["parameters"]["lcm_lora_revision"] = auxiliary_model_revisions["lcm_lora_sdxl"][
            "revision"
        ]
        manifest["parameters"]["taesdxl_revision"] = auxiliary_model_revisions["taesdxl"][
            "revision"
        ]

        if config.probe_external_streamdiffusion:
            manifest["external_streamdiffusion_probe"] = probe_external_streamdiffusion(
                pipe=None, attempt_sdxl_call=False
            )
        else:
            manifest["external_streamdiffusion_probe"] = {
                "package_installed": False,
                "compatible_with_sdxl": False,
                "fallback_engine": "native_sdxl_stream_batch",
                "error_code": "PROBE_SKIPPED_BY_FLAG",
            }

        manifest["compatibility_case_checks"] = _evaluate_conditioning_matrix_checks(
            config.guidance_scale, config.cfg_type
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        outputs_root = out_dir / "outputs"
        outputs_root.mkdir(parents=True, exist_ok=True)

        sched_cfg = scheduler_config or ReplaySchedulerConfig(
            poll_interval_ms=config.poll_interval_ms,
            first_poll_at_ms=config.poll_interval_ms,
            transport_overhead_ms=config.transport_overhead_ms,
        )
        runner = LatestFrameReplayRunner(active_engine, sched_cfg)

        total_missing_finals = 0
        total_leaks = 0
        total_rollbacks = 0
        all_retention_records: list[dict[str, Any]] = []
        last_sheet_bytes: bytes | None = None
        last_sheet_dims: tuple[int, int] = (0, 0)
        contact_sheets_written: dict[str, str] = {}
        png_artifacts: list[dict[str, Any]] = []
        outputs_by_resolution: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
        first_res_histories: tuple[StrokeHistorySequence, ...] | None = None

        def _record_png_artifact(
            png_path: Path,
            *,
            kind: str,
            resolution: str | None = None,
            history_id: str | None = None,
            tag: str | None = None,
        ) -> dict[str, Any]:
            rel = png_path.relative_to(out_dir).as_posix()
            entry: dict[str, Any] = {
                "path": str(png_path),
                "relative_path": rel,
                "sha256": sha256_file(png_path),
                "kind": kind,
            }
            if resolution is not None:
                entry["resolution"] = resolution
            if history_id is not None:
                entry["history_id"] = history_id
            if tag is not None:
                entry["tag"] = tag
            png_artifacts.append(entry)
            return entry

        for size in config.sizes:
            size_key = str(size)
            res_out_dir = outputs_root / f"res_{size}"
            res_out_dir.mkdir(parents=True, exist_ok=True)

            histories = tuple(
                build_stroke_history(
                    h_id, size=size, stroke_interval_ms=config.stroke_interval_ms
                )
                for h_id in config.histories
            )
            if first_res_histories is None:
                first_res_histories = histories

            trials_by_condition: dict[str, list[ReplayTrialMetrics]] = {
                c: [] for c in ALL_REPLAY_CONDITIONS
            }
            trials_by_history: dict[str, dict[str, list[ReplayTrialMetrics]]] = {
                h.history_id: {c: [] for c in ALL_REPLAY_CONDITIONS} for h in histories
            }
            visual_samples: dict[str, dict[str, bytes | None]] = {
                h.history_id: {} for h in histories
            }

            # Cold warmup trial (index 0) + `config.repeats` warm trials (1..repeats)
            trial_specs: list[tuple[int, bool]] = []
            if config.warmup:
                trial_specs.append((0, True))
                for rep in range(1, config.repeats + 1):
                    trial_specs.append((rep, False))
            else:
                for rep in range(1, config.repeats + 1):
                    trial_specs.append((rep, rep == 1))

            for cond_id in ALL_REPLAY_CONDITIONS:
                for hist in histories:
                    for trial_idx, is_cold in trial_specs:
                        metrics = runner.replay_trial(
                            hist,
                            condition=cond_id,
                            trial_index=trial_idx,
                            is_cold_trial=is_cold,
                            seed=config.seed,
                            strength=config.strength,
                        )
                        trials_by_condition[cond_id].append(metrics)
                        trials_by_history[hist.history_id][cond_id].append(metrics)
                        total_missing_finals += metrics.final_frame_missing_count
                        total_leaks += metrics.cross_layer_leak_count
                        total_rollbacks += metrics.stale_rollback_count

                        if not is_cold or trial_idx == trial_specs[-1][0]:
                            visual_samples[hist.history_id][f"{cond_id}_final"] = (
                                metrics.final_output_rgb
                            )
                            visual_samples[hist.history_id][f"{cond_id}_stroke"] = (
                                metrics.last_during_stroke_rgb
                            )

            # Save representative PNG outputs for each history
            res_output_records: dict[str, dict[str, dict[str, Any]]] = {}
            for hist in histories:
                hist_records: dict[str, dict[str, Any]] = {}
                in_path = res_out_dir / f"{hist.history_id}_input_final.png"
                write_png_file(in_path, size, size, hist.frames[-1].rgb_bytes, color_type=2)
                in_entry = _record_png_artifact(
                    in_path,
                    kind="input_final",
                    resolution=size_key,
                    history_id=hist.history_id,
                    tag="input_final",
                )
                hist_records["input_final"] = {
                    "path": in_entry["path"],
                    "relative_path": in_entry["relative_path"],
                    "sha256": in_entry["sha256"],
                }
                for tag, rgb in visual_samples[hist.history_id].items():
                    if rgb is not None:
                        sample_path = res_out_dir / f"{hist.history_id}_{tag}.png"
                        write_png_file(
                            sample_path,
                            size,
                            size,
                            rgb,
                            color_type=2,
                        )
                        sample_entry = _record_png_artifact(
                            sample_path,
                            kind="output_frame",
                            resolution=size_key,
                            history_id=hist.history_id,
                            tag=tag,
                        )
                        hist_records[tag] = {
                            "path": sample_entry["path"],
                            "relative_path": sample_entry["relative_path"],
                            "sha256": sample_entry["sha256"],
                        }
                res_output_records[hist.history_id] = hist_records
            outputs_by_resolution[size_key] = res_output_records

            # Thin-stroke & eraser retention check for this resolution
            ret_records, ret_caps = _evaluate_thin_stroke_and_eraser_retention(
                active_engine,
                histories,
                seed=config.seed,
                strength=config.strength,
                similarity_threshold=config.similarity_threshold,
            )
            all_retention_records.extend(ret_records)

            # Build per-resolution contact sheet PNG
            tile_size = min(256, size)
            sheet_rows: list[list[tuple[str, bytes | None, int, int]]] = []
            for hist in histories:
                vs = visual_samples[hist.history_id]
                prefix = hist.history_id[:4].upper()
                sheet_rows.append(
                    [
                        (f"{prefix} INPUT", hist.frames[-1].rgb_bytes, size, size),
                        (f"{prefix} A 5S", vs.get(f"{CONDITION_A_POLL_5S}_final"), size, size),
                        (
                            f"{prefix} B STROKE",
                            vs.get(f"{CONDITION_B_LOW_LATENCY_SDXL}_stroke")
                            or vs.get(f"{CONDITION_B_LOW_LATENCY_SDXL}_final"),
                            size,
                            size,
                        ),
                        (
                            f"{prefix} C STREAM",
                            vs.get(f"{CONDITION_C_STREAM_BATCH}_stroke")
                            or vs.get(f"{CONDITION_C_STREAM_BATCH}_final"),
                            size,
                            size,
                        ),
                        (
                            f"{prefix} C PENUP",
                            vs.get(f"{CONDITION_C_STREAM_BATCH}_final"),
                            size,
                            size,
                        ),
                    ]
                )
            # Extra row showing thin-stroke & eraser progression on first history
            first_hist = histories[0]
            first_caps = ret_caps.get(first_hist.history_id, {})
            prog_indices = sorted(first_caps.keys())[-5:]
            if prog_indices:
                prog_row: list[tuple[str, bytes | None, int, int]] = []
                for f_idx in prog_indices:
                    fr_obj = next(
                        (f for f in first_hist.frames if f.frame_index == f_idx), None
                    )
                    tag_k = (
                        "ERA"
                        if (fr_obj and fr_obj.is_eraser_stroke)
                        else ("THN" if (fr_obj and fr_obj.is_small_incremental_edit) else "FRM")
                    )
                    prog_row.append((f"F{f_idx} {tag_k}", first_caps[f_idx], size, size))
                sheet_rows.append(prog_row)

            sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(
                sheet_rows, tile_size=tile_size
            )
            sheet_path = out_dir / f"contact_sheet_{size}.png"
            write_png_file(sheet_path, sheet_w, sheet_h, sheet_rgb, color_type=2)
            sheet_entry = _record_png_artifact(
                sheet_path,
                kind="contact_sheet_resolution",
                resolution=size_key,
            )
            contact_sheets_written[size_key] = str(sheet_path)
            last_sheet_bytes = sheet_rgb
            last_sheet_dims = (sheet_w, sheet_h)

            manifest["resolutions"][size_key] = {
                "size": size,
                "histories": list(config.histories),
                "warm_repeats_per_history": config.repeats,
                "warmup_trial_included": config.warmup,
                "conditions": {
                    cond_id: runner.aggregate_trials(trials_by_condition[cond_id])
                    for cond_id in ALL_REPLAY_CONDITIONS
                },
                "by_history": {
                    h_id: {
                        cond_id: runner.aggregate_trials(trials_by_history[h_id][cond_id])
                        for cond_id in ALL_REPLAY_CONDITIONS
                    }
                    for h_id in trials_by_history
                },
                "contact_sheet_png": str(sheet_path),
                "contact_sheet_sha256": sheet_entry["sha256"],
                "output_pngs": res_output_records,
            }

        # Isolation check across projects/layers/stop/disconnect/manual_finish
        iso_size = config.sizes[0]
        iso_histories = first_res_histories or tuple(
            build_stroke_history(
                h_id, size=iso_size, stroke_interval_ms=config.stroke_interval_ms
            )
            for h_id in config.histories
        )
        iso_report = _evaluate_isolation_checks(
            active_engine, iso_histories, seed=config.seed, strength=config.strength
        )
        total_leaks += int(iso_report["cross_layer_or_project_leak_count"])
        manifest["isolation_verification"] = iso_report
        manifest["thin_stroke_and_eraser_retention"] = all_retention_records

        # Top-level contact_sheet.png (mirrors highest resolution contact sheet)
        top_sheet_path = out_dir / "contact_sheet.png"
        top_sheet_entry: dict[str, Any] | None = None
        if last_sheet_bytes is not None:
            write_png_file(
                top_sheet_path,
                last_sheet_dims[0],
                last_sheet_dims[1],
                last_sheet_bytes,
                color_type=2,
            )
            top_sheet_entry = _record_png_artifact(
                top_sheet_path,
                kind="contact_sheet_top",
            )

        manifest["adoption_assessment"] = _build_adoption_assessment(
            manifest["resolutions"],
            real_gpu_verified=manifest["real_gpu_verified"],
        )
        manifest["cache_stats"] = active_engine.cache_stats()
        manifest["invariants"] = {
            "final_frame_missing_count": total_missing_finals,
            "cross_layer_leak_count": total_leaks,
            "stale_rollback_count": total_rollbacks,
            "thin_or_eraser_frames_skipped": sum(
                1
                for r in all_retention_records
                if r["skipped_under_default_similarity_skip_false"]
            ),
            "thin_or_eraser_frames_retained": sum(
                1 for r in all_retention_records if r["output_retained_change"]
            ),
            "thin_or_eraser_frames_checked": len(all_retention_records),
            "all_invariants_passed": (
                total_missing_finals == 0
                and total_leaks == 0
                and total_rollbacks == 0
                and all(
                    not r["skipped_under_default_similarity_skip_false"]
                    and r["output_retained_change"]
                    for r in all_retention_records
                )
            ),
        }

        manifest["status"] = "completed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["total_wall_ms"] = round((time.perf_counter() - wall_t0) * 1000.0, 3)

        manifest_path = out_dir / "manifest.json"
        summary_path = out_dir / "summary.md"
        manifest["artifacts"] = {
            "output_dir": str(out_dir),
            "manifest_json": str(manifest_path),
            "summary_md": str(summary_path),
            "contact_sheet_png": str(top_sheet_path),
            "contact_sheet_sha256": top_sheet_entry["sha256"] if top_sheet_entry else None,
            "contact_sheets_by_resolution": contact_sheets_written,
            "png_files": png_artifacts,
            "png_by_relative_path": {
                item["relative_path"]: {"path": item["path"], "sha256": item["sha256"]}
                for item in png_artifacts
            },
            "outputs_by_resolution": outputs_by_resolution,
            "png_count": len(png_artifacts),
        }
        summary_md = _render_summary_markdown(manifest)
        summary_path.write_text(summary_md, encoding="utf-8")
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return EXIT_OK, manifest, manifest_path

    except BaselineError as exc:
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = exc.to_dict()
        return exc.exit_code, manifest, _try_write_error_manifest(out_dir, manifest)
    except GpuPolicyError as exc:
        err = EnvironmentPolicyError(str(exc), stage="gpu_policy")
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = err.to_dict()
        return EXIT_ENV_POLICY_ERROR, manifest, _try_write_error_manifest(out_dir, manifest)
    except GpuOutOfMemoryError as exc:
        err = CudaOomError(str(exc), stage="cuda_oom", details=exc.details)
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = err.to_dict()
        return EXIT_CUDA_OOM, manifest, _try_write_error_manifest(out_dir, manifest)
    except (EngineLoadError, EngineRuntimeError) as exc:
        err = InferenceRuntimeError(str(exc), stage="inference_runtime")
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = err.to_dict()
        return EXIT_RUNTIME_ERROR, manifest, _try_write_error_manifest(out_dir, manifest)
    except BaseException as exc:
        err = InferenceRuntimeError(f"Unexpected error: {exc}", stage="unexpected")
        manifest["status"] = "failed"
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        manifest["error"] = err.to_dict()
        return EXIT_RUNTIME_ERROR, manifest, _try_write_error_manifest(out_dir, manifest)


def _try_write_error_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path | None:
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
            "Reproducible Issue #108 A/B/C live preview & StreamDiffusion comparison CLI "
            "(supports --dry-run / --backend stub on CPU and --backend diffusers --device cuda on A100/H100)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for manifest.json, summary.md, contact sheets (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument("--run-id", default=None, help="Optional custom run identifier")
    parser.add_argument(
        "--backend",
        choices=("auto", "diffusers", "stub", "dry-run"),
        default="auto",
        help="Inference backend (default: auto; pass --dry-run or --backend stub on CPU)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency CPU stub mode (real_gpu_verified=false)",
    )
    parser.add_argument(
        "--device",
        choices=("cuda", "cpu"),
        default="cuda",
        help="Execution device for Diffusers backend (default: cuda; requires A100/H100)",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Floating-point precision (default: bf16)",
    )
    parser.add_argument(
        "--sizes",
        default="512,1024",
        help="Comma-separated square resolutions to evaluate separately (default: 512,1024)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Optional single resolution override (replaces --sizes)",
    )
    parser.add_argument(
        "--histories",
        default=",".join(DEFAULT_HISTORIES),
        help=f"Comma-separated stroke histories (default: {','.join(DEFAULT_HISTORIES)})",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of warm replay trials per history & condition (default: 3)",
    )
    parser.add_argument("--no-warmup", action="store_true", help="Skip dedicated cold warmup trial 0")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument("--strength", type=float, default=0.55, help="Img2img strength (default: 0.55)")
    parser.add_argument("--preview-steps", type=int, default=6, help="Condition A/B preview steps (default: 6)")
    parser.add_argument("--pen-up-steps", type=int, default=8, help="pen_up_final high-detail steps (default: 8)")
    parser.add_argument("--guidance-scale", type=float, default=1.5, help="LCM guidance scale (default: 1.5)")
    parser.add_argument(
        "--t-index-list",
        default=",".join(str(i) for i in DEFAULT_STREAM_T_INDEX_LIST),
        help="Comma-separated LCM timestep indices for Condition C Stream Batch (default: 23,34,45)",
    )
    parser.add_argument(
        "--cfg-type",
        choices=VALID_CFG_TYPES,
        default="initialize",
        help="StreamDiffusion CFG mode (default: initialize)",
    )
    parser.add_argument("--model-id", default=DEFAULT_SDXL_MODEL_ID)
    parser.add_argument("--model-revision", default=None)
    parser.add_argument("--variant", default="fp16")
    parser.add_argument("--lcm-lora-repo", default=DEFAULT_LCM_LORA_REPO)
    parser.add_argument("--lcm-lora-revision", default=None)
    parser.add_argument("--taesdxl-repo", default=DEFAULT_TAESDXL_REPO)
    parser.add_argument("--no-taesdxl", action="store_true", help="Disable TAESDXL fast preview VAE")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--stroke-interval-ms", type=float, default=180.0)
    parser.add_argument("--poll-interval-ms", type=float, default=5000.0)
    parser.add_argument("--transport-overhead-ms", type=float, default=40.0)
    parser.add_argument("--similarity-threshold", type=float, default=0.98)
    parser.add_argument("--skip-external-probe", action="store_true")
    parser.add_argument("--json-summary", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        sizes = (args.size,) if args.size is not None else _parse_int_csv(args.sizes, flag="--sizes")
        histories = _parse_str_csv(args.histories, flag="--histories")
        t_indices = _parse_int_csv(args.t_index_list, flag="--t-index-list")
    except ValidationError as exc:
        print(f"ERROR [{exc.error_code}]: {exc.message}", file=sys.stderr)
        return exc.exit_code

    backend = "dry-run" if args.dry_run else args.backend
    device = "cpu" if backend in ("dry-run", "stub") else args.device

    config = StreamLiveBenchmarkConfig(
        output_dir=args.output_dir,
        run_id=args.run_id,
        backend=backend,
        device=device,
        dtype=args.dtype,
        sizes=sizes,
        histories=histories,
        repeats=args.repeats,
        warmup=not args.no_warmup,
        seed=args.seed,
        strength=args.strength,
        preview_steps=args.preview_steps,
        pen_up_steps=args.pen_up_steps,
        guidance_scale=args.guidance_scale,
        t_index_list=t_indices,
        cfg_type=args.cfg_type,
        model_id=args.model_id,
        model_revision=args.model_revision,
        variant=args.variant,
        lcm_lora_repo=args.lcm_lora_repo,
        lcm_lora_revision=args.lcm_lora_revision,
        taesdxl_repo=args.taesdxl_repo,
        use_taesdxl=not args.no_taesdxl,
        local_files_only=args.local_files_only,
        stroke_interval_ms=args.stroke_interval_ms,
        poll_interval_ms=args.poll_interval_ms,
        transport_overhead_ms=args.transport_overhead_ms,
        similarity_threshold=args.similarity_threshold,
        probe_external_streamdiffusion=not args.skip_external_probe,
        json_summary=args.json_summary,
    )

    exit_code, manifest, manifest_path = run_streamdiffusion_live_benchmark(config)
    if config.json_summary:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    elif exit_code == EXIT_OK:
        print(
            f"Completed Issue #108 comparison ({manifest['execution_mode']}, "
            f"real_gpu_verified={manifest['real_gpu_verified']})"
        )
        print(f"Manifest: {manifest_path}")
        print(f"Summary:  {manifest['artifacts']['summary_md']}")
        print(f"Sheet:    {manifest['artifacts']['contact_sheet_png']}")
    else:
        err = manifest.get("error") or {}
        print(
            f"ERROR [{err.get('error_code', 'FAILED')}]: {err.get('message', 'unknown error')}",
            file=sys.stderr,
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
