#!/usr/bin/env python3
"""Reproducible per-material reference & IP-Adapter overhead benchmark CLI (Issues #79 / #149).

Compares the 4 Issue #79 reference-conditioning conditions on the deterministic
3-material Issue #72 fixture (`mat_wood`, `mat_metal`, `mat_lace`) across
`preview` and `finish` modes:
  1. `none`              : no global or per-material references (baseline)
  2. `global_only`       : shared global style reference across all regions
  3. `per_material_only` : per-material references on `mat_wood` + `mat_lace`
                           (`mat_metal` intentionally unset -> falls back to none)
  4. `combined`          : per-material references on `mat_wood` + `mat_lace`
                           with `mat_metal` falling back to the global reference
  5. `post_clean_isolation_check`: immediate clean request after `combined` to
                           verify zero IP-Adapter state leakage (`l1 == 0.0`,
                           byte-identical PNG to `none`)

Explicit Timing & Provenance Guarantees (#79 / #149):
  - Measures BOTH `gpu_ms` (CUDA Event denoising time) AND `wall_ms` (full
    end-to-end wall latency), plus `wall_minus_gpu_ms` AND explicit
    `adapter_overhead_ms` (directly timing `load_ip_adapter` / `pipe.to` /
    `set_ip_adapter_scale` / `unload_ip_adapter` calls on the resident pipe when
    present, and reporting wall-minus-GPU deltas so ~6s/pass IP-Adapter
    load/unload overhead can never hide outside `gpu_ms`!).
  - Flags any `preview` condition whose `wall_ms` exceeds the 5,000 ms budget.
  - Resolves HF base `model_revision` and `auxiliary_model_revisions`
    (`lcm_lora_sdxl`, `taesdxl`, `ip_adapter` as actually loaded) offline via
    `experiments.hf_revision.resolve_hf_commit_hash` on real Diffusers/CUDA runs,
    keeping all revisions strictly `None` on CPU `--dry-run` / `--backend stub`.
  - Records every generated PNG path and SHA-256 checksum inside
    `manifest["artifacts"]`, alongside `summary.md` and `contact_sheet_issue79.png`.

Usage:
    # Zero-dependency CPU dry-run verification:
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/compare_material_reference.py \\
        --dry-run --size 64 --output-dir /tmp/issue79-dryrun

    # Real NVIDIA A100/H100 GPU run:
    .venv-gpu/bin/python experiments/compare_material_reference.py \\
        --backend diffusers --device cuda --dtype bf16 \\
        --output-dir experiments/runs/issue79-a100
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, replace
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
from typing import Any, Iterator, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.benchmark_quality_multidiffusion import build_grid_contact_sheet_rgb
from experiments.hf_revision import is_commit_sha, resolve_hf_commit_hash
from experiments.png_utils import write_png_file
from experiments.verify_jp_materials import (
    EN_LACE_FLORAL_PROMPT,
    EN_METAL_PROMPT,
    EN_WOOD_PROMPT,
    LACE_HEX,
    METAL_HEX,
    WOOD_HEX,
    build_issue72_three_material_fixture,
    verify_alpha_invariance,
)
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    EngineLoadError,
    GpuPolicyError,
    InferenceEngineConfig,
    VALID_DTYPES,
    VALID_SILHOUETTE_MODES,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.material_reference import MaterialReferenceSpec
from server.inference.presets import load_inference_presets
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, encode_png_rgba, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    ReferenceImageSpec,
)

DEFAULT_MODES: tuple[str, ...] = ("preview", "finish")
VALID_MODES: tuple[str, ...] = ("preview", "finish")
VALID_CONDITIONS: tuple[str, ...] = (
    "none",
    "global_only",
    "per_material_only",
    "combined",
)
CONDITION_FLAGS: dict[str, tuple[bool, bool]] = {
    "none": (False, False),
    "global_only": (True, False),
    "per_material_only": (False, True),
    "combined": (True, True),
}
PREVIEW_WALL_BUDGET_MS = 5000.0

EXIT_OK = 0
EXIT_VALIDATION_ERROR = 2
EXIT_ENV_POLICY_ERROR = 5
EXIT_RUNTIME_ERROR = 7


def _clamp8(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


def _git_info() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parent.parent
    sha = "0" * 40
    dirty = False
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


def _normalize_optional_mb(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), 2)
    return None


def _parse_token_list(values: Sequence[str] | str) -> list[str]:
    raw_items = [values] if isinstance(values, str) else list(values)
    tokens: list[str] = []
    for item in raw_items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _parse_modes(values: Sequence[str] | str) -> tuple[str, ...]:
    tokens = _parse_token_list(values)
    if not tokens:
        raise ValueError("At least one mode must be specified (preview or finish).")
    deduped: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in VALID_MODES:
            raise ValueError(f"Unsupported mode {tok!r}; expected one of {VALID_MODES}.")
        if low not in deduped:
            deduped.append(low)
    return tuple(deduped)


def _parse_conditions(values: Sequence[str] | str) -> tuple[str, ...]:
    tokens = _parse_token_list(values)
    if not tokens:
        raise ValueError(f"At least one condition must be specified ({VALID_CONDITIONS}).")
    deduped: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in VALID_CONDITIONS:
            raise ValueError(f"Unsupported condition {tok!r}; expected one of {VALID_CONDITIONS}.")
        if low not in deduped:
            deduped.append(low)
    return tuple(deduped)


def _rgba_to_checker_rgb(img: RgbaImage, cell: int = 16) -> bytes:
    w, h = img.width, img.height
    src = img.pixels
    out = bytearray(w * h * 3)
    for y in range(h):
        cy = (y // cell) & 1
        row_off = y * w
        for x in range(w):
            bg = 224 if ((x // cell) & 1) == cy else 184
            p4 = (row_off + x) * 4
            p3 = (row_off + x) * 3
            a = src[p4 + 3]
            inv = 255 - a
            out[p3] = (src[p4] * a + bg * inv + 127) // 255
            out[p3 + 1] = (src[p4 + 1] * a + bg * inv + 127) // 255
            out[p3 + 2] = (src[p4 + 2] * a + bg * inv + 127) // 255
    return bytes(out)


def _masked_l1_rgb_delta(img_a: RgbaImage, img_b: RgbaImage, mask: bytes) -> float:
    pa = img_a.pixels
    pb = img_b.pixels
    total = 0
    acc = 0
    for idx, mv in enumerate(mask):
        if mv == 0:
            continue
        o = idx * 4
        if pa[o + 3] == 0 and pb[o + 3] == 0:
            continue
        acc += abs(pa[o] - pb[o]) + abs(pa[o + 1] - pb[o + 1]) + abs(pa[o + 2] - pb[o + 2])
        total += 3
    return round(acc / max(1, total), 3)


def make_reference_image(kind: str, size: int = 256) -> RgbaImage:
    """Create distinct deterministic synthetic reference images for Issue #79."""
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            if kind == "global_gold_watercolor":
                v = 0.5 + 0.5 * math.sin((x + y) * 0.14) * math.cos((x - y) * 0.09)
                r = _clamp8(218 + 30 * v)
                g = _clamp8(168 + 35 * v)
                b = _clamp8(62 + 25 * (1.0 - v))
            elif kind == "wood_dark_walnut":
                ring = 0.5 + 0.5 * math.sin(y * 0.28 + 3.0 * math.sin(x * 0.05))
                r = _clamp8(72 + 44 * ring)
                g = _clamp8(38 + 26 * ring)
                b = _clamp8(18 + 14 * ring)
            elif kind == "lace_crimson_floral":
                fx = (x % 32) - 16
                fy = (y % 32) - 16
                d = math.hypot(fx, fy)
                petal = (
                    1.0
                    if (6.0 <= d <= 12.0 and ((int(math.atan2(fy, fx) * 3.0) + 6) % 2 == 0))
                    else 0.0
                )
                if d < 4.5 or petal > 0.5:
                    r, g, b = 248, 240, 244
                else:
                    r, g, b = 178, 36, 86
            else:
                r, g, b = 128, 128, 128
            px[o], px[o + 1], px[o + 2], px[o + 3] = r, g, b, 255
    return RgbaImage(width=size, height=size, pixels=bytes(px))


@dataclass
class AdapterOverheadStats:
    """Directly instrumented IP-Adapter lifecycle call counts and wall timings."""

    load_calls: int = 0
    unload_calls: int = 0
    set_scale_calls: int = 0
    to_calls_during_adapter: int = 0
    load_ms: float = 0.0
    unload_ms: float = 0.0
    set_scale_ms: float = 0.0
    to_ms_during_adapter: float = 0.0

    @property
    def lifecycle_ms(self) -> float:
        return round(
            self.load_ms + self.unload_ms + self.set_scale_ms + self.to_ms_during_adapter,
            2,
        )


@contextmanager
def instrument_ip_adapter_overhead(engine: Any) -> Iterator[AdapterOverheadStats]:
    """Non-invasively time `load_ip_adapter` / `pipe.to` / `set_ip_adapter_scale` / `unload_ip_adapter`.

    Restores all original attributes cleanly in `finally` even on exceptions.
    """
    stats = AdapterOverheadStats()
    pipe = getattr(engine, "_pipe", None)
    if pipe is None:
        yield stats
        return

    saved: list[tuple[str, bool, Any]] = []
    adapter_active = False

    def _wrap_attr(attr_name: str, wrapper_factory: Any) -> None:
        orig = getattr(pipe, attr_name, None)
        if not callable(orig):
            return
        in_dict = isinstance(getattr(pipe, "__dict__", None), dict) and (attr_name in pipe.__dict__)
        saved.append((attr_name, in_dict, pipe.__dict__[attr_name] if in_dict else None))
        setattr(pipe, attr_name, wrapper_factory(orig))

    def _wrap_load(orig: Any) -> Any:
        def _timed_load(*args: Any, **kwargs: Any) -> Any:
            nonlocal adapter_active
            t0 = time.perf_counter()
            try:
                out = orig(*args, **kwargs)
                adapter_active = True
                return out
            finally:
                stats.load_calls += 1
                stats.load_ms += (time.perf_counter() - t0) * 1000.0

        return _timed_load

    def _wrap_unload(orig: Any) -> Any:
        def _timed_unload(*args: Any, **kwargs: Any) -> Any:
            nonlocal adapter_active
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                adapter_active = False
                stats.unload_calls += 1
                stats.unload_ms += (time.perf_counter() - t0) * 1000.0

        return _timed_unload

    def _wrap_set_scale(orig: Any) -> Any:
        def _timed_set_scale(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                stats.set_scale_calls += 1
                stats.set_scale_ms += (time.perf_counter() - t0) * 1000.0

        return _timed_set_scale

    def _wrap_to(orig: Any) -> Any:
        def _timed_to(*args: Any, **kwargs: Any) -> Any:
            if not adapter_active:
                return orig(*args, **kwargs)
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                stats.to_calls_during_adapter += 1
                stats.to_ms_during_adapter += (time.perf_counter() - t0) * 1000.0

        return _timed_to

    try:
        _wrap_attr("load_ip_adapter", _wrap_load)
        _wrap_attr("unload_ip_adapter", _wrap_unload)
        _wrap_attr("set_ip_adapter_scale", _wrap_set_scale)
        _wrap_attr("to", _wrap_to)
        yield stats
    finally:
        for attr_name, had_in_dict, prev_val in reversed(saved):
            try:
                if had_in_dict:
                    setattr(pipe, attr_name, prev_val)
                elif isinstance(getattr(pipe, "__dict__", None), dict) and attr_name in pipe.__dict__:
                    delattr(pipe, attr_name)
            except Exception:
                pass


def compute_adapter_overhead_fields(
    *,
    backend: str,
    gpu_ms: float,
    wall_ms: float,
    reference_image_applied: bool,
    stats: AdapterOverheadStats,
    none_wall_minus_gpu_ms: float | None,
    engine_timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute explicit `wall_minus_gpu_ms` and `adapter_overhead_ms` metrics for a single case."""
    wall_minus_gpu = round(max(0.0, wall_ms - gpu_ms), 2)
    wall_minus_gpu_delta_vs_none = (
        round(max(0.0, wall_minus_gpu - none_wall_minus_gpu_ms), 2)
        if none_wall_minus_gpu_ms is not None
        else None
    )
    lifecycle_ms = stats.lifecycle_ms

    # Optional granular engine telemetry (e.g. resident IP-Adapter cache #149)
    granular_keys = (
        "ip_adapter_load_ms",
        "ip_adapter_attach_ms",
        "ip_adapter_encode_ms",
        "ip_adapter_detach_ms",
    )
    granular_vals = {
        k: float(engine_timings[k])
        for k in granular_keys
        if isinstance(engine_timings, dict)
        and isinstance(engine_timings.get(k), (int, float))
        and not isinstance(engine_timings.get(k), bool)
    }
    granular_sum_ms = round(sum(granular_vals.values()), 2) if granular_vals else None

    if backend != "diffusers":
        adapter_overhead_ms = 0.0
        source = "none_stub"
    elif stats.load_calls > 0 or stats.unload_calls > 0:
        adapter_overhead_ms = lifecycle_ms
        source = "ip_adapter_lifecycle_hooks"
    elif reference_image_applied and granular_sum_ms is not None:
        adapter_overhead_ms = granular_sum_ms
        source = "engine_ip_adapter_timings"
    elif reference_image_applied:
        if wall_minus_gpu_delta_vs_none is not None:
            adapter_overhead_ms = wall_minus_gpu_delta_vs_none
            source = "wall_minus_gpu_delta_vs_none"
        else:
            adapter_overhead_ms = wall_minus_gpu
            source = "wall_minus_gpu"
    else:
        adapter_overhead_ms = 0.0
        source = "none"

    return {
        "wall_minus_gpu_ms": wall_minus_gpu,
        "wall_minus_gpu_delta_vs_none_ms": wall_minus_gpu_delta_vs_none,
        "adapter_overhead_ms": round(float(adapter_overhead_ms), 2),
        "adapter_overhead_source": source,
        "ip_adapter_load_calls": stats.load_calls,
        "ip_adapter_unload_calls": stats.unload_calls,
        "ip_adapter_set_scale_calls": stats.set_scale_calls,
        "ip_adapter_to_calls": stats.to_calls_during_adapter,
        "ip_adapter_load_ms": round(stats.load_ms, 2),
        "ip_adapter_unload_ms": round(stats.unload_ms, 2),
        "ip_adapter_to_ms": round(stats.to_ms_during_adapter, 2),
        "ip_adapter_lifecycle_ms": lifecycle_ms,
        "engine_ip_adapter_timings_ms": granular_vals if granular_vals else None,
    }


class _ArtifactRecorder:
    """Tracks every PNG emitted under `out_dir` with exact relative path and SHA-256."""

    def __init__(self, out_dir: Path) -> None:
        self._out_dir = out_dir
        self._entries: list[dict[str, Any]] = []
        self._by_path: dict[str, dict[str, Any]] = {}
        self._sha256: dict[str, str] = {}

    def save_rgba(self, key: str, path: Path, img: RgbaImage) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = encode_png_rgba(img)
        path.write_bytes(raw)
        return self._record_bytes(key, path, raw, width=img.width, height=img.height)

    def save_rgb(self, key: str, path: Path, width: int, height: int, rgb: bytes) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_png_file(path, width, height, rgb, color_type=2)
        raw = path.read_bytes()
        return self._record_bytes(key, path, raw, width=width, height=height)

    def _record_bytes(
        self,
        key: str,
        path: Path,
        raw: bytes,
        *,
        width: int,
        height: int,
    ) -> dict[str, Any]:
        rel = path.relative_to(self._out_dir).as_posix()
        digest = hashlib.sha256(raw).hexdigest()
        entry = {
            "key": key,
            "path": rel,
            "sha256": digest,
            "bytes": len(raw),
            "width": width,
            "height": height,
        }
        self._entries.append(entry)
        self._by_path[rel] = {
            "path": rel,
            "sha256": digest,
            "bytes": len(raw),
            "width": width,
            "height": height,
        }
        self._sha256[rel] = digest
        return entry

    def to_manifest_dict(self, *, contact_sheet_path: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "output_dir": str(self._out_dir),
            "png_count": len(self._entries),
            "png_files": list(self._entries),
            "by_path": dict(self._by_path),
            "sha256": dict(self._sha256),
        }
        if contact_sheet_path is not None and contact_sheet_path in self._by_path:
            out["contact_sheet"] = dict(self._by_path[contact_sheet_path])
        return out


def resolve_model_provenance(
    *,
    backend: str,
    model_id: str,
    requested_revision: str | None = None,
    meta: Any = None,
    engine: Any = None,
    lcm_lora_repo: str | None = None,
    taesdxl_repo: str | None = None,
    ip_adapter_repo: str | None = None,
    ip_adapter_subfolder: str | None = None,
    ip_adapter_weight: str | None = None,
    ip_adapter_loaded: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    """Resolve offline HF commit SHAs under `diffusers`; strictly `None` on CPU stub / dry-run."""
    is_diffusers = backend == "diffusers"
    if not is_diffusers:
        return None, {
            "lcm_lora_sdxl": {
                "repo_id": lcm_lora_repo,
                "revision": None,
                "loaded": False,
            },
            "taesdxl": {
                "repo_id": taesdxl_repo,
                "revision": None,
                "loaded": False,
            },
            "ip_adapter": {
                "repo_id": ip_adapter_repo,
                "subfolder": ip_adapter_subfolder,
                "weight_name": ip_adapter_weight,
                "revision": None,
                "loaded": False,
            },
        }

    pipe = getattr(engine, "_pipe", None) if engine is not None else None
    meta_rev = getattr(meta, "model_revision", None) if meta is not None else None
    if isinstance(meta_rev, str) and is_commit_sha(meta_rev):
        resolved_model_rev: str | None = meta_rev.strip()
    else:
        resolved = resolve_hf_commit_hash(
            model_id,
            requested_revision=requested_revision,
            pipe=pipe,
            cache_dir=cache_dir,
        )
        if resolved:
            resolved_model_rev = str(resolved)
        elif isinstance(meta_rev, str) and meta_rev.strip():
            resolved_model_rev = meta_rev.strip()
        else:
            resolved_model_rev = None

    lcm_loaded = bool(
        (getattr(meta, "lcm_lora_loaded", False) if meta is not None else False)
        or (getattr(engine, "_lcm_lora_loaded", False) if engine is not None else False)
    )
    lcm_rev = (
        resolve_hf_commit_hash(lcm_lora_repo, cache_dir=cache_dir)
        if (lcm_loaded and lcm_lora_repo)
        else None
    )

    tiny_vae_loaded = bool(getattr(engine, "_tiny_vae_loaded", False)) if engine is not None else False
    tiny_vae_mgr = getattr(engine, "_tiny_vae_mgr", None) if engine is not None else None
    tiny_vae_obj = getattr(tiny_vae_mgr, "tiny_vae", None) if tiny_vae_mgr is not None else None
    taesdxl_rev = (
        resolve_hf_commit_hash(taesdxl_repo, pipe=tiny_vae_obj, cache_dir=cache_dir)
        if (tiny_vae_loaded and taesdxl_repo)
        else None
    )

    ip_loaded = bool(ip_adapter_loaded)
    ip_rev = (
        resolve_hf_commit_hash(ip_adapter_repo, cache_dir=cache_dir)
        if (ip_loaded and ip_adapter_repo)
        else None
    )

    return resolved_model_rev, {
        "lcm_lora_sdxl": {
            "repo_id": lcm_lora_repo,
            "revision": str(lcm_rev) if lcm_rev else None,
            "loaded": bool(lcm_loaded and lcm_lora_repo),
        },
        "taesdxl": {
            "repo_id": taesdxl_repo,
            "revision": str(taesdxl_rev) if taesdxl_rev else None,
            "loaded": bool(tiny_vae_loaded and taesdxl_repo),
        },
        "ip_adapter": {
            "repo_id": ip_adapter_repo,
            "subfolder": ip_adapter_subfolder,
            "weight_name": ip_adapter_weight,
            "revision": str(ip_rev) if ip_rev else None,
            "loaded": bool(ip_loaded and ip_adapter_repo),
        },
    }


def run_material_reference_comparison(
    *,
    backend: str = "stub",
    device: str | None = None,
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    model_revision: str | None = None,
    local_files_only: bool = False,
    silhouette_mode: str = "preserve",
    size: int = 512,
    reference_size: int | None = None,
    seed: int = 42,
    strength: float = 0.60,
    modes: Sequence[str] = DEFAULT_MODES,
    conditions: Sequence[str] = VALID_CONDITIONS,
    include_post_clean: bool = True,
    preview_steps: int = 6,
    finish_steps: int = 25,
    preview_cfg: float = 1.5,
    finish_cfg: float = 7.5,
    warmup: bool = True,
    output_dir: str | Path | None = None,
    command_line: str = "",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Issue #79 4-condition material-reference benchmark with explicit IP-Adapter overhead timing."""
    if backend not in ("stub", "diffusers"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'stub' or 'diffusers'.")
    if dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {VALID_DTYPES}.")
    if silhouette_mode not in VALID_SILHOUETTE_MODES:
        raise ValueError(
            f"Unsupported silhouette_mode {silhouette_mode!r}; expected one of {VALID_SILHOUETTE_MODES}."
        )
    if size < 48 or size > 4096 or (size % 8 != 0):
        raise ValueError(f"size must be a multiple of 8 in [48, 4096], got {size}.")
    resolved_ref_size = reference_size if reference_size is not None else min(256, size)
    if resolved_ref_size < 16 or resolved_ref_size > 2048:
        raise ValueError(f"reference_size must be in [16, 2048], got {resolved_ref_size}.")
    if not math.isfinite(strength) or strength <= 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in (0.0, 1.0], got {strength!r}.")
    if preview_steps < 1 or finish_steps < 1:
        raise ValueError("preview_steps and finish_steps must be >= 1.")

    resolved_modes = _parse_modes(modes)
    resolved_conditions = _parse_conditions(conditions)
    effective_device = "cpu" if backend == "stub" else (device or "cuda")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(output_dir) if output_dir else Path("experiments/runs") / f"issue79-material-refs-{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    recorder = _ArtifactRecorder(out_dir)

    presets = load_inference_presets()
    config = InferenceEngineConfig(
        backend=backend,
        model_id=model_id,
        model_revision=model_revision if backend == "diffusers" else None,
        dtype=dtype,
        device=effective_device,
        local_files_only=local_files_only,
        silhouette_mode=silhouette_mode,
        interior_alpha_mode="preserve",
        use_preview_tiny_vae=True,
        use_prompt_cache=True,
        regional_strategy="latent_multidiffusion",
    )
    engine: Any = StubInferenceEngine(config) if backend == "stub" else DiffusersInferenceEngine(config)
    meta = engine.load()
    cancel_ev = threading.Event()

    fixture = build_issue72_three_material_fixture(size=size)
    union_mask = bytes(
        255 if (a or b or c) else 0
        for a, b, c in zip(fixture.wood_mask, fixture.metal_mask, fixture.lace_mask)
    )
    input_art = recorder.save_rgba("input_3mat", out_dir / "input_3mat.png", fixture.image_3mat)

    ref_global_img = make_reference_image("global_gold_watercolor", resolved_ref_size)
    ref_wood_img = make_reference_image("wood_dark_walnut", resolved_ref_size)
    ref_lace_img = make_reference_image("lace_crimson_floral", resolved_ref_size)
    ref_global_art = recorder.save_rgba(
        "ref_global_gold_watercolor",
        out_dir / "ref_global_gold_watercolor.png",
        ref_global_img,
    )
    ref_wood_art = recorder.save_rgba(
        "ref_wood_dark_walnut",
        out_dir / "ref_wood_dark_walnut.png",
        ref_wood_img,
    )
    ref_lace_art = recorder.save_rgba(
        "ref_lace_crimson_floral",
        out_dir / "ref_lace_crimson_floral.png",
        ref_lace_img,
    )

    global_ref_spec = ReferenceImageSpec(image=ref_global_img, mode="style", weight=0.65)
    wood_ref_spec = MaterialReferenceSpec(image=ref_wood_img, mode="texture", weight=0.70)
    lace_ref_spec = MaterialReferenceSpec(image=ref_lace_img, mode="pattern", weight=0.75)

    def _build_mats(with_per_material: bool) -> list[MaterialSpec]:
        return [
            MaterialSpec(
                id="mat_wood",
                name="Wood",
                prompt=EN_WOOD_PROMPT,
                color=WOOD_HEX,
                palette_colors=(WOOD_HEX,),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(size, size, fixture.wood_mask),
                mask_weights=fixture.wood_mask,
                reference=wood_ref_spec if with_per_material else None,
            ),
            MaterialSpec(
                id="mat_metal",
                name="Metal",
                prompt=EN_METAL_PROMPT,
                color=METAL_HEX,
                palette_colors=(METAL_HEX,),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(size, size, fixture.metal_mask),
                mask_weights=fixture.metal_mask,
                reference=None,  # intentionally unset to verify fallback to none vs global
            ),
            MaterialSpec(
                id="mat_lace",
                name="Lace",
                prompt=EN_LACE_FLORAL_PROMPT,
                color=LACE_HEX,
                palette_colors=(LACE_HEX,),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(size, size, fixture.lace_mask),
                mask_weights=fixture.lace_mask,
                reference=lace_ref_spec if with_per_material else None,
            ),
        ]

    def _run_case(req: GenerateRequest) -> tuple[Any, float, AdapterOverheadStats]:
        if hasattr(engine, "_config"):
            engine._config = replace(
                engine._config,
                silhouette_mode=silhouette_mode,
                interior_alpha_mode="preserve",
            )
        with instrument_ip_adapter_overhead(engine) as overhead_stats:
            t0 = time.perf_counter()
            res = engine.generate(req, cancel_event=cancel_ev)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res, wall_ms, overhead_stats

    warmup_info: dict[str, Any] = {"performed": False, "modes": {}}
    if backend == "diffusers" and warmup:
        warmup_info["performed"] = True
        for mode in resolved_modes:
            w_steps = preview_steps if mode == "preview" else finish_steps
            w_cfg = preview_cfg if mode == "preview" else finish_cfg
            w_req = GenerateRequest(
                request_id=f"i79-warmup-{mode}",
                layer_id="layer_bench",
                edit_revision=0,
                mode=mode,
                image=fixture.image_3mat,
                global_prompt="",
                negative_prompt="",
                materials=tuple(_build_mats(False)),
                region_mask_image=None,
                region_mask_weights=None,
                reference_image=None,
                settings=GenerationSettings(
                    steps=w_steps,
                    strength=strength,
                    guidance_scale=w_cfg,
                    seed=seed,
                ),
            )
            w_res, w_wall, _ = _run_case(w_req)
            warmup_info["modes"][mode] = {
                "gpu_ms": round(float(w_res.gpu_ms), 2),
                "wall_ms": w_wall,
            }
    elif backend == "stub":
        warmup_info["reason"] = "cpu_stub_dry_run"
    else:
        warmup_info["reason"] = "disabled_by_flag"

    records: list[dict[str, Any]] = []
    sheet_rows: list[list[tuple[str, bytes | None, int, int]]] = []
    none_outputs: dict[str, RgbaImage] = {}
    none_sha256: dict[str, str] = {}
    none_wall_minus_gpu: dict[str, float] = {}
    all_vram_alloc: list[float] = []
    all_vram_resv: list[float] = []
    ip_adapter_actually_loaded = False

    for mode in resolved_modes:
        steps = preview_steps if mode == "preview" else finish_steps
        cfg = preview_cfg if mode == "preview" else finish_cfg
        row_tiles: list[tuple[str, bytes | None, int, int]] = []

        for cond_name in resolved_conditions:
            use_global, use_per_mat = CONDITION_FLAGS[cond_name]
            req = GenerateRequest(
                request_id=f"i79-{mode}-{cond_name}",
                layer_id="layer_bench",
                edit_revision=1,
                mode=mode,
                image=fixture.image_3mat,
                global_prompt="",
                negative_prompt="",
                materials=tuple(_build_mats(use_per_mat)),
                region_mask_image=None,
                region_mask_weights=None,
                reference_image=global_ref_spec if use_global else None,
                settings=GenerationSettings(
                    steps=steps,
                    strength=strength,
                    guidance_scale=cfg,
                    seed=seed,
                ),
            )
            res, wall_ms, overhead_stats = _run_case(req)
            fname = f"ref_{mode}_{cond_name}.png"
            out_art = recorder.save_rgba(f"output_{mode}_{cond_name}", out_dir / fname, res.image)

            ref_applied = bool(res.applied_settings.get("reference_image_applied"))
            ref_method = res.applied_settings.get("reference_image_method")
            if backend == "diffusers" and (
                overhead_stats.load_calls > 0
                or (ref_applied and ref_method in ("instantstyle", "ip_adapter"))
            ):
                ip_adapter_actually_loaded = True

            gpu_ms_r = round(float(res.gpu_ms), 2)
            if cond_name == "none":
                none_outputs[mode] = res.image
                none_sha256[mode] = out_art["sha256"]
                none_wall_minus_gpu[mode] = round(max(0.0, wall_ms - gpu_ms_r), 2)

            overhead_fields = compute_adapter_overhead_fields(
                backend=backend,
                gpu_ms=gpu_ms_r,
                wall_ms=wall_ms,
                reference_image_applied=ref_applied,
                stats=overhead_stats,
                none_wall_minus_gpu_ms=none_wall_minus_gpu.get(mode),
                engine_timings=getattr(res, "timings", None) or res.applied_settings,
            )

            base_img = none_outputs.get(mode)
            deltas = (
                {
                    "mat_wood_l1_vs_none": _masked_l1_rgb_delta(base_img, res.image, fixture.wood_mask),
                    "mat_metal_l1_vs_none": _masked_l1_rgb_delta(base_img, res.image, fixture.metal_mask),
                    "mat_lace_l1_vs_none": _masked_l1_rgb_delta(base_img, res.image, fixture.lace_mask),
                }
                if base_img is not None
                else None
            )

            peak_alloc = _normalize_optional_mb(res.peak_vram_allocated_mb) if backend == "diffusers" else None
            peak_resv = _normalize_optional_mb(res.peak_vram_reserved_mb) if backend == "diffusers" else None
            if peak_alloc is not None:
                all_vram_alloc.append(peak_alloc)
            if peak_resv is not None:
                all_vram_resv.append(peak_resv)

            alpha_check = verify_alpha_invariance(fixture.image_3mat, res.image)
            row_tiles.append((f"{mode.upper()} {cond_name.upper()}", _rgba_to_checker_rgb(res.image), size, size))
            records.append(
                {
                    "mode": mode,
                    "condition": cond_name,
                    "gpu_ms": gpu_ms_r,
                    "wall_ms": wall_ms,
                    **overhead_fields,
                    "within_5s_preview_wall_target": (
                        (wall_ms < PREVIEW_WALL_BUDGET_MS) if mode == "preview" else None
                    ),
                    "timing_method": res.timing_method,
                    "peak_vram_allocated_mb": peak_alloc,
                    "peak_vram_reserved_mb": peak_resv,
                    "regional_pass_count": res.applied_settings.get("regional_pass_count"),
                    "regional_conditioning_strategy": res.applied_settings.get(
                        "regional_conditioning_strategy"
                    ),
                    "reference_image_applied": ref_applied,
                    "reference_image_method": ref_method,
                    "material_references_applied": res.applied_settings.get(
                        "material_references_applied"
                    ),
                    "per_material_l1_delta_vs_none": deltas,
                    "transparent_bg_changed_pixels": alpha_check["transparent_bg_changed_pixels"],
                    "alpha_mismatched_pixels": alpha_check["alpha_mismatched_pixels"],
                    "warnings": list(res.warnings),
                    "output_png": out_art["path"],
                    "output_sha256": out_art["sha256"],
                    "applied_settings": res.applied_settings,
                }
            )

        if include_post_clean:
            req_clean = GenerateRequest(
                request_id=f"i79-{mode}-post-clean-isolation",
                layer_id="layer_bench",
                edit_revision=2,
                mode=mode,
                image=fixture.image_3mat,
                global_prompt="",
                negative_prompt="",
                materials=tuple(_build_mats(False)),
                region_mask_image=None,
                region_mask_weights=None,
                reference_image=None,
                settings=GenerationSettings(
                    steps=steps,
                    strength=strength,
                    guidance_scale=cfg,
                    seed=seed,
                ),
            )
            res_clean, wall_clean, clean_stats = _run_case(req_clean)
            clean_art = recorder.save_rgba(
                f"output_{mode}_post_clean",
                out_dir / f"ref_{mode}_post_clean.png",
                res_clean.image,
            )
            gpu_clean_r = round(float(res_clean.gpu_ms), 2)
            clean_ref_applied = bool(res_clean.applied_settings.get("reference_image_applied"))
            clean_overhead = compute_adapter_overhead_fields(
                backend=backend,
                gpu_ms=gpu_clean_r,
                wall_ms=wall_clean,
                reference_image_applied=clean_ref_applied,
                stats=clean_stats,
                none_wall_minus_gpu_ms=none_wall_minus_gpu.get(mode),
                engine_timings=getattr(res_clean, "timings", None) or res_clean.applied_settings,
            )
            base_img = none_outputs.get(mode)
            leak_l1 = (
                _masked_l1_rgb_delta(base_img, res_clean.image, union_mask)
                if base_img is not None
                else None
            )
            byte_identical = (
                (clean_art["sha256"] == none_sha256[mode])
                if mode in none_sha256
                else None
            )
            peak_alloc = (
                _normalize_optional_mb(res_clean.peak_vram_allocated_mb)
                if backend == "diffusers"
                else None
            )
            peak_resv = (
                _normalize_optional_mb(res_clean.peak_vram_reserved_mb)
                if backend == "diffusers"
                else None
            )
            if peak_alloc is not None:
                all_vram_alloc.append(peak_alloc)
            if peak_resv is not None:
                all_vram_resv.append(peak_resv)
            alpha_check = verify_alpha_invariance(fixture.image_3mat, res_clean.image)

            records.append(
                {
                    "mode": mode,
                    "condition": "post_clean_isolation_check",
                    "gpu_ms": gpu_clean_r,
                    "wall_ms": wall_clean,
                    **clean_overhead,
                    "within_5s_preview_wall_target": (
                        (wall_clean < PREVIEW_WALL_BUDGET_MS) if mode == "preview" else None
                    ),
                    "timing_method": res_clean.timing_method,
                    "peak_vram_allocated_mb": peak_alloc,
                    "peak_vram_reserved_mb": peak_resv,
                    "regional_pass_count": res_clean.applied_settings.get("regional_pass_count"),
                    "regional_conditioning_strategy": res_clean.applied_settings.get(
                        "regional_conditioning_strategy"
                    ),
                    "reference_image_applied": clean_ref_applied,
                    "reference_image_method": res_clean.applied_settings.get(
                        "reference_image_method"
                    ),
                    "material_references_applied": res_clean.applied_settings.get(
                        "material_references_applied"
                    ),
                    "l1_drift_vs_initial_none": leak_l1,
                    "byte_identical_to_none": byte_identical,
                    "zero_state_leak": (
                        (not clean_ref_applied) and (leak_l1 is None or leak_l1 < 0.5)
                    ),
                    "transparent_bg_changed_pixels": alpha_check["transparent_bg_changed_pixels"],
                    "alpha_mismatched_pixels": alpha_check["alpha_mismatched_pixels"],
                    "warnings": list(res_clean.warnings),
                    "output_png": clean_art["path"],
                    "output_sha256": clean_art["sha256"],
                    "applied_settings": res_clean.applied_settings,
                }
            )
        sheet_rows.append(row_tiles)

    tile_size = min(256, max(64, size))
    sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(sheet_rows, tile_size=tile_size)
    sheet_art = recorder.save_rgb(
        "contact_sheet",
        out_dir / "contact_sheet_issue79.png",
        sheet_w,
        sheet_h,
        sheet_rgb,
    )

    resolved_model_rev, aux_revs = resolve_model_provenance(
        backend=backend,
        model_id=meta.model_id,
        requested_revision=model_revision,
        meta=meta,
        engine=engine,
        lcm_lora_repo=presets.preview.lcm_lora_repo if presets.preview.lcm_lora_enabled else None,
        taesdxl_repo=config.preview_tiny_vae_repo if config.use_preview_tiny_vae else None,
        ip_adapter_repo=presets.reference_style.ip_adapter_repo,
        ip_adapter_subfolder=presets.reference_style.ip_adapter_subfolder,
        ip_adapter_weight=presets.reference_style.ip_adapter_weight,
        ip_adapter_loaded=ip_adapter_actually_loaded,
        cache_dir=cache_dir,
    )

    overhead_by_mode: dict[str, dict[str, Any]] = {}
    for mode in resolved_modes:
        m_recs = [r for r in records if r["mode"] == mode]
        exceeding_5s = [
            r["condition"]
            for r in m_recs
            if mode == "preview" and r["wall_ms"] >= PREVIEW_WALL_BUDGET_MS
        ]
        overhead_by_mode[mode] = {
            "max_gpu_ms": max((r["gpu_ms"] for r in m_recs), default=0.0),
            "max_wall_ms": max((r["wall_ms"] for r in m_recs), default=0.0),
            "max_wall_minus_gpu_ms": max((r["wall_minus_gpu_ms"] for r in m_recs), default=0.0),
            "max_adapter_overhead_ms": max((r["adapter_overhead_ms"] for r in m_recs), default=0.0),
            "total_ip_adapter_load_calls": sum(r["ip_adapter_load_calls"] for r in m_recs),
            "total_ip_adapter_unload_calls": sum(r["ip_adapter_unload_calls"] for r in m_recs),
            "exceeds_5s_preview_wall_budget_conditions": exceeding_5s if mode == "preview" else [],
        }

    post_clean_recs = [r for r in records if r["condition"] == "post_clean_isolation_check"]
    invariants = {
        "all_post_clean_zero_state_leak": all(bool(r["zero_state_leak"]) for r in post_clean_recs),
        "all_ip_adapter_loads_unloaded": all(
            r["ip_adapter_load_calls"] == r["ip_adapter_unload_calls"] for r in records
        ),
        "transparent_bg_changed_pixels_total": sum(
            r["transparent_bg_changed_pixels"] for r in records
        ),
        "alpha_mismatched_pixels_total": sum(r["alpha_mismatched_pixels"] for r in records),
    }

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#79 (parent #72; overhead tracking #149)",
        "timestamp_utc": ts,
        "command_line": command_line or shlex.join([sys.executable, __file__, *sys.argv[1:]]),
        "execution_mode": "dry_run" if backend == "stub" else "real_gpu",
        "real_gpu_verified": bool(meta.real_gpu_verified) if backend == "diffusers" else False,
        "backend": backend,
        "device": effective_device,
        "dtype": dtype,
        "silhouette_mode": silhouette_mode,
        "model_id": meta.model_id,
        "model_revision": resolved_model_rev,
        "auxiliary_model_revisions": aux_revs,
        "gpu_device_name": meta.gpu_device_name,
        "gpu_policy_matched": meta.gpu_policy_matched if backend == "diffusers" else None,
        "load_wall_ms": round(float(meta.load_wall_ms), 2),
        "peak_vram_allocated_mb": max(all_vram_alloc) if all_vram_alloc else None,
        "peak_vram_reserved_mb": max(all_vram_resv) if all_vram_resv else None,
        "canvas_size": {"width": size, "height": size},
        "reference_size": {"width": resolved_ref_size, "height": resolved_ref_size},
        "seed": seed,
        "strength": strength,
        "modes": list(resolved_modes),
        "conditions": list(resolved_conditions),
        "include_post_clean": include_post_clean,
        "warmup": warmup_info,
        "overhead_summary": {
            "preview_wall_budget_ms": PREVIEW_WALL_BUDGET_MS,
            "by_mode": overhead_by_mode,
        },
        "invariants": invariants,
        "input_png": input_art["path"],
        "reference_pngs": {
            "global": ref_global_art["path"],
            "mat_wood": ref_wood_art["path"],
            "mat_lace": ref_lace_art["path"],
        },
        "contact_sheet": sheet_art["path"],
        "records": records,
        "artifacts": recorder.to_manifest_dict(contact_sheet_path=sheet_art["path"]),
        **_git_info(),
        "python_version": sys.version.split()[0],
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        "# Issue #79 Per-Material Reference & IP-Adapter Overhead Summary",
        "",
        f"- **Execution Mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{backend}` on `{manifest['gpu_device_name']}` (`device={effective_device}`, `dtype={dtype}`)",
        f"- **Model**: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- **Silhouette Mode**: `{silhouette_mode}` | **Canvas**: `{size}x{size}` | **Ref Size**: `{resolved_ref_size}x{resolved_ref_size}` | **Seed**: `{seed}` | **Strength**: `{strength}`",
        f"- **Peak VRAM (MiB)**: allocated `{manifest['peak_vram_allocated_mb']}`, reserved `{manifest['peak_vram_reserved_mb']}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (`dirty={manifest['git_dirty']}`)",
        "",
    ]
    if not manifest["real_gpu_verified"]:
        summary_lines += [
            "> [!NOTE]",
            "> CPU `--dry-run` / stub execution verifies per-material priority routing, state isolation, timing schema, and artifact manifests only — NOT real SDXL/IP-Adapter GPU quality or CUDA latency.",
            "",
        ]

    summary_lines += [
        "## 4-Condition Comparison & Explicit Adapter Overhead (`gpu_ms` vs `wall_ms` vs `adapter_overhead_ms`)",
        "",
        "| Mode | Condition | Passes | Ref Applied | Method | GPU ms | Wall ms | Wall-GPU ms | Adapter Overhead ms | IP Load/Unload | Peak VRAM (MiB) | Wood Δ | Metal Δ | Lace Δ |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        vram_str = f"{r['peak_vram_allocated_mb']:.1f}" if r["peak_vram_allocated_mb"] is not None else "-"
        d = r.get("per_material_l1_delta_vs_none")
        if d:
            dw = f"{d['mat_wood_l1_vs_none']:.2f}"
            dm = f"{d['mat_metal_l1_vs_none']:.2f}"
            dl = f"{d['mat_lace_l1_vs_none']:.2f}"
        elif r["condition"] == "post_clean_isolation_check":
            leak_val = r.get("l1_drift_vs_initial_none")
            leak_s = f"leak={leak_val:.3f}" if leak_val is not None else "leak=n/a"
            dw = dm = dl = leak_s
        else:
            dw = dm = dl = "-"
        summary_lines.append(
            f"| `{r['mode']}` | `{r['condition']}` | {r.get('regional_pass_count', '-')} | "
            f"`{r['reference_image_applied']}` | `{r.get('reference_image_method')}` | "
            f"{r['gpu_ms']:.2f} | {r['wall_ms']:.2f} | {r['wall_minus_gpu_ms']:.2f} | "
            f"{r['adapter_overhead_ms']:.2f} | {r['ip_adapter_load_calls']}/{r['ip_adapter_unload_calls']} | "
            f"{vram_str} | {dw} | {dm} | {dl} |"
        )

    summary_lines += [
        "",
        "## IP-Adapter Overhead Breakdown (#79 / #149)",
        "",
        "- `gpu_ms` measures CUDA Event denoising time inside the diffusion pass only (`perf_counter_stub` on CPU dry-run).",
        "- `wall_ms` measures full end-to-end `engine.generate()` latency, including any `load_ip_adapter()` / `pipe.to()` / `unload_ip_adapter()` cycles.",
        "- `wall_minus_gpu_ms` records `max(0.0, wall_ms - gpu_ms)` for every case.",
        "- `adapter_overhead_ms` explicitly isolates IP-Adapter lifecycle overhead (directly timed `load_ip_adapter` + `pipe.to` + `set_ip_adapter_scale` + `unload_ip_adapter` when hooks fire, or wall-minus-GPU delta vs `none` on Diffusers without pipe hooks; `0.0` on CPU stub / clean non-reference runs).",
        "",
    ]
    for mode, ov in overhead_by_mode.items():
        budget_note = ""
        if mode == "preview":
            over = ov["exceeds_5s_preview_wall_budget_conditions"]
            budget_note = (
                f" | **Exceeds 5s preview wall budget**: `{over}`"
                if over
                else " | Within 5s preview wall budget"
            )
        summary_lines.append(
            f"- Mode `{mode}`: max `gpu_ms={ov['max_gpu_ms']:.2f}`, max `wall_ms={ov['max_wall_ms']:.2f}`, "
            f"max `wall_minus_gpu_ms={ov['max_wall_minus_gpu_ms']:.2f}`, "
            f"max `adapter_overhead_ms={ov['max_adapter_overhead_ms']:.2f}`, "
            f"total IP-Adapter load/unload calls `{ov['total_ip_adapter_load_calls']}/{ov['total_ip_adapter_unload_calls']}`{budget_note}"
        )

    summary_lines += [
        "",
        "## Auxiliary Model Revisions",
        "",
        "| Component | Repo ID | Loaded | Resolved Revision |",
        "| --- | --- | --- | --- |",
    ]
    for comp_name, comp_info in aux_revs.items():
        summary_lines.append(
            f"| `{comp_name}` | `{comp_info.get('repo_id')}` | `{comp_info.get('loaded')}` | `{comp_info.get('revision')}` |"
        )

    summary_lines += [
        "",
        "## PNG Artifacts (SHA-256)",
        "",
        "| Path | Dimensions | Bytes | SHA-256 |",
        "| --- | --- | ---: | --- |",
    ]
    for art in manifest["artifacts"]["png_files"]:
        summary_lines.append(
            f"| `{art['path']}` | `{art['width']}x{art['height']}` | {art['bytes']} | `{art['sha256']}` |"
        )

    summary_path = out_dir / "summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return {
        "output_dir": str(out_dir),
        "manifest_json": str(manifest_path),
        "summary_md": str(summary_path),
        "manifest": manifest,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Issue #79 reproducible per-material reference & IP-Adapter overhead benchmark CLI."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-dependency CPU stub verification (forces --backend stub --device cpu).",
    )
    parser.add_argument(
        "--backend",
        choices=("stub", "diffusers"),
        default="stub",
        help="Inference backend: 'stub' (CPU dry-run) or 'diffusers' (A100/H100 CUDA).",
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default=None,
        help="Target device ('cpu' for stub, 'cuda' for diffusers).",
    )
    parser.add_argument("--dtype", choices=VALID_DTYPES, default="bf16", help="Torch dtype (default: bf16).")
    parser.add_argument("--model-id", default=DEFAULT_SDXL_MODEL_ID, help="SDXL model ID or local path.")
    parser.add_argument("--model-revision", default=None, help="Optional HF model revision/commit SHA.")
    parser.add_argument("--local-files-only", action="store_true", help="Load HF weights strictly from cache.")
    parser.add_argument(
        "--silhouette-mode",
        choices=VALID_SILHOUETTE_MODES,
        default="preserve",
        help="Silhouette alpha policy (default: preserve).",
    )
    parser.add_argument("--size", type=int, default=512, help="Square canvas size in px (multiple of 8, default: 512).")
    parser.add_argument(
        "--reference-size",
        type=int,
        default=None,
        help="Synthetic reference image size in px (default: min(256, size)).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed (default: 42).")
    parser.add_argument("--strength", type=float, default=0.60, help="Denoising strength (default: 0.60).")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        help="Modes to evaluate (space- or comma-separated: preview, finish).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=list(VALID_CONDITIONS),
        help="Conditions to compare (default: none global_only per_material_only combined).",
    )
    parser.add_argument(
        "--skip-post-clean",
        action="store_true",
        help="Skip post-reference clean isolation verification pass.",
    )
    parser.add_argument("--preview-steps", type=int, default=6, help="Steps for preview mode (default: 6).")
    parser.add_argument("--finish-steps", type=int, default=25, help="Steps for finish mode (default: 25).")
    parser.add_argument("--preview-cfg", type=float, default=1.5, help="Guidance scale for preview mode (default: 1.5).")
    parser.add_argument("--finish-cfg", type=float, default=7.5, help="Guidance scale for finish mode (default: 7.5).")
    parser.add_argument("--no-warmup", action="store_true", help="Skip GPU warmup passes.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for PNGs, manifest.json, and summary.md.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    backend = "stub" if args.dry_run else args.backend
    device = "cpu" if backend == "stub" else (args.device or "cuda")
    cmd_str = shlex.join([sys.executable, __file__, *(argv if argv is not None else sys.argv[1:])])

    try:
        modes = _parse_modes(args.modes)
        conditions = _parse_conditions(args.conditions)
        result = run_material_reference_comparison(
            backend=backend,
            device=device,
            dtype=args.dtype,
            model_id=args.model_id,
            model_revision=args.model_revision,
            local_files_only=args.local_files_only,
            silhouette_mode=args.silhouette_mode,
            size=args.size,
            reference_size=args.reference_size,
            seed=args.seed,
            strength=args.strength,
            modes=modes,
            conditions=conditions,
            include_post_clean=not args.skip_post_clean,
            preview_steps=args.preview_steps,
            finish_steps=args.finish_steps,
            preview_cfg=args.preview_cfg,
            finish_cfg=args.finish_cfg,
            warmup=not args.no_warmup,
            output_dir=args.output_dir,
            command_line=cmd_str,
        )
    except ValueError as exc:
        print(f"VALIDATION ERROR: {exc}", file=sys.stderr)
        return EXIT_VALIDATION_ERROR
    except (GpuPolicyError, EngineLoadError) as exc:
        print(f"ENVIRONMENT/GPU POLICY ERROR: {exc}", file=sys.stderr)
        return EXIT_ENV_POLICY_ERROR
    except Exception as exc:
        print(f"RUNTIME ERROR: {exc}", file=sys.stderr)
        return EXIT_RUNTIME_ERROR

    m = result["manifest"]
    print(
        json.dumps(
            {
                "issue": m["issue"],
                "execution_mode": m["execution_mode"],
                "real_gpu_verified": m["real_gpu_verified"],
                "output_dir": result["output_dir"],
                "png_count": m["artifacts"]["png_count"],
                "overhead_summary": m["overhead_summary"],
                "invariants": m["invariants"],
            },
            ensure_ascii=False,
        )
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
