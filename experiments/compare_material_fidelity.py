#!/usr/bin/env python3
"""Reproducible material-detail strength-sweep benchmark CLI for AssetInk Issue #74 (parent #72).

Evaluates denoising strength (`0.35`, `0.55`, `0.75` by default) across `preview`
and `finish` modes on the deterministic 3-material Issue #72 fixture
(`mat_wood` #8B5A2B, `mat_metal` #B0B8C1, `mat_lace` #FFD4D4) using a single
resident inference engine (`weights_reloaded=False`):

  - Verifies exact step/strength parity (`effective_steps == int(steps * strength)`,
    applied `strength`, `steps`, zero weight reload).
  - Measures per-case `gpu_ms`, `wall_ms`, peak VRAM (MiB on CUDA; strictly `None`
    on CPU stub), masked L1 delta vs input (all / wood / metal / lace), and local
    high-frequency luminance gradient energy (texture detail proxy).
  - Verifies strict alpha & transparent-background invariance (`0` changed
    transparent background pixels, `0` alpha mismatched pixels under
    `silhouette_mode="preserve"`).
  - Resolves Hugging Face base `model_revision` and `auxiliary_model_revisions`
    (`lcm_lora_sdxl`, `taesdxl`, `ip_adapter` as actually loaded) offline via
    `experiments.hf_revision.resolve_hf_commit_hash` on real Diffusers/CUDA runs,
    keeping all HF revisions strictly `None` on CPU `--dry-run` / `--backend stub`.
  - Records every generated PNG path and SHA-256 checksum inside
    `manifest["artifacts"]`, alongside `summary.md` and `contact_sheet_issue74.png`.

Usage:
    # Zero-dependency CPU dry-run (pipeline, parity & manifest verification):
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/compare_material_fidelity.py \\
        --dry-run --size 64 --output-dir /tmp/issue74-dryrun

    # Real NVIDIA A100/H100 GPU run:
    .venv-gpu/bin/python experiments/compare_material_fidelity.py \\
        --backend diffusers --device cuda --dtype bf16 \\
        --output-dir experiments/runs/issue74-a100
"""

from __future__ import annotations

import argparse
from dataclasses import replace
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
from server.inference.presets import load_inference_presets
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, encode_png_rgba, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec

DEFAULT_STRENGTHS: tuple[float, ...] = (0.35, 0.55, 0.75)
DEFAULT_MODES: tuple[str, ...] = ("preview", "finish")
VALID_MODES: tuple[str, ...] = ("preview", "finish")

EXIT_OK = 0
EXIT_VALIDATION_ERROR = 2
EXIT_ENV_POLICY_ERROR = 5
EXIT_RUNTIME_ERROR = 7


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
    if isinstance(values, str):
        raw_items = [values]
    else:
        raw_items = list(values)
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


def _parse_strengths(values: Sequence[str] | Sequence[float] | str) -> tuple[float, ...]:
    if isinstance(values, str):
        raw_tokens = _parse_token_list(values)
    else:
        raw_tokens = []
        for v in values:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                raw_tokens.append(str(v))
            else:
                raw_tokens.extend(_parse_token_list(str(v)))
    if not raw_tokens:
        raise ValueError("At least one strength value must be specified.")
    parsed: list[float] = []
    for tok in raw_tokens:
        try:
            val = float(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid strength value {tok!r}: must be a float in (0.0, 1.0].") from exc
        if not math.isfinite(val) or val <= 0.0 or val > 1.0:
            raise ValueError(f"Strength {val!r} out of bounds; expected (0.0, 1.0].")
        if all(abs(val - existing) > 1e-6 for existing in parsed):
            parsed.append(val)
    return tuple(parsed)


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


def _masked_hf_energy(img: RgbaImage, mask: bytes) -> float:
    """Mean local luminance gradient magnitude inside mask (texture detail proxy)."""
    w, h = img.width, img.height
    p = img.pixels
    acc = 0.0
    cnt = 0
    for y in range(1, h - 1):
        row = y * w
        for x in range(1, w - 1):
            idx = row + x
            if mask[idx] == 0:
                continue
            o = idx * 4
            if p[o + 3] < 128:
                continue
            ox = (idx + 1) * 4
            oy = (idx + w) * 4
            l0 = 0.299 * p[o] + 0.587 * p[o + 1] + 0.114 * p[o + 2]
            lx = 0.299 * p[ox] + 0.587 * p[ox + 1] + 0.114 * p[ox + 2]
            ly = 0.299 * p[oy] + 0.587 * p[oy + 1] + 0.114 * p[oy + 2]
            acc += math.hypot(lx - l0, ly - l0)
            cnt += 1
    return round(acc / max(1, cnt), 3)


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


def _build_three_material_specs(size: int) -> tuple[Any, list[MaterialSpec], bytes]:
    fixture = build_issue72_three_material_fixture(size=size)
    mats = [
        MaterialSpec(
            id="mat_wood",
            name="Wood",
            prompt=EN_WOOD_PROMPT,
            color=WOOD_HEX,
            palette_colors=(WOOD_HEX,),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(size, size, fixture.wood_mask),
            mask_weights=fixture.wood_mask,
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
        ),
    ]
    union_mask = bytes(
        255 if (a or b or c) else 0
        for a, b, c in zip(fixture.wood_mask, fixture.metal_mask, fixture.lace_mask)
    )
    return fixture, mats, union_mask


def run_material_fidelity_comparison(
    *,
    backend: str = "stub",
    device: str | None = None,
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    model_revision: str | None = None,
    local_files_only: bool = False,
    silhouette_mode: str = "preserve",
    size: int = 512,
    seed: int = 42,
    modes: Sequence[str] = DEFAULT_MODES,
    strengths: Sequence[float] = DEFAULT_STRENGTHS,
    preview_steps: int = 6,
    finish_steps: int = 25,
    preview_cfg: float = 1.5,
    finish_cfg: float = 7.5,
    warmup: bool = True,
    output_dir: str | Path | None = None,
    command_line: str = "",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Issue #74 strength-sweep fidelity comparison and write PNGs, manifest.json, summary.md."""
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
    if preview_steps < 1 or finish_steps < 1:
        raise ValueError("preview_steps and finish_steps must be >= 1.")

    resolved_modes = _parse_modes(modes)
    resolved_strengths = _parse_strengths(strengths)
    effective_device = "cpu" if backend == "stub" else (device or "cuda")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(output_dir) if output_dir else Path("experiments/runs") / f"issue74-material-fidelity-{ts}"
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

    fixture, mats, union_mask = _build_three_material_specs(size)
    input_artifact = recorder.save_rgba("input_3mat", out_dir / "input_3mat.png", fixture.image_3mat)

    def _run_case(req: GenerateRequest) -> tuple[Any, float]:
        if hasattr(engine, "_config"):
            engine._config = replace(
                engine._config,
                silhouette_mode=silhouette_mode,
                interior_alpha_mode="preserve",
            )
        t0 = time.perf_counter()
        res = engine.generate(req, cancel_event=cancel_ev)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res, wall_ms

    warmup_info: dict[str, Any] = {"performed": False, "modes": {}}
    if backend == "diffusers" and warmup:
        warmup_info["performed"] = True
        for mode in resolved_modes:
            w_steps = preview_steps if mode == "preview" else finish_steps
            w_cfg = preview_cfg if mode == "preview" else finish_cfg
            w_req = GenerateRequest(
                request_id=f"i74-warmup-{mode}",
                layer_id="layer_bench",
                edit_revision=0,
                mode=mode,
                image=fixture.image_3mat,
                global_prompt="",
                negative_prompt="",
                materials=tuple(mats),
                region_mask_image=None,
                region_mask_weights=None,
                reference_image=None,
                settings=GenerationSettings(
                    steps=w_steps,
                    strength=0.55,
                    guidance_scale=w_cfg,
                    seed=seed,
                ),
            )
            w_res, w_wall = _run_case(w_req)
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
    all_vram_alloc: list[float] = []
    all_vram_resv: list[float] = []
    input_checker = _rgba_to_checker_rgb(fixture.image_3mat)

    for mode in resolved_modes:
        steps = preview_steps if mode == "preview" else finish_steps
        cfg = preview_cfg if mode == "preview" else finish_cfg
        row_tiles: list[tuple[str, bytes | None, int, int]] = [
            (f"{mode.upper()} INPUT", input_checker, size, size)
        ]
        for strength in resolved_strengths:
            req = GenerateRequest(
                request_id=f"i74-{mode}-s{int(round(strength * 100))}",
                layer_id="layer_bench",
                edit_revision=1,
                mode=mode,
                image=fixture.image_3mat,
                global_prompt="",
                negative_prompt="",
                materials=tuple(mats),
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
            res, wall_ms = _run_case(req)
            fname = f"sweep_{mode}_str_{strength:.2f}.png"
            art = recorder.save_rgba(f"output_{mode}_str_{strength:.2f}", out_dir / fname, res.image)

            expected_eff = max(1, int(steps * strength))
            applied_eff = res.applied_settings.get("effective_steps")
            applied_strength = res.applied_settings.get("strength")
            parity_exact = (
                applied_eff == expected_eff
                and applied_strength is not None
                and abs(float(applied_strength) - strength) < 1e-6
                and res.applied_settings.get("steps") == steps
                and res.applied_settings.get("weights_reloaded") is False
            )

            peak_alloc = _normalize_optional_mb(res.peak_vram_allocated_mb) if backend == "diffusers" else None
            peak_resv = _normalize_optional_mb(res.peak_vram_reserved_mb) if backend == "diffusers" else None
            if peak_alloc is not None:
                all_vram_alloc.append(peak_alloc)
            if peak_resv is not None:
                all_vram_resv.append(peak_resv)

            alpha_check = verify_alpha_invariance(fixture.image_3mat, res.image)
            l1_all = _masked_l1_rgb_delta(fixture.image_3mat, res.image, union_mask)
            l1_wood = _masked_l1_rgb_delta(fixture.image_3mat, res.image, fixture.wood_mask)
            l1_metal = _masked_l1_rgb_delta(fixture.image_3mat, res.image, fixture.metal_mask)
            l1_lace = _masked_l1_rgb_delta(fixture.image_3mat, res.image, fixture.lace_mask)
            hf_lace = _masked_hf_energy(res.image, fixture.lace_mask)
            hf_wood = _masked_hf_energy(res.image, fixture.wood_mask)
            hf_metal = _masked_hf_energy(res.image, fixture.metal_mask)

            row_tiles.append((f"{mode.upper()} S={strength:.2f}", _rgba_to_checker_rgb(res.image), size, size))
            records.append(
                {
                    "mode": mode,
                    "requested_steps": steps,
                    "requested_strength": strength,
                    "requested_guidance_scale": cfg,
                    "expected_effective_steps": expected_eff,
                    "applied_effective_steps": applied_eff,
                    "steps_executed": res.steps_executed,
                    "applied_strength": applied_strength,
                    "parity_exact": parity_exact,
                    "gpu_ms": round(float(res.gpu_ms), 2),
                    "wall_ms": wall_ms,
                    "timing_method": res.timing_method,
                    "peak_vram_allocated_mb": peak_alloc,
                    "peak_vram_reserved_mb": peak_resv,
                    "l1_delta_vs_input_all": l1_all,
                    "l1_delta_vs_input_wood": l1_wood,
                    "l1_delta_vs_input_metal": l1_metal,
                    "l1_delta_vs_input_lace": l1_lace,
                    "hf_energy_lace": hf_lace,
                    "hf_energy_wood": hf_wood,
                    "hf_energy_metal": hf_metal,
                    "transparent_bg_changed_pixels": alpha_check["transparent_bg_changed_pixels"],
                    "alpha_mismatched_pixels": alpha_check["alpha_mismatched_pixels"],
                    "output_png": art["path"],
                    "output_sha256": art["sha256"],
                    "applied_settings": res.applied_settings,
                }
            )
        sheet_rows.append(row_tiles)

    tile_size = min(256, max(64, size))
    sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(sheet_rows, tile_size=tile_size)
    sheet_art = recorder.save_rgb(
        "contact_sheet",
        out_dir / "contact_sheet_issue74.png",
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
        ip_adapter_loaded=False,
        cache_dir=cache_dir,
    )

    monotonic_l1_by_mode: dict[str, bool] = {}
    for mode in resolved_modes:
        mode_l1s = [r["l1_delta_vs_input_all"] for r in records if r["mode"] == mode]
        monotonic_l1_by_mode[mode] = all(
            mode_l1s[i] <= mode_l1s[i + 1] for i in range(len(mode_l1s) - 1)
        )

    invariants = {
        "all_parity_exact": all(r["parity_exact"] for r in records),
        "transparent_bg_changed_pixels_total": sum(r["transparent_bg_changed_pixels"] for r in records),
        "alpha_mismatched_pixels_total": sum(r["alpha_mismatched_pixels"] for r in records),
        "monotonic_l1_by_mode": monotonic_l1_by_mode,
    }

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#74 (parent #72)",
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
        "seed": seed,
        "modes": list(resolved_modes),
        "strengths": list(resolved_strengths),
        "step_config": {
            "preview_steps": preview_steps,
            "finish_steps": finish_steps,
            "preview_cfg": preview_cfg,
            "finish_cfg": finish_cfg,
        },
        "warmup": warmup_info,
        "invariants": invariants,
        "input_png": input_artifact["path"],
        "contact_sheet": sheet_art["path"],
        "records": records,
        "artifacts": recorder.to_manifest_dict(contact_sheet_path=sheet_art["path"]),
        **_git_info(),
        "python_version": sys.version.split()[0],
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    summary_lines = [
        "# Issue #74 Material Fidelity & Strength Sweep Summary",
        "",
        f"- **Execution Mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{backend}` on `{manifest['gpu_device_name']}` (`device={effective_device}`, `dtype={dtype}`)",
        f"- **Model**: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- **Silhouette Mode**: `{silhouette_mode}` | **Canvas**: `{size}x{size}` | **Seed**: `{seed}`",
        f"- **Peak VRAM (MiB)**: allocated `{manifest['peak_vram_allocated_mb']}`, reserved `{manifest['peak_vram_reserved_mb']}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (`dirty={manifest['git_dirty']}`)",
        "",
    ]
    if not manifest["real_gpu_verified"]:
        summary_lines += [
            "> [!NOTE]",
            "> CPU `--dry-run` / stub execution verifies CLI contracts, effective-step parity, alpha invariance, and artifact manifests only — NOT real SDXL GPU image quality or CUDA latency.",
            "",
        ]

    summary_lines += [
        "## Strength Sweep Results",
        "",
        "| Mode | Steps | Strength | Eff Steps | Parity | GPU ms | Wall ms | Peak VRAM (MiB) | L1 vs Input (All) | L1 vs Input (Lace) | HF Energy (Lace) | Alpha/BG Errs |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in records:
        vram_str = f"{r['peak_vram_allocated_mb']:.1f}" if r["peak_vram_allocated_mb"] is not None else "-"
        errs = r["transparent_bg_changed_pixels"] + r["alpha_mismatched_pixels"]
        summary_lines.append(
            f"| `{r['mode']}` | {r['requested_steps']} | {r['requested_strength']:.2f} | "
            f"{r['applied_effective_steps']} | `{r['parity_exact']}` | {r['gpu_ms']:.2f} | "
            f"{r['wall_ms']:.2f} | {vram_str} | {r['l1_delta_vs_input_all']:.3f} | "
            f"{r['l1_delta_vs_input_lace']:.3f} | {r['hf_energy_lace']:.3f} | {errs} |"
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
        description="Issue #74 reproducible strength-sweep and material-fidelity comparison CLI."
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
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed (default: 42).")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        help="Modes to evaluate (space- or comma-separated: preview, finish).",
    )
    parser.add_argument(
        "--strengths",
        nargs="+",
        default=[str(s) for s in DEFAULT_STRENGTHS],
        help="Denoising strengths to sweep (default: 0.35 0.55 0.75).",
    )
    parser.add_argument("--preview-steps", type=int, default=6, help="Steps for preview mode (default: 6).")
    parser.add_argument("--finish-steps", type=int, default=25, help="Steps for finish mode (default: 25).")
    parser.add_argument("--preview-cfg", type=float, default=1.5, help="Guidance scale for preview mode (default: 1.5).")
    parser.add_argument("--finish-cfg", type=float, default=7.5, help="Guidance scale for finish mode (default: 7.5).")
    parser.add_argument("--no-warmup", action="store_true", help="Skip GPU warmup passes before timed sweep.")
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
        strengths = _parse_strengths(args.strengths)
        result = run_material_fidelity_comparison(
            backend=backend,
            device=device,
            dtype=args.dtype,
            model_id=args.model_id,
            model_revision=args.model_revision,
            local_files_only=args.local_files_only,
            silhouette_mode=args.silhouette_mode,
            size=args.size,
            seed=args.seed,
            modes=modes,
            strengths=strengths,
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
                "invariants": m["invariants"],
            },
            ensure_ascii=False,
        )
    )
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
