#!/usr/bin/env python3
"""Reproducible interior material translucency benchmark CLI for AssetInk Issue #77 (parent #72).

Evaluates `interior_alpha_mode` (`preserve` vs `auto`, plus optional explicit
`lace_mesh` / `tinted_glass`) across `preview` and `finish` modes on a
deterministic 4-material swatch fixture:
  1. `mat_wood`  (#8B5A2B): opaque carved oak wood panel (must carve 0 holes)
  2. `mat_metal` (#B0B8C1): opaque brushed silver metal plate (must carve 0 holes)
  3. `mat_lace`  (#FFD4D4): pale pink openwork floral lace mesh
  4. `mat_glass` (#7DD3FC): sky-blue tinted translucent crystal glass pane

Verifies & records:
  - Per-material alpha statistics (transparent, semi-transparent, opaque counts &
    ratios, mean alpha, mean visible RGB).
  - Multi-background compositing fringe checks (`check_multi_background_fringe`)
    across white `(255, 255, 255)`, black `(0, 0, 0)`, and green `(34, 197, 94)`.
  - Strict safety invariants: 0 holes on opaque wood/metal, 0 alpha drift under
    `preserve` mode, 0 transparent background bleed, and canonical `(0, 0, 0, 0)`
    transparent pixels.
  - Hugging Face `model_revision` and `auxiliary_model_revisions`
    (`lcm_lora_sdxl`, `taesdxl`, `ip_adapter` as actually loaded) resolved offline
    via `experiments.hf_revision.resolve_hf_commit_hash` on real Diffusers/CUDA
    runs and strictly `None` on CPU `--dry-run` / `--backend stub`.
  - Every generated PNG path and SHA-256 checksum inside `manifest["artifacts"]`,
    plus `summary.md` and `contact_sheet_issue77_backgrounds.png`.

Usage:
    # Zero-dependency CPU dry-run verification:
    PYTHONDONTWRITEBYTECODE=1 python3 -B experiments/compare_interior_alpha.py \\
        --dry-run --size 64 --output-dir /tmp/issue77-dryrun

    # Real NVIDIA A100/H100 GPU run:
    .venv-gpu/bin/python experiments/compare_interior_alpha.py \\
        --backend diffusers --device cuda --dtype bf16 \\
        --output-dir experiments/runs/issue77-a100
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
from experiments.verify_jp_materials import verify_alpha_invariance
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    EngineLoadError,
    GpuPolicyError,
    InferenceEngineConfig,
    VALID_CROP_DETAIL_MODES,
    VALID_DTYPES,
    VALID_INTERIOR_ALPHA_MODES,
    VALID_SILHOUETTE_MODES,
    composite_rgba_over_rgb,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.interior_alpha import check_multi_background_fringe
from server.inference.presets import load_inference_presets
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, encode_png_rgba, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec

DEFAULT_MODES: tuple[str, ...] = ("preview", "finish")
VALID_MODES: tuple[str, ...] = ("preview", "finish")
DEFAULT_IA_MODES: tuple[str, ...] = ("preserve", "auto")

BG_WHITE = (255, 255, 255)
BG_BLACK = (0, 0, 0)
BG_GREEN = (34, 197, 94)
THREE_BGS: tuple[tuple[int, int, int], ...] = (BG_WHITE, BG_BLACK, BG_GREEN)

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
        raise ValueError("At least one generation mode must be specified (preview or finish).")
    deduped: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in VALID_MODES:
            raise ValueError(f"Unsupported mode {tok!r}; expected one of {VALID_MODES}.")
        if low not in deduped:
            deduped.append(low)
    return tuple(deduped)


def _parse_interior_alpha_modes(values: Sequence[str] | str) -> tuple[str, ...]:
    tokens = _parse_token_list(values)
    if not tokens:
        raise ValueError(
            f"At least one interior_alpha_mode must be specified ({VALID_INTERIOR_ALPHA_MODES})."
        )
    deduped: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low not in VALID_INTERIOR_ALPHA_MODES:
            raise ValueError(
                f"Unsupported interior_alpha_mode {tok!r}; expected one of {VALID_INTERIOR_ALPHA_MODES}."
            )
        if low not in deduped:
            deduped.append(low)
    return tuple(deduped)


def _mask_stats_rgba(
    img: RgbaImage,
    mask: bytes,
    *,
    backdrop_rgb: tuple[int, int, int] = BG_WHITE,
) -> dict[str, Any]:
    src = img.pixels
    n = img.width * img.height
    br, bg, bb = backdrop_rgb
    total = 0
    trans = 0
    semi = 0
    opaque = 0
    a_sum = 0
    r_sum = 0
    g_sum = 0
    b_sum = 0
    vis_count = 0
    vis_luma_sum = 0.0
    vis_luma_sq_sum = 0.0
    comp_luma_sum = 0.0
    comp_luma_sq_sum = 0.0
    for idx in range(n):
        if mask[idx] == 0:
            continue
        total += 1
        p4 = idx * 4
        r = src[p4]
        g = src[p4 + 1]
        b = src[p4 + 2]
        a = src[p4 + 3]
        a_sum += a
        if a == 0:
            trans += 1
        elif a == 255:
            opaque += 1
        else:
            semi += 1
        if a > 0:
            r_sum += r
            g_sum += g
            b_sum += b
            vis_count += 1
            vl = 0.299 * r + 0.587 * g + 0.114 * b
            vis_luma_sum += vl
            vis_luma_sq_sum += vl * vl
        inv = 255 - a
        cr = (r * a + br * inv + 127) // 255
        cg = (g * a + bg * inv + 127) // 255
        cb = (b * a + bb * inv + 127) // 255
        cl = 0.299 * cr + 0.587 * cg + 0.114 * cb
        comp_luma_sum += cl
        comp_luma_sq_sum += cl * cl

    if vis_count > 0:
        vis_luma_mean = vis_luma_sum / vis_count
        vis_luma_var = max(0.0, (vis_luma_sq_sum / vis_count) - (vis_luma_mean * vis_luma_mean))
        vis_luma_std = math.sqrt(vis_luma_var)
    else:
        vis_luma_mean = 0.0
        vis_luma_std = 0.0

    if total > 0:
        comp_luma_mean = comp_luma_sum / total
        comp_luma_var = max(0.0, (comp_luma_sq_sum / total) - (comp_luma_mean * comp_luma_mean))
        comp_luma_std = math.sqrt(comp_luma_var)
    else:
        comp_luma_std = 0.0

    return {
        "mask_pixels": total,
        "transparent_pixels": trans,
        "semi_transparent_pixels": semi,
        "opaque_pixels": opaque,
        "transparent_ratio": round(trans / max(1, total), 5),
        "semi_ratio": round(semi / max(1, total), 5),
        "mean_alpha": round(a_sum / max(1, total), 2),
        "mean_visible_rgb": [
            round(r_sum / max(1, vis_count), 2),
            round(g_sum / max(1, vis_count), 2),
            round(b_sum / max(1, vis_count), 2),
        ],
        "visible_luma_mean": round(vis_luma_mean, 3),
        "visible_luma_std": round(vis_luma_std, 3),
        "luma_std": round(comp_luma_std, 3),
    }


def _count_transparent_invariants(inp: RgbaImage, out: RgbaImage) -> dict[str, int]:
    pi = inp.pixels
    po = out.pixels
    n = inp.width * inp.height
    bg_changed = 0
    non_canonical = 0
    for idx in range(n):
        o = idx * 4
        ai = pi[o + 3]
        ao = po[o + 3]
        if ai == 0 and (ao != 0 or po[o] != 0 or po[o + 1] != 0 or po[o + 2] != 0):
            bg_changed += 1
        if ao == 0 and (po[o] != 0 or po[o + 1] != 0 or po[o + 2] != 0):
            non_canonical += 1
    return {
        "transparent_bg_changed_pixels": bg_changed,
        "non_canonical_transparent_pixels": non_canonical,
    }


def build_four_material_alpha_fixture(
    size: int = 512,
) -> tuple[RgbaImage, list[MaterialSpec], dict[str, bytes]]:
    """Deterministic 4-material swatch fixture: wood, metal, floral lace, tinted glass."""
    w = h = size
    px = bytearray(w * h * 4)
    masks = {
        "mat_wood": bytearray(w * h),
        "mat_metal": bytearray(w * h),
        "mat_lace": bytearray(w * h),
        "mat_glass": bytearray(w * h),
    }

    x0, x1 = int(w * 0.12), int(w * 0.88)
    y0, y1 = int(h * 0.12), int(h * 0.88)
    mx = w // 2
    my = h // 2
    gap = max(2, int(round(size * 6.0 / 512.0)))

    quads = [
        ("mat_wood", x0, y0, mx - gap, my - gap, (139, 90, 43)),
        ("mat_metal", mx + gap, y0, x1, my - gap, (176, 184, 193)),
        ("mat_lace", x0, my + gap, mx - gap, y1, (255, 212, 212)),
        ("mat_glass", mx + gap, my + gap, x1, y1, (125, 211, 252)),
    ]
    for mid, qx0, qy0, qx1, qy1, (r, g, b) in quads:
        for y in range(qy0, qy1):
            row = y * w
            for x in range(qx0, qx1):
                idx = row + x
                o4 = idx * 4
                px[o4], px[o4 + 1], px[o4 + 2], px[o4 + 3] = r, g, b, 255
                masks[mid][idx] = 255

    img = RgbaImage(width=w, height=h, pixels=bytes(px))
    mask_bytes = {k: bytes(v) for k, v in masks.items()}
    mats = [
        MaterialSpec(
            id="mat_wood",
            name="Carved Wood",
            prompt="opaque carved dark oak wood panel with natural timber grain",
            color="#8B5A2B",
            palette_colors=("#8B5A2B",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, mask_bytes["mat_wood"]),
            mask_weights=mask_bytes["mat_wood"],
        ),
        MaterialSpec(
            id="mat_metal",
            name="Brushed Metal",
            prompt="opaque brushed polished silver metal plate with crisp bevel highlight",
            color="#B0B8C1",
            palette_colors=("#B0B8C1",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, mask_bytes["mat_metal"]),
            mask_weights=mask_bytes["mat_metal"],
        ),
        MaterialSpec(
            id="mat_lace",
            name="Floral Lace",
            prompt="delicate pale pink openwork floral lace mesh with fine embroidered holes and airy threads",
            color="#FFD4D4",
            palette_colors=("#FFD4D4",),
            opacity=0.85,
            mask_image=mask_weights_to_rgba_image(w, h, mask_bytes["mat_lace"]),
            mask_weights=mask_bytes["mat_lace"],
        ),
        MaterialSpec(
            id="mat_glass",
            name="Tinted Glass",
            prompt="translucent sky-blue tinted crystal glass pane with glossy specular highlights and dark rim",
            color="#7DD3FC",
            palette_colors=("#7DD3FC",),
            opacity=0.65,
            mask_image=mask_weights_to_rgba_image(w, h, mask_bytes["mat_glass"]),
            mask_weights=mask_bytes["mat_glass"],
        ),
    ]
    return img, mats, mask_bytes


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


def run_interior_alpha_comparison(
    *,
    backend: str = "stub",
    device: str | None = None,
    dtype: str = "bf16",
    model_id: str = DEFAULT_SDXL_MODEL_ID,
    model_revision: str | None = None,
    local_files_only: bool = False,
    silhouette_mode: str = "preserve",
    crop_detail_mode: str = "off",
    include_crop_detail_comparison: bool = False,
    size: int = 512,
    seed: int = 42,
    strength: float = 0.65,
    modes: Sequence[str] = DEFAULT_MODES,
    interior_alpha_modes: Sequence[str] = DEFAULT_IA_MODES,
    preview_steps: int = 6,
    finish_steps: int = 25,
    preview_cfg: float = 1.5,
    finish_cfg: float = 7.5,
    warmup: bool = True,
    output_dir: str | Path | None = None,
    command_line: str = "",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Issue #77 interior alpha comparison and write PNGs, manifest.json, and summary.md."""
    if backend not in ("stub", "diffusers"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'stub' or 'diffusers'.")
    if dtype not in VALID_DTYPES:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {VALID_DTYPES}.")
    if silhouette_mode not in VALID_SILHOUETTE_MODES:
        raise ValueError(
            f"Unsupported silhouette_mode {silhouette_mode!r}; expected one of {VALID_SILHOUETTE_MODES}."
        )
    if crop_detail_mode not in VALID_CROP_DETAIL_MODES:
        raise ValueError(
            f"Unsupported crop_detail_mode {crop_detail_mode!r}; expected one of {VALID_CROP_DETAIL_MODES}."
        )
    if size < 48 or size > 4096 or (size % 8 != 0):
        raise ValueError(f"size must be a multiple of 8 in [48, 4096], got {size}.")
    if not math.isfinite(strength) or strength <= 0.0 or strength > 1.0:
        raise ValueError(f"strength must be in (0.0, 1.0], got {strength!r}.")
    if preview_steps < 1 or finish_steps < 1:
        raise ValueError("preview_steps and finish_steps must be >= 1.")

    resolved_modes = _parse_modes(modes)
    resolved_ia_modes = _parse_interior_alpha_modes(interior_alpha_modes)
    effective_device = "cpu" if backend == "stub" else (device or "cuda")

    conditions: list[tuple[str, str, str, str]] = [
        (
            ia_mode,
            ia_mode,
            crop_detail_mode,
            ia_mode.upper() if crop_detail_mode == "off" else f"{ia_mode.upper()} CROP={crop_detail_mode.upper()}",
        )
        for ia_mode in resolved_ia_modes
    ]
    if include_crop_detail_comparison:
        conditions.append(("auto_crop_force", "auto", "force", "AUTO_CROP_FORCE"))

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(output_dir) if output_dir else Path("experiments/runs") / f"issue77-interior-alpha-{ts}"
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
        crop_detail_mode=crop_detail_mode,
        use_preview_tiny_vae=True,
        use_prompt_cache=True,
        regional_strategy="latent_multidiffusion",
    )
    engine: Any = StubInferenceEngine(config) if backend == "stub" else DiffusersInferenceEngine(config)
    meta = engine.load()
    cancel_ev = threading.Event()

    alpha_img, alpha_mats, alpha_masks = build_four_material_alpha_fixture(size=size)
    input_artifact = recorder.save_rgba("input_4mat", out_dir / "input_4mat.png", alpha_img)

    def _run_case(
        req: GenerateRequest,
        *,
        ia_mode: str,
        cond_crop_mode: str,
    ) -> tuple[Any, float]:
        if hasattr(engine, "_config"):
            engine._config = replace(
                engine._config,
                silhouette_mode=silhouette_mode,
                interior_alpha_mode=ia_mode,
                crop_detail_mode=cond_crop_mode,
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
                request_id=f"i77-warmup-{mode}",
                layer_id="layer_bench",
                edit_revision=0,
                mode=mode,
                image=alpha_img,
                global_prompt="detailed game material swatch panel on pure white studio backdrop",
                negative_prompt="",
                materials=tuple(alpha_mats),
                region_mask_image=None,
                region_mask_weights=None,
                reference_image=None,
                settings=GenerationSettings(
                    steps=w_steps,
                    strength=strength,
                    guidance_scale=w_cfg,
                    seed=seed,
                    interior_alpha_mode="preserve",
                    crop_detail_mode="off",
                ),
            )
            w_res, w_wall = _run_case(w_req, ia_mode="preserve", cond_crop_mode="off")
            warmup_info["modes"][mode] = {
                "gpu_ms": round(float(w_res.gpu_ms), 2),
                "wall_ms": w_wall,
            }
    elif backend == "stub":
        warmup_info["reason"] = "cpu_stub_dry_run"
    else:
        warmup_info["reason"] = "disabled_by_flag"

    composite_mode = "finish" if "finish" in resolved_modes else resolved_modes[0]
    records: list[dict[str, Any]] = []
    sheet_rows: list[list[tuple[str, bytes | None, int, int]]] = []
    all_vram_alloc: list[float] = []
    all_vram_resv: list[float] = []

    for mode in resolved_modes:
        steps = preview_steps if mode == "preview" else finish_steps
        cfg = preview_cfg if mode == "preview" else finish_cfg
        for cond_id, ia_mode, cond_crop_mode, panel_prefix in conditions:
            req = GenerateRequest(
                request_id=f"i77-{mode}-{cond_id}",
                layer_id="layer_bench",
                edit_revision=1,
                mode=mode,
                image=alpha_img,
                global_prompt="detailed game material swatch panel on pure white studio backdrop",
                negative_prompt="",
                materials=tuple(alpha_mats),
                region_mask_image=None,
                region_mask_weights=None,
                reference_image=None,
                settings=GenerationSettings(
                    steps=steps,
                    strength=strength,
                    guidance_scale=cfg,
                    seed=seed,
                    interior_alpha_mode=ia_mode,
                    crop_detail_mode=cond_crop_mode,
                ),
            )
            res, wall_ms = _run_case(req, ia_mode=ia_mode, cond_crop_mode=cond_crop_mode)
            fname = f"alpha_{mode}_{cond_id}.png"
            out_art = recorder.save_rgba(f"output_{mode}_{cond_id}", out_dir / fname, res.image)

            raw_backdrop = res.applied_settings.get("studio_backdrop_rgb", [255, 255, 255])
            backdrop = (int(raw_backdrop[0]), int(raw_backdrop[1]), int(raw_backdrop[2]))
            per_mat_stats = {
                mid: _mask_stats_rgba(res.image, mb, backdrop_rgb=backdrop)
                for mid, mb in alpha_masks.items()
            }
            per_mat_fringe = {
                mid: check_multi_background_fringe(
                    res.image,
                    mask_weights=mb,
                    backgrounds=THREE_BGS,
                    backdrop_rgb=backdrop,
                )
                for mid, mb in alpha_masks.items()
            }
            overall_fringe = check_multi_background_fringe(
                res.image,
                backgrounds=THREE_BGS,
                backdrop_rgb=backdrop,
            )
            trans_inv = _count_transparent_invariants(alpha_img, res.image)
            preserve_alpha_mismatch = (
                verify_alpha_invariance(alpha_img, res.image)["alpha_mismatched_pixels"]
                if ia_mode == "preserve"
                else None
            )

            peak_alloc = _normalize_optional_mb(res.peak_vram_allocated_mb) if backend == "diffusers" else None
            peak_resv = _normalize_optional_mb(res.peak_vram_reserved_mb) if backend == "diffusers" else None
            if peak_alloc is not None:
                all_vram_alloc.append(peak_alloc)
            if peak_resv is not None:
                all_vram_resv.append(peak_resv)

            bg_previews: dict[str, dict[str, str]] = {}
            if mode == composite_mode:
                bg_row: list[tuple[str, bytes | None, int, int]] = []
                for bg_name, bg_rgb in (("white", BG_WHITE), ("black", BG_BLACK), ("green", BG_GREEN)):
                    comp = composite_rgba_over_rgb(res.image, bg_rgb)
                    bfname = f"alpha_{mode}_{cond_id}_on_{bg_name}.png"
                    bg_art = recorder.save_rgb(
                        f"bg_{mode}_{cond_id}_{bg_name}",
                        out_dir / bfname,
                        size,
                        size,
                        comp,
                    )
                    bg_previews[bg_name] = {"path": bg_art["path"], "sha256": bg_art["sha256"]}
                    bg_row.append((f"{panel_prefix} {bg_name.upper()}", comp, size, size))
                sheet_rows.append(bg_row)

            opaque_zero_holes = (
                per_mat_stats["mat_wood"]["transparent_pixels"] == 0
                and per_mat_stats["mat_metal"]["transparent_pixels"] == 0
            )
            records.append(
                {
                    "condition": cond_id,
                    "mode": mode,
                    "interior_alpha_mode": ia_mode,
                    "crop_detail_mode": cond_crop_mode,
                    "crop_detail_applied": bool(res.applied_settings.get("crop_detail_applied", False)),
                    "crop_detail_rois_processed": int(
                        res.applied_settings.get("crop_detail_rois_processed", 0)
                    ),
                    "gpu_ms": round(float(res.gpu_ms), 2),
                    "wall_ms": wall_ms,
                    "timing_method": res.timing_method,
                    "peak_vram_allocated_mb": peak_alloc,
                    "peak_vram_reserved_mb": peak_resv,
                    "material_interior_alpha_modes": res.applied_settings.get(
                        "material_interior_alpha_modes"
                    ),
                    "interior_alpha_applied": res.applied_settings.get("interior_alpha_applied"),
                    "lace_transparent_ratio": per_mat_stats["mat_lace"]["transparent_ratio"],
                    "lace_luma_std": per_mat_stats["mat_lace"]["luma_std"],
                    "lace_visible_luma_std": per_mat_stats["mat_lace"]["visible_luma_std"],
                    "per_material_alpha_stats": per_mat_stats,
                    "opaque_materials_zero_holes": opaque_zero_holes,
                    "transparent_bg_changed_pixels": trans_inv["transparent_bg_changed_pixels"],
                    "non_canonical_transparent_pixels": trans_inv["non_canonical_transparent_pixels"],
                    "preserve_alpha_mismatched_pixels": preserve_alpha_mismatch,
                    "overall_fringe": overall_fringe,
                    "per_material_fringe": per_mat_fringe,
                    "output_png": out_art["path"],
                    "output_sha256": out_art["sha256"],
                    "background_previews": bg_previews,
                    "applied_settings": res.applied_settings,
                }
            )

    tile_size = min(256, max(64, size))
    sheet_rgb, sheet_w, sheet_h = build_grid_contact_sheet_rgb(sheet_rows, tile_size=tile_size)
    sheet_art = recorder.save_rgb(
        "contact_sheet",
        out_dir / "contact_sheet_issue77_backgrounds.png",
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

    preserve_records = [r for r in records if r["interior_alpha_mode"] == "preserve"]
    invariants: dict[str, Any] = {
        "all_opaque_materials_zero_holes": all(r["opaque_materials_zero_holes"] for r in records),
        "all_preserve_mode_zero_alpha_drift": all(
            r["preserve_alpha_mismatched_pixels"] == 0 for r in preserve_records
        ),
        "all_overall_fringe_passed": all(bool(r["overall_fringe"]["passed"]) for r in records),
        "transparent_bg_changed_pixels_total": sum(
            r["transparent_bg_changed_pixels"] for r in records
        ),
        "non_canonical_transparent_pixels_total": sum(
            r["non_canonical_transparent_pixels"] for r in records
        ),
    }

    crop_detail_comparison: dict[str, Any] | None = None
    if include_crop_detail_comparison:
        crop_force_recs = [r for r in records if r["condition"] == "auto_crop_force"]
        invariants["auto_crop_force_applied"] = bool(crop_force_recs) and all(
            r["crop_detail_applied"] for r in crop_force_recs
        )
        crop_detail_comparison = {}
        for mode in resolved_modes:
            mode_by_cond = {
                r["condition"]: r for r in records if r["mode"] == mode
            }
            per_cond: dict[str, Any] = {}
            for cid, _, _, _ in conditions:
                rec = mode_by_cond.get(cid)
                if rec is None:
                    continue
                lace_st = rec["per_material_alpha_stats"]["mat_lace"]
                glass_st = rec["per_material_alpha_stats"]["mat_glass"]
                per_cond[cid] = {
                    "interior_alpha_mode": rec["interior_alpha_mode"],
                    "crop_detail_mode": rec["crop_detail_mode"],
                    "crop_detail_applied": rec["crop_detail_applied"],
                    "crop_detail_rois_processed": rec["crop_detail_rois_processed"],
                    "lace_transparent_ratio": lace_st["transparent_ratio"],
                    "lace_transparent_pixels": lace_st["transparent_pixels"],
                    "lace_luma_std": lace_st["luma_std"],
                    "lace_visible_luma_std": lace_st["visible_luma_std"],
                    "glass_semi_ratio": glass_st["semi_ratio"],
                    "opaque_materials_zero_holes": rec["opaque_materials_zero_holes"],
                    "overall_fringe_passed": bool(rec["overall_fringe"]["passed"]),
                    "lace_fringe_passed": bool(rec["per_material_fringe"]["mat_lace"]["passed"]),
                    "gpu_ms": rec["gpu_ms"],
                    "wall_ms": rec["wall_ms"],
                    "output_png": rec["output_png"],
                    "output_sha256": rec["output_sha256"],
                }
            deltas: dict[str, Any] | None = None
            if "auto" in per_cond and "auto_crop_force" in per_cond:
                a_rec = per_cond["auto"]
                c_rec = per_cond["auto_crop_force"]
                deltas = {
                    "lace_transparent_ratio_delta": round(
                        c_rec["lace_transparent_ratio"] - a_rec["lace_transparent_ratio"], 5
                    ),
                    "lace_luma_std_delta": round(
                        c_rec["lace_luma_std"] - a_rec["lace_luma_std"], 3
                    ),
                    "lace_visible_luma_std_delta": round(
                        c_rec["lace_visible_luma_std"] - a_rec["lace_visible_luma_std"], 3
                    ),
                    "gpu_ms_delta": round(c_rec["gpu_ms"] - a_rec["gpu_ms"], 2),
                    "wall_ms_delta": round(c_rec["wall_ms"] - a_rec["wall_ms"], 2),
                }
            crop_detail_comparison[mode] = {
                "conditions": per_cond,
                "delta_auto_crop_force_vs_auto": deltas,
            }

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "issue": "#77 (parent #72)",
        "timestamp_utc": ts,
        "command_line": command_line or shlex.join([sys.executable, __file__, *sys.argv[1:]]),
        "execution_mode": "dry_run" if backend == "stub" else "real_gpu",
        "real_gpu_verified": bool(meta.real_gpu_verified) if backend == "diffusers" else False,
        "backend": backend,
        "device": effective_device,
        "dtype": dtype,
        "silhouette_mode": silhouette_mode,
        "crop_detail_mode": crop_detail_mode,
        "include_crop_detail_comparison": bool(include_crop_detail_comparison),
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
        "strength": strength,
        "modes": list(resolved_modes),
        "interior_alpha_modes": list(resolved_ia_modes),
        "conditions": [cond_id for cond_id, _, _, _ in conditions],
        "composite_preview_mode": composite_mode,
        "warmup": warmup_info,
        "invariants": invariants,
        "crop_detail_comparison": crop_detail_comparison,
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
        "# Issue #77 Interior Alpha & Translucency Verification Summary",
        "",
        f"- **Execution Mode**: `{manifest['execution_mode']}` (`real_gpu_verified={manifest['real_gpu_verified']}`)",
        f"- **Backend / Device**: `{backend}` on `{manifest['gpu_device_name']}` (`device={effective_device}`, `dtype={dtype}`)",
        f"- **Model**: `{manifest['model_id']}` (`revision={manifest['model_revision']}`)",
        f"- **Silhouette Mode**: `{silhouette_mode}` | **Crop Detail Mode**: `{crop_detail_mode}` (`include_comparison={bool(include_crop_detail_comparison)}`) | **Canvas**: `{size}x{size}` | **Seed**: `{seed}` | **Strength**: `{strength}`",
        f"- **Peak VRAM (MiB)**: allocated `{manifest['peak_vram_allocated_mb']}`, reserved `{manifest['peak_vram_reserved_mb']}`",
        f"- **Git SHA**: `{manifest['git_sha']}` (`dirty={manifest['git_dirty']}`)",
        "",
    ]
    if not manifest["real_gpu_verified"]:
        summary_lines += [
            "> [!NOTE]",
            "> CPU `--dry-run` / stub execution verifies interior alpha routing, opaque-material zero-hole invariants, multi-background fringe checks, and artifact manifests only — NOT real SDXL GPU image quality or CUDA latency.",
            "",
        ]

    summary_lines += [
        "## Interior Alpha Results (White / Black / Green Backgrounds)",
        "",
        "| Mode | Condition | IA Mode | Crop Detail | ROIs | GPU ms | Wall ms | Peak VRAM (MiB) | Opaque 0-Holes | Lace Trans % | Lace Luma Std | Glass Semi % | Overall Fringe Pass |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        vram_str = f"{r['peak_vram_allocated_mb']:.1f}" if r["peak_vram_allocated_mb"] is not None else "-"
        lace_t = r["per_material_alpha_stats"]["mat_lace"]["transparent_ratio"] * 100.0
        lace_lstd = r["per_material_alpha_stats"]["mat_lace"]["luma_std"]
        glass_s = r["per_material_alpha_stats"]["mat_glass"]["semi_ratio"] * 100.0
        summary_lines.append(
            f"| `{r['mode']}` | `{r['condition']}` | `{r['interior_alpha_mode']}` | `{r['crop_detail_mode']}` | "
            f"{r['crop_detail_rois_processed']} | {r['gpu_ms']:.2f} | {r['wall_ms']:.2f} | "
            f"{vram_str} | `{r['opaque_materials_zero_holes']}` | {lace_t:.2f}% | {lace_lstd:.2f} | "
            f"{glass_s:.2f}% | `{r['overall_fringe']['passed']}` |"
        )

    if crop_detail_comparison:
        summary_lines += [
            "",
            "## Side-by-Side Crop-Detail Comparison (`preserve` vs `auto` vs `auto_crop_force`)",
            "",
            "| Mode | Condition | Lace Trans % | Lace Luma Std | Visible Luma Std | Lace Fringe Pass | Opaque 0-Holes | GPU ms | Wall ms |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |",
        ]
        for mode, mcomp in crop_detail_comparison.items():
            for cid, cinfo in mcomp["conditions"].items():
                summary_lines.append(
                    f"| `{mode}` | `{cid}` | {cinfo['lace_transparent_ratio'] * 100.0:.2f}% | "
                    f"{cinfo['lace_luma_std']:.2f} | {cinfo['lace_visible_luma_std']:.2f} | "
                    f"`{cinfo['lace_fringe_passed']}` | `{cinfo['opaque_materials_zero_holes']}` | "
                    f"{cinfo['gpu_ms']:.2f} | {cinfo['wall_ms']:.2f} |"
                )
            delta = mcomp.get("delta_auto_crop_force_vs_auto")
            if delta is not None:
                summary_lines.append(
                    f"- **`{mode}` delta (`auto_crop_force` - `auto`)**: "
                    f"lace_transparent_ratio `{delta['lace_transparent_ratio_delta'] * 100.0:+.2f}%`, "
                    f"lace_luma_std `{delta['lace_luma_std_delta']:+.2f}`, "
                    f"gpu_ms `{delta['gpu_ms_delta']:+.2f} ms`, "
                    f"wall_ms `{delta['wall_ms_delta']:+.2f} ms`"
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
        description="Issue #77 reproducible interior material translucency comparison CLI."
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
    parser.add_argument(
        "--crop-detail-mode",
        choices=VALID_CROP_DETAIL_MODES,
        default="off",
        help="Issue #76 crop-detail refinement mode for standard conditions (default: off).",
    )
    parser.add_argument(
        "--include-crop-detail-comparison",
        action="store_true",
        help="Append an `auto_crop_force` condition (interior_alpha_mode=auto + crop_detail_mode=force) for side-by-side lace openwork comparison.",
    )
    parser.add_argument("--size", type=int, default=512, help="Square canvas size in px (multiple of 8, default: 512).")
    parser.add_argument("--seed", type=int, default=42, help="Fixed RNG seed (default: 42).")
    parser.add_argument("--strength", type=float, default=0.65, help="Denoising strength (default: 0.65).")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        help="Modes to evaluate (space- or comma-separated: preview, finish).",
    )
    parser.add_argument(
        "--interior-alpha-modes",
        nargs="+",
        default=list(DEFAULT_IA_MODES),
        help="Interior alpha modes to compare (default: preserve auto).",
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
        ia_modes = _parse_interior_alpha_modes(args.interior_alpha_modes)
        result = run_interior_alpha_comparison(
            backend=backend,
            device=device,
            dtype=args.dtype,
            model_id=args.model_id,
            model_revision=args.model_revision,
            local_files_only=args.local_files_only,
            silhouette_mode=args.silhouette_mode,
            crop_detail_mode=args.crop_detail_mode,
            include_crop_detail_comparison=args.include_crop_detail_comparison,
            size=args.size,
            seed=args.seed,
            strength=args.strength,
            modes=modes,
            interior_alpha_modes=ia_modes,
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
