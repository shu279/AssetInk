"""Comprehensive unit, `--dry-run`, mocked-CUDA provenance, and leak-check tests for Issue #149.

Covers `experiments/benchmark_reference_latency.py`:
  1. Unit tests for deterministic fixtures, incremental stroke history, stats/percentiles,
     granular `ip_adapter_*` timing extraction (`result.timings` + `applied_settings`),
     wall-minus-GPU fallback for stub/pre-cache engines, pipe observer cleanup, and
     offline HF commit SHA resolution.
  2. End-to-end CPU `--dry-run` CLI subprocess tests (`--help`, all 5 tracks, strict
     `real_gpu_verified: false` / `device: "cpu"` / `model_revision: None` /
     `auxiliary_model_revisions: None`, fixed conditions verification, PNG CRC/IDAT
     integrity, SHA-256 artifact completeness, determinism, zero secret leakage, zero
     writes to `experiments/runs/`, and non-zero failure for `--backend diffusers` without CUDA).
  3. Mocked-CUDA provenance & telemetry tests for BOTH `opt-149-ip-cache` (granular
     `result.timings`, resident IP-Adapter `ip_adapter_load_count == 1`, high
     `embed_cache_hit_rate`) AND pre-cache `main` (wall-minus-GPU fallback + pipe
     observer), verifying exact offline HF commit SHAs for `model_revision` and
     `auxiliary_model_revisions` (`lcm_lora_sdxl`, `taesdxl`, `ip_adapter`) plus PNG
     SHA-256 artifact manifests.
  4. Positive and negative leak/bleed detection tests proving the harness catches
     residual leak after clear, residual ref-A influence after replace-with-B, and
     cross-material bleed into the unreferenced 3rd control region.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
        tests/experiments/test_benchmark_reference_latency.py \
        tests/experiments/test_experiment_cli_contracts.py -v
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any
import zlib

from experiments.benchmark_reference_latency import (
    DEFAULT_GLOBAL_PROMPT,
    DEFAULT_LAYER_ID,
    DEFAULT_NEGATIVE_PROMPT,
    TRACK_ORDER,
    _PipeIpAdapterObserver,
    _erode_mask_interior,
    _median,
    _percentile,
    build_multi_material_fixture,
    build_reference_image_set,
    build_single_material_fixture,
    compute_region_rgb_diff,
    extract_adapter_telemetry,
    resolve_benchmark_revisions,
    run_reference_latency_benchmark,
    summarize_track_calls,
    verify_alpha_invariance,
)
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    InferenceEngineConfig,
    InferenceOutput,
    ModelMetadata,
)
from server.inference.material_reference import (
    DEFAULT_IP_ADAPTER_REPO,
    compute_average_opaque_rgb,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_SCRIPT = REPO_ROOT / "experiments" / "benchmark_reference_latency.py"
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

SECRET_SENTINELS = {
    "HF_TOKEN": "hf_SentinelTokenBench149DoNotLeak99999",
    "HUGGING_FACE_HUB_TOKEN": "hf_HubSentinelBench149DoNotLeak88888",
    "GITHUB_TOKEN": "ghp_SentinelGitHubBench149DoNotLeak7777",
    "OPENAI_API_KEY": "sk-SentinelOpenAiBench149DoNotLeak66666",
}


def _snapshot_experiments_runs() -> frozenset[str]:
    if not EXPERIMENTS_RUNS_DIR.exists():
        return frozenset()
    return frozenset(
        str(p.relative_to(EXPERIMENTS_RUNS_DIR))
        for p in EXPERIMENTS_RUNS_DIR.rglob("*")
    )


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_png_strict(path: Path) -> tuple[int, int, int]:
    """Verify PNG signature, IHDR, CRCs, zlib IDAT payload size, and IEND."""
    data = path.read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Bad PNG signature: {path}")
    pos = 8
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        crc_expected = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        crc_actual = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if crc_actual != crc_expected:
            raise AssertionError(f"CRC mismatch on {ctype!r} in {path}")
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos += 12 + length
            break
        pos += 12 + length
    if ihdr is None or not saw_iend or pos != len(data):
        raise AssertionError(f"Malformed PNG structure in {path}")
    w, h, bit_depth, color_type, comp, flt, interlace = ihdr
    if (bit_depth, comp, flt, interlace) != (8, 0, 0, 0) or color_type not in (2, 6):
        raise AssertionError(f"Unexpected PNG IHDR {ihdr} in {path}")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) != h * (1 + w * channels):
        raise AssertionError(f"Unexpected decompressed IDAT byte length in {path}")
    return w, h, color_type


def _create_fake_hf_hub_cache(root: Path, repo_shas: dict[str, str]) -> Path:
    """Populate a realistic offline HF Hub cache structure under `root`."""
    for repo_id, sha in repo_shas.items():
        folder = "models--" + "--".join(repo_id.strip("/").split("/"))
        model_dir = root / folder
        refs_dir = model_dir / "refs"
        snap_dir = model_dir / "snapshots" / sha
        refs_dir.mkdir(parents=True, exist_ok=True)
        snap_dir.mkdir(parents=True, exist_ok=True)
        (refs_dir / "main").write_text(sha + "\n", encoding="utf-8")
        (snap_dir / "config.json").write_text('{"_name_or_path": "mock"}\n', encoding="utf-8")
    return root


def _tint_rgba_image(img: RgbaImage, rgb: tuple[int, int, int], strength: float = 0.25) -> RgbaImage:
    """Deterministic RGB tint helper strictly preserving alpha for leak injection tests."""
    src = img.pixels
    out = bytearray(len(src))
    tr, tg, tb = rgb
    keep = 1.0 - strength
    for off in range(0, len(src), 4):
        a = src[off + 3]
        if a == 0:
            continue
        out[off] = min(255, max(0, int(round(src[off] * keep + tr * strength))))
        out[off + 1] = min(255, max(0, int(round(src[off + 1] * keep + tg * strength))))
        out[off + 2] = min(255, max(0, int(round(src[off + 2] * keep + tb * strength))))
        out[off + 3] = a
    return RgbaImage(width=img.width, height=img.height, pixels=bytes(out))


@dataclass
class _MockTimingsInferenceOutput:
    """Result wrapper mirroring `InferenceOutput` plus `opt-149-ip-cache` `result.timings`."""

    image: RgbaImage
    gpu_ms: float
    timing_method: str
    peak_vram_allocated_mb: float | None
    peak_vram_reserved_mb: float | None
    steps_executed: int
    applied_settings: dict[str, Any]
    timings: dict[str, Any]
    warnings: tuple[str, ...] = ()
    switch_ms: float = 0.0
    mode_switched: bool = False
    weights_reloaded: bool = False


class _FakeDiffusersPipe:
    """Fake Diffusers pipe exposing `load_ip_adapter`, `set_ip_adapter_scale`, `unload_ip_adapter`."""

    def __init__(self, commit_hash: str) -> None:
        self._commit_hash = commit_hash
        self.load_calls: int = 0
        self.scale_calls: int = 0
        self.unload_calls: int = 0

    def load_ip_adapter(
        self,
        pretrained_model_name_or_path_or_dict: str,
        subfolder: str | None = None,
        weight_name: str | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.load_calls += 1

    def set_ip_adapter_scale(self, scale: Any) -> None:
        self.scale_calls += 1

    def unload_ip_adapter(self) -> None:
        self.unload_calls += 1


class _MockCudaCachedEngine:
    """Simulates a real A100 Diffusers engine upgraded with `opt-149-ip-cache` granular timings."""

    def __init__(
        self,
        *,
        model_id: str,
        base_sha: str,
        taesdxl_sha: str,
    ) -> None:
        self._model_id = model_id
        self._stub = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", model_id=model_id)
        )
        self._pipe = _FakeDiffusersPipe(commit_hash=base_sha)

        class _FakeTinyVae:
            def __init__(self, rev: str) -> None:
                self._commit_hash = rev

        class _FakeTinyMgr:
            def __init__(self, rev: str) -> None:
                self.tiny_vae = _FakeTinyVae(rev)

        self._tiny_vae_mgr = _FakeTinyMgr(taesdxl_sha)
        self._tiny_vae_loaded = True
        self._ip_loaded = False
        self._ip_load_count = 0
        self._embed_cache: dict[str, int] = {}
        self._metadata: ModelMetadata | None = None

    @property
    def load_count(self) -> int:
        return 1

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    def load(self) -> ModelMetadata:
        self._stub.load()
        self._metadata = ModelMetadata(
            backend="diffusers",
            model_id=self._model_id,
            model_revision=self._pipe._commit_hash,
            scheduler="dpmpp_2m_karras",
            dtype="bf16",
            pipeline_class="MockStableDiffusionXLImg2ImgPipeline",
            gpu_available=True,
            gpu_device_name="NVIDIA A100-SXM4-40GB",
            gpu_policy_matched="A100",
            vram_total_mb=40960.0,
            load_wall_ms=7800.0,
            model_load_count=1,
            real_gpu_verified=True,
            supports_preview_negative_prompt=True,
            lora_load_count=1,
            lcm_lora_loaded=True,
            preset_id="assetink-mvp-sdxl-preview-finish-v1",
            preset_verification_status="verified_a100_40gb",
        )
        return self._metadata

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> _MockTimingsInferenceOutput:
        base_out = self._stub.generate(req, cancel_event=cancel_event)
        applied = dict(base_out.applied_settings)
        ref_applied = bool(applied.get("reference_image_applied", False))
        pass_count = int(applied.get("regional_pass_count", 1))

        # Collect active reference digests
        ref_digests: list[str] = []
        for mat in req.materials:
            if mat.reference is not None:
                ref_digests.append(mat.reference.image_digest())
        if not ref_digests and req.reference_image is not None:
            d = hashlib.sha256(req.reference_image.image.pixels).hexdigest()[:16]
            ref_digests.append(d)

        load_ms = 0.0
        attach_ms = 0.0
        encode_ms = 0.0
        detach_ms = 0.0
        cache_hits = 0
        cache_misses = 0

        if ref_applied and ref_digests:
            if not self._ip_loaded:
                self._ip_loaded = True
                self._ip_load_count = 1
                load_ms = 6200.0
            for digest in ref_digests:
                attach_ms += 1.2
                detach_ms += 0.8
                if digest in self._embed_cache:
                    cache_hits += 1
                else:
                    cache_misses += 1
                    encode_ms += 84.5
                    self._embed_cache[digest] = 4 * 1024 * 1024  # 4 MiB mock embed

        gpu_ms = round(1080.0 * pass_count, 3)
        overhead_ms = load_ms + attach_ms + encode_ms + detach_ms
        total_ms = round(gpu_ms + 38.0 + overhead_ms, 3)
        peak_alloc = 8120.5 if ref_applied else 7515.2
        peak_resv = 10240.0 if ref_applied else 9216.0

        timings = {
            "queue_ms": 0.2,
            "preprocess_ms": 14.0,
            "gpu_ms": gpu_ms,
            "encode_ms": 23.8,
            "total_ms": total_ms,
            "ip_adapter_load_ms": load_ms,
            "ip_adapter_attach_ms": attach_ms,
            "ip_adapter_encode_ms": encode_ms,
            "ip_adapter_detach_ms": detach_ms,
            "ip_adapter_cache_hit": int(cache_hits > 0 and cache_misses == 0),
            "ip_adapter_cache_hits": cache_hits,
            "ip_adapter_cache_misses": cache_misses,
            "ip_adapter_load_count": self._ip_load_count,
            "ip_adapter_embed_cache_entries": len(self._embed_cache),
            "ip_adapter_embed_cache_bytes": sum(self._embed_cache.values()),
            "generation_pass_count": pass_count,
        }
        applied["peak_vram_allocated_mb"] = peak_alloc
        applied["peak_vram_reserved_mb"] = peak_resv
        return _MockTimingsInferenceOutput(
            image=base_out.image,
            gpu_ms=gpu_ms,
            timing_method="cuda_event",
            peak_vram_allocated_mb=peak_alloc,
            peak_vram_reserved_mb=peak_resv,
            steps_executed=base_out.steps_executed,
            applied_settings=applied,
            timings=timings,
        )


class _MockCudaPreCacheEngine:
    """Simulates pre-cache `main` DiffusersInferenceEngine (no `result.timings`, reloads IP-Adapter)."""

    def __init__(self, *, model_id: str, base_sha: str) -> None:
        self._model_id = model_id
        self._stub = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", model_id=model_id)
        )
        self._pipe = _FakeDiffusersPipe(commit_hash=base_sha)
        self._tiny_vae_mgr = None
        self._tiny_vae_loaded = False
        self._metadata: ModelMetadata | None = None

    @property
    def load_count(self) -> int:
        return 1

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    def load(self) -> ModelMetadata:
        self._stub.load()
        self._metadata = ModelMetadata(
            backend="diffusers",
            model_id=self._model_id,
            model_revision=self._pipe._commit_hash,
            scheduler="dpmpp_2m_karras",
            dtype="bf16",
            pipeline_class="MockPreCacheSDXLPipeline",
            gpu_available=True,
            gpu_device_name="NVIDIA A100-SXM4-40GB",
            gpu_policy_matched="A100",
            vram_total_mb=40960.0,
            load_wall_ms=7900.0,
            model_load_count=1,
            real_gpu_verified=True,
            supports_preview_negative_prompt=True,
            lora_load_count=1,
            lcm_lora_loaded=True,
            preset_id="assetink-mvp-sdxl-preview-finish-v1",
            preset_verification_status="verified_a100_40gb",
        )
        return self._metadata

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput:
        base_out = self._stub.generate(req, cancel_event=cancel_event)
        applied = dict(base_out.applied_settings)
        ref_applied = bool(applied.get("reference_image_applied", False))

        if ref_applied:
            # Simulate repeated load/unload overhead outside gpu_ms (tiny real sleep for wall > gpu)
            self._pipe.load_ip_adapter(DEFAULT_IP_ADAPTER_REPO)
            self._pipe.set_ip_adapter_scale(0.6)
            time.sleep(0.003)
            self._pipe.unload_ip_adapter()

        # Deliberately report small gpu_ms (0.5 ms) so wall_ms - gpu_ms > 0 on ref calls
        gpu_ms = 0.5
        return InferenceOutput(
            image=base_out.image,
            gpu_ms=gpu_ms,
            timing_method="cuda_event",
            peak_vram_allocated_mb=9850.0 if ref_applied else 7520.0,
            peak_vram_reserved_mb=12288.0 if ref_applied else 9216.0,
            steps_executed=base_out.steps_executed,
            applied_settings=applied,
        )


class _LeakyStubEngine:
    """Configurable buggy engine wrapper proving the benchmark catches reference leaks, bleed & silent drops."""

    def __init__(self, *, leak_mode: str) -> None:
        self._leak_mode = leak_mode
        self._inner = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", model_id=DEFAULT_SDXL_MODEL_ID)
        )
        self._last_ref_rgb: tuple[int, int, int] | None = None
        self._ref_calls_seen: int = 0
        self._first_ref_rgb: tuple[int, int, int] | None = None

    def load(self) -> ModelMetadata:
        return self._inner.load()

    def generate(self, req: GenerateRequest, *, cancel_event: threading.Event) -> InferenceOutput:
        # Track active reference RGB
        cur_ref_rgb: tuple[int, int, int] | None = None
        for m in req.materials:
            if m.reference is not None:
                cur_ref_rgb = compute_average_opaque_rgb(m.reference.image)
                break
        if cur_ref_rgb is None and req.reference_image is not None:
            cur_ref_rgb = compute_average_opaque_rgb(req.reference_image.image)

        if self._leak_mode == "silent_drop_after_first_ref" and cur_ref_rgb is not None:
            self._ref_calls_seen += 1
            if self._ref_calls_seen >= 2:
                # Simulates real A100 Diffusers 0.33.1 FrozenDict bug: Call #1 applies
                # IP-Adapter, every subsequent reference call silently ignores it while
                # still reporting reference_image_applied=True.
                from dataclasses import replace as _dc_replace

                stripped_mats = tuple(_dc_replace(m, reference=None) for m in req.materials)
                stripped_req = _dc_replace(req, reference_image=None, materials=stripped_mats)
                out_noref = self._inner.generate(stripped_req, cancel_event=cancel_event)
                applied = dict(out_noref.applied_settings)
                applied["reference_image_applied"] = True
                return InferenceOutput(
                    image=out_noref.image,
                    gpu_ms=out_noref.gpu_ms,
                    timing_method=out_noref.timing_method,
                    peak_vram_allocated_mb=out_noref.peak_vram_allocated_mb,
                    peak_vram_reserved_mb=out_noref.peak_vram_reserved_mb,
                    steps_executed=out_noref.steps_executed,
                    applied_settings=applied,
                    warnings=out_noref.warnings,
                    switch_ms=out_noref.switch_ms,
                    mode_switched=out_noref.mode_switched,
                    weights_reloaded=out_noref.weights_reloaded,
                )

        if self._leak_mode == "identical_ref_a_and_ref_b" and cur_ref_rgb is not None:
            # Simulates a buggy pipeline that applies a constant/stale conditioning for
            # both ref_a and ref_b (returning identical images for ref_a and ref_b).
            from dataclasses import replace as _dc_replace

            if self._first_ref_rgb is None:
                self._first_ref_rgb = cur_ref_rgb
            stripped_mats = tuple(_dc_replace(m, reference=None) for m in req.materials)
            stripped_req = _dc_replace(req, reference_image=None, materials=stripped_mats)
            out_noref = self._inner.generate(stripped_req, cancel_event=cancel_event)
            img = out_noref.image
            # Apply the exact same tint inside whichever regions requested a reference
            # (keeps control region bleed == 0 and clear residual == 0, but ref_a == ref_b!).
            tinted = _tint_rgba_image(img, self._first_ref_rgb, strength=0.30)
            merged = bytearray(img.pixels)
            tp = tinted.pixels
            has_mat_refs = any(m.reference is not None for m in req.materials)
            if has_mat_refs:
                for m in req.materials:
                    if m.reference is None:
                        continue
                    for idx, w in enumerate(m.mask_weights):
                        if w > 0:
                            off = idx * 4
                            merged[off : off + 4] = tp[off : off + 4]
                img = RgbaImage(width=img.width, height=img.height, pixels=bytes(merged))
            else:
                img = tinted
            applied = dict(out_noref.applied_settings)
            applied["reference_image_applied"] = True
            return InferenceOutput(
                image=img,
                gpu_ms=out_noref.gpu_ms,
                timing_method=out_noref.timing_method,
                peak_vram_allocated_mb=out_noref.peak_vram_allocated_mb,
                peak_vram_reserved_mb=out_noref.peak_vram_reserved_mb,
                steps_executed=out_noref.steps_executed,
                applied_settings=applied,
                warnings=out_noref.warnings,
                switch_ms=out_noref.switch_ms,
                mode_switched=out_noref.mode_switched,
                weights_reloaded=out_noref.weights_reloaded,
            )

        out = self._inner.generate(req, cancel_event=cancel_event)
        img = out.image

        if self._leak_mode == "residual_after_clear":
            if cur_ref_rgb is None and self._last_ref_rgb is not None:
                img = _tint_rgba_image(img, self._last_ref_rgb, strength=0.30)
            elif cur_ref_rgb is not None:
                self._last_ref_rgb = cur_ref_rgb
        elif self._leak_mode == "residual_after_replace":
            # Blend prior ref A into ref B when replacing directly without clearing
            if cur_ref_rgb is not None and self._last_ref_rgb is not None and cur_ref_rgb != self._last_ref_rgb:
                img = _tint_rgba_image(img, self._last_ref_rgb, strength=0.30)
            self._last_ref_rgb = cur_ref_rgb
        elif self._leak_mode == "control_region_bleed":
            # Bleed mat_wood's reference tint into unreferenced mat_ctrl
            if len(req.materials) == 3 and req.materials[0].reference is not None:
                ref_a_rgb = compute_average_opaque_rgb(req.materials[0].reference.image)
                ctrl_mask = req.materials[2].mask_weights
                tinted = _tint_rgba_image(img, ref_a_rgb, strength=0.35)
                merged = bytearray(img.pixels)
                tp = tinted.pixels
                for idx, w in enumerate(ctrl_mask):
                    if w > 0:
                        off = idx * 4
                        merged[off : off + 4] = tp[off : off + 4]
                img = RgbaImage(width=img.width, height=img.height, pixels=bytes(merged))

        return InferenceOutput(
            image=img,
            gpu_ms=out.gpu_ms,
            timing_method=out.timing_method,
            peak_vram_allocated_mb=out.peak_vram_allocated_mb,
            peak_vram_reserved_mb=out.peak_vram_reserved_mb,
            steps_executed=out.steps_executed,
            applied_settings=out.applied_settings,
            warnings=out.warnings,
            switch_ms=out.switch_ms,
            mode_switched=out.mode_switched,
            weights_reloaded=out.weights_reloaded,
        )


class TestReferenceBenchmarkUnitHelpers(unittest.TestCase):
    """Unit tests for fixtures, telemetry extraction, pipe observer, stats, and HF revisions."""

    def test_single_material_fixture_strokes_preserve_alpha_and_modify_interior(self) -> None:
        fix = build_single_material_fixture(size=64, stroke_count=10)
        self.assertEqual((fix.width, fix.height), (64, 64))
        self.assertEqual(len(fix.frames), 11)
        # Mask covers 100% of opaque pixels and 0 transparent pixels
        f0 = fix.frames[0]
        for idx, mw in enumerate(fix.mask_weights):
            a = f0.pixels[idx * 4 + 3]
            self.assertEqual(a, mw)
            if a == 0:
                self.assertEqual(f0.pixels[idx * 4 : idx * 4 + 3], b"\x00\x00\x00")
        # Each incremental stroke preserves alpha strictly while changing interior RGB
        for s in range(1, len(fix.frames)):
            inv = verify_alpha_invariance(f0, fix.frames[s])
            self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
            self.assertEqual(inv["alpha_mismatched_pixels"], 0)
            diff = compute_region_rgb_diff(fix.frames[s - 1], fix.frames[s], fix.mask_weights)
            self.assertGreater(diff["changed_pixels"], 0)

    def test_multi_material_fixture_three_disjoint_adjacent_regions(self) -> None:
        fix = build_multi_material_fixture(size=64, stroke_count=5)
        self.assertEqual(len(fix.frames), 6)
        n = fix.width * fix.height
        for i in range(n):
            active_count = (
                (1 if fix.mat_a_mask_weights[i] > 0 else 0)
                + (1 if fix.mat_b_mask_weights[i] > 0 else 0)
                + (1 if fix.mat_ctrl_mask_weights[i] > 0 else 0)
            )
            self.assertLessEqual(active_count, 1, "Masks must be strictly disjoint")
            expected_a = 255 if active_count == 1 else 0
            self.assertEqual(fix.frames[0].pixels[i * 4 + 3], expected_a)

        eroded_ctrl = _erode_mask_interior(fix.mat_ctrl_mask_weights, 64, 64, 2)
        self.assertGreater(sum(1 for v in eroded_ctrl if v > 0), 50)

    def test_reference_image_set_all_distinct(self) -> None:
        refs = build_reference_image_set(ref_size=64)
        all_imgs = (
            refs.ref_global,
            refs.ref_mat_single,
            refs.ref_multi_a,
            refs.ref_multi_b,
            refs.ref_cycle_a,
            refs.ref_cycle_b,
        )
        digests = {hashlib.sha256(img.pixels).hexdigest() for img in all_imgs}
        self.assertEqual(len(digests), 6)
        avg_rgbs = {compute_average_opaque_rgb(img) for img in all_imgs}
        self.assertEqual(len(avg_rgbs), 6)

    def test_stats_helpers_median_and_percentile(self) -> None:
        self.assertEqual(_median([]), 0.0)
        self.assertEqual(_median([10.0, 20.0, 30.0]), 20.0)
        self.assertEqual(_median([10.0, 20.0, 30.0, 40.0]), 25.0)
        self.assertEqual(_percentile([100.0], 95.0), 100.0)
        self.assertEqual(_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95.0), 48.0)

    def test_extract_adapter_telemetry_granular_result_timings(self) -> None:
        dummy_img = RgbaImage(width=8, height=8, pixels=b"\x00" * (8 * 8 * 4))
        result = _MockTimingsInferenceOutput(
            image=dummy_img,
            gpu_ms=1100.0,
            timing_method="cuda_event",
            peak_vram_allocated_mb=8250.456,
            peak_vram_reserved_mb=10240.0,
            steps_executed=5,
            applied_settings={
                "reference_image_applied": True,
                "reference_image_method": "instantstyle",
                "regional_pass_count": 2,
            },
            timings={
                "total_ms": 1245.5,
                "gpu_ms": 1100.0,
                "ip_adapter_load_ms": 0.0,
                "ip_adapter_attach_ms": 1.25,
                "ip_adapter_encode_ms": 84.5,
                "ip_adapter_detach_ms": 0.75,
                "ip_adapter_cache_hit": 0,
                "ip_adapter_load_count": 1,
                "ip_adapter_embed_cache_entries": 2,
                "ip_adapter_embed_cache_bytes": 8388608,
                "generation_pass_count": 1,
            },
        )
        tel = extract_adapter_telemetry(result, wall_ms=5.0)
        self.assertEqual(tel["adapter_timing_source"], "granular_result_timings")
        self.assertEqual(tel["total_ms"], 1245.5)
        self.assertEqual(tel["gpu_ms"], 1100.0)
        self.assertEqual(tel["adapter_load_ms"], 0.0)
        self.assertEqual(tel["adapter_attach_ms"], 1.25)
        self.assertEqual(tel["adapter_encode_ms"], 84.5)
        self.assertEqual(tel["adapter_detach_ms"], 0.75)
        self.assertEqual(tel["adapter_overhead_ms"], 86.5)
        self.assertIs(tel["ip_adapter_cache_hit"], False)
        self.assertEqual(tel["ip_adapter_cache_hits"], 0)
        self.assertEqual(tel["ip_adapter_cache_misses"], 1)
        self.assertEqual(tel["ip_adapter_load_count"], 1)
        self.assertEqual(tel["ip_adapter_embed_cache_entries"], 2)
        self.assertEqual(tel["ip_adapter_embed_cache_bytes"], 8388608)
        self.assertEqual(tel["generation_pass_count"], 1)
        self.assertEqual(tel["peak_vram_allocated_mb"], 8250.46)
        self.assertEqual(tel["peak_vram_reserved_mb"], 10240.0)

    def test_extract_adapter_telemetry_wall_minus_gpu_fallback(self) -> None:
        dummy_img = RgbaImage(width=8, height=8, pixels=b"\x00" * (8 * 8 * 4))
        ref_out = InferenceOutput(
            image=dummy_img,
            gpu_ms=1120.0,
            timing_method="cuda_event",
            peak_vram_allocated_mb=9800.0,
            peak_vram_reserved_mb=11000.0,
            steps_executed=5,
            applied_settings={
                "reference_image_applied": True,
                "reference_image_method": "instantstyle",
                "regional_pass_count": 1,
            },
        )
        tel_ref = extract_adapter_telemetry(ref_out, wall_ms=8520.0)
        self.assertEqual(tel_ref["adapter_timing_source"], "wall_minus_gpu_fallback")
        self.assertEqual(tel_ref["total_ms"], 8520.0)
        self.assertEqual(tel_ref["gpu_ms"], 1120.0)
        self.assertEqual(tel_ref["wall_minus_gpu_ms"], 7400.0)
        self.assertEqual(tel_ref["adapter_overhead_ms"], 7400.0)
        self.assertEqual(tel_ref["generation_pass_count"], 1)

        noref_out = InferenceOutput(
            image=dummy_img,
            gpu_ms=1080.0,
            timing_method="cuda_event",
            peak_vram_allocated_mb=7500.0,
            peak_vram_reserved_mb=9000.0,
            steps_executed=5,
            applied_settings={"reference_image_applied": False, "regional_pass_count": 1},
        )
        tel_noref = extract_adapter_telemetry(noref_out, wall_ms=1500.0)
        self.assertEqual(tel_noref["adapter_overhead_ms"], 0.0)
        self.assertEqual(tel_noref["wall_minus_gpu_ms"], 420.0)

    def test_pipe_observer_counts_preserves_signature_and_restores(self) -> None:
        pipe = _FakeDiffusersPipe(commit_hash="a" * 40)
        orig_sig = inspect.signature(pipe.load_ip_adapter)
        obs = _PipeIpAdapterObserver(pipe)
        with obs.attach():
            self.assertEqual(inspect.signature(pipe.load_ip_adapter), orig_sig)
            obs.reset_call()
            pipe.load_ip_adapter(DEFAULT_IP_ADAPTER_REPO, subfolder="sdxl_models")
            pipe.set_ip_adapter_scale(0.6)
            pipe.unload_ip_adapter()
            snap = obs.snapshot_call()
            self.assertEqual(snap["call_load_count"], 1)
            self.assertEqual(snap["cumulative_load_count"], 1)
        # Original bound methods restored cleanly
        self.assertEqual(pipe.load_calls, 1)
        self.assertEqual(pipe.scale_calls, 1)
        self.assertEqual(pipe.unload_calls, 1)
        self.assertNotIn("load_ip_adapter", pipe.__dict__)

    def test_resolve_benchmark_revisions_strict_none_on_stub_and_sha_on_cuda(self) -> None:
        base_sha = "1" * 40
        lcm_sha = "2" * 40
        tae_sha = "3" * 40
        ip_sha = "4" * 40
        with tempfile.TemporaryDirectory(prefix="assetink_i149_hf_") as tmp:
            cache_dir = _create_fake_hf_hub_cache(
                Path(tmp),
                {
                    DEFAULT_SDXL_MODEL_ID: base_sha,
                    "latent-consistency/lcm-lora-sdxl": lcm_sha,
                    "madebyollin/taesdxl": tae_sha,
                    DEFAULT_IP_ADAPTER_REPO: ip_sha,
                },
            )
            # Even with a populated offline HF Hub cache, stub/dry-run MUST stay strictly None
            rev_stub, aux_stub = resolve_benchmark_revisions(
                backend="stub",
                real_gpu_verified=False,
                model_id=DEFAULT_SDXL_MODEL_ID,
                meta_model_revision="stub-v2",
                lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                lcm_lora_loaded=True,
                taesdxl_repo="madebyollin/taesdxl",
                taesdxl_loaded=True,
                ip_adapter_repo=DEFAULT_IP_ADAPTER_REPO,
                ip_adapter_loaded=True,
                cache_dir=cache_dir,
            )
            self.assertIsNone(rev_stub)
            self.assertIsNone(aux_stub)

            rev_gpu, aux_gpu = resolve_benchmark_revisions(
                backend="diffusers",
                real_gpu_verified=True,
                model_id=DEFAULT_SDXL_MODEL_ID,
                lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                lcm_lora_loaded=True,
                taesdxl_repo="madebyollin/taesdxl",
                taesdxl_loaded=True,
                ip_adapter_repo=DEFAULT_IP_ADAPTER_REPO,
                ip_adapter_loaded=True,
                cache_dir=cache_dir,
            )
            self.assertEqual(rev_gpu, base_sha)
            self.assertIsNotNone(aux_gpu)
            assert aux_gpu is not None
            self.assertEqual(aux_gpu["lcm_lora_sdxl"]["revision"], lcm_sha)
            self.assertEqual(aux_gpu["taesdxl"]["revision"], tae_sha)
            self.assertEqual(aux_gpu["ip_adapter"]["revision"], ip_sha)
            self.assertTrue(aux_gpu["ip_adapter"]["loaded"])

    def test_summarize_track_calls_delta_and_hit_rate(self) -> None:
        base_first = {
            "total_ms": 1500.0,
            "gpu_ms": 1080.0,
            "adapter_load_ms": 0.0,
            "adapter_attach_ms": 0.0,
            "adapter_encode_ms": 0.0,
            "adapter_detach_ms": 0.0,
            "adapter_overhead_ms": 0.0,
            "adapter_timing_source": "granular_result_timings",
            "ip_adapter_load_count": 0,
            "ip_adapter_load_count_before": 0,
            "ip_adapter_cache_hit": None,
            "ip_adapter_cache_hits": 0,
            "ip_adapter_cache_misses": 0,
            "generation_pass_count": 1,
            "peak_vram_allocated_mb": 7500.0,
            "peak_vram_reserved_mb": 9000.0,
            "reference_image_applied": False,
        }
        no_ref_sum = summarize_track_calls(
            track_id="no_ref",
            description="baseline",
            first_call=base_first,
            warm_calls=[{**base_first, "total_ms": 1150.0, "gpu_ms": 1070.0} for _ in range(10)],
            has_reference=False,
        )
        self.assertIsNone(no_ref_sum["embed_cache_hit_rate"])
        self.assertEqual(no_ref_sum["delta_vs_no_ref_ms"], 0.0)

        ref_first = {
            **base_first,
            "total_ms": 7400.0,
            "gpu_ms": 1100.0,
            "adapter_load_ms": 6200.0,
            "adapter_attach_ms": 1.2,
            "adapter_encode_ms": 84.5,
            "adapter_detach_ms": 0.8,
            "adapter_overhead_ms": 6286.5,
            "ip_adapter_load_count": 1,
            "ip_adapter_cache_hit": False,
            "ip_adapter_cache_hits": 0,
            "ip_adapter_cache_misses": 1,
            "peak_vram_allocated_mb": 8200.0,
            "reference_image_applied": True,
        }
        ref_warm = [
            {
                **ref_first,
                "total_ms": 1200.0 + i * 5.0,
                "gpu_ms": 1090.0,
                "adapter_load_ms": 0.0,
                "adapter_encode_ms": 0.0,
                "adapter_overhead_ms": 2.0,
                "ip_adapter_load_count_before": 1,
                "ip_adapter_cache_hit": True,
                "ip_adapter_cache_hits": 1,
                "ip_adapter_cache_misses": 0,
            }
            for i in range(10)
        ]
        ref_sum = summarize_track_calls(
            track_id="global_1ref",
            description="1 global ref",
            first_call=ref_first,
            warm_calls=ref_warm,
            has_reference=True,
            no_ref_baseline=no_ref_sum,
        )
        self.assertEqual(ref_sum["first_total_ms"], 7400.0)
        self.assertEqual(ref_sum["warm_median_total_ms"], 1222.5)
        self.assertEqual(ref_sum["warm_max_total_ms"], 1245.0)
        self.assertEqual(ref_sum["delta_vs_no_ref_ms"], 72.5)
        self.assertEqual(ref_sum["adapter_load_ms"], 6200.0)
        self.assertEqual(ref_sum["adapter_overhead_ms"], 2.0)
        self.assertEqual(ref_sum["ip_adapter_load_count"], 1)
        self.assertEqual(ref_sum["embed_cache_hit_rate"], round(10 / 11, 4))
        self.assertEqual(ref_sum["warm_embed_cache_hit_rate"], 1.0)


class TestReferenceBenchmarkDryRunCli(unittest.TestCase):
    """End-to-end subprocess `--dry-run` contract, honesty, PNG, determinism, and hygiene tests."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def _run_cli(cls, args: list[str]) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.update(SECRET_SENTINELS)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        return subprocess.run(
            [sys.executable, "-B", str(BENCH_SCRIPT), *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=60.0,
        )

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i149_dryrun_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        # Intentionally pass --dry-run without --size to verify default dry-run size=64 & repeats=10
        cls.proc = cls._run_cli(["--dry-run", "--output-dir", str(cls.out_dir)])
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"benchmark_reference_latency.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_help_flag_clean_exit(self) -> None:
        proc = self._run_cli(["--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("usage:", proc.stdout.lower())
        self.assertIn("--dry-run", proc.stdout)
        self.assertIn("--size", proc.stdout)
        self.assertIn("--repeats", proc.stdout)
        self.assertIn("--output-dir", proc.stdout)
        self.assertEqual(proc.stderr.strip(), "")

    def test_strict_dry_run_honesty_and_no_experiments_runs_writes(self) -> None:
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        m = self.manifest
        self.assertEqual(m["schema_version"], "1.0")
        self.assertEqual(m["issue"], "#149")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["execution_mode"], "cpu_stub_dry_run")
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertIsNone(m["auxiliary_model_revisions"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertIn("cpu", m["gpu_device_name"].lower())
        self.assertNotIn("a100", m["gpu_device_name"].lower())
        self.assertNotIn("h100", m["gpu_device_name"].lower())
        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertRegex(m["git_sha"], r"^[0-9a-f]{40}$")

    def test_dry_run_overrides_cuda_device_flag_to_cpu(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_forcecpu_") as tmp:
            out_dir = Path(tmp) / "run"
            proc = self._run_cli(
                ["--dry-run", "--device", "cuda", "--repeats", "2", "--output-dir", str(out_dir)]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            m = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertIs(m["real_gpu_verified"], False)
            self.assertEqual(m["backend"], "stub")
            self.assertEqual(m["device"], "cpu")
            self.assertIsNone(m["model_revision"])
            self.assertIsNone(m["auxiliary_model_revisions"])

    def test_all_five_tracks_fixed_conditions_and_required_metrics(self) -> None:
        m = self.manifest
        self.assertEqual(m["canvas_size"], {"width": 64, "height": 64})
        self.assertEqual(m["repeats"], 10)
        fc = m["fixed_conditions"]
        self.assertEqual(fc["layer_id"], DEFAULT_LAYER_ID)
        self.assertEqual(fc["global_prompt"], DEFAULT_GLOBAL_PROMPT)
        self.assertEqual(fc["negative_prompt"], DEFAULT_NEGATIVE_PROMPT)
        self.assertEqual(fc["seed"], 42)
        self.assertTrue(m["invariants"]["fixed_conditions_verified"])

        self.assertEqual(tuple(m["tracks"].keys()), TRACK_ORDER)
        required_keys = (
            "first_total_ms",
            "first_gpu_ms",
            "warm_median_total_ms",
            "warm_max_total_ms",
            "warm_p95_total_ms",
            "warm_median_gpu_ms",
            "delta_vs_no_ref_ms",
            "adapter_load_ms",
            "adapter_attach_ms",
            "adapter_encode_ms",
            "adapter_detach_ms",
            "adapter_overhead_ms",
            "ip_adapter_load_count",
            "embed_cache_hit_rate",
            "generation_pass_count",
            "peak_vram_allocated_mb",
            "peak_vram_reserved_mb",
        )
        for tid in TRACK_ORDER:
            tr = m["tracks"][tid]
            for key in required_keys:
                self.assertIn(key, tr, f"Missing required metric '{key}' in track '{tid}'")
            self.assertEqual(len(tr["calls"]), tr["call_count"])
            self.assertIsNone(tr["peak_vram_allocated_mb"])
            self.assertIsNone(tr["peak_vram_reserved_mb"])
            self.assertEqual(tr["ip_adapter_load_count"], 0)
            self.assertIn(f"`{tid}`", self.summary_text)

        for tid in ("no_ref", "global_1ref", "material_1ref", "multi_material_2ref"):
            self.assertEqual(m["tracks"][tid]["call_count"], 11)
            self.assertEqual(m["tracks"][tid]["warm_count"], 10)

        self.assertEqual(m["tracks"]["no_ref"]["generation_pass_count"], 1)
        self.assertEqual(m["tracks"]["global_1ref"]["generation_pass_count"], 1)
        self.assertEqual(m["tracks"]["material_1ref"]["generation_pass_count"], 1)
        self.assertEqual(m["tracks"]["multi_material_2ref"]["generation_pass_count"], 3)
        self.assertIsNone(m["tracks"]["no_ref"]["embed_cache_hit_rate"])
        self.assertEqual(m["tracks"]["global_1ref"]["embed_cache_hit_rate"], 0.0)

        # Strict 0-bleed, non-zero reference-effect & 0-residual-leak invariants
        inv = m["invariants"]
        self.assertTrue(inv["reference_effect_passed"])
        self.assertTrue(inv["all_leak_checks_passed"])
        self.assertTrue(inv["all_invariants_passed"])
        self.assertGreater(inv["global_1ref_effect_vs_no_ref_l1_rgb"], 0.0)
        self.assertGreater(inv["material_1ref_effect_vs_no_ref_l1_rgb"], 0.0)
        self.assertEqual(inv["multi_material_control_bleed_l1_rgb"], 0.0)
        self.assertEqual(inv["multi_material_control_bleed_changed_pixels"], 0)
        self.assertGreater(inv["multi_material_mat_a_ref_effect_l1_rgb"], 0.0)
        self.assertGreater(inv["multi_material_mat_b_ref_effect_l1_rgb"], 0.0)
        self.assertGreater(inv["replace_clear_material_add_a_effect_l1_rgb"], 0.0)
        self.assertGreater(inv["replace_clear_material_replace_b_vs_a_l1_rgb"], 0.0)
        self.assertGreater(inv["replace_clear_global_add_a_effect_l1_rgb"], 0.0)
        self.assertGreater(inv["replace_clear_global_replace_b_vs_a_l1_rgb"], 0.0)
        self.assertEqual(inv["replace_clear_material_residual_l1_rgb"], 0.0)
        self.assertEqual(inv["replace_clear_material_residual_changed_pixels"], 0)
        self.assertEqual(inv["replace_clear_global_residual_l1_rgb"], 0.0)
        self.assertEqual(inv["replace_clear_global_residual_changed_pixels"], 0)
        self.assertEqual(inv["replace_b_vs_clean_b_residual_l1_rgb"], 0.0)
        self.assertEqual(inv["replace_b_vs_clean_b_residual_changed_pixels"], 0)
        self.assertEqual(inv["transparent_bg_max_changed_pixels"], 0)
        self.assertEqual(inv["alpha_max_mismatched_pixels"], 0)

    def test_all_png_artifacts_valid_and_sha256_complete(self) -> None:
        artifacts = self.manifest["artifacts"]
        disk_pngs = sorted(
            p.relative_to(self.out_dir).as_posix() for p in self.out_dir.rglob("*.png")
        )
        recorded_pngs = sorted(artifacts["sha256"].keys())
        self.assertEqual(disk_pngs, recorded_pngs)
        self.assertEqual(len(artifacts["png_files"]), len(disk_pngs))
        self.assertGreaterEqual(len(disk_pngs), 20)

        for entry in artifacts["png_files"]:
            rel = entry["path"]
            full_path = self.out_dir / rel
            w, h, color_type = _validate_png_strict(full_path)
            self.assertEqual((w, h), (entry["width"], entry["height"]))
            self.assertEqual(color_type, 6)
            actual_sha = _sha256_file(full_path)
            self.assertEqual(entry["sha256"], actual_sha)
            self.assertEqual(artifacts["sha256"][rel], actual_sha)
            self.assertIn(actual_sha, self.summary_text)

    def test_zero_secrets_leaked(self) -> None:
        texts = [self.proc.stdout, self.proc.stderr, self.summary_text]
        texts.append((self.out_dir / "manifest.json").read_text(encoding="utf-8"))
        combined = "\n".join(texts)
        for key, sentinel in SECRET_SENTINELS.items():
            self.assertNotIn(sentinel, combined, f"Leaked secret sentinel {key}")

    def test_deterministic_png_outputs_across_repeated_runs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_det_") as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            p_a = self._run_cli(["--dry-run", "--repeats", "3", "--output-dir", str(dir_a)])
            p_b = self._run_cli(["--dry-run", "--repeats", "3", "--output-dir", str(dir_b)])
            self.assertEqual(p_a.returncode, 0, p_a.stderr)
            self.assertEqual(p_b.returncode, 0, p_b.stderr)
            m_a = json.loads((dir_a / "manifest.json").read_text(encoding="utf-8"))
            m_b = json.loads((dir_b / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m_a["artifacts"]["sha256"], m_b["artifacts"]["sha256"])

    def test_diffusers_cuda_fails_nonzero_without_cuda(self) -> None:
        if _has_cuda():
            self.skipTest("CUDA is available on this host")
        with tempfile.TemporaryDirectory(prefix="assetink_i149_nocuda_") as tmp:
            proc = self._run_cli(
                [
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--size",
                    "64",
                    "--repeats",
                    "1",
                    "--output-dir",
                    str(Path(tmp) / "out"),
                ]
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertTrue(proc.stderr.strip())


class TestReferenceBenchmarkMockedCuda(unittest.TestCase):
    """Mocked-CUDA provenance & telemetry tests for cached (`opt-149`) and pre-cache (`main`) engines."""

    def test_mocked_cuda_cached_engine_provenance_and_granular_timings(self) -> None:
        base_sha = "a1b2c3d4" * 5
        lcm_sha = "b2c3d4e5" * 5
        tae_sha = "c3d4e5f6" * 5
        ip_sha = "d4e5f607" * 5

        with tempfile.TemporaryDirectory(prefix="assetink_i149_mockgpu_") as tmp:
            cache_dir = _create_fake_hf_hub_cache(
                Path(tmp) / "hf_cache",
                {
                    DEFAULT_SDXL_MODEL_ID: base_sha,
                    "latent-consistency/lcm-lora-sdxl": lcm_sha,
                    "madebyollin/taesdxl": tae_sha,
                    DEFAULT_IP_ADAPTER_REPO: ip_sha,
                },
            )
            out_dir = Path(tmp) / "run_cached"
            mock_engine = _MockCudaCachedEngine(
                model_id=DEFAULT_SDXL_MODEL_ID,
                base_sha=base_sha,
                taesdxl_sha=tae_sha,
            )

            res = run_reference_latency_benchmark(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                model_id=DEFAULT_SDXL_MODEL_ID,
                size=64,
                repeats=10,
                seed=42,
                output_dir=out_dir,
                command_line="benchmark_reference_latency.py --backend diffusers --device cuda",
                engine=mock_engine,
                cache_dir=cache_dir,
            )

            m = res["manifest"]
            self.assertIs(m["real_gpu_verified"], True)
            self.assertEqual(m["execution_mode"], "gpu_diffusers")
            self.assertEqual(m["device"], "cuda")
            self.assertIsNone(m["disclaimer"])
            self.assertEqual(m["gpu_device_name"], "NVIDIA A100-SXM4-40GB")

            # Resolved HF model + auxiliary commit SHAs
            self.assertEqual(m["model_revision"], base_sha)
            aux = m["auxiliary_model_revisions"]
            self.assertIsInstance(aux, dict)
            self.assertEqual(aux["lcm_lora_sdxl"]["revision"], lcm_sha)
            self.assertTrue(aux["lcm_lora_sdxl"]["loaded"])
            self.assertEqual(aux["taesdxl"]["revision"], tae_sha)
            self.assertTrue(aux["taesdxl"]["loaded"])
            self.assertEqual(aux["ip_adapter"]["revision"], ip_sha)
            self.assertTrue(aux["ip_adapter"]["loaded"])

            # Resident IP-Adapter loaded ONCE across all 5 tracks!
            self.assertEqual(m["summary"]["ip_adapter_load_count"], 1)
            self.assertTrue(m["summary"]["material_1ref_warm_under_5000ms"])

            t_noref = m["tracks"]["no_ref"]
            t_global = m["tracks"]["global_1ref"]
            t_mat1 = m["tracks"]["material_1ref"]
            t_multi = m["tracks"]["multi_material_2ref"]

            self.assertEqual(t_noref["adapter_timing_source"], "granular_result_timings")
            self.assertEqual(t_noref["ip_adapter_load_count"], 0)
            self.assertEqual(t_noref["warm_median_total_ms"], 1118.0)

            self.assertEqual(t_global["ip_adapter_load_count"], 1)
            self.assertEqual(t_global["track_ip_adapter_loads"], 1)
            self.assertEqual(t_global["adapter_load_ms"], 6200.0)
            self.assertEqual(t_global["first_total_ms"], 7404.5)
            self.assertEqual(t_global["warm_median_total_ms"], 1120.0)
            self.assertEqual(t_global["delta_vs_no_ref_ms"], 2.0)
            self.assertEqual(t_global["adapter_attach_ms"], 1.2)
            self.assertEqual(t_global["adapter_encode_ms"], 0.0)
            self.assertEqual(t_global["adapter_detach_ms"], 0.8)
            self.assertEqual(t_global["adapter_overhead_ms"], 2.0)
            self.assertEqual(t_global["embed_cache_hit_rate"], round(10 / 11, 4))
            self.assertEqual(t_global["warm_embed_cache_hit_rate"], 1.0)

            # material_1ref reuses resident weights (0 extra loads!) and caches new ref after 1st encode
            self.assertEqual(t_mat1["ip_adapter_load_count"], 1)
            self.assertEqual(t_mat1["track_ip_adapter_loads"], 0)
            self.assertEqual(t_mat1["adapter_load_ms"], 0.0)
            self.assertEqual(t_mat1["adapter_breakdown"]["first"]["adapter_encode_ms"], 84.5)
            self.assertEqual(t_mat1["warm_median_total_ms"], 1120.0)
            self.assertEqual(t_mat1["warm_embed_cache_hit_rate"], 1.0)
            self.assertEqual(t_mat1["generation_pass_count"], 1)

            self.assertEqual(t_multi["generation_pass_count"], 3)
            self.assertEqual(t_multi["bleed_check"]["control_region_bleed_l1_rgb"], 0.0)
            self.assertTrue(m["invariants"]["reference_effect_passed"])
            self.assertTrue(m["invariants"]["all_leak_checks_passed"])
            self.assertTrue(m["invariants"]["all_invariants_passed"])

            # VRAM and artifact manifest completeness
            self.assertEqual(m["peak_vram_allocated_mb"], 8120.5)
            self.assertEqual(m["peak_vram_reserved_mb"], 10240.0)
            disk_pngs = sorted(
                p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.png")
            )
            self.assertEqual(disk_pngs, sorted(m["artifacts"]["sha256"].keys()))
            for rel, expected_sha in m["artifacts"]["sha256"].items():
                self.assertEqual(_sha256_file(out_dir / rel), expected_sha)

            summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn(base_sha, summary_md)
            self.assertIn(ip_sha, summary_md)
            self.assertIn("Auxiliary Model Revisions", summary_md)

    def test_mocked_cuda_pre_cache_engine_uses_wall_minus_gpu_fallback(self) -> None:
        base_sha = "e5f60718" * 5
        ip_sha = "f6071829" * 5

        with tempfile.TemporaryDirectory(prefix="assetink_i149_precache_") as tmp:
            cache_dir = _create_fake_hf_hub_cache(
                Path(tmp) / "hf_cache",
                {
                    DEFAULT_SDXL_MODEL_ID: base_sha,
                    DEFAULT_IP_ADAPTER_REPO: ip_sha,
                },
            )
            out_dir = Path(tmp) / "run_precache"
            pre_engine = _MockCudaPreCacheEngine(
                model_id=DEFAULT_SDXL_MODEL_ID,
                base_sha=base_sha,
            )

            res = run_reference_latency_benchmark(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                model_id=DEFAULT_SDXL_MODEL_ID,
                size=64,
                repeats=3,
                seed=42,
                output_dir=out_dir,
                engine=pre_engine,
                cache_dir=cache_dir,
            )

            m = res["manifest"]
            self.assertIs(m["real_gpu_verified"], True)
            self.assertEqual(m["model_revision"], base_sha)
            self.assertEqual(m["auxiliary_model_revisions"]["ip_adapter"]["revision"], ip_sha)

            t_noref = m["tracks"]["no_ref"]
            t_global = m["tracks"]["global_1ref"]
            self.assertEqual(t_noref["adapter_timing_source"], "wall_minus_gpu_fallback")
            self.assertEqual(t_noref["adapter_overhead_ms"], 0.0)
            self.assertEqual(t_noref["ip_adapter_load_count"], 0)
            self.assertIsNone(t_noref["embed_cache_hit_rate"])

            self.assertEqual(t_global["adapter_timing_source"], "wall_minus_gpu_fallback")
            self.assertGreater(t_global["adapter_overhead_ms"], 0.0)
            self.assertEqual(t_global["embed_cache_hit_rate"], 0.0)
            # Pre-cache reloads IP-Adapter on every reference call (4 calls in global_1ref)
            self.assertEqual(t_global["track_ip_adapter_loads"], 4)
            self.assertGreater(m["summary"]["ip_adapter_load_count"], 4)
            # Observer restored pipe cleanly
            self.assertNotIn("load_ip_adapter", pre_engine._pipe.__dict__)


class TestReferenceBenchmarkLeakChecks(unittest.TestCase):
    """Negative regression tests proving leak & bleed checks catch real isolation bugs."""

    def test_detects_residual_leak_after_clear(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_leak_clr_") as tmp:
            res = run_reference_latency_benchmark(
                backend="stub",
                device="cpu",
                size=64,
                repeats=2,
                output_dir=Path(tmp) / "run",
                engine=_LeakyStubEngine(leak_mode="residual_after_clear"),
            )
            inv = res["manifest"]["invariants"]
            lc = res["manifest"]["tracks"]["replace_and_clear_cycle"]["leak_check"]
            self.assertGreater(inv["replace_clear_material_residual_l1_rgb"], 0.0)
            self.assertGreater(inv["replace_clear_material_residual_changed_pixels"], 0)
            self.assertFalse(lc["zero_residual_leak_passed"])
            self.assertFalse(inv["all_leak_checks_passed"])

    def test_detects_residual_ref_a_leak_after_replace_with_ref_b(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_leak_rep_") as tmp:
            res = run_reference_latency_benchmark(
                backend="stub",
                device="cpu",
                size=64,
                repeats=2,
                output_dir=Path(tmp) / "run",
                engine=_LeakyStubEngine(leak_mode="residual_after_replace"),
            )
            inv = res["manifest"]["invariants"]
            lc = res["manifest"]["tracks"]["replace_and_clear_cycle"]["leak_check"]
            self.assertGreater(inv["replace_b_vs_clean_b_residual_l1_rgb"], 0.0)
            self.assertGreater(inv["replace_b_vs_clean_b_residual_changed_pixels"], 0)
            self.assertFalse(lc["zero_residual_leak_passed"])
            self.assertFalse(inv["all_leak_checks_passed"])

    def test_detects_cross_material_bleed_into_control_region(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_leak_bleed_") as tmp:
            res = run_reference_latency_benchmark(
                backend="stub",
                device="cpu",
                size=64,
                repeats=2,
                output_dir=Path(tmp) / "run",
                engine=_LeakyStubEngine(leak_mode="control_region_bleed"),
            )
            inv = res["manifest"]["invariants"]
            bc = res["manifest"]["tracks"]["multi_material_2ref"]["bleed_check"]
            self.assertGreater(inv["multi_material_control_bleed_l1_rgb"], 0.0)
            self.assertGreater(inv["multi_material_control_bleed_changed_pixels"], 0)
            self.assertFalse(bc["zero_bleed_passed"])
            self.assertFalse(inv["all_leak_checks_passed"])

    def test_detects_identical_images_for_ref_a_and_ref_b(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_ident_ab_") as tmp:
            res = run_reference_latency_benchmark(
                backend="stub",
                device="cpu",
                size=64,
                repeats=2,
                output_dir=Path(tmp) / "run",
                engine=_LeakyStubEngine(leak_mode="identical_ref_a_and_ref_b"),
            )
            inv = res["manifest"]["invariants"]
            bc = res["manifest"]["tracks"]["multi_material_2ref"]["bleed_check"]
            lc = res["manifest"]["tracks"]["replace_and_clear_cycle"]["leak_check"]
            # Even though zero_bleed and zero_residual_leak pass, ref_a == ref_b MUST fail!
            self.assertTrue(bc["zero_bleed_passed"])
            self.assertTrue(lc["zero_residual_leak_passed"])
            self.assertEqual(bc["mat_a_ref_effect_l1_rgb"], 0.0)
            self.assertEqual(bc["mat_b_ref_effect_l1_rgb"], 0.0)
            self.assertEqual(lc["material_replace_b_vs_a_l1_rgb"], 0.0)
            self.assertEqual(lc["global_replace_b_vs_a_l1_rgb"], 0.0)
            self.assertFalse(inv["reference_effect_passed"])
            self.assertFalse(inv["all_leak_checks_passed"])
            self.assertFalse(inv["all_invariants_passed"])

    def test_detects_silent_conditioning_drop_after_first_reference_call(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i149_silent_drop_") as tmp:
            res = run_reference_latency_benchmark(
                backend="stub",
                device="cpu",
                size=64,
                repeats=2,
                output_dir=Path(tmp) / "run",
                engine=_LeakyStubEngine(leak_mode="silent_drop_after_first_ref"),
            )
            inv = res["manifest"]["invariants"]
            bc = res["manifest"]["tracks"]["multi_material_2ref"]["bleed_check"]
            lc = res["manifest"]["tracks"]["replace_and_clear_cycle"]["leak_check"]
            # Mirrors real A100 FrozenDict bug: Call #1 had effect > 0, all subsequent calls had 0.0!
            self.assertGreater(inv["global_1ref_effect_vs_no_ref_l1_rgb"], 0.0)
            self.assertEqual(inv["material_1ref_effect_vs_no_ref_l1_rgb"], 0.0)
            self.assertTrue(bc["zero_bleed_passed"])
            self.assertTrue(lc["zero_residual_leak_passed"])
            self.assertFalse(inv["reference_effect_passed"])
            self.assertFalse(inv["all_leak_checks_passed"])
            self.assertFalse(inv["all_invariants_passed"])


if __name__ == "__main__":
    unittest.main()
