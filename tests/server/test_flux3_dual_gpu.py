"""Comprehensive unit & concurrency tests for FLUX 3 engine and Dual-GPU scheduler (Issue #159).

Covers:
1. Import safety & actionable `Flux3DependencyError` (`RuntimeError`) when FLUX 3
   pipeline class or dedicated venv is missing, plus strict A100/H100 GPU policy.
2. Mocked 2x NVIDIA H100 CUDA `flux3_diffusers` path: per-GPU device index binding
   (`cuda:0` vs `cuda:1`), `cuda_event` timing, per-GPU peak VRAM, HF `model_revision`,
   step-callback cancellation, and CUDA OOM cleanup.
3. Unified `#155/#156` conditioning contract (hand-drawn layout/base color + Object
   Palette + Global Prompt lighting + optional GLOBAL Style Reference ONLY; legacy
   per-material references strictly ignored with non-fatal warning).
4. Bounded `#149` `Flux3ConditioningCache`: prompt & reference reuse, entry/memory
   LRU bounds, and clean invalidation on global lighting or global reference changes.
5. Pixel-exact safety invariants: `0 px` outside-lasso drift, `0 px` other-layer
   drift, `0 px` uncommitted base mutation, and floral lace openwork alpha preservation.
6. True concurrent execution on 2 mocked GPUs (`threading.Barrier(2)` overlap proof),
   non-blocking live drawing while `finish` runs, `auto_commit=False` enforcement,
   and deterministic `per_object_sharding` with `0 px` cross-object bleed.
7. Reliability invariants: explicit cancellation (queued, running, and sharded),
   stale preview superseding & out-of-order response rejection, `project_id`/`session_id`
   generation fencing on `switch_project`, and bidirectional single-GPU failover
   (when `gpu0` or `gpu1` crashes/OOMs/stops, plus clean failure when both fail).

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/server/test_flux3_dual_gpu.py -v
"""

from __future__ import annotations

import ast
from collections import OrderedDict
from dataclasses import dataclass, fields
from pathlib import Path
import threading
import time
import types
from typing import Any
import unittest

from server.inference.base import (
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
)
from server.inference.dual_gpu_scheduler import (
    DualGpuInferenceScheduler,
    DualGpuSchedulerConfig,
    DualGpuUnavailableError,
    partition_independent_objects,
)
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    Flux3ConditioningCache,
    Flux3DependencyError,
    Flux3EngineConfig,
    Flux3InferenceEngine,
    extract_scene_lighting_directive,
    probe_flux3_runtime,
)
from server.inference.material_reference import MaterialReferenceSpec
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    ReferenceImageSpec,
)

FAKE_HF_SHA = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


# ---------------------------------------------------------------------------
# Test fixtures & realistic 2x H100 CUDA / Diffusers / PIL mocks
# ---------------------------------------------------------------------------


def _make_solid_rgba(w: int, h: int, rgba: tuple[int, int, int, int]) -> RgbaImage:
    return RgbaImage(width=w, height=h, pixels=bytes(rgba) * (w * h))


def _make_two_object_scene(size: int = 32) -> tuple[RgbaImage, MaterialSpec, MaterialSpec, bytes]:
    """Build two disjoint painted objects (left blue bottle + right green bottle) + left lasso."""
    w = h = size
    px = bytearray(w * h * 4)
    mask_left = bytearray(w * h)
    mask_right = bytearray(w * h)
    lasso_left = bytearray(w * h)

    for y in range(4, h - 4):
        row = y * w
        for x in range(2, w // 2 - 2):
            idx = row + x
            px[idx * 4 : idx * 4 + 4] = bytes((110, 205, 245, 255))
            mask_left[idx] = 255
        for x in range(w // 2 + 2, w - 2):
            idx = row + x
            px[idx * 4 : idx * 4 + 4] = bytes((82, 183, 136, 255))
            mask_right[idx] = 255

    for y in range(h):
        row = y * w
        for x in range(w // 2):
            lasso_left[row + x] = 255

    mat_left = MaterialSpec(
        id="mat_bottle_blue",
        name="水色の薬瓶",
        prompt="丸いガラスの薬瓶",
        color="#6ECDF5",
        palette_colors=("#6ECDF5",),
        opacity=0.8,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(mask_left)),
        mask_weights=bytes(mask_left),
    )
    mat_right = MaterialSpec(
        id="mat_bottle_green",
        name="緑の薬瓶",
        prompt="細長いガラスの薬瓶",
        color="#52B788",
        palette_colors=("#52B788",),
        opacity=0.8,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(mask_right)),
        mask_weights=bytes(mask_right),
    )
    return RgbaImage(width=w, height=h, pixels=bytes(px)), mat_left, mat_right, bytes(lasso_left)


def _make_lace_scene(size: int = 32) -> tuple[RgbaImage, MaterialSpec, tuple[int, ...]]:
    """Build pink floral lace band with explicit A==0 openwork holes & opaque threads."""
    w = h = size
    px = bytearray(w * h * 4)
    mask = bytearray(w * h)
    holes: list[int] = []
    for y in range(4, h - 4):
        row = y * w
        for x in range(4, w - 4):
            idx = row + x
            is_border = x < 7 or x >= w - 7 or y < 7 or y >= h - 7
            is_hole = (not is_border) and (2 <= (x % 8) <= 4) and (2 <= (y % 8) <= 4)
            if is_hole:
                holes.append(idx)
                continue
            px[idx * 4 : idx * 4 + 4] = bytes((255, 212, 212, 255))
            mask[idx] = 255
    mat = MaterialSpec(
        id="mat_lace",
        name="花柄レース",
        prompt="美しいふんわりした花柄のレース。装飾感のある刺繍と透かし網目",
        color="#FFD4D4",
        palette_colors=("#FFD4D4",),
        opacity=0.9,
        mask_image=mask_weights_to_rgba_image(w, h, bytes(mask)),
        mask_weights=bytes(mask),
    )
    return RgbaImage(width=w, height=h, pixels=bytes(px)), mat, tuple(holes)


def _make_request(
    *,
    request_id: str,
    image: RgbaImage,
    materials: tuple[MaterialSpec, ...],
    layer_id: str = "layer_01",
    edit_revision: int = 1,
    mode: str = "preview",
    phase: str | None = "stroke_stream",
    stream_mode: str | None = None,
    global_prompt: str = "夕方、左の窓から暖かい光が差し込む薬屋",
    reference_image: ReferenceImageSpec | None = None,
    region_mask_weights: bytes | None = None,
    steps: int = 4,
    seed: int = 42,
    interior_alpha_mode: str = "auto",
) -> GenerateRequest:
    return GenerateRequest(
        request_id=request_id,
        layer_id=layer_id,
        edit_revision=edit_revision,
        mode=mode,
        phase=phase,
        stream_mode=stream_mode,
        image=image,
        global_prompt=global_prompt,
        negative_prompt="blurry",
        materials=materials,
        region_mask_image=(
            mask_weights_to_rgba_image(image.width, image.height, region_mask_weights)
            if region_mask_weights is not None
            else None
        ),
        region_mask_weights=region_mask_weights,
        reference_image=reference_image,
        settings=GenerationSettings(
            steps=steps,
            strength=0.55,
            guidance_scale=1.5,
            seed=seed,
            interior_alpha_mode=interior_alpha_mode,
        ),
    )


class _FakePilImage:
    def __init__(self, size: tuple[int, int], raw: bytes) -> None:
        self.size = size
        self._raw = raw

    def convert(self, mode: str) -> _FakePilImage:
        _ = mode
        return self

    def tobytes(self) -> bytes:
        return self._raw


def _build_fake_pil() -> Any:
    mod = types.SimpleNamespace()

    def frombytes(mode: str, size: tuple[int, int], data: bytes) -> _FakePilImage:
        _ = mode
        return _FakePilImage(size, bytes(data))

    mod.frombytes = frombytes
    return mod


def _build_fake_torch(
    *,
    device_names: tuple[str, ...] = ("NVIDIA H100 80GB HBM3", "NVIDIA H100 80GB HBM3"),
    cuda_available: bool = True,
    total_memory_gib: int = 80,
) -> tuple[Any, dict[str, Any]]:
    state: dict[str, Any] = {
        "synchronized_devices": [],
        "reset_peak_devices": [],
        "empty_cache_calls": 0,
        "vram_alloc_by_dev": {i: (22 + i * 2) * 1024 * 1024 * 1024 for i in range(len(device_names))},
        "vram_resv_by_dev": {i: (26 + i * 2) * 1024 * 1024 * 1024 for i in range(len(device_names))},
    }

    class _FakeOutOfMemoryError(RuntimeError):
        pass

    class _FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing
            self.ts = 0.0

        def record(self) -> None:
            self.ts = time.perf_counter()

        def elapsed_time(self, end_event: _FakeEvent) -> float:
            return max(0.5, (end_event.ts - self.ts) * 1000.0)

    class _FakeGenerator:
        def __init__(self, device: str = "cpu") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> _FakeGenerator:
            self.seed = seed
            return self

    cuda_ns = types.SimpleNamespace(
        OutOfMemoryError=_FakeOutOfMemoryError,
        Event=_FakeEvent,
        is_available=lambda: cuda_available,
        device_count=lambda: len(device_names) if cuda_available else 0,
        get_device_name=lambda idx=0: device_names[idx],
        get_device_properties=lambda idx=0: types.SimpleNamespace(
            total_memory=total_memory_gib * 1024 * 1024 * 1024
        ),
        synchronize=lambda idx=0: state["synchronized_devices"].append(idx),
        reset_peak_memory_stats=lambda idx=0: state["reset_peak_devices"].append(idx),
        memory_allocated=lambda idx=0: state["vram_alloc_by_dev"].get(idx, 0),
        memory_reserved=lambda idx=0: state["vram_resv_by_dev"].get(idx, 0),
        max_memory_allocated=lambda idx=0: state["vram_alloc_by_dev"].get(idx, 0),
        max_memory_reserved=lambda idx=0: state["vram_resv_by_dev"].get(idx, 0),
        empty_cache=lambda: state.__setitem__("empty_cache_calls", state["empty_cache_calls"] + 1),
    )

    torch_mod = types.SimpleNamespace(
        cuda=cuda_ns,
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        float32="torch.float32",
        Generator=_FakeGenerator,
    )
    return torch_mod, state


def _build_fake_flux3_diffusers(
    *,
    commit_hash: str = FAKE_HF_SHA,
    step_sleep_s: float = 0.0,
    raise_oom_on_call: bool = False,
    oom_cls: type[Exception] = RuntimeError,
    barrier: threading.Barrier | None = None,
) -> tuple[Any, dict[str, Any]]:
    log: dict[str, Any] = {
        "from_pretrained_calls": [],
        "to_devices": [],
        "encode_prompt_calls": 0,
        "encode_ref_calls": 0,
        "pipe_calls": [],
        "interrupted": False,
    }

    class _FakeFlux3Img2ImgPipeline:
        def __init__(self, model_id: str) -> None:
            self._commit_hash = commit_hash
            self.model_id = model_id
            self.device = "cpu"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> _FakeFlux3Img2ImgPipeline:
            log["from_pretrained_calls"].append((model_id, kwargs))
            return cls(model_id)

        def to(self, device: str) -> _FakeFlux3Img2ImgPipeline:
            self.device = device
            log["to_devices"].append(device)
            return self

        def encode_prompt(self, prompt: str, device: str = "cuda:0", guidance_scale: float = 1.0) -> dict[str, Any]:
            _ = (device, guidance_scale)
            log["encode_prompt_calls"] += 1
            return {"prompt_embeds": f"embeds:{prompt}".encode("utf-8")}

        def encode_reference_image(self, pil_img: Any, weight: float = 0.6) -> bytes:
            log["encode_ref_calls"] += 1
            return f"ref:{pil_img.size}:{weight}".encode("utf-8")

        def __call__(self, **kwargs: Any) -> Any:
            log["pipe_calls"].append({"device": self.device, "kwargs": dict(kwargs)})
            if raise_oom_on_call:
                raise oom_cls("CUDA out of memory while running FLUX 3")
            if barrier is not None:
                barrier.wait(timeout=5.0)
            steps = int(kwargs.get("num_inference_steps", 4))
            cb = kwargs.get("callback_on_step_end")
            for s in range(steps):
                if step_sleep_s > 0:
                    time.sleep(step_sleep_s)
                if callable(cb):
                    try:
                        cb(self, s, s, {})
                    except JobCancelledError:
                        log["interrupted"] = bool(self._interrupt)
                        raise
            in_img: _FakePilImage = kwargs["image"]
            raw = bytearray(in_img.tobytes())
            # Slight deterministic transform so output differs visibly from input
            for i in range(0, len(raw), 3):
                raw[i] = min(255, raw[i] + 12)
                raw[i + 2] = max(0, raw[i + 2] - 8)
            return types.SimpleNamespace(images=[_FakePilImage(in_img.size, bytes(raw))])

    diffusers_mod = types.SimpleNamespace(Flux3Img2ImgPipeline=_FakeFlux3Img2ImgPipeline)
    return diffusers_mod, log


class _FailingOnceOrAlwaysEngine:
    """Mock InferenceEngine that fails with a configurable exception to test GPU failover."""

    def __init__(self, gpu_slot_id: str, exc_factory: Any, *, delay_s: float = 0.0) -> None:
        self._slot = gpu_slot_id
        self._exc_factory = exc_factory
        self._delay_s = delay_s
        self._load_count = 0
        self._metadata: ModelMetadata | None = None
        self.calls = 0

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    def load(self) -> ModelMetadata:
        self._load_count += 1
        self._metadata = ModelMetadata(
            backend="flux3_stub",
            model_id=DEFAULT_FLUX3_MODEL_ID,
            model_revision=None,
            scheduler="flow_match_euler",
            dtype="bf16",
            pipeline_class="FailingMockPipeline",
            gpu_available=False,
            gpu_device_name=f"CPU (failing mock - {self._slot})",
            gpu_policy_matched=None,
            vram_total_mb=None,
            load_wall_ms=0.1,
            model_load_count=self._load_count,
            real_gpu_verified=False,
        )
        return self._metadata

    def current_vram_used_mb(self) -> float | None:
        return None

    def generate(self, req: GenerateRequest, *, cancel_event: threading.Event) -> InferenceOutput:
        _ = (req, cancel_event)
        self.calls += 1
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        raise self._exc_factory()

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
    ) -> dict[str, Any]:
        return {"reason": reason, "clear_prompt_cache": clear_prompt_cache}


# ---------------------------------------------------------------------------
# 1. Dependency Gating, GPU Policy & Mocked 2x H100 CUDA Tests
# ---------------------------------------------------------------------------


class TestFlux3RuntimeGatingAndMockedCuda(unittest.TestCase):
    def test_missing_flux3_pipeline_in_sdxl_only_diffusers_raises_actionable_runtime_error(self) -> None:
        fake_torch, _ = _build_fake_torch()
        # Simulate SDXL-only diffusers module (has SDXL, NO Flux3 pipeline!)
        sdxl_only_diffusers = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=object,
        )
        fake_pil = _build_fake_pil()

        avail = probe_flux3_runtime(
            device="cuda:0",
            torch_module=fake_torch,
            diffusers_module=sdxl_only_diffusers,
            pil_image_module=fake_pil,
        )
        self.assertFalse(avail.ready)
        self.assertIsNone(avail.flux3_pipeline_class)
        self.assertIn("FLUX 3", avail.missing_reason or "")
        self.assertIn(".venv-flux3", avail.remediation or "")

        engine = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0"),
            torch_module=fake_torch,
            diffusers_module=sdxl_only_diffusers,
            pil_image_module=fake_pil,
        )
        with self.assertRaises(Flux3DependencyError) as ctx:
            engine.load()
        self.assertIsInstance(ctx.exception, RuntimeError)
        self.assertIn(".venv-flux3", str(ctx.exception))

    def test_disallowed_gpu_raises_gpu_policy_error(self) -> None:
        fake_torch, _ = _build_fake_torch(device_names=("NVIDIA GeForce RTX 4090",))
        fake_diffusers, _ = _build_fake_flux3_diffusers()
        fake_pil = _build_fake_pil()

        engine = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0"),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        with self.assertRaises(GpuPolicyError):
            engine.load()

    def test_mocked_2x_h100_cuda_path_device_binding_vram_and_hf_revision(self) -> None:
        fake_torch, torch_state = _build_fake_torch()
        fake_diffusers, diff_log = _build_fake_flux3_diffusers()
        fake_pil = _build_fake_pil()

        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                model_id=DEFAULT_FLUX3_MODEL_ID,
                device="cuda:1",
                gpu_slot_id="gpu1",
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        meta = eng1.load()
        self.assertEqual(meta.load_wall_ms >= 0.0, True)
        self.assertEqual(meta.model_load_count, 1)
        self.assertEqual(meta.model_revision, FAKE_HF_SHA)
        self.assertEqual(meta.gpu_policy_matched, "H100")
        self.assertTrue(meta.real_gpu_verified)
        self.assertEqual(diff_log["to_devices"], ["cuda:1"])

        img, mat_l, mat_r, _ = _make_two_object_scene(32)
        ref = ReferenceImageSpec(image=_make_solid_rgba(16, 16, (220, 170, 100, 255)), mode="style", weight=0.6)
        req = _make_request(
            request_id="cuda-test-1",
            image=img,
            materials=(mat_l, mat_r),
            mode="finish",
            phase=None,
            reference_image=ref,
            steps=4,
        )
        out = eng1.generate(req, cancel_event=threading.Event())
        self.assertEqual(out.timing_method, "cuda_event")
        self.assertIn(1, torch_state["synchronized_devices"])
        self.assertIn(1, torch_state["reset_peak_devices"])
        self.assertEqual(out.peak_vram_allocated_mb, 24576.0)  # 24 GiB on cuda:1
        self.assertEqual(out.peak_vram_reserved_mb, 28672.0)  # 28 GiB on cuda:1
        self.assertFalse(out.applied_settings["auto_commit"])
        self.assertFalse(out.applied_settings["per_material_reference_supported"])
        self.assertEqual(diff_log["encode_ref_calls"], 1)

        # Second call with identical lighting & reference MUST reuse cached ref & prompts!
        out2 = eng1.generate(req, cancel_event=threading.Event())
        self.assertTrue(out2.applied_settings["reference_cache_hit"])
        self.assertEqual(diff_log["encode_ref_calls"], 1)
        self.assertGreater(out2.applied_settings["prompt_cache_hits"], 0)

    def test_mocked_cuda_step_callback_cancellation_and_oom_cleanup(self) -> None:
        fake_torch, torch_state = _build_fake_torch()
        fake_diffusers, diff_log = _build_fake_flux3_diffusers(step_sleep_s=0.015)
        fake_pil = _build_fake_pil()

        eng = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0"),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        eng.load()
        img, mat_l, _, _ = _make_two_object_scene(32)
        req = _make_request(request_id="cuda-cancel", image=img, materials=(mat_l,), steps=8)

        cancel_ev = threading.Event()
        timer = threading.Timer(0.02, cancel_ev.set)
        timer.start()
        try:
            with self.assertRaises(JobCancelledError):
                eng.generate(req, cancel_event=cancel_ev)
        finally:
            timer.cancel()
        self.assertTrue(diff_log["interrupted"])

        # OOM path
        oom_diff, _ = _build_fake_flux3_diffusers(
            raise_oom_on_call=True,
            oom_cls=fake_torch.cuda.OutOfMemoryError,
        )
        eng_oom = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0"),
            torch_module=fake_torch,
            diffusers_module=oom_diff,
            pil_image_module=fake_pil,
        )
        eng_oom.load()
        before_empty = torch_state["empty_cache_calls"]
        with self.assertRaises(GpuOutOfMemoryError):
            eng_oom.generate(req, cancel_event=threading.Event())
        self.assertGreater(torch_state["empty_cache_calls"], before_empty)


# ---------------------------------------------------------------------------
# 2. Conditioning Contract (#155/#156), Cache Invalidation (#149), & Pixel Safety
# ---------------------------------------------------------------------------


class TestFlux3ConditioningCacheAndPixelSafety(unittest.TestCase):
    def test_ignores_legacy_per_material_reference_and_uses_global_reference_only(self) -> None:
        img, mat_l, mat_r, _ = _make_two_object_scene(32)
        legacy_mat_ref = MaterialReferenceSpec(
            image=_make_solid_rgba(16, 16, (250, 20, 20, 255)),
            mode="style",
            weight=0.9,
        )
        mat_l_with_legacy = MaterialSpec(
            id=mat_l.id,
            name=mat_l.name,
            prompt=mat_l.prompt,
            color=mat_l.color,
            palette_colors=mat_l.palette_colors,
            opacity=mat_l.opacity,
            mask_image=mat_l.mask_image,
            mask_weights=mat_l.mask_weights,
            reference=legacy_mat_ref,
        )

        eng = Flux3InferenceEngine(Flux3EngineConfig(backend="flux3_stub"))
        req_clean = _make_request(request_id="clean", image=img, materials=(mat_l, mat_r))
        req_legacy = _make_request(request_id="legacy", image=img, materials=(mat_l_with_legacy, mat_r))

        out_clean = eng.generate(req_clean, cancel_event=threading.Event())
        out_legacy = eng.generate(req_legacy, cancel_event=threading.Event())

        self.assertFalse(out_legacy.applied_settings["per_material_reference_applied"])
        self.assertFalse(out_legacy.applied_settings["reference_image_applied"])
        self.assertEqual(out_legacy.applied_settings["per_material_references_ignored"], ["mat_bottle_blue"])
        self.assertTrue(any("Per-material reference image" in w for w in out_legacy.warnings))
        # Output MUST be byte-for-byte identical because legacy per-material ref is NEVER applied!
        self.assertEqual(out_clean.image.pixels, out_legacy.image.pixels)

    def test_cache_invalidation_on_lighting_and_global_reference_change_and_bounds(self) -> None:
        img, mat_l, mat_r, _ = _make_two_object_scene(32)
        ref_warm = ReferenceImageSpec(image=_make_solid_rgba(16, 16, (240, 175, 95, 255)), mode="style", weight=0.6)
        ref_cool = ReferenceImageSpec(image=_make_solid_rgba(16, 16, (85, 145, 235, 255)), mode="style", weight=0.6)

        eng = Flux3InferenceEngine(Flux3EngineConfig(backend="flux3_stub"))
        # 1. No reference, warm left lighting
        out_no_ref_1 = eng.generate(
            _make_request(
                request_id="c1",
                image=img,
                materials=(mat_l, mat_r),
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                reference_image=None,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(out_no_ref_1.applied_settings["scene_lighting"]["direction"], "left")
        self.assertEqual(out_no_ref_1.applied_settings["scene_lighting"]["temperature"], "warm")

        # 2. Add global reference A -> invalidates reference state, encodes Ref A
        out_ref_a1 = eng.generate(
            _make_request(
                request_id="c2",
                image=img,
                materials=(mat_l, mat_r),
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                reference_image=ref_warm,
            ),
            cancel_event=threading.Event(),
        )
        self.assertFalse(out_ref_a1.applied_settings["reference_cache_hit"])
        self.assertTrue(out_ref_a1.applied_settings["cache_sync"]["reference_changed"])
        self.assertNotEqual(out_no_ref_1.image.pixels, out_ref_a1.image.pixels)

        # 3. Same global reference A -> cache HIT!
        out_ref_a2 = eng.generate(
            _make_request(
                request_id="c3",
                image=img,
                materials=(mat_l, mat_r),
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                reference_image=ref_warm,
            ),
            cancel_event=threading.Event(),
        )
        self.assertTrue(out_ref_a2.applied_settings["reference_cache_hit"])
        self.assertGreater(out_ref_a2.applied_settings["prompt_cache_hits"], 0)

        # 4. Replace global reference A -> B: clean invalidation, zero residual Ref A
        out_ref_b = eng.generate(
            _make_request(
                request_id="c4",
                image=img,
                materials=(mat_l, mat_r),
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                reference_image=ref_cool,
            ),
            cancel_event=threading.Event(),
        )
        self.assertFalse(out_ref_b.applied_settings["reference_cache_hit"])
        self.assertTrue(out_ref_b.applied_settings["cache_sync"]["reference_changed"])
        self.assertNotEqual(out_ref_a1.image.pixels, out_ref_b.image.pixels)
        self.assertEqual(eng.conditioning_cache.stats()["ref_entries"], 1)

        # 5. Clear global reference -> byte-identical to initial no_ref output (zero leak!)
        out_no_ref_2 = eng.generate(
            _make_request(
                request_id="c5",
                image=img,
                materials=(mat_l, mat_r),
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                reference_image=None,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(eng.conditioning_cache.stats()["ref_entries"], 0)
        self.assertEqual(out_no_ref_1.image.pixels, out_no_ref_2.image.pixels)

        # 6. Change global lighting direction/temp -> invalidates prompt cache & updates lighting!
        out_cool_right = eng.generate(
            _make_request(
                request_id="c6",
                image=img,
                materials=(mat_l, mat_r),
                global_prompt="夜、右の窓から冷たい光が差し込む薬屋",
                reference_image=None,
            ),
            cancel_event=threading.Event(),
        )
        self.assertTrue(out_cool_right.applied_settings["cache_sync"]["lighting_changed"])
        self.assertTrue(out_cool_right.applied_settings["cache_sync"]["dirty_all_objects"])
        self.assertEqual(out_cool_right.applied_settings["scene_lighting"]["direction"], "right")
        self.assertEqual(out_cool_right.applied_settings["scene_lighting"]["temperature"], "cool")
        self.assertGreaterEqual(eng.conditioning_cache.stats()["lighting_invalidations"], 1)
        self.assertNotEqual(out_no_ref_1.image.pixels, out_cool_right.image.pixels)

        # 7. Bounded LRU memory & count limits on Flux3ConditioningCache
        tiny_cache = Flux3ConditioningCache(
            max_prompt_entries=2,
            max_ref_entries=1,
            max_memory_mb=0.002,  # ~2048 bytes
        )
        for i in range(5):
            tiny_cache.get_or_compute_prompt(
                (f"p{i}",),
                lambda i=i: b"x" * 700,
                lighting_signature="sig",
            )
        st = tiny_cache.stats()
        self.assertLessEqual(st["prompt_entries"], 2)
        self.assertLessEqual(st["estimated_memory_bytes"], st["max_memory_bytes"])
        self.assertGreater(st["evictions"], 0)

    def test_zero_px_outside_lasso_other_layer_uncommitted_base_and_lace_alpha_preserved(self) -> None:
        img, mat_l, mat_r, lasso_left = _make_two_object_scene(32)
        other_layer = _make_solid_rgba(32, 32, (200, 180, 140, 255))
        base_snapshot = bytes(img.pixels)
        other_snapshot = bytes(other_layer.pixels)

        eng = Flux3InferenceEngine(Flux3EngineConfig(backend="flux3_stub"))
        req = _make_request(
            request_id="lasso-check",
            image=img,
            materials=(mat_l, mat_r),
            mode="finish",
            phase=None,
            region_mask_weights=lasso_left,
        )
        out = eng.generate(req, cancel_event=threading.Event())

        # Uncommitted base & other layer: 0 px mutated
        self.assertEqual(img.pixels, base_snapshot)
        self.assertEqual(other_layer.pixels, other_snapshot)

        # Outside lasso (right half): strictly 0 px changed!
        outside_changed = 0
        for idx, mv in enumerate(lasso_left):
            if mv == 0:
                o4 = idx * 4
                if out.image.pixels[o4 : o4 + 4] != base_snapshot[o4 : o4 + 4]:
                    outside_changed += 1
        self.assertEqual(outside_changed, 0)

        # Lace openwork hole & transparent contour preservation
        lace_img, mat_lace, hole_indices = _make_lace_scene(32)
        self.assertGreater(len(hole_indices), 0)
        lace_req = _make_request(
            request_id="lace-check",
            image=lace_img,
            materials=(mat_lace,),
            mode="finish",
            phase=None,
            interior_alpha_mode="lace_mesh",
        )
        lace_out = eng.generate(lace_req, cancel_event=threading.Event())
        for h_idx in hole_indices:
            o4 = h_idx * 4
            self.assertEqual(
                lace_out.image.pixels[o4 : o4 + 4],
                b"\x00\x00\x00\x00",
                "Lace openwork hole must remain canonical transparent (0, 0, 0, 0)",
            )
        # Ensure opaque lace threads still survive around the holes
        opaque_threads = sum(
            1 for i in range(3, len(lace_out.image.pixels), 4) if lace_out.image.pixels[i] >= 200
        )
        self.assertGreater(opaque_threads, 50)


# ---------------------------------------------------------------------------
# 3. Dual-GPU Scheduler: Concurrency, Sharding, Cancel, Stale, Project Fence, Failover
# ---------------------------------------------------------------------------


class TestDualGpuInferenceScheduler(unittest.TestCase):
    def test_true_concurrent_execution_on_two_mocked_h100_gpus_with_barrier(self) -> None:
        """Uses threading.Barrier(2) to mathematically prove both GPUs run simultaneously."""
        fake_torch, _ = _build_fake_torch()
        barrier = threading.Barrier(2)
        fake_diff, _ = _build_fake_flux3_diffusers(step_sleep_s=0.01, barrier=barrier)
        fake_pil = _build_fake_pil()

        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", gpu_slot_id="gpu0"),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:1", gpu_slot_id="gpu1"),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )

        img, mat_l, _, _ = _make_two_object_scene(32)
        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            h_finish = sched.submit(
                _make_request(
                    request_id="bar-finish",
                    image=img,
                    materials=(mat_l,),
                    mode="finish",
                    phase=None,
                    steps=2,
                )
            )
            h_preview = sched.submit(
                _make_request(
                    request_id="bar-preview",
                    image=img,
                    materials=(mat_l,),
                    mode="preview",
                    phase="stroke_stream",
                    steps=2,
                )
            )
            res_preview = h_preview.wait(timeout=10.0)
            res_finish = h_finish.wait(timeout=10.0)

            self.assertEqual(res_preview.status, "completed")
            self.assertEqual(res_finish.status, "completed")
            self.assertEqual(res_preview.gpu_id, "gpu0")
            self.assertEqual(res_finish.gpu_id, "gpu1")

            report = sched.compute_concurrency_report()
            self.assertTrue(report["overlap_detected"])
            self.assertGreaterEqual(report["overlap_pair_count"], 1)
            self.assertIn("bar-finish", report["request_id_correlation"])
            self.assertIn("bar-preview", report["request_id_correlation"])

    def test_non_blocking_live_drawing_while_finish_runs_and_auto_commit_false(self) -> None:
        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0", stub_step_delay_ms=2)
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu1", stub_step_delay_ms=25)
        )
        img, mat_l, mat_r, _ = _make_two_object_scene(32)

        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            # Start slow manual finish on gpu1 (~150ms)
            h_finish = sched.submit(
                _make_request(
                    request_id="slow-finish",
                    image=img,
                    materials=(mat_l, mat_r),
                    mode="finish",
                    phase=None,
                    edit_revision=1,
                    steps=6,
                )
            )
            time.sleep(0.015)

            # User keeps drawing 3 live strokes on gpu0 while finish runs on gpu1!
            live_results = []
            for rev in (2, 3, 4):
                r = sched.execute(
                    _make_request(
                        request_id=f"live-stroke-r{rev}",
                        image=img,
                        materials=(mat_l, mat_r),
                        mode="preview",
                        phase="stroke_stream",
                        edit_revision=rev,
                        steps=2,
                    )
                )
                live_results.append(r)

            # Live strokes MUST complete BEFORE slow finish on gpu1 completes!
            self.assertFalse(h_finish.done(), "Live strokes should complete before slow finish finishes")
            res_finish = h_finish.wait(timeout=10.0)

            for r in live_results:
                self.assertEqual(r.status, "completed")
                self.assertTrue(r.accepted)
                self.assertEqual(r.gpu_id, "gpu0")
                self.assertFalse(r.auto_commit)

            self.assertEqual(res_finish.status, "completed")
            self.assertTrue(res_finish.accepted)
            self.assertEqual(res_finish.gpu_id, "gpu1")
            self.assertFalse(res_finish.auto_commit)

            # Also verify post-pen-up high-detail preview routes to gpu1 with auto_commit=False
            res_hd = sched.execute(
                _make_request(
                    request_id="pen-up-hd",
                    image=img,
                    materials=(mat_l, mat_r),
                    mode="preview",
                    phase="pen_up_final",
                    stream_mode="high_detail_preview",
                    edit_revision=4,
                    steps=2,
                )
            )
            self.assertEqual(res_hd.gpu_id, "gpu1")
            self.assertEqual(res_hd.role, "high_detail_preview")
            self.assertFalse(res_hd.auto_commit)
            self.assertTrue(res_hd.accepted)

            report = sched.compute_concurrency_report()
            self.assertTrue(report["overlap_detected"])
            self.assertGreaterEqual(report["overlap_pair_count"], 1)

    def test_per_object_sharding_splits_independent_objects_with_zero_cross_bleed(self) -> None:
        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0", stub_step_delay_ms=8)
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu1", stub_step_delay_ms=8)
        )
        img, mat_l, mat_r, lasso_left = _make_two_object_scene(32)

        s0, s1, fb = partition_independent_objects(
            _make_request(request_id="p", image=img, materials=(mat_l, mat_r))
        )
        self.assertIsNone(fb)
        self.assertEqual(len(s0), 1)
        self.assertEqual(len(s1), 1)

        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            req1 = _make_request(
                request_id="shard-run-1",
                image=img,
                materials=(mat_l, mat_r),
                mode="finish",
                phase=None,
                steps=4,
            )
            req2 = _make_request(
                request_id="shard-run-2",
                image=img,
                materials=(mat_l, mat_r),
                mode="finish",
                phase=None,
                steps=4,
            )
            res1 = sched.execute(req1, dispatch_mode="per_object_sharding")
            res2 = sched.execute(req2, dispatch_mode="per_object_sharding")

            self.assertTrue(res1.sharded)
            self.assertEqual(res1.status, "completed")
            self.assertTrue(res1.accepted)
            self.assertFalse(res1.auto_commit)
            self.assertEqual(set(res1.shard_gpu_ids), {"gpu0", "gpu1"})
            assert res1.output is not None and res2.output is not None
            # Deterministic across repeated runs
            self.assertEqual(res1.output.image.pixels, res2.output.image.pixels)

            # Explicit 0 px cross-object bleed check: mutating mat_l prompt changes 0 px inside mat_r!
            mat_l_alt = MaterialSpec(
                id=mat_l.id,
                name=mat_l.name,
                prompt="彫刻のある赤い陶器の壺",
                color="#E05252",
                palette_colors=("#E05252",),
                opacity=1.0,
                mask_image=mat_l.mask_image,
                mask_weights=mat_l.mask_weights,
            )
            res_alt = sched.execute(
                _make_request(
                    request_id="shard-run-alt-left",
                    image=img,
                    materials=(mat_l_alt, mat_r),
                    mode="finish",
                    phase=None,
                    steps=4,
                ),
                dispatch_mode="per_object_sharding",
            )
            self.assertTrue(res_alt.sharded)
            assert res_alt.output is not None
            right_bleed_px = 0
            left_changed_px = 0
            for idx in range(32 * 32):
                o4 = idx * 4
                if mat_r.mask_weights[idx] > 0:
                    if res1.output.image.pixels[o4 : o4 + 4] != res_alt.output.image.pixels[o4 : o4 + 4]:
                        right_bleed_px += 1
                elif mat_l.mask_weights[idx] > 0:
                    if res1.output.image.pixels[o4 : o4 + 4] != res_alt.output.image.pixels[o4 : o4 + 4]:
                        left_changed_px += 1
            self.assertEqual(right_bleed_px, 0, "Zero cross-object bleed into untouched shard object")
            self.assertGreater(left_changed_px, 0, "Modified shard object should reflect prompt/color swap")

            # Sharded job cancellation cancels both gpu0 & gpu1 sub-shards cleanly
            h_sh_cancel = sched.submit(
                _make_request(
                    request_id="shard-cancel-both",
                    image=img,
                    materials=(mat_l, mat_r),
                    mode="finish",
                    phase=None,
                    steps=12,
                ),
                dispatch_mode="per_object_sharding",
            )
            time.sleep(0.01)
            c_info = sched.cancel("shard-cancel-both")
            self.assertTrue(c_info["cancelled"])
            self.assertTrue(c_info["sharded"])
            res_sh_cancel = h_sh_cancel.wait()
            self.assertEqual(res_sh_cancel.status, "cancelled")
            self.assertFalse(res_sh_cancel.accepted)

            # Transparent background pixels outside both objects remain strictly (0, 0, 0, 0)
            for idx in range(32 * 32):
                if mat_l.mask_weights[idx] == 0 and mat_r.mask_weights[idx] == 0:
                    o4 = idx * 4
                    self.assertEqual(res1.output.image.pixels[o4 : o4 + 4], b"\x00\x00\x00\x00")

            # True 2-GPU overlap occurred during sharded execution
            conc = sched.compute_concurrency_report()
            self.assertTrue(conc["overlap_detected"])

            # Lasso scoping down to 1 object falls back cleanly with 0 px outside lasso
            res_lasso = sched.execute(
                _make_request(
                    request_id="shard-lasso-1obj",
                    image=img,
                    materials=(mat_l, mat_r),
                    mode="finish",
                    phase=None,
                    region_mask_weights=lasso_left,
                    steps=2,
                ),
                dispatch_mode="per_object_sharding",
            )
            self.assertFalse(res_lasso.sharded)
            self.assertEqual(res_lasso.sharding_fallback_reason, "fewer_than_two_active_objects")
            assert res_lasso.output is not None
            for idx, mv in enumerate(lasso_left):
                if mv == 0:
                    o4 = idx * 4
                    self.assertEqual(res_lasso.output.image.pixels[o4 : o4 + 4], img.pixels[o4 : o4 + 4])

    def test_cancellation_out_of_order_rejection_and_project_switch_fence(self) -> None:
        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0", stub_step_delay_ms=4)
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu1", stub_step_delay_ms=15)
        )
        img, mat_l, mat_r, _ = _make_two_object_scene(32)

        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            # 1. Explicit cancellation of running job on gpu1 + queued job behind it
            h_run = sched.submit(
                _make_request(
                    request_id="cancel-running",
                    image=img,
                    materials=(mat_l,),
                    mode="finish",
                    phase=None,
                    steps=12,
                )
            )
            h_queued = sched.submit(
                _make_request(
                    request_id="cancel-queued",
                    image=img,
                    materials=(mat_l,),
                    mode="finish",
                    phase=None,
                    steps=4,
                )
            )
            time.sleep(0.01)
            c_q = sched.cancel("cancel-queued")
            c_r = sched.cancel("cancel-running")
            self.assertTrue(c_q["cancelled"])
            self.assertTrue(c_r["cancelled"])
            res_q = h_queued.wait()
            res_r = h_run.wait()
            self.assertEqual(res_q.status, "cancelled")
            self.assertFalse(res_q.accepted)
            self.assertEqual(res_r.status, "cancelled")
            self.assertFalse(res_r.accepted)

            # 2. Out-of-order response rejection: slow rev 1 on gpu1 completes AFTER fast rev 2 on gpu0
            h_rev1 = sched.submit(
                _make_request(
                    request_id="ooo-rev1-slow",
                    layer_id="layer_ooo",
                    edit_revision=1,
                    image=img,
                    materials=(mat_l,),
                    mode="preview",
                    phase="pen_up_final",
                    stream_mode="high_detail_preview",
                    steps=8,
                )
            )
            time.sleep(0.015)  # ensure rev1 is actively executing on gpu1
            h_rev2 = sched.submit(
                _make_request(
                    request_id="ooo-rev2-fast",
                    layer_id="layer_ooo",
                    edit_revision=2,
                    image=img,
                    materials=(mat_l,),
                    mode="preview",
                    phase="stroke_stream",
                    steps=2,
                )
            )
            res_rev2 = h_rev2.wait()
            res_rev1 = h_rev1.wait()

            self.assertTrue(res_rev2.accepted)
            self.assertEqual(res_rev2.status, "completed")
            self.assertFalse(res_rev1.accepted)
            self.assertEqual(res_rev1.status, "superseded")
            self.assertEqual(res_rev1.stale_reason, "out_of_order_stale_response")
            layer_state = sched.get_accepted_layer_state("layer_ooo")
            self.assertEqual(layer_state["latest_accepted_revision"], 2)
            self.assertEqual(layer_state["latest_accepted_request_id"], "ooo-rev2-fast")

            # Submitting an even older revision (rev 1) now is rejected immediately
            res_stale_submit = sched.execute(
                _make_request(
                    request_id="ooo-rev1-late-submit",
                    layer_id="layer_ooo",
                    edit_revision=1,
                    image=img,
                    materials=(mat_l,),
                    mode="preview",
                    phase="stroke_stream",
                    steps=2,
                )
            )
            self.assertFalse(res_stale_submit.accepted)
            self.assertEqual(res_stale_submit.status, "superseded")

            # 3. Project-switch isolation fence
            h_proj_a = sched.submit(
                _make_request(
                    request_id="proj-a-inflight",
                    layer_id="layer_01",
                    edit_revision=1,
                    image=img,
                    materials=(mat_l, mat_r),
                    mode="finish",
                    phase=None,
                    steps=10,
                ),
                project_id=sched.active_project_id,
                session_id=sched.active_session_id,
            )
            time.sleep(0.01)
            sw = sched.switch_project("project-two", session_id="session-two")
            self.assertEqual(sw["project_id"], "project-two")
            self.assertEqual(sw["project_generation"], 2)

            res_proj_a = h_proj_a.wait()
            self.assertFalse(res_proj_a.accepted)
            self.assertEqual(res_proj_a.status, "project_fenced")
            self.assertEqual(res_proj_a.stale_reason, "project_switched")

            # Engine caches were cleared on project switch
            self.assertEqual(eng0.conditioning_cache.stats()["prompt_entries"], 0)
            self.assertEqual(eng1.conditioning_cache.stats()["prompt_entries"], 0)

            # Submitting with old project_id is immediately fenced
            res_wrong_proj = sched.execute(
                _make_request(request_id="wrong-proj", image=img, materials=(mat_l,)),
                project_id="default-project",
                session_id="default-session",
            )
            self.assertFalse(res_wrong_proj.accepted)
            self.assertEqual(res_wrong_proj.status, "project_fenced")

            # New project works cleanly
            res_proj_b = sched.execute(
                _make_request(request_id="proj-b-ok", image=img, materials=(mat_l,)),
                project_id="project-two",
                session_id="session-two",
            )
            self.assertTrue(res_proj_b.accepted)
            self.assertEqual(res_proj_b.status, "completed")

    def test_single_gpu_failover_both_directions_and_double_failure(self) -> None:
        img, mat_l, mat_r, _ = _make_two_object_scene(32)

        # Direction A: gpu1 crashes with CUDA OOM during finish -> reroutes seamlessly to gpu0!
        healthy_gpu0 = Flux3InferenceEngine(Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0"))
        oom_gpu1 = _FailingOnceOrAlwaysEngine(
            "gpu1", lambda: GpuOutOfMemoryError("Simulated H100 #1 OOM")
        )
        with DualGpuInferenceScheduler(healthy_gpu0, oom_gpu1) as sched:
            res_finish = sched.execute(
                _make_request(
                    request_id="failover-g1-to-g0",
                    image=img,
                    materials=(mat_l, mat_r),
                    mode="finish",
                    phase=None,
                    steps=4,
                )
            )
            self.assertEqual(res_finish.status, "completed")
            self.assertTrue(res_finish.accepted)
            self.assertEqual(res_finish.gpu_id, "gpu0")
            self.assertTrue(res_finish.failover_rerouted)
            self.assertEqual(res_finish.original_gpu_id, "gpu1")

            health = sched.health_snapshot()
            self.assertTrue(health["degraded_single_gpu_mode"])
            self.assertFalse(health["gpus"]["gpu1"]["healthy"])
            self.assertTrue(health["gpus"]["gpu0"]["healthy"])
            self.assertGreaterEqual(len(health["failover_events"]), 1)

            # Subsequent live preview & finish both succeed on surviving gpu0
            res_prev = sched.execute(
                _make_request(request_id="after-g1-fail-prev", image=img, materials=(mat_l,))
            )
            self.assertEqual(res_prev.status, "completed")
            self.assertEqual(res_prev.gpu_id, "gpu0")

        # Direction B: gpu0 stops explicitly -> live preview reroutes seamlessly to gpu1!
        eng0 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu0", stub_step_delay_ms=10)
        )
        eng1 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", gpu_slot_id="gpu1", stub_step_delay_ms=2)
        )
        with DualGpuInferenceScheduler(eng0, eng1) as sched:
            info = sched.mark_gpu_unhealthy("gpu0", reason="gpu0_process_stopped")
            self.assertEqual(info["surviving_gpu_id"], "gpu1")
            res_live = sched.execute(
                _make_request(
                    request_id="failover-g0-to-g1",
                    image=img,
                    materials=(mat_l,),
                    mode="preview",
                    phase="stroke_stream",
                    steps=2,
                )
            )
            self.assertEqual(res_live.status, "completed")
            self.assertTrue(res_live.accepted)
            self.assertEqual(res_live.gpu_id, "gpu1")
            self.assertTrue(res_live.failover_rerouted)
            self.assertEqual(res_live.original_gpu_id, "gpu0")

            # Direction C: Both GPUs become unhealthy -> clean structured failure (no crash/hang!)
            sched.mark_gpu_unhealthy("gpu1", reason="gpu1_also_stopped")
            res_both_down = sched.execute(
                _make_request(request_id="both-down", image=img, materials=(mat_l,))
            )
            self.assertEqual(res_both_down.status, "failed")
            self.assertFalse(res_both_down.accepted)
            self.assertEqual(res_both_down.error_code, "ALL_GPUS_UNHEALTHY")


# ---------------------------------------------------------------------------
# 4. Official Diffusers ModularPipeline + ComponentsManager + PUP Tests (#159)
# ---------------------------------------------------------------------------


def _make_three_object_scene(
    width: int = 32,
    height: int = 32,
) -> tuple[RgbaImage, tuple[MaterialSpec, MaterialSpec, MaterialSpec]]:
    """Build 3 disjoint painted objects on an arbitrary (width, height) canvas."""
    px = bytearray(width * height * 4)
    masks = [bytearray(width * height) for _ in range(3)]
    specs = [
        ("mat_left", "水色の薬瓶", "丸いガラスの薬瓶", "#6ECDF5", (110, 205, 245, 255), (2, 4, 10, 14)),
        ("mat_mid", "緑の薬瓶", "細長いガラスの薬瓶", "#52B788", (82, 183, 136, 255), (12, 4, 20, 16)),
        ("mat_shelf", "木の棚", "古い木の棚", "#8B5A2B", (139, 90, 43, 255), (2, 20, width - 4, height - 4)),
    ]
    materials: list[MaterialSpec] = []
    for idx_m, (mid, name, prompt, hex_col, rgba, (x0, y0, x1, y1)) in enumerate(specs):
        mw = masks[idx_m]
        for y in range(y0, y1):
            row = y * width
            for x in range(x0, x1):
                i = row + x
                px[i * 4 : i * 4 + 4] = bytes(rgba)
                mw[i] = 255
        materials.append(
            MaterialSpec(
                id=mid,
                name=name,
                prompt=prompt,
                color=hex_col,
                palette_colors=(hex_col,),
                opacity=0.9,
                mask_image=mask_weights_to_rgba_image(width, height, bytes(mw)),
                mask_weights=bytes(mw),
            )
        )
    return RgbaImage(width=width, height=height, pixels=bytes(px)), tuple(materials)  # type: ignore[return-value]


def _build_fake_modular_diffusers(
    *,
    commit_hash: str = FAKE_HF_SHA,
    return_format: str = "list",  # "list" | "dict" | "output"
    include_guidance_input: bool = False,
    pup_has_init_pipeline: bool = True,
    step_sleep_s: float = 0.0,
    on_pup_call: Any | None = None,
    raise_oom_on_call: bool = False,
    oom_cls: type[Exception] = RuntimeError,
    preserve_white_backdrop_holes: bool = False,
) -> tuple[Any, dict[str, Any]]:
    log: dict[str, Any] = {
        "events": [],
        "cm_created": 0,
        "cm_offload_calls": [],
        "from_pretrained_calls": [],
        "init_pipeline_calls": [],
        "pup_init_pipeline_calls": [],
        "pipe_load_components_calls": [],
        "pup_load_components_calls": [],
        "pipe_to_calls": [],
        "pup_to_calls": [],
        "pup_calls": [],
        "pipe_calls": [],
        "denoise_steps_executed": [],
        "interrupted": False,
        "last_blocks": None,
    }

    class _FakeComponentsManager:
        def __init__(self) -> None:
            log["cm_created"] += 1
            log["events"].append("cm_init")
            self.offload_device: str | None = None

        def enable_auto_cpu_offload(self, device: str = "cuda") -> None:
            self.offload_device = device
            log["cm_offload_calls"].append(device)
            log["events"].append(("cm_offload", device))

    class _FakePupPipeline:
        input_names = ["prompt", "image"]

        def __init__(self, model_id: str, components_manager: Any | None = None) -> None:
            self.model_id = model_id
            self.components_manager = components_manager
            self.device = "cpu"
            self.loaded = False

        def load_components(self, dtype: Any = None, local_files_only: bool = False) -> None:
            self.loaded = True
            log["pup_load_components_calls"].append(
                {"dtype": dtype, "local_files_only": local_files_only}
            )
            log["events"].append("pup_load_components")

        def to(self, device: str) -> _FakePupPipeline:
            self.device = device
            log["pup_to_calls"].append(device)
            return self

        def __call__(self, **kwargs: Any) -> Any:
            call_num = len(log["pup_calls"]) + 1
            log["pup_calls"].append(dict(kwargs))
            log["events"].append(("pup_call", call_num))
            if callable(on_pup_call):
                on_pup_call(call_num, kwargs)
            return f"UPSAMPLED[{call_num}]: {kwargs.get('prompt', '')}"

    class _FakePupBlock:
        if pup_has_init_pipeline:
            def init_pipeline(
                self,
                model_id: str,
                components_manager: Any | None = None,
                local_files_only: bool = False,
                trust_remote_code: bool = True,
                revision: str | None = None,
            ) -> _FakePupPipeline:
                log["pup_init_pipeline_calls"].append(
                    {
                        "model_id": model_id,
                        "components_manager": components_manager,
                        "local_files_only": local_files_only,
                        "trust_remote_code": trust_remote_code,
                        "revision": revision,
                    }
                )
                log["events"].append("pup_init_pipeline")
                return _FakePupPipeline(model_id, components_manager=components_manager)

    class _FakeDenoiseLoopBlock:
        is_denoise_loop = True

        def __init__(self) -> None:
            self.sub_blocks: OrderedDict[str, Any] = OrderedDict(
                [
                    ("denoiser", lambda c, bs, i, t: (c, bs)),
                    ("scheduler", lambda c, bs, i, t: (c, bs)),
                ]
            )

    class _FakeRootBlocks:
        def __init__(self) -> None:
            self.sub_blocks: OrderedDict[str, Any] = OrderedDict(
                [
                    ("prompt_upsampler", _FakePupBlock()),
                    ("text_encoder", object()),
                    ("denoise", _FakeDenoiseLoopBlock()),
                    ("decode", object()),
                ]
            )

        def init_pipeline(
            self,
            model_id: str,
            components_manager: Any | None = None,
            local_files_only: bool = False,
            trust_remote_code: bool = True,
            revision: str | None = None,
        ) -> _FakeModularPipeline:
            log["init_pipeline_calls"].append(
                {
                    "model_id": model_id,
                    "components_manager": components_manager,
                    "local_files_only": local_files_only,
                    "trust_remote_code": trust_remote_code,
                    "revision": revision,
                    "sub_block_keys": list(self.sub_blocks.keys()),
                }
            )
            log["events"].append("root_init_pipeline")
            return _FakeModularPipeline(
                model_id,
                blocks=self,
                components_manager=components_manager,
            )

    class _FakeModularPipeline:
        def __init__(
            self,
            model_id: str,
            *,
            blocks: _FakeRootBlocks | None = None,
            components_manager: Any | None = None,
        ) -> None:
            self._commit_hash = commit_hash
            self.model_id = model_id
            self.blocks = blocks if blocks is not None else _FakeRootBlocks()
            log["last_blocks"] = self.blocks
            self.components_manager = components_manager
            self.device = "cpu"
            self._interrupt = False
            self.progress_disabled = False
            names = [
                "prompt",
                "image",
                "height",
                "width",
                "num_inference_steps",
                "generator",
            ]
            if include_guidance_input:
                names.append("guidance_scale")
            self.input_names = names

        @classmethod
        def from_pretrained(
            cls,
            model_id: str,
            *,
            components_manager: Any | None = None,
            local_files_only: bool = False,
            trust_remote_code: bool = True,
            revision: str | None = None,
        ) -> _FakeModularPipeline:
            log["from_pretrained_calls"].append(
                {
                    "model_id": model_id,
                    "components_manager": components_manager,
                    "local_files_only": local_files_only,
                    "trust_remote_code": trust_remote_code,
                    "revision": revision,
                }
            )
            log["events"].append("from_pretrained")
            return cls(model_id, components_manager=components_manager)

        def load_components(self, dtype: Any = None, local_files_only: bool = False) -> None:
            log["pipe_load_components_calls"].append(
                {"dtype": dtype, "local_files_only": local_files_only}
            )
            log["events"].append("pipe_load_components")

        def to(self, device: str) -> _FakeModularPipeline:
            self.device = device
            log["pipe_to_calls"].append(device)
            log["events"].append(("pipe_to", device))
            return self

        def set_progress_bar_config(self, disable: bool = False) -> None:
            self.progress_disabled = disable

        def __call__(self, **kwargs: Any) -> Any:
            log["pipe_calls"].append({"device": self.device, "kwargs": dict(kwargs)})
            log["events"].append("pipe_call")
            if raise_oom_on_call:
                raise oom_cls("CUDA out of memory inside ModularPipeline")

            steps = int(kwargs.get("num_inference_steps", 4))
            denoise_loop = self.blocks.sub_blocks["denoise"]
            block_state = types.SimpleNamespace(
                callback_on_step_end=kwargs.get("callback_on_step_end"),
                latents="latents_0",
            )
            steps_ran = 0
            for i in range(steps):
                if step_sleep_s > 0:
                    time.sleep(step_sleep_s)
                steps_ran += 1
                for _, sub in denoise_loop.sub_blocks.items():
                    try:
                        _, block_state = sub(self, block_state, i, float(steps - i))
                    except JobCancelledError:
                        log["interrupted"] = bool(self._interrupt)
                        log["denoise_steps_executed"].append(steps_ran)
                        raise
            log["denoise_steps_executed"].append(steps_ran)

            img_arg = kwargs["image"]
            sketch_pil = img_arg[0] if isinstance(img_arg, list) else img_arg
            raw = bytearray(sketch_pil.tobytes())
            for i in range(0, len(raw), 3):
                if preserve_white_backdrop_holes and raw[i] >= 250 and raw[i + 1] >= 250 and raw[i + 2] >= 250:
                    continue
                raw[i] = min(255, raw[i] + 15)
                raw[i + 1] = max(0, raw[i + 1] - 5)
                raw[i + 2] = max(0, raw[i + 2] - 10)
            out_pil = _FakePilImage(sketch_pil.size, bytes(raw))
            if return_format == "list":
                return [out_pil]
            if return_format == "dict":
                return {"images": [out_pil]}
            return types.SimpleNamespace(images=[out_pil])

    diffusers_mod = types.SimpleNamespace(
        ModularPipeline=_FakeModularPipeline,
        ComponentsManager=_FakeComponentsManager,
    )
    return diffusers_mod, log


class TestFlux3ModularPipeline(unittest.TestCase):
    def test_from_pretrained_then_load_components_with_vae_fp32_and_default_bf16(self) -> None:
        fake_torch, _ = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        fake_diff, log = _build_fake_modular_diffusers()
        fake_pil = _build_fake_pil()

        eng = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                dtype="bf16",
                vae_fp32=True,
                local_files_only=True,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )
        meta = eng.load()
        self.assertEqual(meta.pipeline_class, "ModularPipeline")
        self.assertEqual(meta.model_revision, FAKE_HF_SHA)
        self.assertEqual(meta.extra["pipeline_architecture"], "modular")
        self.assertEqual(meta.extra["execution_strategy"], "single_pass_native")
        self.assertTrue(meta.extra["step_callback_injected"])
        self.assertFalse(meta.extra["depends_on_texture_prior"])

        # Order: from_pretrained MUST happen before pipe.load_components
        self.assertEqual(len(log["from_pretrained_calls"]), 1)
        self.assertEqual(len(log["pipe_load_components_calls"]), 1)
        self.assertLess(
            log["events"].index("from_pretrained"),
            log["events"].index("pipe_load_components"),
        )
        lc = log["pipe_load_components_calls"][0]
        self.assertEqual(
            lc["dtype"],
            {"vae": fake_torch.float32, "default": fake_torch.bfloat16},
        )
        self.assertTrue(lc["local_files_only"])

        caps = eng.capabilities()
        self.assertEqual(caps["pipeline_architecture"], "modular")
        self.assertEqual(caps["execution_strategy"], "single_pass_native")
        self.assertFalse(caps["depends_on_texture_prior"])
        self.assertFalse(caps["supports_per_material_reference"])

    def test_auto_cpu_offload_a100_40gb_vs_h100_80gb_and_explicit_overrides(self) -> None:
        fake_pil = _build_fake_pil()
        img, mat_l, _, _ = _make_two_object_scene(32)
        req = _make_request(request_id="offload-check", image=img, materials=(mat_l,), steps=2)

        # 1. A100 40 GB + cpu_offload="auto" -> ComponentsManager enabled, pipe.to() NOT called, CPU generator
        torch_a100, _ = _build_fake_torch(
            device_names=("NVIDIA A100-PCIE-40GB",), total_memory_gib=40
        )
        diff_a100, log_a100 = _build_fake_modular_diffusers()
        eng_a100 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", cpu_offload="auto"),
            torch_module=torch_a100,
            diffusers_module=diff_a100,
            pil_image_module=fake_pil,
        )
        meta_a100 = eng_a100.load()
        self.assertTrue(meta_a100.extra["cpu_offload_enabled"])
        self.assertTrue(eng_a100.capabilities()["cpu_offload_enabled"])
        self.assertEqual(log_a100["cm_created"], 1)
        self.assertEqual(log_a100["cm_offload_calls"], ["cuda:0"])
        self.assertEqual(log_a100["pipe_to_calls"], [])
        self.assertEqual(log_a100["pup_to_calls"], [])
        self.assertIsNotNone(log_a100["from_pretrained_calls"][0]["components_manager"])
        out_a100 = eng_a100.generate(req, cancel_event=threading.Event())
        self.assertTrue(out_a100.applied_settings["cpu_offload_enabled"])
        self.assertEqual(log_a100["pipe_calls"][0]["kwargs"]["generator"].device, "cpu")

        # 2. H100 80 GB + cpu_offload="auto" -> resident on GPU, pipe.to("cuda:0") IS called, CUDA generator
        torch_h100, _ = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        diff_h100, log_h100 = _build_fake_modular_diffusers()
        eng_h100 = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", cpu_offload="auto"),
            torch_module=torch_h100,
            diffusers_module=diff_h100,
            pil_image_module=fake_pil,
        )
        meta_h100 = eng_h100.load()
        self.assertFalse(meta_h100.extra["cpu_offload_enabled"])
        self.assertFalse(eng_h100.capabilities()["cpu_offload_enabled"])
        self.assertEqual(log_h100["cm_created"], 0)
        self.assertEqual(log_h100["pipe_to_calls"], ["cuda:0"])
        self.assertEqual(log_h100["pup_to_calls"], ["cuda:0"])
        out_h100 = eng_h100.generate(req, cancel_event=threading.Event())
        self.assertFalse(out_h100.applied_settings["cpu_offload_enabled"])
        self.assertEqual(log_h100["pipe_calls"][0]["kwargs"]["generator"].device, "cuda:0")

        # 3. H100 80 GB + cpu_offload="always" -> offload forced ON, pipe.to() NOT called
        diff_always, log_always = _build_fake_modular_diffusers()
        eng_always = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", cpu_offload="always"),
            torch_module=torch_h100,
            diffusers_module=diff_always,
            pil_image_module=fake_pil,
        )
        meta_always = eng_always.load()
        self.assertTrue(meta_always.extra["cpu_offload_enabled"])
        self.assertEqual(log_always["cm_created"], 1)
        self.assertEqual(log_always["pipe_to_calls"], [])

        # 4. A100 40 GB + cpu_offload="never" -> offload forced OFF, pipe.to("cuda:0") IS called
        diff_never, log_never = _build_fake_modular_diffusers()
        eng_never = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", cpu_offload="never"),
            torch_module=torch_a100,
            diffusers_module=diff_never,
            pil_image_module=fake_pil,
        )
        meta_never = eng_never.load()
        self.assertFalse(meta_never.extra["cpu_offload_enabled"])
        self.assertEqual(log_never["cm_created"], 0)
        self.assertEqual(log_never["pipe_to_calls"], ["cuda:0"])

    def test_prompt_upsampler_separated_cached_finish_refresh_invalidation_and_disabled(self) -> None:
        fake_torch, _ = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        fake_pil = _build_fake_pil()
        img, mat_l, mat_r, _ = _make_two_object_scene(32)
        ref_a = ReferenceImageSpec(image=_make_solid_rgba(16, 16, (230, 170, 90, 255)), mode="style", weight=0.6)
        ref_b = ReferenceImageSpec(image=_make_solid_rgba(16, 16, (90, 140, 230, 255)), mode="style", weight=0.6)

        # A. Separated & cached mode
        fake_diff, log = _build_fake_modular_diffusers()
        eng = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                enable_prompt_upsampler=True,
                reuse_upsampled_prompt_in_preview=True,
                force_pup_on_finish=True,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )
        meta = eng.load()
        self.assertEqual(meta.extra["prompt_upsampler_mode"], "separated_cached")
        self.assertNotIn("prompt_upsampler", log["last_blocks"].sub_blocks)
        self.assertEqual(len(log["pup_load_components_calls"]), 1)

        # 1. First live_preview -> PUP runs once
        out1 = eng.generate(
            _make_request(
                request_id="pup-1",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 1)
        self.assertTrue(out1.applied_settings["prompt_upsampler_ran"])
        self.assertFalse(out1.applied_settings["prompt_upsampler_cache_hit"])
        self.assertTrue(log["pipe_calls"][-1]["kwargs"]["prompt"].startswith("UPSAMPLED[1]:"))

        # 2. Second live_preview (same prompt/objects/ref) -> cache HIT, 0 extra PUP calls
        out2 = eng.generate(
            _make_request(
                request_id="pup-2",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 1)
        self.assertFalse(out2.applied_settings["prompt_upsampler_ran"])
        self.assertTrue(out2.applied_settings["prompt_upsampler_cache_hit"])
        self.assertTrue(log["pipe_calls"][-1]["kwargs"]["prompt"].startswith("UPSAMPLED[1]:"))

        # 3. Finish (force_pup_on_finish=True) -> refreshes PUP!
        out3 = eng.generate(
            _make_request(
                request_id="pup-finish",
                image=img,
                materials=(mat_l, mat_r),
                mode="finish",
                phase=None,
                global_prompt="夕方、左の窓から暖かい光が差し込む薬屋",
                steps=4,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 2)
        self.assertTrue(out3.applied_settings["prompt_upsampler_ran"])
        self.assertFalse(out3.applied_settings["prompt_upsampler_cache_hit"])

        # 4. Global lighting change on live_preview -> invalidates PUP cache & re-runs PUP!
        out4 = eng.generate(
            _make_request(
                request_id="pup-light-change",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夜、右の窓から冷たい光が差し込む薬屋",
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 3)
        self.assertTrue(out4.applied_settings["prompt_upsampler_ran"])
        self.assertFalse(out4.applied_settings["prompt_upsampler_cache_hit"])
        self.assertTrue(out4.applied_settings["cache_sync"]["lighting_changed"])

        # 5. Global Style Reference changes: None -> ref_a -> ref_b -> ref_a (every transition invalidates!)
        out5 = eng.generate(
            _make_request(
                request_id="pup-ref-a",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夜、右の窓から冷たい光が差し込む薬屋",
                reference_image=ref_a,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 4)
        self.assertFalse(out5.applied_settings["prompt_upsampler_cache_hit"])

        # Same ref_a hits cache
        out5_hit = eng.generate(
            _make_request(
                request_id="pup-ref-a-hit",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夜、右の窓から冷たい光が差し込む薬屋",
                reference_image=ref_a,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 4)
        self.assertTrue(out5_hit.applied_settings["prompt_upsampler_cache_hit"])

        # Replace ref_a -> ref_b invalidates PUP cache
        out6 = eng.generate(
            _make_request(
                request_id="pup-ref-b",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夜、右の窓から冷たい光が差し込む薬屋",
                reference_image=ref_b,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 5)
        self.assertFalse(out6.applied_settings["prompt_upsampler_cache_hit"])
        self.assertTrue(out6.applied_settings["cache_sync"]["reference_changed"])

        # Switch back ref_b -> ref_a MUST miss because stale ref_a PUP caption was evicted!
        out7 = eng.generate(
            _make_request(
                request_id="pup-ref-a-again",
                image=img,
                materials=(mat_l, mat_r),
                mode="preview",
                phase="stroke_stream",
                global_prompt="夜、右の窓から冷たい光が差し込む薬屋",
                reference_image=ref_a,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(len(log["pup_calls"]), 6)
        self.assertFalse(out7.applied_settings["prompt_upsampler_cache_hit"])

        # B. Disabled mode: prompt_upsampler popped and NEVER loaded or invoked
        diff_dis, log_dis = _build_fake_modular_diffusers()
        eng_dis = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=diff_dis,
            pil_image_module=fake_pil,
        )
        meta_dis = eng_dis.load()
        self.assertEqual(meta_dis.extra["prompt_upsampler_mode"], "disabled")
        self.assertFalse(meta_dis.extra["prompt_upsampler_enabled"])
        self.assertNotIn("prompt_upsampler", log_dis["last_blocks"].sub_blocks)
        self.assertEqual(log_dis["pup_init_pipeline_calls"], [])
        self.assertEqual(log_dis["pup_load_components_calls"], [])
        out_dis = eng_dis.generate(
            _make_request(request_id="pup-disabled", image=img, materials=(mat_l,), steps=2),
            cancel_event=threading.Event(),
        )
        self.assertEqual(log_dis["pup_calls"], [])
        self.assertFalse(out_dis.applied_settings["prompt_upsampler_ran"])
        self.assertFalse(out_dis.applied_settings["prompt_upsampler_enabled"])

        # C. Block order preservation when pup_block lacks init_pipeline (fallback to integrated)
        diff_int, log_int = _build_fake_modular_diffusers(pup_has_init_pipeline=False)
        eng_int = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", enable_prompt_upsampler=True),
            torch_module=fake_torch,
            diffusers_module=diff_int,
            pil_image_module=fake_pil,
        )
        meta_int = eng_int.load()
        self.assertEqual(meta_int.extra["prompt_upsampler_mode"], "integrated")
        self.assertEqual(
            list(log_int["last_blocks"].sub_blocks.keys())[0],
            "prompt_upsampler",
        )

    def test_single_pass_flat_across_1_2_3_materials_bboxes_refs_return_shapes_and_no_sdxl_kwargs(self) -> None:
        fake_torch, _ = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        fake_pil = _build_fake_pil()
        img3, mats3 = _make_three_object_scene(32, 32)
        global_ref = ReferenceImageSpec(
            image=_make_solid_rgba(16, 16, (215, 165, 95, 255)),
            mode="style",
            weight=0.75,
        )

        # 1. Flat single-pass execution across 1, 2, AND 3 materials + strict kwargs contract
        fake_diff, log = _build_fake_modular_diffusers(
            return_format="list", include_guidance_input=False
        )
        eng = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )
        eng.load()

        for n_mats in (1, 2, 3):
            before_calls = len(log["pipe_calls"])
            out = eng.generate(
                _make_request(
                    request_id=f"single-pass-{n_mats}",
                    image=img3,
                    materials=mats3[:n_mats],
                    mode="finish",
                    phase=None,
                    steps=2,
                ),
                cancel_event=threading.Event(),
            )
            self.assertEqual(out.applied_settings["regional_pass_count"], 1)
            self.assertEqual(len(log["pipe_calls"]) - before_calls, 1)
            kw = log["pipe_calls"][-1]["kwargs"]
            self.assertEqual(kw["output"], "images")
            # No global ref -> image is single sketch PIL (not a list!)
            self.assertIsInstance(kw["image"], _FakePilImage)
            self.assertEqual(out.applied_settings["reference_image_count"], 1)
            self.assertIn("<ref_image_0>", kw["prompt"])
            self.assertNotIn("<ref_image_1>", kw["prompt"])
            # No SDXL-only kwargs and no guidance_scale when absent from pipe.input_names
            for forbidden in (
                "strength",
                "style_reference_image",
                "style_reference_embeds",
                "style_reference_weight",
                "guidance_scale",
            ):
                self.assertNotIn(forbidden, kw)

        # Verify 0-1000 [y_min, x_min, y_max, x_max] bboxes for all 3 materials on 32x32
        prompt_3 = log["pipe_calls"][-1]["kwargs"]["prompt"]
        # mat_left bbox=(2, 4, 10, 14) on 32x32 -> [125, 62, 438, 312]
        self.assertIn("tgt_bbox [125, 62, 438, 312]", prompt_3)
        # mat_mid bbox=(12, 4, 20, 16) on 32x32 -> [125, 375, 500, 625]
        self.assertIn("tgt_bbox [125, 375, 500, 625]", prompt_3)
        # mat_shelf bbox=(2, 20, 28, 28) on 32x32 -> [625, 62, 875, 875]
        self.assertIn("tgt_bbox [625, 62, 875, 875]", prompt_3)

        # 2. Regression test (#724 #2): non-multiple-of-16 canvas (40x40 -> padded 48x48)
        #    normalizes tgt_bbox against pad_w=48, pad_h=48 matching <ref_image_0>!
        img40, mats40 = _make_three_object_scene(40, 40)
        eng.generate(
            _make_request(
                request_id="bbox-pad-40x48",
                image=img40,
                materials=(mats40[0],),  # bbox=(2, 4, 10, 14)
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        kw40 = log["pipe_calls"][-1]["kwargs"]
        self.assertEqual(kw40["image"].size, (48, 48))
        # Against 48x48: y0=4->83, x0=2->42, y1=14->292, x1=10->208 (NOT 40x40: [100, 50, 350, 250]!)
        self.assertIn("tgt_bbox [83, 42, 292, 208]", kw40["prompt"])
        self.assertNotIn("tgt_bbox [100, 50, 350, 250]", kw40["prompt"])

        # 3. With global Style Reference -> image=[sketch_pil, ref_pil] & <ref_image_1>;
        #    legacy per-material ref is NEVER passed!
        legacy_ref = MaterialReferenceSpec(
            image=_make_solid_rgba(16, 16, (255, 0, 0, 255)), mode="style", weight=0.9
        )
        mat0_with_legacy = MaterialSpec(
            id=mats3[0].id,
            name=mats3[0].name,
            prompt=mats3[0].prompt,
            color=mats3[0].color,
            palette_colors=mats3[0].palette_colors,
            opacity=mats3[0].opacity,
            mask_image=mats3[0].mask_image,
            mask_weights=mats3[0].mask_weights,
            reference=legacy_ref,
        )
        out_legacy_only = eng.generate(
            _make_request(
                request_id="no-per-mat-ref",
                image=img3,
                materials=(mat0_with_legacy, mats3[1]),
                reference_image=None,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertIsInstance(log["pipe_calls"][-1]["kwargs"]["image"], _FakePilImage)
        self.assertFalse(out_legacy_only.applied_settings["per_material_reference_applied"])
        self.assertEqual(out_legacy_only.applied_settings["per_material_references_ignored"], ["mat_left"])

        out_gref = eng.generate(
            _make_request(
                request_id="with-global-ref",
                image=img3,
                materials=mats3,
                reference_image=global_ref,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        kw_gref = log["pipe_calls"][-1]["kwargs"]
        self.assertIsInstance(kw_gref["image"], list)
        self.assertEqual(len(kw_gref["image"]), 2)
        self.assertEqual(out_gref.applied_settings["reference_image_count"], 2)
        self.assertIn("<ref_image_0>", kw_gref["prompt"])
        self.assertIn("<ref_image_1>", kw_gref["prompt"])
        self.assertNotIn("style_reference_image", kw_gref)

        # 4. output="images" return handling across list, dict, and PipelineOutput (+ guidance_scale opt-in)
        for fmt in ("list", "dict", "output"):
            diff_fmt, log_fmt = _build_fake_modular_diffusers(
                return_format=fmt,
                include_guidance_input=(fmt == "output"),
            )
            eng_fmt = Flux3InferenceEngine(
                Flux3EngineConfig(
                    backend="flux3_diffusers",
                    device="cuda:0",
                    enable_prompt_upsampler=False,
                ),
                torch_module=fake_torch,
                diffusers_module=diff_fmt,
                pil_image_module=fake_pil,
            )
            out_fmt = eng_fmt.generate(
                _make_request(request_id=f"fmt-{fmt}", image=img3, materials=(mats3[0],), steps=2),
                cancel_event=threading.Event(),
            )
            self.assertEqual((out_fmt.image.width, out_fmt.image.height), (32, 32))
            if fmt == "output":
                self.assertIn("guidance_scale", log_fmt["pipe_calls"][0]["kwargs"])
            else:
                self.assertNotIn("guidance_scale", log_fmt["pipe_calls"][0]["kwargs"])

    def test_modular_step_cancellation_pre_post_pup_cancellation_and_oom_cleanup(self) -> None:
        fake_torch, torch_state = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        fake_pil = _build_fake_pil()
        img, mat_l, _, _ = _make_two_object_scene(32)

        # 1. Step-level cancellation via injected CallbackOnStepEnd block inside denoise loop
        diff_step, log_step = _build_fake_modular_diffusers(step_sleep_s=0.015)
        eng_step = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=diff_step,
            pil_image_module=fake_pil,
        )
        eng_step.load()
        denoise_sub = log_step["last_blocks"].sub_blocks["denoise"].sub_blocks
        self.assertIn("assetink_cancel_callback", denoise_sub)

        cancel_step = threading.Event()
        timer = threading.Timer(0.02, cancel_step.set)
        before_empty = torch_state["empty_cache_calls"]
        timer.start()
        try:
            with self.assertRaises(JobCancelledError):
                eng_step.generate(
                    _make_request(request_id="mod-step-cancel", image=img, materials=(mat_l,), steps=8),
                    cancel_event=cancel_step,
                )
        finally:
            timer.cancel()
        self.assertTrue(log_step["interrupted"])
        self.assertLess(log_step["denoise_steps_executed"][0], 8)
        self.assertGreater(torch_state["empty_cache_calls"], before_empty)

        # 2. Pre-PUP cancellation -> neither PUP nor main pipe runs
        diff_pre, log_pre = _build_fake_modular_diffusers()
        eng_pre = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", enable_prompt_upsampler=True),
            torch_module=fake_torch,
            diffusers_module=diff_pre,
            pil_image_module=fake_pil,
        )
        eng_pre.load()
        pre_ev = threading.Event()
        pre_ev.set()
        with self.assertRaises(JobCancelledError):
            eng_pre.generate(
                _make_request(request_id="mod-pre-pup-cancel", image=img, materials=(mat_l,), steps=4),
                cancel_event=pre_ev,
            )
        self.assertEqual(log_pre["pup_calls"], [])
        self.assertEqual(log_pre["pipe_calls"], [])

        # 3. Post-PUP cancellation -> PUP runs, cancel triggers during PUP, main pipe NEVER runs
        post_ev = threading.Event()
        diff_post, log_post = _build_fake_modular_diffusers(
            on_pup_call=lambda _n, _kw: post_ev.set()
        )
        eng_post = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", enable_prompt_upsampler=True),
            torch_module=fake_torch,
            diffusers_module=diff_post,
            pil_image_module=fake_pil,
        )
        eng_post.load()
        with self.assertRaises(JobCancelledError):
            eng_post.generate(
                _make_request(request_id="mod-post-pup-cancel", image=img, materials=(mat_l,), steps=4),
                cancel_event=post_ev,
            )
        self.assertEqual(len(log_post["pup_calls"]), 1)
        self.assertEqual(log_post["pipe_calls"], [])

        # 4. CUDA OOM cleanup in ModularPipeline
        diff_oom, _ = _build_fake_modular_diffusers(
            raise_oom_on_call=True,
            oom_cls=fake_torch.cuda.OutOfMemoryError,
        )
        eng_oom = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=diff_oom,
            pil_image_module=fake_pil,
        )
        eng_oom.load()
        before_oom_empty = torch_state["empty_cache_calls"]
        with self.assertRaises(GpuOutOfMemoryError):
            eng_oom.generate(
                _make_request(request_id="mod-oom", image=img, materials=(mat_l,), steps=2),
                cancel_event=threading.Event(),
            )
        self.assertGreater(torch_state["empty_cache_calls"], before_oom_empty)

    def test_modular_pixel_safety_outside_lasso_uncommitted_base_and_lace_holes(self) -> None:
        fake_torch, _ = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        fake_diff, _ = _build_fake_modular_diffusers(preserve_white_backdrop_holes=True)
        fake_pil = _build_fake_pil()

        eng = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )
        eng.load()

        # 0-px outside-lasso and 0-px uncommitted base mutation
        img, mat_l, mat_r, lasso_left = _make_two_object_scene(32)
        base_before = bytes(img.pixels)
        out = eng.generate(
            _make_request(
                request_id="mod-lasso",
                image=img,
                materials=(mat_l, mat_r),
                mode="finish",
                phase=None,
                region_mask_weights=lasso_left,
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(img.pixels, base_before)
        outside_changed = sum(
            1
            for idx, mv in enumerate(lasso_left)
            if mv == 0 and out.image.pixels[idx * 4 : idx * 4 + 4] != base_before[idx * 4 : idx * 4 + 4]
        )
        self.assertEqual(outside_changed, 0)
        inside_changed = sum(
            1
            for idx, mv in enumerate(lasso_left)
            if mv > 0 and out.image.pixels[idx * 4 : idx * 4 + 4] != base_before[idx * 4 : idx * 4 + 4]
        )
        self.assertGreater(inside_changed, 0)

        # Lace openwork hole preservation with ModularPipeline
        lace_img, mat_lace, hole_indices = _make_lace_scene(32)
        lace_before = bytes(lace_img.pixels)
        lace_out = eng.generate(
            _make_request(
                request_id="mod-lace",
                image=lace_img,
                materials=(mat_lace,),
                mode="finish",
                phase=None,
                interior_alpha_mode="lace_mesh",
                steps=2,
            ),
            cancel_event=threading.Event(),
        )
        self.assertEqual(lace_img.pixels, lace_before)
        for h_idx in hole_indices:
            self.assertEqual(lace_out.image.pixels[h_idx * 4 : h_idx * 4 + 4], b"\x00\x00\x00\x00")
        opaque_threads = sum(
            1 for i in range(3, len(lace_out.image.pixels), 4) if lace_out.image.pixels[i] >= 200
        )
        self.assertGreater(opaque_threads, 50)

    def test_strict_zero_dependency_on_material_texture_prior(self) -> None:
        # 1. Static AST audit: flux3_engine.py must NEVER import or reference material_texture_prior
        import server.inference.flux3_engine as flux3_mod

        src_path = Path(flux3_mod.__file__).resolve()
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn("material_texture_prior", alias.name)
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn("material_texture_prior", node.module or "")
                for alias in node.names:
                    self.assertNotIn("texture_prior", alias.name.lower())
            elif isinstance(node, ast.Name):
                self.assertNotIn("texture_prior", node.id.lower())

        # 2. Runtime module namespace & config audit: zero bindings from material_texture_prior
        for name, obj in vars(flux3_mod).items():
            self.assertNotIn("texture_prior", name.lower())
            self.assertNotEqual(
                getattr(obj, "__module__", None),
                "server.inference.material_texture_prior",
            )
        self.assertTrue(
            all("texture_prior" not in f.name.lower() for f in fields(Flux3EngineConfig))
        )

        # 3. Runtime capabilities, metadata, and applied_settings explicitly report False
        fake_torch, _ = _build_fake_torch(
            device_names=("NVIDIA H100 80GB HBM3",), total_memory_gib=80
        )
        fake_diff, _ = _build_fake_modular_diffusers()
        fake_pil = _build_fake_pil()
        eng_mod = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_diffusers", device="cuda:0", enable_prompt_upsampler=False),
            torch_module=fake_torch,
            diffusers_module=fake_diff,
            pil_image_module=fake_pil,
        )
        meta = eng_mod.load()
        self.assertIs(meta.extra["depends_on_texture_prior"], False)
        self.assertIs(eng_mod.capabilities()["depends_on_texture_prior"], False)
        img, mat_l, _, _ = _make_two_object_scene(32)
        out = eng_mod.generate(
            _make_request(request_id="no-tp", image=img, materials=(mat_l,), steps=2),
            cancel_event=threading.Event(),
        )
        self.assertIs(out.applied_settings["depends_on_texture_prior"], False)

    def test_single_pass_native_vs_regional_multidiffusion_on_modular_and_stub_3mat_prop(self) -> None:
        from experiments.compare_flux3_dual_gpu import (
            build_single_material_baseline_fixture,
            build_wood_metal_leather_prop_fixture,
        )

        scene_3 = build_wood_metal_leather_prop_fixture(32)
        scene_1 = build_single_material_baseline_fixture(32)
        self.assertEqual(len(scene_3.materials), 3)
        self.assertEqual(len(scene_1.materials), 1)

        fake_torch, _ = _build_fake_torch(
            device_names=("NVIDIA A100-PCIE-40GB",), total_memory_gib=40
        )
        fake_pil = _build_fake_pil()

        # 1. Mock ModularPipeline: 1 call (single_pass_native) vs 3 calls (regional_multidiffusion)
        #    on 3-material wood_metal_leather_prop (both full canvas and lasso-masked!)
        diff_bbox, log_bbox = _build_fake_modular_diffusers(preserve_white_backdrop_holes=True)
        eng_bbox = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                execution_strategy="single_pass_native",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=diff_bbox,
            pil_image_module=fake_pil,
        )
        eng_bbox.load()

        diff_reg, log_reg = _build_fake_modular_diffusers(preserve_white_backdrop_holes=True)
        eng_reg = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                execution_strategy="regional_multidiffusion",
                enable_prompt_upsampler=False,
            ),
            torch_module=fake_torch,
            diffusers_module=diff_reg,
            pil_image_module=fake_pil,
        )
        eng_reg.load()

        req_full = _make_request(
            request_id="ab-3mat-full",
            image=scene_3.base_image,
            materials=scene_3.materials,
            mode="finish",
            phase=None,
            global_prompt=scene_3.global_prompt,
            steps=2,
        )
        out_bbox = eng_bbox.generate(req_full, cancel_event=threading.Event())
        out_reg = eng_reg.generate(req_full, cancel_event=threading.Event())

        self.assertEqual(len(log_bbox["pipe_calls"]), 1)
        self.assertEqual(out_bbox.applied_settings["model_call_count"], 1)
        self.assertEqual(out_bbox.applied_settings["regional_pass_count"], 1)
        self.assertEqual(out_bbox.applied_settings["execution_strategy"], "single_pass_native")
        self.assertEqual(log_bbox["pipe_calls"][0]["kwargs"]["prompt"].count("tgt_bbox ["), 3)
        self.assertEqual(log_bbox["pipe_calls"][0]["kwargs"]["output"], "images")
        self.assertNotIn("strength", log_bbox["pipe_calls"][0]["kwargs"])

        self.assertEqual(len(log_reg["pipe_calls"]), 3)
        self.assertEqual(out_reg.applied_settings["model_call_count"], 3)
        self.assertEqual(out_reg.applied_settings["regional_pass_count"], 3)
        self.assertEqual(out_reg.applied_settings["execution_strategy"], "regional_multidiffusion")
        for call in log_reg["pipe_calls"]:
            self.assertEqual(call["kwargs"]["output"], "images")
            self.assertNotIn("strength", call["kwargs"])
            self.assertEqual(call["kwargs"]["prompt"].count("tgt_bbox ["), 1)

        # 2. Lasso invariance (0 px outside lasso, 0 px uncommitted base mutation) in BOTH strategies
        base_before = bytes(scene_3.base_image.pixels)
        req_lasso = _make_request(
            request_id="ab-3mat-lasso",
            image=scene_3.base_image,
            materials=scene_3.materials,
            mode="finish",
            phase=None,
            global_prompt=scene_3.global_prompt,
            region_mask_weights=scene_3.lasso_mask_weights,
            steps=2,
        )
        bbox_before = len(log_bbox["pipe_calls"])
        reg_before = len(log_reg["pipe_calls"])
        out_bbox_lasso = eng_bbox.generate(req_lasso, cancel_event=threading.Event())
        out_reg_lasso = eng_reg.generate(req_lasso, cancel_event=threading.Event())

        self.assertEqual(scene_3.base_image.pixels, base_before)
        self.assertEqual(len(log_bbox["pipe_calls"]) - bbox_before, 1)
        self.assertEqual(len(log_reg["pipe_calls"]) - reg_before, 3)
        self.assertEqual(out_bbox_lasso.applied_settings["model_call_count"], 1)
        self.assertEqual(out_reg_lasso.applied_settings["model_call_count"], 3)

        for label, out_obj in (("single_pass_native", out_bbox_lasso), ("regional_multidiffusion", out_reg_lasso)):
            outside_changed = sum(
                1
                for idx, mv in enumerate(scene_3.lasso_mask_weights)
                if mv == 0 and out_obj.image.pixels[idx * 4 : idx * 4 + 4] != base_before[idx * 4 : idx * 4 + 4]
            )
            self.assertEqual(outside_changed, 0, f"{label} mutated pixels outside lasso")
            inside_changed = sum(
                1
                for idx, mv in enumerate(scene_3.lasso_mask_weights)
                if mv > 0 and out_obj.image.pixels[idx * 4 : idx * 4 + 4] != base_before[idx * 4 : idx * 4 + 4]
            )
            self.assertGreater(inside_changed, 0, f"{label} did not modify pixels inside lasso")

        # 3. Lace openwork hole preservation on ModularPipeline under BOTH strategies
        lace_img, mat_lace, hole_indices = _make_lace_scene(32)
        lace_req = _make_request(
            request_id="ab-lace",
            image=lace_img,
            materials=(mat_lace,),
            mode="finish",
            phase=None,
            interior_alpha_mode="lace_mesh",
            steps=2,
        )
        for label, eng_obj in (("single_pass_native", eng_bbox), ("regional_multidiffusion", eng_reg)):
            lace_out = eng_obj.generate(lace_req, cancel_event=threading.Event())
            for h_idx in hole_indices:
                self.assertEqual(
                    lace_out.image.pixels[h_idx * 4 : h_idx * 4 + 4],
                    b"\x00\x00\x00\x00",
                    f"{label} filled lace transparent hole",
                )

        # 4. flux3_stub parity: 1 vs 3 model calls on 3-material scene, 1 vs 1 on 1-material scene, 0 px lasso drift
        stub_bbox = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", execution_strategy="single_pass_native")
        )
        stub_reg = Flux3InferenceEngine(
            Flux3EngineConfig(backend="flux3_stub", execution_strategy="regional_multidiffusion")
        )
        out_s3_bbox = stub_bbox.generate(req_lasso, cancel_event=threading.Event())
        out_s3_reg = stub_reg.generate(req_lasso, cancel_event=threading.Event())
        self.assertEqual(out_s3_bbox.applied_settings["model_call_count"], 1)
        self.assertEqual(out_s3_bbox.applied_settings["regional_pass_count"], 1)
        self.assertEqual(out_s3_reg.applied_settings["model_call_count"], 3)
        self.assertEqual(out_s3_reg.applied_settings["regional_pass_count"], 3)
        for out_obj in (out_s3_bbox, out_s3_reg):
            outside_changed = sum(
                1
                for idx, mv in enumerate(scene_3.lasso_mask_weights)
                if mv == 0 and out_obj.image.pixels[idx * 4 : idx * 4 + 4] != base_before[idx * 4 : idx * 4 + 4]
            )
            self.assertEqual(outside_changed, 0)

        req_1mat = _make_request(
            request_id="ab-1mat",
            image=scene_1.base_image,
            materials=scene_1.materials,
            mode="finish",
            phase=None,
            global_prompt=scene_1.global_prompt,
            steps=2,
        )
        self.assertEqual(stub_bbox.generate(req_1mat, cancel_event=threading.Event()).applied_settings["model_call_count"], 1)
        self.assertEqual(stub_reg.generate(req_1mat, cancel_event=threading.Event()).applied_settings["model_call_count"], 1)


if __name__ == "__main__":
    unittest.main()
