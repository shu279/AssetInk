"""Unit and integration tests for the resident GPU inference server (Issue #9).

Covers:
- Consecutive multi-image requests reusing resident model (`model_load_count == 1`)
  without cross-contaminating `layer_id` / `edit_revision` / `request_id`.
- `/health` state transitions: `starting` -> `ready` -> `busy` -> `ready`, plus `error`.
- Single-GPU FIFO queue serialization, immediate queued job cancellation,
  running step-callback cancellation, and full recovery for subsequent requests.
- Mocked CUDA Diffusers pipeline tests:
  * Strict A100/H100 GPU policy enforcement (rejects L4/T4, accepts A100 & H100).
  * `torch.cuda.Event` GPU timing & `torch.cuda.max_memory_allocated` peak VRAM.
  * Non-multiple-of-8 pad-and-crop + straight-alpha + outside-lasso preservation.
  * `callback_on_step_end` mid-flight cancellation setting `pipe._interrupt = True`.
  * `torch.cuda.OutOfMemoryError` handling (`empty_cache()` + HTTP 503, never 200).
  * Invalid effective step count (`int(steps * strength) < 1`) rejected with 422.
- Issue #2 1024x1024 synthetic baseline sketch end-to-end round-trip.
- Operational log hygiene (no Authorization tokens or raw base64 payloads logged).
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference.base import (
    InferenceEngineConfig,
    InferenceOutput,
    ModelMetadata,
    check_allowed_gpu_name,
    GpuPolicyError,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, parse_generate_response

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"
BASELINE_SKETCH_PATH = (
    REPO_ROOT / "experiments" / "assets" / "baseline_sketch_wooden_handle_metal_ornament.png"
)


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + path
    req_headers = dict(headers or {})
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return (
                resp.status,
                {k.lower(): v for k, v in resp.headers.items()},
                json.loads(raw.decode("utf-8")) if raw else None,
            )
    except urllib.error.HTTPError as err:
        raw = err.read()
        return (
            err.code,
            {k.lower(): v for k, v in err.headers.items()},
            json.loads(raw.decode("utf-8")) if raw else None,
        )


def _build_fake_cuda_stack(
    *,
    gpu_name: str = "NVIDIA A100-SXM4-40GB",
    cuda_available: bool = True,
    total_memory_bytes: int = 40 * 1024 * 1024 * 1024,
    step_delay_s: float = 0.0,
    oom_on_call: int | None = None,
    elapsed_ms: float = 42.5,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build lightweight fake `torch`, `diffusers`, and `PIL.Image` modules for CUDA tests."""
    state: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "load_kwargs": [],
        "pipe_calls": 0,
        "empty_cache_calls": 0,
        "sync_calls": 0,
        "steps_completed_per_call": [],
        "interrupt_seen": False,
    }

    class FakeOutOfMemoryError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: "FakeEvent") -> float:
            assert self.recorded and other.recorded
            return elapsed_ms

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakeInferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeOutOfMemoryError,
        is_available=lambda: cuda_available,
        get_device_name=lambda idx=0: gpu_name,
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=total_memory_bytes),
        synchronize=lambda idx=0: state.__setitem__("sync_calls", state["sync_calls"] + 1),
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 8 * 1024 * 1024 * 1024,
        memory_reserved=lambda idx=0: 10 * 1024 * 1024 * 1024,
        max_memory_allocated=lambda idx=0: 12 * 1024 * 1024 * 1024,
        max_memory_reserved=lambda idx=0: 14 * 1024 * 1024 * 1024,
        empty_cache=lambda: state.__setitem__("empty_cache_calls", state["empty_cache_calls"] + 1),
        Event=FakeEvent,
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        Generator=FakeGenerator,
        inference_mode=FakeInferenceMode,
    )

    class FakePilImage:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePilImage":
            assert mode == "RGB"
            return self

        def tobytes(self) -> bytes:
            return self._data

    fake_pil_image_mod = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePilImage(mode, size, data)
    )

    class FakeScheduler:
        def __init__(self, name: str = "euler") -> None:
            self.config = {"name": name}

        @classmethod
        def from_config(cls, cfg: dict[str, Any], **kwargs: Any) -> "FakeScheduler":
            return cls(name=cfg.get("name", "euler"))

    class FakeSDXLPipeline:
        def __init__(self) -> None:
            self.scheduler = FakeScheduler()
            self._commit_hash = "fake-sdxl-rev-001"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeSDXLPipeline":
            state["from_pretrained_calls"] += 1
            state["load_kwargs"].append({"model_id": model_id, **kwargs})
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "FakeSDXLPipeline":
            self.last_to = (device, dtype)
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePilImage,
            strength: float = 0.5,
            num_inference_steps: int = 4,
            guidance_scale: float = 7.0,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
        ) -> Any:
            state["pipe_calls"] += 1
            call_num = state["pipe_calls"]
            if oom_on_call is not None and call_num == oom_on_call:
                raise FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

            eff_steps = max(1, int(num_inference_steps * strength))
            ran = 0
            for step_idx in range(eff_steps):
                if step_delay_s > 0:
                    time.sleep(step_delay_s)
                ran += 1
                if callback_on_step_end is not None:
                    try:
                        callback_on_step_end(self, step_idx, step_idx, {})
                    except Exception:
                        if self._interrupt:
                            state["interrupt_seen"] = True
                        state["steps_completed_per_call"].append(ran)
                        raise
            state["steps_completed_per_call"].append(ran)

            # Deterministic RGB shift based on seed + call input so output differs from input
            seed_offset = ((generator.seed if generator else 0) + call_num * 7) & 0x3F
            out_bytes = bytes((b ^ (0x10 + (seed_offset & 0x0F))) for b in image.tobytes())
            return types.SimpleNamespace(images=[FakePilImage("RGB", image.size, out_bytes)])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakeSDXLPipeline,
        EulerDiscreteScheduler=FakeScheduler,
        EulerAncestralDiscreteScheduler=FakeScheduler,
        DPMSolverMultistepScheduler=FakeScheduler,
        DDIMScheduler=FakeScheduler,
        LCMScheduler=FakeScheduler,
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil_image_mod, state


class _SlowGateEngine(StubInferenceEngine):
    """Stub engine that blocks inside load() until an external Event is released."""

    def __init__(self, gate: threading.Event, fail_exc: Exception | None = None) -> None:
        super().__init__(InferenceEngineConfig(backend="stub", device="cpu"))
        self._gate = gate
        self._fail_exc = fail_exc

    def load(self) -> ModelMetadata:
        self._gate.wait(timeout=5.0)
        if self._fail_exc is not None:
            raise self._fail_exc
        return super().load()


class TestGpuServerResidentAndQueue(unittest.TestCase):
    def _start_server(
        self,
        engine: Any,
        *,
        load_sync: bool = True,
        log_sink: Any = None,
        quiet: bool = True,
    ) -> tuple[AssetInkGpuServer, GpuServerRuntime, str, threading.Thread]:
        runtime = GpuServerRuntime(engine, log_sink=log_sink, quiet=quiet)
        runtime.start(load_sync=load_sync)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        return srv, runtime, f"http://{host}:{port}", thread

    def _stop_server(self, srv: AssetInkGpuServer, runtime: GpuServerRuntime) -> None:
        srv.shutdown()
        srv.server_close()
        runtime.shutdown()

    def test_01_consecutive_requests_reuse_resident_model_and_preserve_ids(self) -> None:
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        srv, runtime, base_url, _ = self._start_server(engine)
        try:
            st, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertEqual(caps["server_kind"], "gpu")
            self.assertFalse(caps["features"]["mock_fault_injection"])

            # Mock fields are rejected on GPU server
            bad_mock = _load_fixture("request_whole_no_ref.json")
            bad_mock["request_id"] = "gpu-reject-mock"
            bad_mock["mock"] = {"delay_ms": 10}
            st_m, _, b_m = _http_request(base_url, "POST", "/generate", body=bad_mock)
            self.assertEqual(st_m, 422)
            self.assertEqual(b_m["error_code"], "UNSUPPORTED_SETTING")

            # Send 2 consecutive requests with different layer_id and edit_revision
            p1 = _load_fixture("request_whole_no_ref.json")
            p1["request_id"] = "gpu-seq-1"
            p1["layer_id"] = "layer_01"
            p1["edit_revision"] = 1

            p2 = _load_fixture("request_finish_lasso_no_ref.json")
            p2["request_id"] = "gpu-seq-2"
            p2["layer_id"] = "layer_02"
            p2["edit_revision"] = 4

            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p1)
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=p2)
            self.assertEqual(s1, 200)
            self.assertEqual(s2, 200)

            r1 = parse_generate_response(b1)
            r2 = parse_generate_response(b2)
            self.assertEqual((r1.request_id, r1.layer_id, r1.edit_revision), ("gpu-seq-1", "layer_01", 1))
            self.assertEqual((r2.request_id, r2.layer_id, r2.edit_revision), ("gpu-seq-2", "layer_02", 4))
            self.assertEqual(engine.load_count, 1)
            self.assertEqual(r1.applied_settings["model_load_count"], 1)
            self.assertEqual(r2.applied_settings["model_load_count"], 1)
            self.assertTrue(r1.applied_settings["alpha_preserved"])
            self.assertIn("preview_preset", r1.applied_settings)
            self.assertIn("prompt_embed_cache", r1.applied_settings)
            self.assertIn("timings", b1)
            self.assertIn("gpu_ms", b1["timings"])

            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ready")
            self.assertEqual(health["model_load_count"], 1)
            self.assertIn("prompt_embed_cache", health)
            self.assertIsInstance(health["prompt_embed_cache"], dict)
            self.assertIn("enabled", health["prompt_embed_cache"])
            self.assertIn("hits", health["prompt_embed_cache"])
            self.assertIn("misses", health["prompt_embed_cache"])
            self.assertIn("entries", health["prompt_embed_cache"])
            self.assertIn("maxsize", health["prompt_embed_cache"])
        finally:
            self._stop_server(srv, runtime)

    def test_02_health_transitions_starting_to_ready_and_load_error(self) -> None:
        # Part A: starting -> ready
        gate = threading.Event()
        engine = _SlowGateEngine(gate)
        srv, runtime, base_url, _ = self._start_server(engine, load_sync=False)
        try:
            st, _, h = _http_request(base_url, "GET", "/health")
            self.assertEqual(st, 503)
            self.assertEqual(h["status"], "starting")
            self.assertFalse(h["model_loaded"])

            p = _load_fixture("request_whole_no_ref.json")
            p["request_id"] = "gpu-while-starting"
            st_g, _, b_g = _http_request(base_url, "POST", "/generate", body=p)
            self.assertEqual(st_g, 503)
            self.assertEqual(b_g["error_code"], "SERVER_STARTING")

            gate.set()
            self.assertEqual(runtime.wait_until_ready(timeout=5.0), "ready")
            st2, _, h2 = _http_request(base_url, "GET", "/health")
            self.assertEqual(st2, 200)
            self.assertEqual(h2["status"], "ready")
            self.assertTrue(h2["model_loaded"])
        finally:
            gate.set()
            self._stop_server(srv, runtime)

        # Part B: load error -> status == "error"
        err_gate = threading.Event()
        err_gate.set()
        err_engine = _SlowGateEngine(
            err_gate,
            fail_exc=GpuPolicyError("Detected GPU 'Tesla T4' is not permitted"),
        )
        srv2, runtime2, base_url2, _ = self._start_server(err_engine, load_sync=True)
        try:
            st, _, h = _http_request(base_url2, "GET", "/health")
            self.assertEqual(st, 503)
            self.assertEqual(h["status"], "error")
            self.assertFalse(h["model_loaded"])
            self.assertEqual(h["error"]["code"], "GPU_POLICY_ERROR")

            p = _load_fixture("request_whole_no_ref.json")
            p["request_id"] = "gpu-in-error"
            st_g, _, b_g = _http_request(base_url2, "POST", "/generate", body=p)
            self.assertEqual(st_g, 503)
            self.assertEqual(b_g["error_code"], "SERVER_UNAVAILABLE")
        finally:
            self._stop_server(srv2, runtime2)

    def test_03_cancel_queued_and_running_jobs_and_continue_serving(self) -> None:
        # 12 effective steps * 60 ms = ~720 ms running window
        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", stub_step_delay_ms=60)
        )
        srv, runtime, base_url, _ = self._start_server(engine)
        try:
            base = _load_fixture("request_finish_lasso_no_ref.json")
            job_a = copy.deepcopy(base)
            job_a["request_id"] = "gpu-run-a"
            job_a["settings"]["steps"] = 20
            job_a["settings"]["strength"] = 0.65  # 13 effective steps

            job_b = copy.deepcopy(base)
            job_b["request_id"] = "gpu-queue-b"
            job_b["settings"]["steps"] = 4
            job_b["settings"]["strength"] = 0.5

            res_a: dict[str, Any] = {}
            res_b: dict[str, Any] = {}

            ta = threading.Thread(
                target=lambda: res_a.update(
                    zip(("status", "headers", "body"), _http_request(base_url, "POST", "/generate", body=job_a))
                )
            )
            tb = threading.Thread(
                target=lambda: res_b.update(
                    zip(("status", "headers", "body"), _http_request(base_url, "POST", "/generate", body=job_b))
                )
            )
            ta.start()

            # Wait for job A to become active (/health -> busy)
            busy_ok = False
            for _ in range(50):
                st, _, h = _http_request(base_url, "GET", "/health")
                if st == 200 and h["status"] == "busy" and h["active_jobs"] == 1:
                    busy_ok = True
                    break
                time.sleep(0.01)
            self.assertTrue(busy_ok, "Expected /health to report busy during active job")

            # Enqueue job B behind job A
            tb.start()
            queued_ok = False
            for _ in range(50):
                _, _, h = _http_request(base_url, "GET", "/health")
                if h["queued_jobs"] == 1:
                    queued_ok = True
                    break
                time.sleep(0.01)
            self.assertTrue(queued_ok, "Expected job B to wait in FIFO queue")

            # Cancel queued job B -> returns immediately with previous_state=queued
            # First confirm duplicate active request_id returns 409 DUPLICATE_REQUEST_ID
            dup_st, _, dup_body = _http_request(base_url, "POST", "/generate", body=job_a)
            self.assertEqual(dup_st, 409)
            self.assertEqual(dup_body["error_code"], "DUPLICATE_REQUEST_ID")

            cb_st, _, cb_body = _http_request(base_url, "POST", "/jobs/gpu-queue-b/cancel", body={})
            self.assertEqual(cb_st, 200)
            self.assertEqual(cb_body["previous_state"], "queued")
            tb.join(timeout=2.0)
            self.assertEqual(res_b["status"], 409)
            self.assertEqual(res_b["body"]["error_code"], "JOB_CANCELLED")
            self.assertEqual(res_b["body"]["details"]["cancelled_from"], "queued")

            # Idempotent re-cancel on cancelled job returns 200
            cb2_st, _, cb2_body = _http_request(base_url, "POST", "/jobs/gpu-queue-b/cancel", body={})
            self.assertEqual(cb2_st, 200)
            self.assertEqual(cb2_body["previous_state"], "cancelled")

            # Cancel running job A mid-flight
            ca_st, _, ca_body = _http_request(base_url, "POST", "/jobs/gpu-run-a/cancel", body={})
            self.assertEqual(ca_st, 200)
            self.assertEqual(ca_body["previous_state"], "running")
            ta.join(timeout=3.0)
            self.assertEqual(res_a["status"], 409)
            self.assertEqual(res_a["body"]["error_code"], "JOB_CANCELLED")
            self.assertEqual(res_a["body"]["details"]["cancelled_from"], "running")

            # Follow-up job C must succeed immediately and leave server ready
            job_c = _load_fixture("request_whole_no_ref.json")
            job_c["request_id"] = "gpu-recover-c"
            job_c["settings"]["steps"] = 2
            job_c["settings"]["strength"] = 0.5
            sc, _, bc = _http_request(base_url, "POST", "/generate", body=job_c)
            self.assertEqual(sc, 200)
            self.assertEqual(bc["status"], "completed")

            # Cancelling an already-completed job returns 409 JOB_ALREADY_FINISHED
            fin_st, _, fin_body = _http_request(base_url, "POST", "/jobs/gpu-recover-c/cancel", body={})
            self.assertEqual(fin_st, 409)
            self.assertEqual(fin_body["error_code"], "JOB_ALREADY_FINISHED")

            st_h, _, h = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(h["status"], "ready")
            self.assertEqual((h["active_jobs"], h["queued_jobs"]), (0, 0))
        finally:
            self._stop_server(srv, runtime)

    def test_04_baseline_1024x1024_sketch_roundtrip_and_log_hygiene(self) -> None:
        self.assertTrue(BASELINE_SKETCH_PATH.is_file(), f"Missing #2 sketch: {BASELINE_SKETCH_PATH}")
        sketch_b64 = base64.b64encode(BASELINE_SKETCH_PATH.read_bytes()).decode("ascii")
        sketch_img = RgbaImage.from_base64(sketch_b64)
        self.assertEqual((sketch_img.width, sketch_img.height), (1024, 1024))

        logs: list[str] = []
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        srv, runtime, base_url, _ = self._start_server(engine, log_sink=logs.append, quiet=False)
        try:
            payload = {
                "request_id": "gpu-baseline-1024",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": sketch_b64,
                "global_prompt": "secret-prompt-never-logged stylized wood and metal prop",
                "negative_prompt": "blurry, watermark",
                "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
            }
            st, _, body = _http_request(
                base_url,
                "POST",
                "/generate",
                body=payload,
                headers={"Authorization": "Bearer super-secret-token-xyz"},
            )
            self.assertEqual(st, 200)
            resp = parse_generate_response(body)
            self.assertEqual((resp.image.width, resp.image.height), (1024, 1024))
            self.assertEqual(resp.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertGreaterEqual(resp.timings.gpu_ms, 0.0)
            self.assertGreaterEqual(resp.timings.encode_ms, 0.0)

            # Verify logs contain operational event without secrets, prompts, or base64 image
            joined_logs = "\n".join(logs)
            self.assertIn("job_completed", joined_logs)
            self.assertIn("gpu-baseline-1024", joined_logs)
            self.assertNotIn("super-secret-token-xyz", joined_logs)
            self.assertNotIn("secret-prompt-never-logged", joined_logs)
            self.assertNotIn(sketch_b64[:40], joined_logs)
        finally:
            self._stop_server(srv, runtime)


class TestDiffusersEngineWithMockedCuda(unittest.TestCase):
    def test_gpu_policy_allows_only_a100_and_h100(self) -> None:
        self.assertEqual(check_allowed_gpu_name("NVIDIA A100-SXM4-40GB"), "A100")
        self.assertEqual(check_allowed_gpu_name("NVIDIA H100 80GB HBM3"), "H100")
        for forbidden in ("NVIDIA L4", "Tesla T4", "NVIDIA GeForce RTX 4090"):
            with self.assertRaises(GpuPolicyError):
                check_allowed_gpu_name(forbidden)

        torch_l4, diffusers_mod, pil_mod, _ = _build_fake_cuda_stack(gpu_name="NVIDIA L4")
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda"),
            torch_module=torch_l4,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        with self.assertRaises(GpuPolicyError):
            engine.load()

    def test_resident_load_once_cuda_events_vram_pad_crop_and_oom(self) -> None:
        torch_mod, diffusers_mod, pil_mod, state = _build_fake_cuda_stack(
            gpu_name="NVIDIA H100 80GB HBM3",
            oom_on_call=3,
            elapsed_ms=37.25,
        )
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda", scheduler="euler", dtype="bf16"),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            # Verify /health reports real H100 metadata and model_load_count == 1
            st_h, _, h = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(h["status"], "ready")
            self.assertTrue(h["gpu"]["available"])
            self.assertEqual(h["gpu"]["device_name"], "NVIDIA H100 80GB HBM3")
            self.assertEqual(h["model_load_count"], 1)
            self.assertEqual(state["from_pretrained_calls"], 1)
            self.assertFalse(state["load_kwargs"][0]["add_watermarker"])

            # Request 1: non-multiple-of-8 image (70x66) with transparent & semi-transparent alpha
            buf = bytearray(70 * 66 * 4)
            for y in range(10, 50):
                for x in range(10, 60):
                    idx = (y * 70 + x) * 4
                    alpha = 128 if x == 10 else 255
                    buf[idx : idx + 4] = bytes((140, 90, 45, alpha))
            img_70x66 = RgbaImage(width=70, height=66, pixels=bytes(buf))
            req1 = {
                "request_id": "cuda-nonmul8-1",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": img_70x66.to_base64(),
                "global_prompt": "stylized wood",
                "settings": {"steps": 4, "strength": 0.5, "guidance_scale": 1.5, "seed": 11},
            }
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=req1)
            self.assertEqual(s1, 200)
            r1 = parse_generate_response(b1)
            self.assertEqual((r1.image.width, r1.image.height), (70, 66))
            self.assertEqual(r1.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(r1.image.get_pixel(10, 20)[3], 128)
            self.assertAlmostEqual(r1.timings.gpu_ms, 37.25, places=2)
            self.assertEqual(r1.applied_settings["timing_method"], "cuda_event")
            self.assertGreater(r1.applied_settings["peak_vram_allocated_mb"], 0)

            # Request 2: fixture with lasso -> outside lasso untouched, still loaded only once
            req2 = _load_fixture("request_finish_lasso_no_ref.json")
            req2["request_id"] = "cuda-lasso-2"
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=req2)
            self.assertEqual(s2, 200)
            self.assertEqual(state["from_pretrained_calls"], 1)

            # Request 3: triggers mocked CUDA OOM -> HTTP 503 GPU_OUT_OF_MEMORY + empty_cache()
            req3 = _load_fixture("request_whole_no_ref.json")
            req3["request_id"] = "cuda-oom-3"
            s3, _, b3 = _http_request(base_url, "POST", "/generate", body=req3)
            self.assertEqual(s3, 503)
            self.assertEqual(b3["error_code"], "GPU_OUT_OF_MEMORY")
            self.assertTrue(b3["retryable"])
            self.assertGreaterEqual(state["empty_cache_calls"], 1)

            # Request 4: invalid effective steps int(1 * 0.5) == 0 -> HTTP 422, never 200
            req4 = _load_fixture("request_whole_no_ref.json")
            req4["request_id"] = "cuda-zero-eff-4"
            req4["settings"] = {"steps": 1, "strength": 0.5, "guidance_scale": 1.5, "seed": 42}
            s4, _, b4 = _http_request(base_url, "POST", "/generate", body=req4)
            self.assertEqual(s4, 422)
            self.assertEqual(b4["error_code"], "UNSUPPORTED_SETTING")

            # Request 5: after OOM and 422, server stays healthy and succeeds without reload
            req5 = _load_fixture("request_full_with_ref.json")
            req5["request_id"] = "cuda-recover-ref-5"
            s5, _, b5 = _http_request(base_url, "POST", "/generate", body=req5)
            self.assertEqual(s5, 200)
            r5 = parse_generate_response(b5)
            self.assertTrue(r5.applied_settings["reference_image_applied"])
            self.assertEqual(state["from_pretrained_calls"], 1)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_diffusers_step_callback_cancellation(self) -> None:
        torch_mod, diffusers_mod, pil_mod, state = _build_fake_cuda_stack(
            gpu_name="NVIDIA A100-SXM4-40GB",
            step_delay_s=0.05,
        )
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda"),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            payload = _load_fixture("request_finish_lasso_no_ref.json")
            payload["request_id"] = "cuda-cancel-step"
            payload["settings"]["steps"] = 20
            payload["settings"]["strength"] = 0.75  # 15 effective steps * 50ms = 750ms

            box: dict[str, Any] = {}
            t = threading.Thread(
                target=lambda: box.update(
                    zip(("status", "headers", "body"), _http_request(base_url, "POST", "/generate", body=payload))
                )
            )
            t.start()

            # Wait until pipeline starts executing, then cancel mid-denoising
            for _ in range(40):
                if state["pipe_calls"] >= 1:
                    break
                time.sleep(0.01)
            time.sleep(0.07)

            cst, _, cbody = _http_request(base_url, "POST", "/jobs/cuda-cancel-step/cancel", body={})
            self.assertEqual(cst, 200)
            self.assertEqual(cbody["previous_state"], "running")

            t.join(timeout=5.0)
            self.assertEqual(box["status"], 409)
            self.assertEqual(box["body"]["error_code"], "JOB_CANCELLED")
            self.assertTrue(state["interrupt_seen"])
            self.assertLess(state["steps_completed_per_call"][0], 15)

            # Next request succeeds cleanly
            follow = _load_fixture("request_whole_no_ref.json")
            follow["request_id"] = "cuda-after-cancel"
            follow["settings"]["steps"] = 2
            follow["settings"]["strength"] = 0.5
            fs, _, fb = _http_request(base_url, "POST", "/generate", body=follow)
            self.assertEqual(fs, 200)
            self.assertEqual(fb["status"], "completed")
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
