"""Regression tests for Issue #149: `--preload-ip-adapter` modes & comparison benchmark.

Verifies:
1. CLI `--preload-ip-adapter` modes: `off` (default), `background`, `sync`.
2. Default `off` mode performs 0 preload work (`ip_adapter_preload_state == "disabled"`).
3. `background` mode starts serving immediately (`/health` HTTP 200 < 200ms while
   background preload takes 1.0s), transitions `loading -> ready`, and sets
   `ip_adapter_load_count == 1`.
4. `sync` mode completes preload before serving and records `ip_adapter_preload_ms > 0`.
5. Failure in background preload sets `ip_adapter_preload_state == "failed"` cleanly
   without crashing the server.
6. `experiments/benchmark_reference_latency.py --dry-run --compare-preload` emits
   `preload_comparison` in `manifest.json` and `summary.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import unittest
import urllib.error
import urllib.request

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime, build_arg_parser
from server.inference.base import InferenceEngineConfig, InferenceOutput
from server.inference.material_reference import ResidentIpAdapterManager
from server.inference.stub_engine import StubInferenceEngine
from server.protocol import GenerateRequest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> tuple[int, Any, float]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return resp.status, json.loads(raw.decode("utf-8")) if raw else None, elapsed_ms
    except urllib.error.HTTPError as err:
        raw = err.read()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return err.code, json.loads(raw.decode("utf-8")) if raw else None, elapsed_ms


class _FakeUnet:
    def __init__(self) -> None:
        self.attn_processors = {"down_0": object()}
        self.encoder_hid_proj = None
        self.config: dict[str, Any] = {}

    def set_attn_processor(self, procs: dict[str, Any]) -> None:
        self.attn_processors = dict(procs)


class _ConfigurableIpAdapterPipeline:
    def __init__(
        self,
        *,
        load_started: threading.Event | None = None,
        load_delay_s: float = 0.0,
        should_fail: bool = False,
    ) -> None:
        self.unet = _FakeUnet()
        self._load_started = load_started
        self._load_delay_s = load_delay_s
        self._should_fail = should_fail
        self.scale_calls: list[Any] = []

    def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
        if self._load_started is not None:
            self._load_started.set()
        if self._load_delay_s > 0.0:
            time.sleep(self._load_delay_s)
        if self._should_fail:
            raise RuntimeError("simulated IP-Adapter weight download failure")
        self.unet.set_attn_processor({"down_0": object()})

    def set_ip_adapter_scale(self, scale: Any) -> None:
        self.scale_calls.append(scale)


class _PreloadableStubEngine(StubInferenceEngine):
    def __init__(
        self,
        *,
        load_started: threading.Event | None = None,
        load_delay_s: float = 0.0,
        should_fail: bool = False,
    ) -> None:
        super().__init__(InferenceEngineConfig(backend="stub", device="cpu"))
        self._ip_adapter_mgr = ResidentIpAdapterManager()
        self._pipe = _ConfigurableIpAdapterPipeline(
            load_started=load_started,
            load_delay_s=load_delay_s,
            should_fail=should_fail,
        )

    @property
    def ip_adapter_load_count(self) -> int:
        return self._ip_adapter_mgr.load_count

    @property
    def ip_adapter_manager(self) -> ResidentIpAdapterManager:
        return self._ip_adapter_mgr

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput:
        return super().generate(req, cancel_event=cancel_event)


def _start_ephemeral_server(
    engine: StubInferenceEngine,
    *,
    preload_mode: str,
) -> tuple[AssetInkGpuServer, GpuServerRuntime, str]:
    runtime = GpuServerRuntime(
        engine,
        preload_ip_adapter_mode=preload_mode,
        quiet=True,
    )
    runtime.start(load_sync=False)
    srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
    host, port = srv.server_address[:2]
    base_url = f"http://{host}:{port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, runtime, base_url


class TestIpAdapterPreload149(unittest.TestCase):
    def test_01_cli_preload_ip_adapter_modes(self) -> None:
        parser = build_arg_parser()
        self.assertEqual(parser.parse_args([]).preload_ip_adapter, "off")
        self.assertEqual(
            parser.parse_args(["--preload-ip-adapter", "off"]).preload_ip_adapter,
            "off",
        )
        self.assertEqual(
            parser.parse_args(["--preload-ip-adapter", "background"]).preload_ip_adapter,
            "background",
        )
        self.assertEqual(
            parser.parse_args(["--preload-ip-adapter", "sync"]).preload_ip_adapter,
            "sync",
        )
        self.assertEqual(
            parser.parse_args(["--preload-ip-adapter"]).preload_ip_adapter,
            "sync",
        )

    def test_02_off_mode_does_zero_preload_work(self) -> None:
        engine = _PreloadableStubEngine(load_delay_s=1.0)
        srv, runtime, base_url = _start_ephemeral_server(engine, preload_mode="off")
        try:
            self.assertEqual(runtime.wait_until_ready(timeout=5.0), "ready")
            st, body, elapsed_ms = _http_request(base_url, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertLess(elapsed_ms, 200.0)
            self.assertEqual(body["ip_adapter_preload_mode"], "off")
            self.assertEqual(body["ip_adapter_preload_state"], "disabled")
            self.assertEqual(body["ip_adapter_preload_ms"], 0.0)
            self.assertEqual(body["ip_adapter_load_count"], 0)
            self.assertFalse(engine.ip_adapter_manager.is_loaded)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_03_background_mode_serves_immediately_and_transitions_loading_to_ready(self) -> None:
        load_started = threading.Event()
        engine = _PreloadableStubEngine(load_started=load_started, load_delay_s=1.0)
        srv, runtime, base_url = _start_ephemeral_server(engine, preload_mode="background")
        try:
            # Base model becomes ready immediately without waiting 1.0s for IP-Adapter preload.
            t0 = time.perf_counter()
            self.assertEqual(runtime.wait_until_ready(timeout=5.0), "ready")
            ready_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(ready_ms, 500.0)

            self.assertTrue(
                load_started.wait(timeout=5.0),
                "Background preload thread did not enter load_ip_adapter",
            )

            # While 1.0s background preload is holding the lock, /health responds < 200ms.
            st_mid, body_mid, elapsed_mid = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_mid, 200)
            self.assertLess(elapsed_mid, 200.0)
            self.assertTrue(body_mid["model_loaded"])
            self.assertEqual(body_mid["ip_adapter_preload_mode"], "background")
            self.assertEqual(body_mid["ip_adapter_preload_state"], "loading")
            self.assertEqual(body_mid["ip_adapter_load_count"], 0)

            # Wait for background preload to finish -> state=ready, load_count=1.
            self.assertEqual(
                runtime.wait_until_ip_adapter_preload_done(timeout=5.0),
                "ready",
            )
            st_done, body_done, elapsed_done = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_done, 200)
            self.assertLess(elapsed_done, 200.0)
            self.assertEqual(body_done["ip_adapter_preload_mode"], "background")
            self.assertEqual(body_done["ip_adapter_preload_state"], "ready")
            self.assertGreater(body_done["ip_adapter_preload_ms"], 500.0)
            self.assertEqual(body_done["ip_adapter_load_count"], 1)
            self.assertTrue(engine.ip_adapter_manager.is_loaded)
            self.assertIn("prompt_embed_cache", body_done)
            self.assertIsInstance(body_done["prompt_embed_cache"], dict)
            self.assertIn("enabled", body_done["prompt_embed_cache"])
            self.assertFalse(engine.ip_adapter_manager.is_attached)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_04_sync_mode_completes_preload_before_serving_and_records_ms(self) -> None:
        engine = _PreloadableStubEngine(load_delay_s=0.15)
        srv, runtime, base_url = _start_ephemeral_server(engine, preload_mode="sync")
        try:
            self.assertEqual(runtime.wait_until_ready(timeout=5.0), "ready")
            st, body, elapsed_ms = _http_request(base_url, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertLess(elapsed_ms, 200.0)
            self.assertEqual(body["ip_adapter_preload_mode"], "sync")
            self.assertEqual(body["ip_adapter_preload_state"], "ready")
            self.assertGreater(body["ip_adapter_preload_ms"], 50.0)
            self.assertEqual(body["ip_adapter_load_count"], 1)
            self.assertTrue(engine.ip_adapter_manager.is_loaded)
            self.assertFalse(engine.ip_adapter_manager.is_attached)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_05_background_preload_failure_sets_failed_without_crashing_server(self) -> None:
        engine = _PreloadableStubEngine(load_delay_s=0.05, should_fail=True)
        srv, runtime, base_url = _start_ephemeral_server(engine, preload_mode="background")
        try:
            self.assertEqual(runtime.wait_until_ready(timeout=5.0), "ready")
            self.assertEqual(
                runtime.wait_until_ip_adapter_preload_done(timeout=5.0),
                "failed",
            )
            st, body, elapsed_ms = _http_request(base_url, "GET", "/health")
            self.assertEqual(st, 200)
            self.assertLess(elapsed_ms, 200.0)
            self.assertEqual(body["status"], "ready")
            self.assertTrue(body["model_loaded"])
            self.assertEqual(body["ip_adapter_preload_mode"], "background")
            self.assertEqual(body["ip_adapter_preload_state"], "failed")
            self.assertGreater(body["ip_adapter_preload_ms"], 0.0)
            self.assertEqual(body["ip_adapter_load_count"], 0)

            # Server remains healthy and serves /generate requests normally.
            payload = _load_fixture("request_whole_no_ref.json")
            payload["request_id"] = "issue-149-bg-fail-still-serves"
            st_gen, body_gen, _ = _http_request(base_url, "POST", "/generate", body=payload)
            self.assertEqual(st_gen, 200)
            self.assertEqual(body_gen["request_id"], payload["request_id"])
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_06_benchmark_compare_preload_dry_run_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "bench-preload-149"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "experiments" / "benchmark_reference_latency.py"),
                    "--dry-run",
                    "--compare-preload",
                    "--repeats",
                    "2",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"benchmark_reference_latency.py --dry-run --compare-preload failed:\n"
                f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}",
            )
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["real_gpu_verified"])
            self.assertIn("preload_comparison", manifest)
            modes = manifest["preload_comparison"]["modes"]
            self.assertEqual(set(modes.keys()), {"off", "background", "sync"})
            for mname in ("off", "background", "sync"):
                self.assertGreaterEqual(float(modes[mname]["startup_ms"]), 0.0)
                self.assertGreaterEqual(float(modes[mname]["repeat_median_ms"]), 0.0)
            self.assertIn("first_ref_ms", modes["off"])
            self.assertIn("first_ref_after_warmup_ms", modes["background"])
            self.assertIn("first_ref_ms", modes["sync"])
            self.assertEqual(modes["off"]["ip_adapter_preload_state"], "disabled")

            summary_md = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("IP-Adapter Preload Mode Comparison", summary_md)


if __name__ == "__main__":
    unittest.main()
