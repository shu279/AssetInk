"""Regression tests for Issue #149 / #66: non-blocking `/health` during IP-Adapter weight load.

Verifies:
1. `ResidentIpAdapterManager` status properties (`load_count`, `unload_count`, `is_loaded`,
   `is_attached`, `supports_resident_swap`, `telemetry_snapshot()`, `stats()`) and
   `IpAdapterEmbedCache` counters (`entry_count`, `total_bytes`, `stats()`) never acquire
   the heavy weight-loading lock and return in < 50 ms even while `ensure_loaded()` holds
   `_lock` for >= 1.5 s.
2. Real HTTP `GET /health` against an ephemeral `server.gpu_server` (`--backend stub`
   with an injected slow IP-Adapter loader holding the load lock for 2.0 s during
   `/generate`) returns HTTP 200 in < 200 ms for every concurrent request with valid JSON
   fields, and reflects `ip_adapter_load_count == 1` once loading completes.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any
import unittest
import urllib.error
import urllib.request

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference.base import InferenceEngineConfig, InferenceOutput
from server.inference.material_reference import (
    IpAdapterEmbedCache,
    ResidentIpAdapterManager,
)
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


class _SlowFakeUnet:
    def __init__(self) -> None:
        self.attn_processors = {"down_0": object()}
        self.encoder_hid_proj = None
        self.config: dict[str, Any] = {}

    def set_attn_processor(self, procs: dict[str, Any]) -> None:
        self.attn_processors = dict(procs)


class _SlowIpAdapterPipeline:
    def __init__(
        self,
        *,
        load_started: threading.Event,
        load_delay_s: float,
    ) -> None:
        self.unet = _SlowFakeUnet()
        self._load_started = load_started
        self._load_delay_s = load_delay_s
        self.scale_calls: list[Any] = []

    def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
        self._load_started.set()
        time.sleep(self._load_delay_s)
        self.unet.set_attn_processor({"down_0": object()})

    def set_ip_adapter_scale(self, scale: Any) -> None:
        self.scale_calls.append(scale)


class _SlowIpAdapterStubEngine(StubInferenceEngine):
    """Stub engine whose first generate() triggers a slow 2.0s ResidentIpAdapterManager load."""

    def __init__(
        self,
        *,
        load_started: threading.Event,
        load_delay_s: float = 2.0,
    ) -> None:
        super().__init__(InferenceEngineConfig(backend="stub", device="cpu"))
        self._ip_adapter_mgr = ResidentIpAdapterManager()
        self._slow_pipe = _SlowIpAdapterPipeline(
            load_started=load_started,
            load_delay_s=load_delay_s,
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
        self._ip_adapter_mgr.ensure_loaded(self._slow_pipe, device="cpu")
        return super().generate(req, cancel_event=cancel_event)


class TestNonBlockingHealth149(unittest.TestCase):
    def test_01_resident_ip_adapter_manager_nonblocking_during_heavy_load(self) -> None:
        load_started = threading.Event()
        pipe = _SlowIpAdapterPipeline(load_started=load_started, load_delay_s=1.5)
        mgr = ResidentIpAdapterManager()

        load_errors: list[BaseException] = []

        def _run_load() -> None:
            try:
                mgr.ensure_loaded(pipe, device="cpu")
            except BaseException as exc:  # pragma: no cover - defensive
                load_errors.append(exc)

        loader = threading.Thread(target=_run_load, daemon=True)
        loader.start()
        self.assertTrue(load_started.wait(timeout=5.0), "ensure_loaded did not enter load_ip_adapter")

        latencies_ms: list[float] = []
        for _ in range(10):
            t0 = time.perf_counter()
            lc = mgr.load_count
            uc = mgr.unload_count
            is_loaded = mgr.is_loaded
            is_attached = mgr.is_attached
            swap_ok = mgr.supports_resident_swap
            tel = mgr.telemetry_snapshot()
            st = mgr.stats()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            self.assertLess(
                elapsed_ms,
                50.0,
                f"ResidentIpAdapterManager status read blocked for {elapsed_ms:.3f} ms (>= 50 ms)",
            )
            self.assertEqual(lc, 0)
            self.assertEqual(uc, 0)
            self.assertFalse(is_loaded)
            self.assertFalse(is_attached)
            self.assertTrue(swap_ok)
            self.assertEqual(tel["ip_adapter_load_count"], 0)
            self.assertEqual(st["load_count"], 0)
            time.sleep(0.05)

        loader.join(timeout=5.0)
        self.assertFalse(loader.is_alive(), "Loader thread did not finish")
        self.assertEqual(load_errors, [])
        self.assertEqual(mgr.load_count, 1)
        self.assertTrue(mgr.is_loaded)
        self.assertTrue(mgr.is_attached)
        print(
            f"[test_01] ResidentIpAdapterManager status max={max(latencies_ms):.3f}ms "
            f"mean={sum(latencies_ms) / len(latencies_ms):.3f}ms (n={len(latencies_ms)})",
            flush=True,
        )

    def test_02_embed_cache_stats_nonblocking_while_cache_lock_held(self) -> None:
        cache = IpAdapterEmbedCache()
        lock_held = threading.Event()
        release = threading.Event()

        def _hold_lock() -> None:
            with cache._lock:
                lock_held.set()
                release.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        self.assertTrue(lock_held.wait(timeout=5.0))
        try:
            t0 = time.perf_counter()
            entries = cache.entry_count
            total_bytes = cache.total_bytes
            stats = cache.stats()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 50.0)
            self.assertEqual(entries, 0)
            self.assertEqual(total_bytes, 0)
            self.assertEqual(stats["entries"], 0)
        finally:
            release.set()
            holder.join(timeout=5.0)

    def test_03_http_health_nonblocking_during_2s_ip_adapter_load(self) -> None:
        load_started = threading.Event()
        engine = _SlowIpAdapterStubEngine(load_started=load_started, load_delay_s=2.0)
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()

        try:
            payload = _load_fixture("request_whole_no_ref.json")
            payload["request_id"] = "issue-149-slow-ip-load"
            gen_result: dict[str, Any] = {}

            def _run_generate() -> None:
                st, body, elapsed_ms = _http_request(
                    base_url, "POST", "/generate", body=payload, timeout=15.0
                )
                gen_result["status"] = st
                gen_result["body"] = body
                gen_result["elapsed_ms"] = elapsed_ms

            gen_thread = threading.Thread(target=_run_generate, daemon=True)
            gen_thread.start()

            self.assertTrue(
                load_started.wait(timeout=5.0),
                "Expected /generate to enter slow load_ip_adapter",
            )

            # Fire 8 concurrent GET /health requests while the 2.0s IP-Adapter load holds _lock.
            health_results: list[tuple[int, Any, float]] = []
            results_lock = threading.Lock()
            barrier = threading.Barrier(8)

            def _poll_health() -> None:
                barrier.wait(timeout=5.0)
                res = _http_request(base_url, "GET", "/health", timeout=5.0)
                with results_lock:
                    health_results.append(res)

            pollers = [threading.Thread(target=_poll_health, daemon=True) for _ in range(8)]
            for p in pollers:
                p.start()
            for p in pollers:
                p.join(timeout=5.0)

            self.assertEqual(len(health_results), 8)
            latencies_ms = [r[2] for r in health_results]
            for st, body, elapsed_ms in health_results:
                self.assertEqual(st, 200, f"Expected HTTP 200 from /health, got {st}: {body}")
                self.assertLess(
                    elapsed_ms,
                    200.0,
                    f"GET /health blocked for {elapsed_ms:.3f} ms (>= 200 ms)",
                )
                self.assertIsInstance(body, dict)
                self.assertIn(body["status"], ("ready", "busy"))
                self.assertTrue(body["model_loaded"])
                self.assertEqual(body["model_load_count"], 1)
                self.assertEqual(body["ip_adapter_load_count"], 0)
                self.assertIn("active_jobs", body)
                self.assertIn("queued_jobs", body)
                self.assertIn("gpu", body)
                self.assertIn("uptime_ms", body)

            gen_thread.join(timeout=10.0)
            self.assertEqual(gen_result.get("status"), 200)

            # Once load finishes, /health reflects the completed IP-Adapter load.
            st_after, body_after, after_ms = _http_request(base_url, "GET", "/health", timeout=5.0)
            self.assertEqual(st_after, 200)
            self.assertLess(after_ms, 200.0)
            self.assertEqual(body_after["status"], "ready")
            self.assertEqual(body_after["ip_adapter_load_count"], 1)
            print(
                f"[test_03] Concurrent GET /health (n=8 during 2.0s load): "
                f"max={max(latencies_ms):.3f}ms mean={sum(latencies_ms) / len(latencies_ms):.3f}ms "
                f"post_load={after_ms:.3f}ms",
                flush=True,
            )
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
