"""Live-HTTP API integration tests for Issue #158 (POST /suggest-prompts + GpuShareArbitrator)
and Issue #159 (--backend flux3 + --dual-gpu DualGpuInferenceScheduler).

All tests run cleanly with Python 3.12 stdlib only (zero GPU hardware, zero external APIs,
zero orphan threads/processes).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any

from server import API_VERSION
from server.gpu_server import (
    AssetInkGpuServer,
    GpuServerRuntime,
    build_arg_parser,
    create_dual_gpu_engines_from_config,
    create_engine_from_config,
    create_prompt_suggester_from_config,
    parse_dual_gpu_devices,
)
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    EngineRuntimeError,
    InferenceEngineConfig,
    InferenceOutput,
)
from server.inference.dual_gpu_scheduler import (
    DualGpuInferenceScheduler,
    DualGpuSchedulerConfig,
)
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    Flux3EngineConfig,
    Flux3InferenceEngine,
)
from server.inference.prompt_suggester import (
    DEFAULT_LLM_MODEL_ID,
    HeuristicLocalPromptSuggester,
    LocalTransformersPromptSuggester,
    LocalTransformersSuggesterConfig,
    PromptSuggestionRequest,
    evaluate_suggestion_quality,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    ApiError,
    default_mock_capabilities,
    parse_generate_response,
    parse_suggest_prompts_request,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + path
    req_headers = dict(headers or {})
    data: bytes | None = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        data = body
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


def _start_live_server(
    runtime: GpuServerRuntime,
    *,
    load_sync: bool = True,
) -> tuple[AssetInkGpuServer, str, threading.Thread]:
    runtime.start(load_sync=load_sync)
    srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
    host, port = srv.server_address[:2]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://{host}:{port}", thread


def _stop_live_server(
    srv: AssetInkGpuServer,
    runtime: GpuServerRuntime,
    thread: threading.Thread,
) -> None:
    srv.shutdown()
    srv.server_close()
    runtime.shutdown()
    thread.join(timeout=5.0)


def _make_two_object_image_and_masks(width: int = 64, height: int = 64) -> tuple[RgbaImage, bytes, bytes]:
    """Create a 64x64 RGBA image with two disjoint non-overlapping painted objects."""
    px = bytearray(width * height * 4)
    mask_a = bytearray(width * height)
    mask_b = bytearray(width * height)
    for y in range(12, 52):
        for x in range(8, 28):
            idx = y * width + x
            o4 = idx * 4
            px[o4 : o4 + 4] = bytes((150, 95, 45, 255))
            mask_a[idx] = 255
        for x in range(36, 56):
            idx = y * width + x
            o4 = idx * 4
            px[o4 : o4 + 4] = bytes((180, 192, 205, 255))
            mask_b[idx] = 255
    return RgbaImage(width=width, height=height, pixels=bytes(px)), bytes(mask_a), bytes(mask_b)


class _GateTrackingEngine(StubInferenceEngine):
    """Stub engine with optional finish gate & execution order log for arbitrator tests."""

    def __init__(
        self,
        *,
        finish_started: threading.Event | None = None,
        finish_release: threading.Event | None = None,
        order_log: list[str] | None = None,
        step_delay_ms: int = 0,
    ) -> None:
        super().__init__(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                stub_step_delay_ms=step_delay_ms,
            )
        )
        self._finish_started = finish_started
        self._finish_release = finish_release
        self._order_log = order_log if order_log is not None else []
        self._order_lock = threading.Lock()

    def generate(self, req: Any, *, cancel_event: threading.Event) -> InferenceOutput:
        with self._order_lock:
            self._order_log.append(f"start:{req.mode}:{req.request_id}")
        if req.mode == "finish" and self._finish_started is not None:
            self._finish_started.set()
            if self._finish_release is not None:
                self._finish_release.wait(timeout=5.0)
        out = super().generate(req, cancel_event=cancel_event)
        with self._order_lock:
            self._order_log.append(f"end:{req.mode}:{req.request_id}")
        return out


class _OrderRecordingSuggester(HeuristicLocalPromptSuggester):
    """Wraps HeuristicLocalPromptSuggester to record execution order inside GpuShareArbitrator."""

    def __init__(self, order_log: list[str]) -> None:
        super().__init__()
        self._order_log = order_log
        self._lock = threading.Lock()

    def suggest(self, request: PromptSuggestionRequest) -> Any:
        with self._lock:
            self._order_log.append(f"start:suggest:{request.request_id}")
        res = super().suggest(request)
        with self._lock:
            self._order_log.append(f"end:suggest:{request.request_id}")
        return res


class _CrashingOnCallEngine(StubInferenceEngine):
    """Stub engine that raises an error on its first inference call to trigger failover."""

    def __init__(self, *, fail_calls: int = 1) -> None:
        super().__init__(InferenceEngineConfig(backend="stub", device="cpu"))
        self._remaining_failures = fail_calls

    def generate(self, req: Any, *, cancel_event: threading.Event) -> InferenceOutput:
        if self._remaining_failures > 0:
            self._remaining_failures -= 1
            raise EngineRuntimeError("Simulated GPU 1 runtime crash")
        return super().generate(req, cancel_event=cancel_event)


class _BarrierStubEngine(StubInferenceEngine):
    """Stub engine that synchronizes on a barrier so two GPUs prove true parallel overlap."""

    def __init__(self, barrier: threading.Barrier, *, enable_stream_preview: bool = False) -> None:
        super().__init__(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                stub_step_delay_ms=10,
                enable_stream_preview=enable_stream_preview,
            )
        )
        self._barrier = barrier

    def generate(self, req: Any, *, cancel_event: threading.Event) -> InferenceOutput:
        # Both gpu0 and gpu1 must enter generate() concurrently for the barrier to release!
        self._barrier.wait(timeout=5.0)
        return super().generate(req, cancel_event=cancel_event)


class TestCliFlagsAndFactories(unittest.TestCase):
    def test_cli_flag_defaults_and_opt_in_values(self) -> None:
        parser = build_arg_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.backend, "diffusers")
        self.assertEqual(defaults.model_id, DEFAULT_SDXL_MODEL_ID)
        self.assertFalse(defaults.enable_prompt_suggestions)
        self.assertEqual(defaults.prompt_suggester_backend, "heuristic")
        self.assertEqual(defaults.prompt_suggester_model, DEFAULT_LLM_MODEL_ID)
        self.assertEqual(defaults.prompt_suggester_quantization, "none")
        self.assertFalse(defaults.dual_gpu)
        self.assertEqual(defaults.dual_gpu_devices, "cuda:0,cuda:1")
        self.assertFalse(defaults.dual_gpu_object_sharding)

        opted = parser.parse_args(
            [
                "--backend",
                "flux3",
                "--enable-prompt-suggestions",
                "--prompt-suggester-backend",
                "local_llm",
                "--prompt-suggester-model",
                "Qwen/Qwen2.5-3B-Instruct",
                "--prompt-suggester-quantization",
                "4bit",
                "--dual-gpu",
                "--dual-gpu-devices",
                "cuda:0,cuda:1",
                "--dual-gpu-object-sharding",
            ]
        )
        self.assertEqual(opted.backend, "flux3")
        self.assertTrue(opted.enable_prompt_suggestions)
        self.assertEqual(opted.prompt_suggester_backend, "local_llm")
        self.assertEqual(opted.prompt_suggester_model, "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(opted.prompt_suggester_quantization, "4bit")
        self.assertTrue(opted.dual_gpu)
        self.assertEqual(opted.dual_gpu_devices, "cuda:0,cuda:1")
        self.assertTrue(opted.dual_gpu_object_sharding)

    def test_parse_dual_gpu_devices_validation(self) -> None:
        self.assertEqual(parse_dual_gpu_devices("cuda:0,cuda:1", backend="flux3"), ("cuda:0", "cuda:1"))
        self.assertEqual(parse_dual_gpu_devices(" cpu , cpu ", backend="stub"), ("cpu", "cpu"))
        with self.assertRaises(ValueError):
            parse_dual_gpu_devices("cuda:0", backend="diffusers")
        with self.assertRaises(ValueError):
            parse_dual_gpu_devices("cuda:0,cuda:0", backend="diffusers")
        with self.assertRaises(ValueError):
            parse_dual_gpu_devices("cuda:0,cuda:0", backend="flux3")

    def test_dual_gpu_diffusers_factory_does_not_fail_device_check(self) -> None:
        cfg = InferenceEngineConfig(backend="diffusers", device="cuda")
        eng0, eng1 = create_dual_gpu_engines_from_config(cfg, devices=("cuda:0", "cuda:1"))
        self.assertEqual(getattr(eng0, "cuda_device"), "cuda:0")
        self.assertEqual(getattr(eng1, "cuda_device"), "cuda:1")
        self.assertEqual(getattr(eng0, "gpu_slot_id"), "gpu0")
        self.assertEqual(getattr(eng1, "gpu_slot_id"), "gpu1")

    def test_prompt_suggester_factory_heuristic_and_local_llm(self) -> None:
        h = create_prompt_suggester_from_config(backend="heuristic")
        self.assertIsInstance(h, HeuristicLocalPromptSuggester)

        llm = create_prompt_suggester_from_config(
            backend="local_llm",
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            quantization="4bit",
            device="cpu",
        )
        self.assertIsInstance(llm, LocalTransformersPromptSuggester)
        self.assertEqual(llm.model_id, "Qwen/Qwen2.5-1.5B-Instruct")
        self.assertEqual(llm.config.quantization, "4bit")


class TestIssue158PromptSuggestionsApi(unittest.TestCase):
    def test_default_off_capabilities_and_422_unsupported_feature(self) -> None:
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(engine, quiet=True)
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            st_caps, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_caps, 200)
            self.assertFalse(caps["features"]["prompt_suggestions"])
            self.assertFalse(caps["features"]["flux3"])
            self.assertFalse(caps["features"]["dual_gpu"])
            self.assertNotIn("prompt_suggestions", caps)

            # Valid JSON payload while disabled -> HTTP 422 UNSUPPORTED_FEATURE
            st, _, body = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body={
                    "request_id": "sug-off-001",
                    "field_kind": "material",
                    "material_name": "薬瓶",
                    "current_text": "",
                    "user_language": "ja",
                },
            )
            self.assertEqual(st, 422)
            self.assertEqual(body["api_version"], API_VERSION)
            self.assertEqual(body["error_code"], "UNSUPPORTED_FEATURE")
            self.assertFalse(body["retryable"])
            self.assertEqual(body["request_id"], "sug-off-001")
            self.assertEqual(body["details"]["feature"], "prompt_suggestions")

            # Empty body while disabled -> also HTTP 422 UNSUPPORTED_FEATURE
            st_empty, _, body_empty = _http_request(base_url, "POST", "/suggest-prompts", body=b"")
            self.assertEqual(st_empty, 422)
            self.assertEqual(body_empty["error_code"], "UNSUPPORTED_FEATURE")

            # Protocol helper also enforces 422 UNSUPPORTED_FEATURE
            with self.assertRaises(ApiError) as ctx:
                parse_suggest_prompts_request({"field_kind": "global"}, default_mock_capabilities())
            self.assertEqual(ctx.exception.http_status, 422)
            self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_FEATURE")
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_enabled_jp_en_material_and_global_suggestions_validation_and_log_hygiene(self) -> None:
        logs: list[str] = []
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(
            engine,
            enable_prompt_suggestions=True,
            prompt_suggester_backend="heuristic",
            log_sink=logs.append,
            quiet=False,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            # Capabilities & health advertise prompt_suggestions cleanly
            st_caps, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_caps, 200)
            self.assertTrue(caps["features"]["prompt_suggestions"])
            self.assertTrue(caps["prompt_suggestions"]["supported"])
            self.assertEqual(caps["prompt_suggestions"]["endpoint"], "/suggest-prompts")
            self.assertEqual(caps["prompt_suggestions"]["field_kinds"], ["material", "global"])
            self.assertTrue(caps["prompt_suggestions"]["local_only"])

            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertTrue(health["prompt_suggestions"]["enabled"])
            self.assertTrue(health["prompt_suggestions"]["loaded"])

            # CORS preflight allows X-Request-Id used by PromptSuggestionController
            st_opt, opt_headers, _ = _http_request(
                base_url,
                "OPTIONS",
                "/suggest-prompts",
                headers={
                    "Origin": "http://127.0.0.1:4173",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type, X-AssetInk-Client, X-Request-Id",
                },
            )
            self.assertEqual(st_opt, 204)
            self.assertIn("X-Request-Id", opt_headers.get("access-control-allow-headers", ""))

            # 1) Material JP ("薬瓶") empty -> 3 distinct JP suggestions (exact PromptSuggestionController shape!)
            req_jp_mat = {
                "request_id": "suggest-jp-mat-1",
                "field_kind": "material",
                "current_text": "",
                "material_name": "薬瓶",
                "global_style": "ダークファンタジーの厚塗り",
                "previous_suggestions": [],
                "user_language": "ja",
                "detected_language": "ja",
            }
            st, _, body = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body=req_jp_mat,
                headers={"X-Request-Id": "suggest-jp-mat-1"},
            )
            self.assertEqual(st, 200, body)
            self.assertEqual(body["api_version"], API_VERSION)
            self.assertEqual(body["request_id"], "suggest-jp-mat-1")
            self.assertEqual(len(body["suggestions"]), 3)
            self.assertEqual(len(set(body["suggestions"])), 3)
            self.assertEqual(body["language"], "ja")
            self.assertEqual(body["backend"], "heuristic")
            self.assertTrue(isinstance(body["model_id"], str) and body["model_id"])
            self.assertGreaterEqual(body["latency_ms"], 0.0)
            q1 = evaluate_suggestion_quality(
                PromptSuggestionRequest.from_dict(req_jp_mat),
                body["suggestions"],
            )
            self.assertTrue(q1["passed"], q1)

            # 2) Material JP deepening ("薬瓶", current_text="すりガラス") -> respects frosted constraint & avoids previous
            first_chips = body["suggestions"]
            req_jp_deep = {
                "request_id": "suggest-jp-mat-2",
                "field_kind": "material",
                "current_text": "すりガラス、SECRET_PROMPT_LEAK_CHECK",
                "material_name": "薬瓶",
                "global_style": "柔らかい水彩画",
                "previous_suggestions": first_chips,
                "user_language": "ja",
            }
            st2, _, body2 = _http_request(base_url, "POST", "/suggest-prompts", body=req_jp_deep)
            self.assertEqual(st2, 200, body2)
            self.assertEqual(body2["language"], "ja")
            self.assertEqual(len(body2["suggestions"]), 3)
            for phrase in body2["suggestions"]:
                self.assertNotIn(phrase, first_chips)
            q2 = evaluate_suggestion_quality(
                PromptSuggestionRequest.from_dict(req_jp_deep),
                body2["suggestions"],
            )
            self.assertTrue(q2["passed"], q2)
            self.assertEqual(q2["contradiction_count"], 0)

            # 3) Material EN ("potion bottle") -> 3 distinct EN suggestions
            req_en_mat = {
                "request_id": "suggest-en-mat-1",
                "field_kind": "material",
                "current_text": "frosted glass",
                "material_name": "potion bottle",
                "global_style": "painterly fantasy",
                "previous_suggestions": [],
                "user_language": "en",
            }
            st_en, _, body_en = _http_request(base_url, "POST", "/suggest-prompts", body=req_en_mat)
            self.assertEqual(st_en, 200, body_en)
            self.assertEqual(body_en["language"], "en")
            self.assertEqual(len(body_en["suggestions"]), 3)
            q_en = evaluate_suggestion_quality(
                PromptSuggestionRequest.from_dict(req_en_mat),
                body_en["suggestions"],
            )
            self.assertTrue(q_en["passed"], q_en)

            # 4) Global empty (JP & EN) -> 3 distinct styles with ZERO concrete object leaks
            for lang, rid in (("ja", "suggest-glob-empty-ja"), ("en", "suggest-glob-empty-en")):
                req_g_empty = {
                    "request_id": rid,
                    "field_kind": "global",
                    "current_text": "",
                    "material_name": "",
                    "global_style": "",
                    "previous_suggestions": [],
                    "user_language": lang,
                }
                stg, _, bodyg = _http_request(base_url, "POST", "/suggest-prompts", body=req_g_empty)
                self.assertEqual(stg, 200, bodyg)
                self.assertEqual(bodyg["language"], lang)
                self.assertEqual(len(bodyg["suggestions"]), 3)
                qg = evaluate_suggestion_quality(
                    PromptSuggestionRequest.from_dict(req_g_empty),
                    bodyg["suggestions"],
                )
                self.assertTrue(qg["passed"], qg)
                self.assertFalse(qg["empty_global_object_leak"])

            # 5) Global deepening ("水彩画") -> lighting/color/brushwork follow-ups, 0 contradictions
            req_g_deep = {
                "request_id": "suggest-glob-deep-ja",
                "field_kind": "global",
                "current_text": "柔らかな水彩画",
                "previous_suggestions": [],
                "user_language": "ja",
            }
            stgd, _, bodygd = _http_request(base_url, "POST", "/suggest-prompts", body=req_g_deep)
            self.assertEqual(stgd, 200, bodygd)
            self.assertEqual(bodygd["language"], "ja")
            qgd = evaluate_suggestion_quality(
                PromptSuggestionRequest.from_dict(req_g_deep),
                bodygd["suggestions"],
            )
            self.assertTrue(qgd["passed"], qgd)
            self.assertEqual(qgd["contradiction_count"], 0)

            # 6) Validation errors (missing field_kind, negative field_kind, unknown field, bad prev type)
            st_m, _, bm = _http_request(base_url, "POST", "/suggest-prompts", body={"current_text": "test"})
            self.assertEqual(st_m, 400)
            self.assertEqual(bm["error_code"], "MISSING_FIELD")

            st_neg, _, bneg = _http_request(
                base_url, "POST", "/suggest-prompts", body={"field_kind": "negative"}
            )
            self.assertEqual(st_neg, 422)
            self.assertEqual(bneg["error_code"], "UNSUPPORTED_SETTING")

            st_unk, _, bunk = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body={"field_kind": "global", "external_api_key": "nope"},
            )
            self.assertEqual(st_unk, 422)
            self.assertEqual(bunk["error_code"], "UNSUPPORTED_SETTING")

            st_prev, _, bprev = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body={"field_kind": "global", "previous_suggestions": "not-a-list"},
            )
            self.assertEqual(st_prev, 400)
            self.assertEqual(bprev["error_code"], "INVALID_FIELD_TYPE")

            # 7) Operational log hygiene: prompt text & suggestion strings must NEVER leak into logs
            joined_logs = "\n".join(logs)
            self.assertIn("prompt_suggestions_completed", joined_logs)
            self.assertNotIn("SECRET_PROMPT_LEAK_CHECK", joined_logs)
            self.assertNotIn("薬瓶", joined_logs)
            for s in first_chips:
                self.assertNotIn(s, joined_logs)
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_gpu_share_arbitrator_prioritizes_suggestions_and_never_cancels_manual_finish(self) -> None:
        order_log: list[str] = []
        finish_started = threading.Event()
        finish_release = threading.Event()
        engine = _GateTrackingEngine(
            finish_started=finish_started,
            finish_release=finish_release,
            order_log=order_log,
        )
        suggester = _OrderRecordingSuggester(order_log)
        runtime = GpuServerRuntime(
            engine,
            enable_prompt_suggestions=True,
            prompt_suggester=suggester,
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            finish_payload = _load_fixture("request_whole_no_ref.json")
            finish_payload["request_id"] = "arb-finish-1"
            finish_payload["mode"] = "finish"
            finish_payload["settings"]["steps"] = 4

            preview_payload = _load_fixture("request_whole_no_ref.json")
            preview_payload["request_id"] = "arb-preview-1"
            preview_payload["layer_id"] = "layer_01"
            preview_payload["mode"] = "preview"
            preview_payload["settings"]["steps"] = 2

            results: dict[str, tuple[int, Any]] = {}

            def _call(key: str, path: str, payload: dict[str, Any]) -> None:
                st, _, body = _http_request(base_url, "POST", path, body=payload)
                results[key] = (st, body)

            t_finish = threading.Thread(target=_call, args=("finish", "/generate", finish_payload))
            t_finish.start()
            self.assertTrue(finish_started.wait(timeout=5.0), "Manual finish did not start")

            # While manual finish is running: queue auto_preview FIRST, then two prompt suggestions
            t_preview = threading.Thread(target=_call, args=("preview", "/generate", preview_payload))
            t_preview.start()
            time.sleep(0.05)

            t_sug_old = threading.Thread(
                target=_call,
                args=(
                    "sug_old",
                    "/suggest-prompts",
                    {
                        "request_id": "arb-sug-1",
                        "field_kind": "material",
                        "material_name": "薬瓶",
                        "current_text": "",
                        "user_language": "ja",
                    },
                ),
            )
            t_sug_old.start()
            time.sleep(0.05)

            t_sug_new = threading.Thread(
                target=_call,
                args=(
                    "sug_new",
                    "/suggest-prompts",
                    {
                        "request_id": "arb-sug-2",
                        "field_kind": "material",
                        "material_name": "薬瓶",
                        "current_text": "厚手のガラス",
                        "user_language": "ja",
                    },
                ),
            )
            t_sug_new.start()
            time.sleep(0.05)

            # Release the in-flight manual finish
            finish_release.set()

            for t in (t_finish, t_preview, t_sug_old, t_sug_new):
                t.join(timeout=10.0)

            # 1) Manual finish completed uninterrupted (NEVER cancelled!)
            self.assertEqual(results["finish"][0], 200, results["finish"][1])
            self.assertEqual(results["finish"][1]["status"], "completed")

            # 2) Older queued suggestion was superseded cleanly; latest suggestion succeeded 200
            self.assertEqual(results["sug_old"][0], 409, results["sug_old"][1])
            self.assertEqual(results["sug_old"][1]["error_code"], "REQUEST_SUPERSEDED")
            self.assertEqual(results["sug_new"][0], 200, results["sug_new"][1])
            self.assertEqual(len(results["sug_new"][1]["suggestions"]), 3)

            # 3) Queued auto_preview still ran and succeeded 200 AFTER the latest suggestion
            self.assertEqual(results["preview"][0], 200, results["preview"][1])

            # 4) Verify strict execution order: finish -> latest suggestion -> auto_preview
            self.assertLess(
                order_log.index("end:finish:arb-finish-1"),
                order_log.index("start:suggest:arb-sug-2"),
                order_log,
            )
            self.assertLess(
                order_log.index("end:suggest:arb-sug-2"),
                order_log.index("start:preview:arb-preview-1"),
                order_log,
            )
            self.assertNotIn("start:suggest:arb-sug-1", order_log)

            # 5) Verify arbitrator safety stats (0 manual finish cancellations!)
            assert runtime.arbitrator is not None
            stats = runtime.arbitrator.get_stats()
            self.assertEqual(stats["manual_finish_cancelled"], 0)
            self.assertEqual(stats["manual_finish_completed"], 1)
            self.assertEqual(stats["prompt_suggestion_superseded"], 1)
            self.assertEqual(stats["prompt_suggestion_completed"], 1)
        finally:
            finish_release.set()
            _stop_live_server(srv, runtime, thread)

    def test_local_llm_injected_mock_backend_over_http(self) -> None:
        class _FakeModel:
            def generate_text(self, prompt_text: str, *, max_new_tokens: int = 96) -> str:
                _ = prompt_text, max_new_tokens
                return '["コルクの栓", "厚手のガラス", "手書きのラベル"]'

        suggester = LocalTransformersPromptSuggester(
            config=LocalTransformersSuggesterConfig(
                model_id="Qwen/Qwen2.5-1.5B-Instruct",
                device="cpu",
                dtype="fp32",
                quantization="none",
            ),
            model=_FakeModel(),
            tokenizer=object(),
        )
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(
            engine,
            enable_prompt_suggestions=True,
            prompt_suggester=suggester,
            prompt_suggester_backend="local_llm",
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            self.assertEqual(suggester.load_count, 1)
            st, _, body = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body={
                    "request_id": "llm-mock-1",
                    "field_kind": "material",
                    "material_name": "薬瓶",
                    "current_text": "",
                    "user_language": "ja",
                },
            )
            self.assertEqual(st, 200, body)
            self.assertEqual(body["backend"], "transformers")
            self.assertEqual(body["model_id"], "Qwen/Qwen2.5-1.5B-Instruct")
            self.assertEqual(body["suggestions"], ["コルクの栓", "厚手のガラス", "手書きのラベル"])
            self.assertEqual(suggester.load_count, 1)
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_arbitrator_mode_cancel_queued_and_running_and_starting_503(self) -> None:
        # 1) Starting 503 on POST /suggest-prompts while async model load is blocked
        load_gate = threading.Event()

        class _SlowLoadEngine(StubInferenceEngine):
            def load(self) -> Any:
                load_gate.wait(timeout=5.0)
                return super().load()

        slow_rt = GpuServerRuntime(
            _SlowLoadEngine(InferenceEngineConfig(backend="stub", device="cpu")),
            enable_prompt_suggestions=True,
            quiet=True,
        )
        srv_s, url_s, th_s = _start_live_server(slow_rt, load_sync=False)
        try:
            st_503, _, body_503 = _http_request(
                url_s,
                "POST",
                "/suggest-prompts",
                body={"request_id": "sug-starting", "field_kind": "global"},
            )
            self.assertEqual(st_503, 503, body_503)
            self.assertEqual(body_503["error_code"], "SERVER_STARTING")
            self.assertTrue(body_503["retryable"])
            load_gate.set()
            self.assertEqual(slow_rt.wait_until_ready(timeout=5.0), "ready")
            st_ok, _, body_ok = _http_request(
                url_s,
                "POST",
                "/suggest-prompts",
                body={"request_id": "sug-ready", "field_kind": "global", "user_language": "en"},
            )
            self.assertEqual(st_ok, 200, body_ok)
            self.assertEqual(len(body_ok["suggestions"]), 3)
        finally:
            load_gate.set()
            _stop_live_server(srv_s, slow_rt, th_s)

        # 2) Cancel both a queued preview and a running finish in arbitrator mode
        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", stub_step_delay_ms=60)
        )
        runtime = GpuServerRuntime(engine, enable_prompt_suggestions=True, quiet=True)
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            fin_payload = _load_fixture("request_whole_no_ref.json")
            fin_payload["request_id"] = "arb-cancel-run-1"
            fin_payload["mode"] = "finish"
            fin_payload["settings"]["steps"] = 10

            prev_payload = _load_fixture("request_whole_no_ref.json")
            prev_payload["request_id"] = "arb-cancel-queue-1"
            prev_payload["mode"] = "preview"
            prev_payload["settings"]["steps"] = 2

            res: dict[str, tuple[int, Any]] = {}

            def _run(key: str, payload: dict[str, Any]) -> None:
                st, _, body = _http_request(base_url, "POST", "/generate", body=payload)
                res[key] = (st, body)

            t_run = threading.Thread(target=_run, args=("run", fin_payload))
            t_run.start()
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline:
                _, _, h = _http_request(base_url, "GET", "/health")
                if h["active_jobs"] == 1:
                    break
                time.sleep(0.01)

            t_q = threading.Thread(target=_run, args=("queued", prev_payload))
            t_q.start()
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline:
                _, _, h = _http_request(base_url, "GET", "/health")
                if h["queued_jobs"] >= 1:
                    break
                time.sleep(0.01)

            st_cq, _, bcq = _http_request(base_url, "POST", "/jobs/arb-cancel-queue-1/cancel")
            self.assertEqual(st_cq, 200, bcq)
            self.assertEqual(bcq["previous_state"], "queued")

            st_cr, _, bcr = _http_request(base_url, "POST", "/jobs/arb-cancel-run-1/cancel")
            self.assertEqual(st_cr, 200, bcr)
            self.assertEqual(bcr["previous_state"], "running")

            t_q.join(timeout=5.0)
            t_run.join(timeout=5.0)
            self.assertEqual(res["queued"][0], 409)
            self.assertEqual(res["queued"][1]["error_code"], "JOB_CANCELLED")
            self.assertEqual(res["run"][0], 409)
            self.assertEqual(res["run"][1]["error_code"], "JOB_CANCELLED")

            # Server remains healthy and serves suggestions after cancellations
            st_after, _, body_after = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body={"request_id": "arb-after-cancel", "field_kind": "global", "user_language": "ja"},
            )
            self.assertEqual(st_after, 200, body_after)
            self.assertEqual(len(body_after["suggestions"]), 3)
        finally:
            _stop_live_server(srv, runtime, thread)


class TestIssue159DualGpuAndFlux3Api(unittest.TestCase):
    def test_dual_gpu_concurrent_preview_and_finish_over_live_http(self) -> None:
        barrier = threading.Barrier(2)
        eng0 = _BarrierStubEngine(barrier, enable_stream_preview=True)
        eng1 = _BarrierStubEngine(barrier, enable_stream_preview=True)
        runtime = GpuServerRuntime(
            eng0,
            secondary_engine=eng1,
            dual_gpu=True,
            dual_gpu_devices=("cuda:0", "cuda:1"),
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            st_c, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_c, 200)
            self.assertTrue(caps["features"]["dual_gpu"])
            self.assertFalse(caps["features"]["flux3"])
            self.assertTrue(caps["dual_gpu"]["supported"])
            self.assertEqual(caps["dual_gpu"]["devices"], ["cuda:0", "cuda:1"])

            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ready")
            self.assertEqual(health["dual_gpu"]["healthy_gpu_count"], 2)
            self.assertEqual(health["dual_gpu"]["total_gpu_count"], 2)
            self.assertFalse(health["dual_gpu"]["degraded_single_gpu_mode"])
            self.assertTrue(health["dual_gpu"]["gpus"]["gpu0"]["healthy"])
            self.assertTrue(health["dual_gpu"]["gpus"]["gpu1"]["healthy"])

            preview_payload = _load_fixture("request_whole_no_ref.json")
            preview_payload["request_id"] = "dg-live-prev-1"
            preview_payload["mode"] = "preview"
            preview_payload["settings"]["steps"] = 3

            finish_payload = _load_fixture("request_finish_lasso_no_ref.json")
            finish_payload["request_id"] = "dg-live-fin-1"
            finish_payload["mode"] = "finish"
            finish_payload["settings"]["steps"] = 4

            out: dict[str, tuple[int, Any]] = {}

            def _send(key: str, payload: dict[str, Any]) -> None:
                st, _, body = _http_request(base_url, "POST", "/generate", body=payload)
                out[key] = (st, body)

            t0 = threading.Thread(target=_send, args=("preview", preview_payload))
            t1 = threading.Thread(target=_send, args=("finish", finish_payload))
            t0.start()
            t1.start()
            t0.join(timeout=10.0)
            t1.join(timeout=10.0)

            self.assertEqual(out["preview"][0], 200, out["preview"][1])
            self.assertEqual(out["finish"][0], 200, out["finish"][1])

            resp_p = parse_generate_response(out["preview"][1])
            resp_f = parse_generate_response(out["finish"][1])
            self.assertEqual(resp_p.applied_settings["gpu_id"], "gpu0")
            self.assertEqual(resp_p.applied_settings["dual_gpu_role"], "live_preview")
            self.assertFalse(resp_p.applied_settings["auto_commit"])
            self.assertEqual(resp_f.applied_settings["gpu_id"], "gpu1")
            self.assertEqual(resp_f.applied_settings["dual_gpu_role"], "finish")
            self.assertFalse(resp_f.applied_settings["auto_commit"])

            # Prove true concurrent GPU overlap in scheduler trace!
            assert runtime.dual_gpu_scheduler is not None
            report = runtime.dual_gpu_scheduler.compute_concurrency_report()
            self.assertTrue(report["overlap_detected"], report)
            self.assertGreaterEqual(report["overlap_pair_count"], 1)
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_dual_gpu_cancel_and_stream_reset_over_http(self) -> None:
        eng0 = StubInferenceEngine(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                stub_step_delay_ms=5,
                enable_stream_preview=True,
            )
        )
        eng1 = StubInferenceEngine(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                stub_step_delay_ms=80,
                enable_stream_preview=True,
            )
        )
        runtime = GpuServerRuntime(
            eng0,
            secondary_engine=eng1,
            dual_gpu=True,
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            # Start slow finish job on gpu1
            fin_payload = _load_fixture("request_whole_no_ref.json")
            fin_payload["request_id"] = "dg-cancel-fin-1"
            fin_payload["mode"] = "finish"
            fin_payload["settings"]["steps"] = 12

            fin_res: dict[str, Any] = {}

            def _run_fin() -> None:
                st, _, body = _http_request(base_url, "POST", "/generate", body=fin_payload)
                fin_res["status"] = st
                fin_res["body"] = body

            t_fin = threading.Thread(target=_run_fin)
            t_fin.start()

            # Wait until gpu1 reports active_request_id == dg-cancel-fin-1
            deadline = time.perf_counter() + 5.0
            while time.perf_counter() < deadline:
                _, _, h = _http_request(base_url, "GET", "/health")
                if h["dual_gpu"]["gpus"]["gpu1"]["active_request_id"] == "dg-cancel-fin-1":
                    self.assertEqual(h["status"], "busy")
                    break
                time.sleep(0.02)

            # While gpu1 is busy, gpu0 serves a live stream_preview immediately
            prev_payload = _load_fixture("request_whole_no_ref.json")
            prev_payload["request_id"] = "dg-parallel-stream-1"
            prev_payload["mode"] = "stream_preview"
            prev_payload["materials"] = []
            prev_payload["settings"]["steps"] = 2
            st_sp, _, body_sp = _http_request(base_url, "POST", "/generate", body=prev_payload)
            self.assertEqual(st_sp, 200, body_sp)
            self.assertEqual(body_sp["applied_settings"]["gpu_id"], "gpu0")

            # Cancel the running finish job on gpu1
            st_c, _, body_c = _http_request(base_url, "POST", "/jobs/dg-cancel-fin-1/cancel")
            self.assertEqual(st_c, 200, body_c)
            self.assertTrue(body_c["cancelled"])
            self.assertEqual(body_c["status"], "cancelled")

            t_fin.join(timeout=10.0)
            self.assertEqual(fin_res["status"], 409, fin_res["body"])
            self.assertEqual(fin_res["body"]["error_code"], "JOB_CANCELLED")

            # Idempotent re-cancel returns 200; unknown job -> 404; completed job -> 409
            st_c2, _, body_c2 = _http_request(base_url, "POST", "/jobs/dg-cancel-fin-1/cancel")
            self.assertEqual(st_c2, 200)
            self.assertEqual(body_c2["previous_state"], "cancelled")

            st_404, _, body_404 = _http_request(base_url, "POST", "/jobs/no-such-job/cancel")
            self.assertEqual(st_404, 404)
            self.assertEqual(body_404["error_code"], "JOB_NOT_FOUND")

            st_done, _, body_done = _http_request(
                base_url, "POST", "/jobs/dg-parallel-stream-1/cancel"
            )
            self.assertEqual(st_done, 409)
            self.assertEqual(body_done["error_code"], "JOB_ALREADY_FINISHED")

            # POST /stream/reset resets BOTH GPU engines and supports project_id fencing
            st_rst, _, body_rst = _http_request(
                base_url,
                "POST",
                "/stream/reset",
                body={
                    "reason": "project_switch",
                    "clear_prompt_cache": True,
                    "clear_reference_cache": True,
                    "project_id": "proj-b",
                },
            )
            self.assertEqual(st_rst, 200, body_rst)
            self.assertEqual(body_rst["status"], "reset")
            self.assertIn("gpu0", body_rst["per_gpu_resets"])
            self.assertIn("gpu1", body_rst["per_gpu_resets"])
            self.assertEqual(body_rst["project_switch"]["project_id"], "proj-b")
            self.assertGreaterEqual(body_rst["project_switch"]["project_generation"], 2)

            # Subsequent finish job succeeds cleanly after cancel + reset
            fin2 = _load_fixture("request_whole_no_ref.json")
            fin2["request_id"] = "dg-after-cancel-fin-2"
            fin2["mode"] = "finish"
            fin2["settings"]["steps"] = 2
            st_f2, _, body_f2 = _http_request(base_url, "POST", "/generate", body=fin2)
            self.assertEqual(st_f2, 200, body_f2)
            self.assertEqual(body_f2["applied_settings"]["gpu_id"], "gpu1")
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_dual_gpu_single_gpu_failover_and_all_unhealthy_503(self) -> None:
        eng0 = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        eng1 = _CrashingOnCallEngine(fail_calls=1)
        runtime = GpuServerRuntime(
            eng0,
            secondary_engine=eng1,
            dual_gpu=True,
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            # First finish routes to gpu1 -> gpu1 crashes -> scheduler auto-reroutes to gpu0!
            fin_payload = _load_fixture("request_whole_no_ref.json")
            fin_payload["request_id"] = "dg-failover-fin-1"
            fin_payload["mode"] = "finish"
            fin_payload["settings"]["steps"] = 2
            st, _, body = _http_request(base_url, "POST", "/generate", body=fin_payload)
            self.assertEqual(st, 200, body)
            self.assertEqual(body["applied_settings"]["gpu_id"], "gpu0")
            self.assertTrue(body["applied_settings"]["failover_rerouted"])
            self.assertEqual(body["applied_settings"]["original_gpu_id"], "gpu1")

            # GET /health exposes degraded single-GPU failover state while staying HTTP 200 ready
            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ready")
            dg = health["dual_gpu"]
            self.assertEqual(dg["healthy_gpu_count"], 1)
            self.assertTrue(dg["degraded_single_gpu_mode"])
            self.assertTrue(dg["gpus"]["gpu0"]["healthy"])
            self.assertFalse(dg["gpus"]["gpu1"]["healthy"])
            self.assertGreaterEqual(len(dg["failover_events"]), 1)

            # Mark surviving gpu0 unhealthy too -> GET /health returns 503 error & /generate returns 503
            assert runtime.dual_gpu_scheduler is not None
            runtime.dual_gpu_scheduler.mark_gpu_unhealthy("gpu0", reason="simulated_gpu0_loss")

            st_h503, _, h503 = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h503, 503)
            self.assertEqual(h503["status"], "error")
            self.assertEqual(h503["error"]["code"], "ALL_GPUS_UNHEALTHY")

            fin2 = _load_fixture("request_whole_no_ref.json")
            fin2["request_id"] = "dg-failover-none-left"
            fin2["mode"] = "finish"
            fin2["settings"]["steps"] = 2
            st_g503, _, g503 = _http_request(base_url, "POST", "/generate", body=fin2)
            self.assertEqual(st_g503, 503)
            self.assertEqual(g503["error_code"], "SERVER_UNAVAILABLE")
            self.assertEqual(g503["details"]["cause"], "ALL_GPUS_UNHEALTHY")
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_dual_gpu_object_sharding_over_live_http(self) -> None:
        eng0 = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        eng1 = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(
            eng0,
            secondary_engine=eng1,
            dual_gpu=True,
            dual_gpu_object_sharding=True,
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            st_c, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_c, 200)
            self.assertTrue(caps["features"]["dual_gpu_object_sharding"])
            self.assertTrue(caps["dual_gpu"]["object_sharding_enabled"])

            img, mask_a, mask_b = _make_two_object_image_and_masks()
            payload = {
                "request_id": "dg-shard-001",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "finish",
                "image_png_base64": img.to_base64(),
                "global_prompt": "clean stylized illustration",
                "materials": [
                    {
                        "id": "mat_left",
                        "name": "Wood",
                        "prompt": "carved warm wood",
                        "color": "#965F2D",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(64, 64, mask_a).to_base64(),
                    },
                    {
                        "id": "mat_right",
                        "name": "Metal",
                        "prompt": "brushed silver metal",
                        "color": "#B4C0CD",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(64, 64, mask_b).to_base64(),
                    },
                ],
                "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 7.0, "seed": 42},
            }
            st, _, body = _http_request(base_url, "POST", "/generate", body=payload)
            self.assertEqual(st, 200, body)
            resp = parse_generate_response(body)
            self.assertTrue(resp.applied_settings["sharded"])
            self.assertEqual(sorted(resp.applied_settings["shard_gpu_ids"]), ["gpu0", "gpu1"])
            # Unpainted transparent background stays canonical (0, 0, 0, 0)
            self.assertEqual(resp.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(resp.image.get_pixel(32, 32), (0, 0, 0, 0))
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_flux3_backend_graceful_dependency_error_message(self) -> None:
        cfg = InferenceEngineConfig(
            backend="flux3",
            model_id=DEFAULT_SDXL_MODEL_ID,
            device="cuda:0",
        )
        engine = create_engine_from_config(cfg)
        self.assertIsInstance(engine, Flux3InferenceEngine)
        assert isinstance(engine, Flux3InferenceEngine)
        self.assertEqual(engine.config.model_id, DEFAULT_FLUX3_MODEL_ID)

        runtime = GpuServerRuntime(engine, quiet=True)
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            st_c, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_c, 200)
            self.assertTrue(caps["features"]["flux3"])
            self.assertFalse(caps["features"]["supports_per_material_reference"])
            self.assertEqual(caps["flux3"]["model_id"], DEFAULT_FLUX3_MODEL_ID)

            # Without FLUX 3 pipeline / CUDA, server reports structured 503 with actionable remediation
            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 503)
            self.assertEqual(health["status"], "error")
            self.assertEqual(health["error"]["code"], "FLUX3_DEPENDENCY_MISSING")
            self.assertIn(".venv-flux3", health["error"]["message"])
            self.assertIn("FLUX 3", health["error"]["message"])

            gen_payload = _load_fixture("request_whole_no_ref.json")
            gen_payload["request_id"] = "flux3-missing-dep-1"
            st_g, _, gen_body = _http_request(base_url, "POST", "/generate", body=gen_payload)
            self.assertEqual(st_g, 503)
            self.assertEqual(gen_body["error_code"], "SERVER_UNAVAILABLE")
            self.assertEqual(gen_body["details"]["cause"], "FLUX3_DEPENDENCY_MISSING")
            self.assertIn(".venv-flux3", gen_body["message"])
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_flux3_stub_dual_gpu_and_prompt_suggestions_combined_live_http(self) -> None:
        cfg = InferenceEngineConfig(backend="flux3", device="cuda:0")
        eng0, eng1 = create_dual_gpu_engines_from_config(
            cfg,
            devices=("cuda:0", "cuda:1"),
            flux3_stub=True,
        )
        runtime = GpuServerRuntime(
            eng0,
            secondary_engine=eng1,
            dual_gpu=True,
            dual_gpu_devices=("cuda:0", "cuda:1"),
            enable_prompt_suggestions=True,
            prompt_suggester_backend="heuristic",
            quiet=True,
        )
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            st_c, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st_c, 200)
            self.assertTrue(caps["features"]["flux3"])
            self.assertTrue(caps["features"]["dual_gpu"])
            self.assertTrue(caps["features"]["prompt_suggestions"])

            # Suggest prompts works cleanly alongside Dual-GPU FLUX 3
            st_s, _, body_s = _http_request(
                base_url,
                "POST",
                "/suggest-prompts",
                body={
                    "request_id": "combo-sug-1",
                    "field_kind": "material",
                    "material_name": "薬瓶",
                    "current_text": "",
                    "user_language": "ja",
                },
            )
            self.assertEqual(st_s, 200, body_s)
            self.assertEqual(len(body_s["suggestions"]), 3)

            # Live preview routes to gpu0; finish with global ref + lasso routes to gpu1
            prev_payload = _load_fixture("request_whole_no_ref.json")
            prev_payload["request_id"] = "combo-flux3-prev-1"
            prev_payload["mode"] = "preview"
            prev_payload["settings"]["steps"] = 2
            st_p, _, body_p = _http_request(base_url, "POST", "/generate", body=prev_payload)
            self.assertEqual(st_p, 200, body_p)
            self.assertEqual(body_p["applied_settings"]["gpu_id"], "gpu0")
            self.assertEqual(body_p["applied_settings"]["backend"], "flux3_stub")

            fin_payload = _load_fixture("request_full_with_ref.json")
            fin_payload["request_id"] = "combo-flux3-fin-1"
            fin_payload["mode"] = "finish"
            fin_payload["settings"]["steps"] = 4
            st_f, _, body_f = _http_request(base_url, "POST", "/generate", body=fin_payload)
            self.assertEqual(st_f, 200, body_f)
            self.assertEqual(body_f["applied_settings"]["gpu_id"], "gpu1")
            self.assertTrue(body_f["applied_settings"]["reference_image_applied"])
            self.assertEqual(body_f["applied_settings"]["reference_image_scope"], "global_only")
            self.assertFalse(body_f["applied_settings"]["auto_commit"])
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_dual_gpu_pen_up_final_routes_to_gpu1_and_fences_older_revision(self) -> None:
        eng0 = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=True)
        )
        eng1 = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=True)
        )
        runtime = GpuServerRuntime(eng0, secondary_engine=eng1, dual_gpu=True, quiet=True)
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            pen_up = _load_fixture("request_whole_no_ref.json")
            pen_up["request_id"] = "dg-penup-rev2"
            pen_up["layer_id"] = "layer_01"
            pen_up["edit_revision"] = 2
            pen_up["mode"] = "preview"
            pen_up["phase"] = "pen_up_final"
            pen_up["stream_mode"] = "high_detail_preview"
            pen_up["settings"]["steps"] = 4

            st_pu, _, body_pu = _http_request(base_url, "POST", "/generate", body=pen_up)
            self.assertEqual(st_pu, 200, body_pu)
            self.assertEqual(body_pu["applied_settings"]["gpu_id"], "gpu1")
            self.assertEqual(body_pu["applied_settings"]["dual_gpu_role"], "high_detail_preview")
            self.assertFalse(body_pu["applied_settings"]["auto_commit"])

            # Submitting an older edit_revision preview for same layer is cleanly fenced!
            stale = copy.deepcopy(pen_up)
            stale["request_id"] = "dg-stale-rev1"
            stale["edit_revision"] = 1
            stale["phase"] = "stroke_stream"
            stale["stream_mode"] = "low_latency_sdxl"
            st_stale, _, body_stale = _http_request(base_url, "POST", "/generate", body=stale)
            self.assertEqual(st_stale, 409, body_stale)
            self.assertEqual(body_stale["error_code"], "JOB_CANCELLED")
            self.assertEqual(body_stale["details"]["status"], "superseded")
        finally:
            _stop_live_server(srv, runtime, thread)

    def test_flux3_dual_gpu_missing_dependency_reports_clean_503_and_cli_help(self) -> None:
        cfg = InferenceEngineConfig(backend="flux3", device="cuda:0")
        eng0, eng1 = create_dual_gpu_engines_from_config(cfg, devices=("cuda:0", "cuda:1"))
        runtime = GpuServerRuntime(eng0, secondary_engine=eng1, dual_gpu=True, quiet=True)
        srv, base_url, thread = _start_live_server(runtime, load_sync=True)
        try:
            st_h, _, health = _http_request(base_url, "GET", "/health")
            self.assertEqual(st_h, 503)
            self.assertEqual(health["status"], "error")
            self.assertEqual(health["error"]["code"], "FLUX3_DEPENDENCY_MISSING")
            self.assertIn(".venv-flux3", health["error"]["message"])
        finally:
            _stop_live_server(srv, runtime, thread)

        proc = subprocess.run(
            [sys.executable, "-B", "-m", "server.gpu_server", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in (
            "--enable-prompt-suggestions",
            "--prompt-suggester-backend",
            "--prompt-suggester-model",
            "--prompt-suggester-quantization",
            "--dual-gpu",
            "--dual-gpu-devices",
            "--dual-gpu-object-sharding",
            "flux3",
        ):
            self.assertIn(flag, proc.stdout)


if __name__ == "__main__":
    unittest.main()
