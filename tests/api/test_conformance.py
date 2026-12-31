"""Common conformance test suite for both the mock server (#4) and real GPU server (#9).

Run against an auto-started local mock server (default):
    python3 -m unittest discover -s tests/api -v

Run against an external mock or real GPU server:
    ASSETINK_API_URL=http://127.0.0.1:18000 python3 -m unittest tests/api/test_conformance.py -v
    python3 -m tests.api.test_conformance --base-url http://127.0.0.1:18000
"""

from __future__ import annotations

import argparse
import base64
import copy
import functools
import http.client
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from server.gpu_server import AssetInkGpuServer
from server.mock_server import AssetInkMockServer, MockServerRuntime
from server.png_codec import RgbaImage, extract_mask_weights
from server.protocol import parse_generate_response
from server.web_server import AssetInkWebHandler, AssetInkWebServer

FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures" / "api"
_CLI_BASE_URL: str | None = None


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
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
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            parsed = json.loads(raw.decode("utf-8")) if raw else None
            return resp.status, resp_headers, parsed
    except urllib.error.HTTPError as err:
        raw = err.read()
        resp_headers = {k.lower(): v for k, v in err.headers.items()}
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else None
        except json.JSONDecodeError:
            parsed = raw.decode("utf-8", errors="replace")
        return err.code, resp_headers, parsed


class AssetInkConformanceTests(unittest.TestCase):
    base_url: str
    _server: AssetInkMockServer | None = None
    _thread: threading.Thread | None = None
    capabilities: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        external = _CLI_BASE_URL or os.environ.get("ASSETINK_API_URL")
        if external:
            cls.base_url = external.rstrip("/")
            cls._server = None
            cls._thread = None
        else:
            runtime = MockServerRuntime(max_concurrent_jobs=4)
            cls._server = AssetInkMockServer(("127.0.0.1", 0), runtime, quiet=True)
            host, port = cls._server.server_address[:2]
            cls.base_url = f"http://{host}:{port}"
            cls._thread = threading.Thread(target=cls._server.serve_forever, daemon=True)
            cls._thread.start()

        status, _, caps = _http_request(cls.base_url, "GET", "/capabilities")
        if status != 200 or not isinstance(caps, dict):
            raise RuntimeError(f"GET /capabilities failed on {cls.base_url}: HTTP {status}")
        cls.capabilities = caps

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._server is not None:
            cls._server.shutdown()
            cls._server.server_close()

    def _supports_mock_faults(self) -> bool:
        return bool(self.capabilities.get("features", {}).get("mock_fault_injection", False))

    def _reset_mock_if_supported(self) -> None:
        if self._supports_mock_faults():
            status, _, _ = _http_request(self.base_url, "POST", "/_mock/reset", body={})
            self.assertEqual(status, 200)

    def tearDown(self) -> None:
        self._reset_mock_if_supported()

    def test_01_health_and_capabilities(self) -> None:
        status, _, health = _http_request(self.base_url, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertIn(health["status"], ("ready", "busy"))
        self.assertIn("api_version", health)
        self.assertIn("gpu", health)
        self.assertIn("active_jobs", health)
        self.assertIn("queued_jobs", health)

        status, _, caps = _http_request(self.base_url, "GET", "/capabilities")
        self.assertEqual(status, 200)
        self.assertIn("preview", caps["modes"])
        self.assertIn("finish", caps["modes"])
        self.assertEqual(caps["coordinate_system"]["origin"], "top_left")
        self.assertEqual(caps["coordinate_system"]["alpha_mode"], "straight")
        self.assertGreaterEqual(caps["resolution"]["max_width"], 64)
        self.assertGreaterEqual(caps["resolution"]["max_height"], 64)

    def test_02_generate_preview_whole_canvas_no_reference(self) -> None:
        payload = _load_fixture("request_whole_no_ref.json")
        payload["request_id"] = f"conf-preview-{time.time_ns()}"
        input_img = RgbaImage.from_base64(payload["image_png_base64"])

        status, _, body = _http_request(self.base_url, "POST", "/generate", body=payload)
        self.assertEqual(status, 200, f"Unexpected response: {body}")
        resp = parse_generate_response(body)

        self.assertEqual(resp.request_id, payload["request_id"])
        self.assertEqual(resp.layer_id, payload["layer_id"])
        self.assertEqual(resp.edit_revision, payload["edit_revision"])
        self.assertEqual(resp.mode, "preview")
        self.assertEqual(resp.status, "completed")
        self.assertEqual((resp.image.width, resp.image.height), (input_img.width, input_img.height))

        # Exact transparency and straight semi-transparent edge alpha preservation
        self.assertEqual(resp.image.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(resp.image.get_pixel(8, 20)[3], 128)
        self.assertEqual(resp.image.get_pixel(55, 20)[3], 160)
        for idx in range(0, len(input_img.pixels), 4):
            self.assertEqual(resp.image.pixels[idx + 3], input_img.pixels[idx + 3])
            if input_img.pixels[idx + 3] == 0:
                self.assertEqual(resp.image.pixels[idx : idx + 4], b"\x00\x00\x00\x00")

        self.assertFalse(resp.applied_settings["reference_image_applied"])
        self.assertFalse(resp.applied_settings["region_mask_applied"])
        self.assertGreaterEqual(resp.timings.total_ms, 0.0)

    def test_03_generate_finish_lasso_preserves_outside_region_and_alpha(self) -> None:
        payload = _load_fixture("request_finish_lasso_no_ref.json")
        payload["request_id"] = f"conf-lasso-{time.time_ns()}"
        input_img = RgbaImage.from_base64(payload["image_png_base64"])
        region_weights = extract_mask_weights(
            RgbaImage.from_base64(payload["region_mask_png_base64"])
        )

        status, _, body = _http_request(self.base_url, "POST", "/generate", body=payload)
        self.assertEqual(status, 200, f"Unexpected response: {body}")
        resp = parse_generate_response(body)

        self.assertEqual(resp.request_id, payload["request_id"])
        self.assertEqual(resp.layer_id, "layer_01")
        self.assertEqual(resp.edit_revision, 2)
        self.assertEqual(resp.mode, "finish")
        self.assertTrue(resp.applied_settings["region_mask_applied"])
        self.assertFalse(resp.applied_settings["reference_image_applied"])

        # Every pixel outside lasso mask must be byte-for-byte identical to input
        inside_changed = 0
        for px in range(input_img.width * input_img.height):
            base = px * 4
            in_px = input_img.pixels[base : base + 4]
            out_px = resp.image.pixels[base : base + 4]
            if region_weights[px] == 0:
                self.assertEqual(out_px, in_px, f"Outside-lasso pixel index {px} was modified")
            elif in_px[3] > 0 and out_px != in_px:
                inside_changed += 1
        self.assertGreater(inside_changed, 0, "Expected stylization change inside lasso region")

    def test_04_generate_full_with_reference_image_and_determinism(self) -> None:
        payload = _load_fixture("request_full_with_ref.json")
        req1 = copy.deepcopy(payload)
        req1["request_id"] = f"conf-full-a-{time.time_ns()}"
        req2 = copy.deepcopy(payload)
        req2["request_id"] = f"conf-full-b-{time.time_ns()}"

        st1, _, b1 = _http_request(self.base_url, "POST", "/generate", body=req1)
        st2, _, b2 = _http_request(self.base_url, "POST", "/generate", body=req2)
        self.assertEqual(st1, 200)
        self.assertEqual(st2, 200)
        r1 = parse_generate_response(b1)
        r2 = parse_generate_response(b2)
        self.assertTrue(r1.applied_settings["reference_image_applied"])
        self.assertEqual(r1.applied_settings["material_ids_applied"], ["mat_wood", "mat_metal"])

        if self._supports_mock_faults():
            # Mock server guarantees exact determinism for identical inputs + seed
            self.assertEqual(r1.image.pixels, r2.image.pixels)
            # Removing reference image changes stylized output inside masked area
            no_ref = copy.deepcopy(payload)
            no_ref["request_id"] = f"conf-full-noref-{time.time_ns()}"
            no_ref["reference_image"] = None
            st3, _, b3 = _http_request(self.base_url, "POST", "/generate", body=no_ref)
            self.assertEqual(st3, 200)
            r3 = parse_generate_response(b3)
            self.assertNotEqual(r1.image.pixels, r3.image.pixels)

    def test_05_consecutive_requests_preserve_distinct_layer_and_revision_ids(self) -> None:
        p1 = _load_fixture("request_whole_no_ref.json")
        p1["request_id"] = f"conf-seq-1-{time.time_ns()}"
        p1["layer_id"] = "layer_01"
        p1["edit_revision"] = 3

        p2 = _load_fixture("request_whole_no_ref.json")
        p2["request_id"] = f"conf-seq-2-{time.time_ns()}"
        p2["layer_id"] = "layer_02"
        p2["edit_revision"] = 7

        s1, _, b1 = _http_request(self.base_url, "POST", "/generate", body=p1)
        s2, _, b2 = _http_request(self.base_url, "POST", "/generate", body=p2)
        self.assertEqual(s1, 200)
        self.assertEqual(s2, 200)
        self.assertEqual((b1["request_id"], b1["layer_id"], b1["edit_revision"]), (p1["request_id"], "layer_01", 3))
        self.assertEqual((b2["request_id"], b2["layer_id"], b2["edit_revision"]), (p2["request_id"], "layer_02", 7))

    def test_06_error_responses_invalid_settings_corrupt_png_and_mismatched_masks(self) -> None:
        base = _load_fixture("request_whole_no_ref.json")

        # Unsupported mode
        p = copy.deepcopy(base)
        p["request_id"] = f"conf-err-mode-{time.time_ns()}"
        p["mode"] = "nonexistent_mode"
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p)
        self.assertEqual(st, 422)
        self.assertEqual(body["error_code"], "UNSUPPORTED_MODE")
        self.assertEqual(body["request_id"], p["request_id"])

        # Unsupported setting
        p = copy.deepcopy(base)
        p["request_id"] = f"conf-err-setting-{time.time_ns()}"
        p["settings"]["steps"] = 99999
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p)
        self.assertEqual(st, 422)
        self.assertEqual(body["error_code"], "UNSUPPORTED_SETTING")

        # Corrupted PNG
        p = copy.deepcopy(base)
        p["request_id"] = f"conf-err-png-{time.time_ns()}"
        p["image_png_base64"] = base64.b64encode(b"corrupt-png-bytes").decode("ascii")
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p)
        self.assertEqual(st, 400)
        self.assertEqual(body["error_code"], "INVALID_PNG")

        # Data URI prefix
        p = copy.deepcopy(base)
        p["request_id"] = f"conf-err-b64-{time.time_ns()}"
        p["image_png_base64"] = "data:image/png;base64," + base["image_png_base64"]
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p)
        self.assertEqual(st, 400)
        self.assertEqual(body["error_code"], "INVALID_BASE64")

        # Mismatched material mask dimensions
        p = copy.deepcopy(base)
        p["request_id"] = f"conf-err-matmask-{time.time_ns()}"
        p["materials"][0]["mask_png_base64"] = RgbaImage.blank(32, 32, (255, 255, 255, 255)).to_base64()
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p)
        self.assertEqual(st, 422)
        self.assertEqual(body["error_code"], "MASK_DIMENSION_MISMATCH")

        # Mismatched region mask dimensions
        p = copy.deepcopy(base)
        p["request_id"] = f"conf-err-regmask-{time.time_ns()}"
        p["region_mask_png_base64"] = RgbaImage.blank(32, 64, (255, 255, 255, 255)).to_base64()
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p)
        self.assertEqual(st, 422)
        self.assertEqual(body["error_code"], "MASK_DIMENSION_MISMATCH")

        # Unknown job cancel -> 404
        st, _, body = _http_request(self.base_url, "POST", "/jobs/nonexistent-job-id/cancel", body={})
        self.assertEqual(st, 404)
        self.assertEqual(body["error_code"], "JOB_NOT_FOUND")

    def test_07_cors_preflight_and_origin_enforcement(self) -> None:
        for origin in ("http://127.0.0.1:4173", "http://localhost:4173"):
            st, headers, _ = _http_request(
                self.base_url,
                "OPTIONS",
                "/generate",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type",
                },
            )
            self.assertEqual(st, 204)
            self.assertEqual(headers.get("access-control-allow-origin"), origin)
            self.assertIn("POST", headers.get("access-control-allow-methods", ""))
            self.assertIn("Content-Type", headers.get("access-control-allow-headers", ""))
            self.assertIn("Origin", headers.get("vary", ""))

            st, headers, _ = _http_request(
                self.base_url, "GET", "/health", headers={"Origin": origin}
            )
            self.assertEqual(st, 200)
            self.assertEqual(headers.get("access-control-allow-origin"), origin)

        # Disallowed origin rejected on preflight and omitted on GET
        st, headers, body = _http_request(
            self.base_url,
            "OPTIONS",
            "/generate",
            headers={
                "Origin": "https://untrusted.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(st, 403)
        self.assertEqual(body["error_code"], "ORIGIN_NOT_ALLOWED")
        self.assertNotIn("access-control-allow-origin", headers)

        st, headers, _ = _http_request(
            self.base_url, "GET", "/health", headers={"Origin": "https://untrusted.example"}
        )
        self.assertEqual(st, 200)
        self.assertNotIn("access-control-allow-origin", headers)

    def test_08_mock_out_of_order_same_layer_responses(self) -> None:
        if not self._supports_mock_faults():
            self.skipTest("Server does not expose mock_fault_injection")

        base = _load_fixture("request_whole_no_ref.json")
        r_old = copy.deepcopy(base)
        r_old["request_id"] = f"conf-ooo-old-{time.time_ns()}"
        r_old["layer_id"] = "layer_01"
        r_old["edit_revision"] = 1
        r_old["mock"] = {"delay_ms": 450}

        r_new = copy.deepcopy(base)
        r_new["request_id"] = f"conf-ooo-new-{time.time_ns()}"
        r_new["layer_id"] = "layer_01"
        r_new["edit_revision"] = 2
        r_new["mock"] = {"delay_ms": 20}

        arrivals: list[tuple[int, str]] = []
        lock = threading.Lock()
        errors: list[Exception] = []

        def worker(payload: dict[str, Any]) -> None:
            try:
                st, _, body = _http_request(self.base_url, "POST", "/generate", body=payload)
                self.assertEqual(st, 200)
                with lock:
                    arrivals.append((body["edit_revision"], body["request_id"]))
            except Exception as exc:  # pragma: no cover
                with lock:
                    errors.append(exc)

        t_old = threading.Thread(target=worker, args=(r_old,))
        t_new = threading.Thread(target=worker, args=(r_new,))
        t_old.start()
        time.sleep(0.05)  # Ensure older revision starts first
        t_new.start()
        t_old.join(timeout=10.0)
        t_new.join(timeout=10.0)

        self.assertFalse(errors, f"Worker errors: {errors}")
        self.assertEqual([rev for rev, _ in arrivals], [2, 1])

    def test_09_mock_cancel_running_and_queued_jobs_keeps_server_healthy(self) -> None:
        if not self._supports_mock_faults():
            self.skipTest("Server does not expose mock_fault_injection")

        base = _load_fixture("request_whole_no_ref.json")

        # Part A: Cancel a running job mid-flight
        run_id = f"conf-cancel-run-{time.time_ns()}"
        p_run = copy.deepcopy(base)
        p_run["request_id"] = run_id
        p_run["mock"] = {"delay_ms": 3000}

        result_box: dict[str, Any] = {}

        def send_run() -> None:
            st, _, body = _http_request(self.base_url, "POST", "/generate", body=p_run)
            result_box["status"] = st
            result_box["body"] = body

        t = threading.Thread(target=send_run)
        t.start()

        # Poll /health until busy
        busy_seen = False
        for _ in range(40):
            st, _, h = _http_request(self.base_url, "GET", "/health")
            if st == 200 and h["status"] == "busy" and h["active_jobs"] >= 1:
                busy_seen = True
                break
            time.sleep(0.02)
        self.assertTrue(busy_seen, "Expected /health to report busy while job is running")

        # Verify duplicate active request_id returns 409 DUPLICATE_REQUEST_ID
        dup_st, _, dup_body = _http_request(self.base_url, "POST", "/generate", body=p_run)
        self.assertEqual(dup_st, 409)
        self.assertEqual(dup_body["error_code"], "DUPLICATE_REQUEST_ID")

        # Cancel running job
        c_st, _, c_body = _http_request(self.base_url, "POST", f"/jobs/{run_id}/cancel", body={})
        self.assertEqual(c_st, 200)
        self.assertTrue(c_body["cancelled"])
        self.assertEqual(c_body["previous_state"], "running")

        t.join(timeout=5.0)
        self.assertEqual(result_box["status"], 409)
        self.assertEqual(result_box["body"]["error_code"], "JOB_CANCELLED")
        self.assertEqual(result_box["body"]["details"]["cancelled_from"], "running")

        # Part B: Cancel a genuinely queued job (max_concurrent_jobs=1, job A running, job B queued)
        st, _, _ = _http_request(
            self.base_url, "POST", "/_mock/config", body={"max_concurrent_jobs": 1}
        )
        self.assertEqual(st, 200)

        job_a = copy.deepcopy(base)
        job_a["request_id"] = f"conf-queue-a-{time.time_ns()}"
        job_a["mock"] = {"delay_ms": 400}

        job_b = copy.deepcopy(base)
        job_b["request_id"] = f"conf-queue-b-{time.time_ns()}"
        job_b["mock"] = {"delay_ms": 50}

        res_a: dict[str, Any] = {}
        res_b: dict[str, Any] = {}

        ta = threading.Thread(
            target=lambda: res_a.update(
                zip(("status", "headers", "body"), _http_request(self.base_url, "POST", "/generate", body=job_a))
            )
        )
        tb = threading.Thread(
            target=lambda: res_b.update(
                zip(("status", "headers", "body"), _http_request(self.base_url, "POST", "/generate", body=job_b))
            )
        )
        ta.start()
        time.sleep(0.06)
        tb.start()

        queued_seen = False
        for _ in range(40):
            _, _, h = _http_request(self.base_url, "GET", "/health")
            if h["queued_jobs"] >= 1:
                queued_seen = True
                break
            time.sleep(0.01)
        self.assertTrue(queued_seen, "Expected second job to wait in queue")

        cb_st, _, cb_body = _http_request(
            self.base_url, "POST", f"/jobs/{job_b['request_id']}/cancel", body={}
        )
        self.assertEqual(cb_st, 200)
        self.assertEqual(cb_body["previous_state"], "queued")
        self.assertTrue(cb_body["cancelled"])

        tb.join(timeout=5.0)
        ta.join(timeout=5.0)
        self.assertEqual(res_b["status"], 409)
        self.assertEqual(res_b["body"]["error_code"], "JOB_CANCELLED")
        self.assertEqual(res_b["body"]["details"]["cancelled_from"], "queued")
        self.assertEqual(res_a["status"], 200)

        # Part B2: Cancel via per-request queue_delay_ms and idempotent cancel + cancel-after-finish
        q_id = f"conf-qdelay-{time.time_ns()}"
        p_qdelay = copy.deepcopy(base)
        p_qdelay["request_id"] = q_id
        p_qdelay["mock"] = {"queue_delay_ms": 3000}
        res_qd: dict[str, Any] = {}
        t_qd = threading.Thread(
            target=lambda: res_qd.update(
                zip(("status", "headers", "body"), _http_request(self.base_url, "POST", "/generate", body=p_qdelay))
            )
        )
        t_qd.start()
        time.sleep(0.06)
        cq1_st, _, cq1_body = _http_request(self.base_url, "POST", f"/jobs/{q_id}/cancel", body={})
        self.assertEqual(cq1_st, 200)
        self.assertEqual(cq1_body["previous_state"], "queued")
        t_qd.join(timeout=5.0)
        self.assertEqual(res_qd["status"], 409)
        self.assertEqual(res_qd["body"]["error_code"], "JOB_CANCELLED")

        # Idempotent cancel on already-cancelled job returns 200
        cq2_st, _, cq2_body = _http_request(self.base_url, "POST", f"/jobs/{q_id}/cancel", body={})
        self.assertEqual(cq2_st, 200)
        self.assertEqual(cq2_body["previous_state"], "cancelled")

        # Follow-up generation succeeds and cancelling a completed job returns 409 JOB_ALREADY_FINISHED
        follow = copy.deepcopy(base)
        follow["request_id"] = f"conf-after-cancel-{time.time_ns()}"
        f_st, _, f_body = _http_request(self.base_url, "POST", "/generate", body=follow)
        self.assertEqual(f_st, 200)
        self.assertEqual(f_body["status"], "completed")

        fin_st, _, fin_body = _http_request(
            self.base_url, "POST", f"/jobs/{follow['request_id']}/cancel", body={}
        )
        self.assertEqual(fin_st, 409)
        self.assertEqual(fin_body["error_code"], "JOB_ALREADY_FINISHED")

        h_st, _, h_body = _http_request(self.base_url, "GET", "/health")
        self.assertEqual(h_st, 200)
        self.assertEqual(h_body["status"], "ready")
        self.assertEqual(h_body["active_jobs"], 0)
        self.assertEqual(h_body["queued_jobs"], 0)

    def test_10_mock_connection_drop_server_errors_and_health_states(self) -> None:
        if not self._supports_mock_faults():
            self.skipTest("Server does not expose mock_fault_injection")

        base = _load_fixture("request_whole_no_ref.json")

        # 1) Connection drop (immediate and after delay)
        p_drop = copy.deepcopy(base)
        p_drop["request_id"] = f"conf-drop-{time.time_ns()}"
        p_drop["mock"] = {"fault": "drop_connection"}
        with self.assertRaises((http.client.RemoteDisconnected, urllib.error.URLError, ConnectionResetError)):
            _http_request(self.base_url, "POST", "/generate", body=p_drop)

        p_drop_delay = copy.deepcopy(base)
        p_drop_delay["request_id"] = f"conf-drop-delay-{time.time_ns()}"
        p_drop_delay["mock"] = {"delay_ms": 40, "fault": "drop_after_delay"}
        with self.assertRaises((http.client.RemoteDisconnected, urllib.error.URLError, ConnectionResetError)):
            _http_request(self.base_url, "POST", "/generate", body=p_drop_delay)

        # Material prompt/color swap changes only masked pixels on deterministic mock
        p_mat_a = _load_fixture("request_whole_no_ref.json")
        p_mat_a["request_id"] = f"conf-mat-a-{time.time_ns()}"
        p_mat_b = copy.deepcopy(p_mat_a)
        p_mat_b["request_id"] = f"conf-mat-b-{time.time_ns()}"
        p_mat_b["materials"][0]["color"], p_mat_b["materials"][1]["color"] = (
            p_mat_b["materials"][1]["color"],
            p_mat_b["materials"][0]["color"],
        )
        p_mat_b["materials"][0]["prompt"], p_mat_b["materials"][1]["prompt"] = (
            p_mat_b["materials"][1]["prompt"],
            p_mat_b["materials"][0]["prompt"],
        )
        st_a, _, b_a = _http_request(self.base_url, "POST", "/generate", body=p_mat_a)
        st_b, _, b_b = _http_request(self.base_url, "POST", "/generate", body=p_mat_b)
        self.assertEqual(st_a, 200)
        self.assertEqual(st_b, 200)
        img_a = parse_generate_response(b_a).image
        img_b = parse_generate_response(b_b).image
        self.assertNotEqual(img_a.pixels, img_b.pixels)
        self.assertEqual(img_a.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(img_b.get_pixel(0, 0), (0, 0, 0, 0))

        # 2) Server error 500 via header
        p_500 = copy.deepcopy(base)
        p_500["request_id"] = f"conf-500-{time.time_ns()}"
        st, _, body = _http_request(
            self.base_url,
            "POST",
            "/generate",
            body=p_500,
            headers={"X-AssetInk-Mock-Fault": "server_error"},
        )
        self.assertEqual(st, 500)
        self.assertEqual(body["error_code"], "INTERNAL_ERROR")

        # 3) OOM 503
        p_oom = copy.deepcopy(base)
        p_oom["request_id"] = f"conf-oom-{time.time_ns()}"
        p_oom["mock"] = {"fault": "oom"}
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p_oom)
        self.assertEqual(st, 503)
        self.assertEqual(body["error_code"], "GPU_OUT_OF_MEMORY")
        self.assertTrue(body["retryable"])

        # 4) Health state transitions: starting -> error -> ready
        _http_request(self.base_url, "POST", "/_mock/config", body={"health_status": "starting"})
        st, _, h = _http_request(self.base_url, "GET", "/health")
        self.assertEqual(st, 503)
        self.assertEqual(h["status"], "starting")
        p_start = copy.deepcopy(base)
        p_start["request_id"] = f"conf-start-{time.time_ns()}"
        st, _, body = _http_request(self.base_url, "POST", "/generate", body=p_start)
        self.assertEqual(st, 503)
        self.assertEqual(body["error_code"], "SERVER_STARTING")

        _http_request(
            self.base_url,
            "POST",
            "/_mock/config",
            body={"health_status": "error", "error_message": "Simulated GPU init failure"},
        )
        st, _, h = _http_request(self.base_url, "GET", "/health")
        self.assertEqual(st, 503)
        self.assertEqual(h["status"], "error")
        self.assertIsNotNone(h["error"])

        _http_request(self.base_url, "POST", "/_mock/reset", body={})
        st, _, h = _http_request(self.base_url, "GET", "/health")
        self.assertEqual(st, 200)
        self.assertEqual(h["status"], "ready")

    def test_11_http11_keepalive_reuse_after_post_cancel_and_errors(self) -> None:
        parsed = urlparse(self.base_url)
        conn_cls = (
            http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        )
        conn = conn_cls(parsed.hostname or "127.0.0.1", parsed.port, timeout=10.0)
        try:
            # 1) POST /jobs/<nonexistent>/cancel with JSON body followed by GET /health on SAME socket
            conn.request(
                "POST",
                "/jobs/nonexistent-keepalive/cancel",
                body=b"{}",
                headers={"Content-Type": "application/json"},
            )
            r1 = conn.getresponse()
            b1 = json.loads(r1.read().decode("utf-8"))
            self.assertEqual(r1.status, 404)
            self.assertEqual(b1["error_code"], "JOB_NOT_FOUND")

            conn.request("GET", "/health")
            r2 = conn.getresponse()
            b2 = json.loads(r2.read().decode("utf-8"))
            self.assertEqual(r2.status, 200)
            self.assertIn(b2["status"], ("ready", "busy"))

            # 2) Unknown POST path with body followed by GET /health on SAME socket
            conn.request(
                "POST",
                "/unknown-endpoint",
                body=b'{"unused": true}',
                headers={"Content-Type": "application/json"},
            )
            r3 = conn.getresponse()
            b3 = json.loads(r3.read().decode("utf-8"))
            self.assertEqual(r3.status, 404)
            self.assertEqual(b3["error_code"], "NOT_FOUND")

            conn.request("GET", "/health")
            r4 = conn.getresponse()
            b4 = json.loads(r4.read().decode("utf-8"))
            self.assertEqual(r4.status, 200)
            self.assertIn(b4["status"], ("ready", "busy"))

            # 3) Oversized Content-Length (413) explicitly closes connection cleanly
            too_big = int(self.capabilities["limits"]["max_request_bytes"]) + 1024
            conn.putrequest("POST", "/generate")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(too_big))
            conn.endheaders()
            r5 = conn.getresponse()
            b5 = json.loads(r5.read().decode("utf-8"))
            self.assertEqual(r5.status, 413)
            self.assertEqual(b5["error_code"], "PAYLOAD_TOO_LARGE")
            self.assertEqual((r5.getheader("Connection") or "").lower(), "close")
        finally:
            conn.close()


class TestWebProbeServer(unittest.TestCase):
    def test_api_probe_and_fixture_serving(self) -> None:
        class QuietWebHandler(AssetInkWebHandler):
            quiet = True

        handler_cls: Any = functools.partial(QuietWebHandler, directory=str(FIXTURES_DIR.parent.parent))
        srv = AssetInkWebServer(("127.0.0.1", 0), handler_cls)
        host, port = srv.server_address[:2]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/api-probe", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
                self.assertIn("AssetInk API", html)
                self.assertIn("/jobs/", html)

            with urllib.request.urlopen(
                f"http://{host}:{port}/fixtures/api/request_full_with_ref.json", timeout=5
            ) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["layer_id"], "layer_01")

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(f"http://{host}:{port}/fixtures/api/..%2F..%2FAGENTS.md", timeout=5)
            self.assertEqual(ctx.exception.code, 404)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_tcp_listen_backlog_supports_10_layer_concurrent_bursts(self) -> None:
        for server_cls in (AssetInkMockServer, AssetInkGpuServer, AssetInkWebServer):
            self.assertGreaterEqual(
                server_cls.request_queue_size,
                32,
                f"{server_cls.__name__}.request_queue_size must be >= 32 to avoid 10-layer TCP SYN stalls",
            )


def _main() -> int:
    global _CLI_BASE_URL
    parser = argparse.ArgumentParser(description="Run AssetInk API conformance tests.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="External API server base URL (e.g. http://127.0.0.1:18000). Defaults to auto-started mock server.",
    )
    args, remaining = parser.parse_known_args()
    _CLI_BASE_URL = args.base_url
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AssetInkConformanceTests)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(_main())
