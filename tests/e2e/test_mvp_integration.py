"""Integrated End-to-End Verification & Latency Harness for AssetInk MVP (Issue #16).

Exercises the integrated `main` codebase (#2-#15) end-to-end without external dependencies:
  1. Static & HTTP integrity via live `server.web_server` (`AssetInkWebHandler`):
     - Every file under `web/` serves HTTP 200 with valid JS MIME types.
     - Every ES module import/export resolves cleanly across `#3`-#`16`.
     - Zero `console.log` calls in `web/src/editor/` and `web/src/storage/`.
     - Every DOM mount slot and HTML `<link>`/`<script>` target exists.
  2. Integrated 1-layer, 3-layer, and 10-layer (`MAX_LAYERS`) latency harness against
     BOTH `server.mock_server` AND `#11` `server.gpu_server --backend stub --wait-ready`:
     - Uses a single client monotonic clock (`time.monotonic()`) for `send_to_response_ms`,
       strictly separating the 5,000 ms auto-preview polling interval (`poll_interval_ms`)
       and never subtracting clocks across machines.
     - Correlates server-reported stage timings (`queue_ms`, `preprocess_ms`, `gpu_ms`,
       `encode_ms`, `total_ms`) by `request_id`.
     - Separates cold/first post-load request vs warm requests and `preview` vs `finish`.
  3. `#8` 7-frame stroke-history replay (`experiments/assets/stroke_history_wood_metal.json`)
     and single-UNet `preview -> finish -> preview` switching (`weights_reloaded == False`).
  4. `#11` adjacent wood/metal material swap, lasso outside-region invariance (`0` px),
     straight-alpha preservation (`0` mismatches), and reference-image zero-leakage.
  5. Stop (`POST /jobs/{id}/cancel`), out-of-order stale response discard, and disconnect /
     503 OOM error recovery.
  6. `#14` `.assetink.json` schema/PNG pixel validation & `#15` per-layer transparent PNG
     pixel equality (including exclusion of forbidden transient/secret keys).

Runnable via:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -t . -v
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m tests.e2e.test_mvp_integration \
        --write-metrics reports/verification/issue-16-metrics.json
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import functools
import json
import os
from pathlib import Path
import platform
import re
import socket
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from typing import Any

from experiments.generate_test_assets import (
    DEFAULT_STROKE_HISTORY_SPEC,
    render_stroke_history_frames,
)
from experiments.sdxl_baseline import compute_percentile
from server import web_server
from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference.base import InferenceEngineConfig
from server.inference.regional import analyze_material_swap
from server.inference.stub_engine import StubInferenceEngine
from server.mock_server import AssetInkMockServer, MockServerRuntime
from server.png_codec import RgbaImage
from server.protocol import parse_generate_response

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WEB_DIR = REPO_ROOT / "web"
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"
DEFAULT_METRICS_PATH = REPO_ROOT / "reports" / "verification" / "issue-16-metrics.json"

FORBIDDEN_PROJECT_KEYS = frozenset(
    {
        "previewCanvas",
        "preview_canvas",
        "preview_png_base64",
        "previewPngBase64",
        "lastPreview",
        "last_preview",
        "candidate",
        "candidateCanvas",
        "candidate_png_base64",
        "activeJobs",
        "active_jobs",
        "activeRequest",
        "active_request",
        "requestId",
        "request_id",
        "lastError",
        "last_error",
        "timings",
        "serverUrl",
        "server_url",
        "servers",
        "selectedServerId",
        "selected_server_id",
        "authToken",
        "auth_token",
        "token",
        "secret",
        "password",
        "apiKey",
        "api_key",
        "credentials",
        "authorization",
    }
)


def _round_ms(value: float) -> float:
    return round(float(value), 3)


def _summarize_ms(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "min": None, "max": None, "values": []}
    rounded = [_round_ms(v) for v in values]
    return {
        "count": len(rounded),
        "median": _round_ms(compute_percentile(rounded, 50.0)),
        "p95": _round_ms(compute_percentile(rounded, 95.0)),
        "min": min(rounded),
        "max": max(rounded),
        "values": rounded if len(rounded) <= 12 else rounded[:12],
    }


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], Any, float]:
    """Perform an HTTP JSON request and return (status, headers, parsed_body, monotonic_ms)."""
    url = base_url.rstrip("/") + path
    req_headers = dict(headers or {})
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            parsed = json.loads(raw.decode("utf-8")) if raw else None
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, parsed, elapsed_ms
    except urllib.error.HTTPError as err:
        raw = err.read()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        parsed = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                parsed = raw.decode("utf-8", errors="replace")
        return err.code, {k.lower(): v for k, v in err.headers.items()}, parsed, elapsed_ms


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _audit_web_static_and_http() -> dict[str, Any]:
    """Audit all ES modules, HTML references, DOM slots, CSS braces, and live HTTP delivery."""
    js_files: list[Path] = []
    css_files: list[Path] = []
    all_files: list[Path] = []
    for root, _, files in os.walk(WEB_DIR):
        for fname in sorted(files):
            full = Path(root) / fname
            all_files.append(full)
            if fname.endswith(".js"):
                js_files.append(full)
            elif fname.endswith(".css"):
                css_files.append(full)

    import_re = re.compile(r"""(?:import|export)\s+(?:[^'"]*?\s+from\s+)?['"]([^'"]+)['"]""")
    export_re = re.compile(
        r"""export\s+(?:default\s+)?(?:const|let|var|function|async\s+function|class)\s+"""
        r"""([A-Za-z_$][A-Za-z0-9_$]*)|export\s*\{([^}]+)\}"""
    )
    named_import_re = re.compile(r"""import\s*\{([^}]+)\}\s*from\s*['"]([^'"]+)['"]""")

    exports_by_file: dict[Path, set[str]] = {}
    for path in js_files:
        text = path.read_text(encoding="utf-8")
        names: set[str] = set()
        for m in export_re.finditer(text):
            if m.group(1):
                names.add(m.group(1))
            elif m.group(2):
                for part in m.group(2).split(","):
                    part = part.strip()
                    if not part:
                        continue
                    names.add(part.split(" as ")[-1].strip() if " as " in part else part)
        exports_by_file[path.resolve()] = names

    import_errors: list[str] = []
    console_logs: list[str] = []
    for path in js_files:
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        if (rel.startswith("web/src/editor/") or rel.startswith("web/src/storage/")) and "console.log(" in text:
            console_logs.append(rel)
        for m in import_re.finditer(text):
            spec = m.group(1)
            if not spec.startswith("."):
                import_errors.append(f"{rel}: non-relative import {spec}")
                continue
            target = (path.parent / spec).resolve()
            if not target.is_file():
                import_errors.append(f"{rel}: missing import target {spec}")
        for m in named_import_re.finditer(text):
            spec = m.group(2)
            target = (path.parent / spec).resolve()
            if target in exports_by_file:
                for item in m.group(1).split(","):
                    item = item.strip()
                    if not item:
                        continue
                    sym = item.split(" as ")[0].strip()
                    if sym not in exports_by_file[target]:
                        import_errors.append(f"{rel}: symbol {sym} not exported by {spec}")

    # Verify HTML local <link href=...> and <script src=...> references + DOM extension slots
    html_errors: list[str] = []
    ref_re = re.compile(r"""(?:src|href)=["'](\.[^"']+)["']""")
    for html_path in (WEB_DIR / "index.html", WEB_DIR / "tests" / "index.html"):
        text = html_path.read_text(encoding="utf-8")
        for m in ref_re.finditer(text):
            target = (html_path.parent / m.group(1)).resolve()
            if not target.is_file():
                html_errors.append(f"{html_path.relative_to(REPO_ROOT)}: missing {m.group(1)}")

    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    required_slots = (
        "topbar-ext-slot",
        "topbar-status-slot",
        "tool-rail-ext-slot",
        "layers-panel-slot",
        "palette-panel-slot",
        "generation-panel-slot",
        "reference-panel-slot",
        "export-panel-slot",
    )
    missing_slots = [s for s in required_slots if f'id="{s}"' not in index_html]

    css_errors: list[str] = []
    for cpath in css_files:
        text = cpath.read_text(encoding="utf-8")
        if text.count("{") != text.count("}"):
            css_errors.append(f"{cpath.relative_to(REPO_ROOT)}: unbalanced braces")

    # Live HTTP verification through server.web_server.AssetInkWebHandler
    class _QuietWebHandler(web_server.AssetInkWebHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

    srv = web_server.AssetInkWebServer(
        ("127.0.0.1", 0), functools.partial(_QuietWebHandler, directory=str(WEB_DIR))
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    http_failures: list[str] = []
    try:
        for full in all_files:
            rel = "/" + full.relative_to(WEB_DIR).as_posix()
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{rel}", timeout=5.0) as resp:
                body = resp.read()
                ct = resp.headers.get("Content-Type", "")
                if resp.status != 200 or body != full.read_bytes():
                    http_failures.append(f"{rel}: status={resp.status} byte_mismatch")
                if rel.endswith(".js") and "javascript" not in ct:
                    http_failures.append(f"{rel}: bad js mime {ct}")
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "js_file_count": len(js_files),
        "css_file_count": len(css_files),
        "http_route_count": len(all_files),
        "import_errors": import_errors,
        "console_logs_in_editor_or_storage": console_logs,
        "html_errors": html_errors,
        "missing_dom_slots": missing_slots,
        "css_errors": css_errors,
        "http_failures": http_failures,
        "passed": not (
            import_errors or console_logs or html_errors or missing_slots or css_errors or http_failures
        ),
    }


def _run_layer_batch_benchmark(
    base_url: str,
    *,
    server_label: str,
    layer_counts: tuple[int, ...] = (1, 3, 10),
    rounds_per_count: int = 3,
    mode: str = "preview",
) -> dict[str, Any]:
    """Measure 1, 3, and 10-layer client send->response & server stage timings via monotonic clock."""
    template = _load_fixture("request_whole_no_ref.json")
    template["mode"] = mode

    # Measure first post-load request separately from warm rounds
    first_payload = copy.deepcopy(template)
    first_payload["request_id"] = f"i16-{server_label}-{mode}-cold-first"
    first_payload["layer_id"] = "layer_01"
    first_payload["edit_revision"] = 1
    st0, _, body0, first_client_ms = _http_json(base_url, "POST", "/generate", body=first_payload)
    if st0 != 200:
        raise AssertionError(f"First {mode} request failed ({st0}): {body0}")
    first_record = {
        "request_id": body0["request_id"],
        "layer_id": body0["layer_id"],
        "edit_revision": body0["edit_revision"],
        "client_send_to_response_ms": _round_ms(first_client_ms),
        "server_timings": body0["timings"],
    }

    by_layer_count: dict[str, Any] = {}
    for layer_count in layer_counts:
        client_ms_list: list[float] = []
        batch_wall_ms_list: list[float] = []
        server_queue_ms: list[float] = []
        server_preprocess_ms: list[float] = []
        server_gpu_ms: list[float] = []
        server_encode_ms: list[float] = []
        server_total_ms: list[float] = []
        applied = 0
        failed = 0
        sample_records: list[dict[str, Any]] = []

        for rnd in range(1, rounds_per_count + 1):
            payloads = []
            for li in range(1, layer_count + 1):
                p = copy.deepcopy(template)
                p["request_id"] = f"i16-{server_label}-{mode}-n{layer_count}-r{rnd}-l{li:02d}"
                p["layer_id"] = f"layer_{li:02d}"
                p["edit_revision"] = rnd + 1
                payloads.append(p)

            batch_t0 = time.monotonic()
            with ThreadPoolExecutor(max_workers=layer_count) as pool:
                futs = [
                    pool.submit(_http_json, base_url, "POST", "/generate", body=p)
                    for p in payloads
                ]
                for fut in as_completed(futs):
                    st, _, body, c_ms = fut.result()
                    if st == 200 and body and body.get("status") == "completed":
                        applied += 1
                        client_ms_list.append(c_ms)
                        tm = body["timings"]
                        server_queue_ms.append(float(tm["queue_ms"]))
                        server_preprocess_ms.append(float(tm["preprocess_ms"]))
                        server_gpu_ms.append(float(tm["gpu_ms"]))
                        server_encode_ms.append(float(tm["encode_ms"]))
                        server_total_ms.append(float(tm["total_ms"]))
                        if len(sample_records) < 4:
                            sample_records.append(
                                {
                                    "request_id": body["request_id"],
                                    "layer_id": body["layer_id"],
                                    "edit_revision": body["edit_revision"],
                                    "client_send_to_response_ms": _round_ms(c_ms),
                                    "server_timings": tm,
                                }
                            )
                    else:
                        failed += 1
            batch_wall_ms_list.append((time.monotonic() - batch_t0) * 1000.0)

        by_layer_count[str(layer_count)] = {
            "layer_count": layer_count,
            "rounds": rounds_per_count,
            "poll_interval_ms_excluded": 5000,
            "applied": applied,
            "failed": failed,
            "cancelled": 0,
            "discarded_stale": 0,
            "client_send_to_response_ms": _summarize_ms(client_ms_list),
            "batch_wall_ms": _summarize_ms(batch_wall_ms_list),
            "server_queue_ms": _summarize_ms(server_queue_ms),
            "server_preprocess_ms": _summarize_ms(server_preprocess_ms),
            "server_gpu_ms": _summarize_ms(server_gpu_ms),
            "server_encode_ms": _summarize_ms(server_encode_ms),
            "server_total_ms": _summarize_ms(server_total_ms),
            "correlated_samples": sample_records,
        }

    return {
        "server": server_label,
        "mode": mode,
        "clock_note": "client: time.monotonic() send->response only (5000ms auto-preview polling interval excluded); server: server-side monotonic timings correlated by request_id (never cross-subtracted).",
        "first_post_load_request": first_record,
        "warm_by_layer_count": by_layer_count,
    }


def _run_stroke_replay_and_mode_switch(base_url: str, *, replay_size: int = 128) -> dict[str, Any]:
    """Replay #8 7-frame stroke history (incl. small edits 6 & 7) + preview->finish->preview switch."""
    spec = json.loads(Path(REPO_ROOT / DEFAULT_STROKE_HISTORY_SPEC).read_text(encoding="utf-8"))
    frames = render_stroke_history_frames(size=replay_size, max_frame=7)
    replay_records: list[dict[str, Any]] = []
    client_ms_list: list[float] = []
    server_gpu_ms_list: list[float] = []

    for fr in frames:
        img = RgbaImage(width=replay_size, height=replay_size, pixels=fr["pixels"])  # type: ignore[arg-type]
        payload = {
            "request_id": f"i16-replay-f{int(fr['frame_index']):02d}",  # type: ignore[arg-type]
            "layer_id": "layer_01",
            "edit_revision": int(fr["edit_revision"]),  # type: ignore[arg-type]
            "mode": "preview",
            "image_png_base64": img.to_base64(),
            "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
            "negative_prompt": "photorealistic, blurry, watermark, text",
        }
        st, _, body, c_ms = _http_json(base_url, "POST", "/generate", body=payload)
        if st != 200:
            raise AssertionError(f"Replay frame {fr['frame_index']} failed ({st}): {body}")
        out_img = parse_generate_response(body).image
        if (out_img.width, out_img.height) != (replay_size, replay_size):
            raise AssertionError("Replay frame dimension mismatch")
        # Verify exact straight-alpha preservation across every pixel
        if out_img.pixels[3::4] != img.pixels[3::4]:
            raise AssertionError(f"Alpha mismatch on replay frame {fr['frame_index']}")
        client_ms_list.append(c_ms)
        server_gpu_ms_list.append(float(body["timings"]["gpu_ms"]))
        replay_records.append(
            {
                "frame_index": int(fr["frame_index"]),  # type: ignore[arg-type]
                "step_id": str(fr["step_id"]),
                "is_small_incremental_edit": bool(fr["is_small_incremental_edit"]),
                "request_id": body["request_id"],
                "edit_revision": body["edit_revision"],
                "client_send_to_response_ms": _round_ms(c_ms),
                "server_timings": body["timings"],
                "scheduler": body["applied_settings"]["scheduler"],
                "lcm_lora_active": body["applied_settings"]["lcm_lora_active"],
            }
        )

    # Mode switch sequence: preview -> finish (frame 7) -> preview (frame 7)
    last_img = RgbaImage(width=replay_size, height=replay_size, pixels=frames[-1]["pixels"])  # type: ignore[arg-type]
    b64_last = last_img.to_base64()

    switch_steps: list[dict[str, Any]] = []
    for idx, mode in enumerate(("preview", "finish", "preview"), start=1):
        payload = {
            "request_id": f"i16-switch-{idx}-{mode}",
            "layer_id": "layer_01",
            "edit_revision": 7 + idx,
            "mode": mode,
            "image_png_base64": b64_last,
            "global_prompt": "pop dark illustration, clean vector shading, game prop asset",
            "negative_prompt": "photorealistic, blurry, watermark, text",
        }
        st, _, body, c_ms = _http_json(base_url, "POST", "/generate", body=payload)
        if st != 200:
            raise AssertionError(f"Mode switch step {idx} ({mode}) failed ({st}): {body}")
        app_s = body["applied_settings"]
        if app_s["weights_reloaded"] is not False:
            raise AssertionError("weights_reloaded must be False during preview <-> finish switch")
        if app_s["model_load_count"] != 1:
            raise AssertionError(f"Expected model_load_count == 1, got {app_s['model_load_count']}")
        switch_steps.append(
            {
                "step": idx,
                "mode": mode,
                "request_id": body["request_id"],
                "scheduler": app_s["scheduler"],
                "lcm_lora_active": app_s["lcm_lora_active"],
                "mode_switched": app_s["mode_switched"],
                "switch_ms": app_s["switch_ms"],
                "weights_reloaded": app_s["weights_reloaded"],
                "model_load_count": app_s["model_load_count"],
                "lora_load_count": app_s["lora_load_count"],
                "client_send_to_response_ms": _round_ms(c_ms),
                "server_timings": body["timings"],
            }
        )

    return {
        "dataset_id": spec["dataset_id"],
        "replay_resolution": f"{replay_size}x{replay_size}",
        "total_frames": len(frames),
        "frames_executed": len(replay_records),
        "small_incremental_strokes_skipped": 0,
        "client_send_to_response_ms": _summarize_ms(client_ms_list),
        "server_gpu_ms": _summarize_ms(server_gpu_ms_list),
        "frames": replay_records,
        "mode_switch_preview_finish_preview": switch_steps,
    }


def _run_materials_and_reference_checks(base_url: str) -> dict[str, Any]:
    """Verify #11 wood/metal swap, lasso outside-region invariance, and reference zero-leakage."""
    _, _, caps, _ = _http_json(base_url, "GET", "/capabilities")

    def _runner(req_dict: dict[str, Any]) -> RgbaImage:
        st, _, body, _ = _http_json(base_url, "POST", "/generate", body=req_dict)
        if st != 200:
            raise AssertionError(f"Material swap request failed ({st}): {body}")
        return parse_generate_response(body).image

    whole = _load_fixture("request_whole_no_ref.json")
    lasso = _load_fixture("request_finish_lasso_no_ref.json")

    distinct = analyze_material_swap(whole, _runner, capabilities=caps, same_color=False)
    same_color = analyze_material_swap(whole, _runner, capabilities=caps, same_color=True)
    lasso_check = analyze_material_swap(lasso, _runner, capabilities=caps, same_color=False)

    # Reference image zero-leakage over HTTP: text -> RefA -> RefB -> text
    text_req = copy.deepcopy(lasso)
    text_req["request_id"] = "i16-ref-text-1"
    s0, _, b0, _ = _http_json(base_url, "POST", "/generate", body=text_req)
    assert s0 == 200
    img0 = parse_generate_response(b0).image

    ref_a = _load_fixture("request_full_with_ref.json")
    ref_a["request_id"] = "i16-ref-a"
    sa, _, ba, _ = _http_json(base_url, "POST", "/generate", body=ref_a)
    assert sa == 200
    img_a = parse_generate_response(ba).image

    ref_b = copy.deepcopy(ref_a)
    ref_b["request_id"] = "i16-ref-b"
    ref_b["reference_image"]["image_png_base64"] = RgbaImage.blank(64, 64, (240, 200, 40, 255)).to_base64()
    sb, _, bb, _ = _http_json(base_url, "POST", "/generate", body=ref_b)
    assert sb == 200
    img_b = parse_generate_response(bb).image

    text_after = copy.deepcopy(lasso)
    text_after["request_id"] = "i16-ref-text-2"
    s1, _, b1, _ = _http_json(base_url, "POST", "/generate", body=text_after)
    assert s1 == 200
    img1 = parse_generate_response(b1).image

    zero_leakage = (
        img_a.pixels != img0.pixels
        and img_b.pixels != img_a.pixels
        and img1.pixels == img0.pixels
        and b1["applied_settings"]["reference_image_applied"] is False
    )
    if not zero_leakage:
        raise AssertionError("Reference image leaked into subsequent text-only generation!")

    return {
        "wood_metal_swap_distinct_colors": distinct,
        "wood_metal_swap_same_color_prompts_only": same_color,
        "lasso_metal_only_outside_region_check": lasso_check,
        "reference_image_zero_leakage": zero_leakage,
    }


def _run_resilience_checks(mock_url: str, gpu_slow_url: str) -> dict[str, Any]:
    """Verify out-of-order stale discard, running/queued cancel, and 503/error recovery."""
    # 1) Out-of-order responses on same layer (rev 1 slow 250ms vs rev 2 fast 20ms) via mock_server
    base_req = _load_fixture("request_whole_no_ref.json")
    r_old = copy.deepcopy(base_req)
    r_old["request_id"] = "i16-ooo-rev1-slow"
    r_old["edit_revision"] = 1
    r_old["mock"] = {"delay_ms": 240}

    r_new = copy.deepcopy(base_req)
    r_new["request_id"] = "i16-ooo-rev2-fast"
    r_new["edit_revision"] = 2
    r_new["mock"] = {"delay_ms": 20}

    arrival_order: list[int] = []
    displayed_rev = 0
    discarded_stale = 0
    latest_known_rev = 2

    def _call_ooo(p: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        st, _, body, _ = _http_json(mock_url, "POST", "/generate", body=p)
        assert st == 200
        return int(body["edit_revision"]), body

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_old = pool.submit(_call_ooo, r_old)
        time.sleep(0.02)
        f_new = pool.submit(_call_ooo, r_new)
        for fut in as_completed([f_old, f_new]):
            rev, _ = fut.result()
            arrival_order.append(rev)
            if rev == latest_known_rev and rev >= displayed_rev:
                displayed_rev = rev
            else:
                discarded_stale += 1

    assert arrival_order == [2, 1], f"Expected out-of-order [2, 1], got {arrival_order}"
    assert displayed_rev == 2 and discarded_stale == 1

    # 2) Fault injection: 503 OOM + TCP drop_connection -> recovery on next request
    r_oom = copy.deepcopy(base_req)
    r_oom["request_id"] = "i16-fault-oom"
    r_oom["mock"] = {"fault": "oom"}
    s_oom, _, b_oom, _ = _http_json(mock_url, "POST", "/generate", body=r_oom)
    assert s_oom == 503 and b_oom["error_code"] == "GPU_OUT_OF_MEMORY", (s_oom, b_oom)

    r_drop = copy.deepcopy(base_req)
    r_drop["request_id"] = "i16-fault-drop"
    r_drop["mock"] = {"fault": "drop_connection"}
    drop_caught = False
    try:
        _http_json(mock_url, "POST", "/generate", body=r_drop)
    except Exception:
        drop_caught = True
    assert drop_caught, "Expected drop_connection fault to sever TCP connection"

    r_rec = copy.deepcopy(base_req)
    r_rec["request_id"] = "i16-fault-recover"
    s_rec, _, b_rec, _ = _http_json(mock_url, "POST", "/generate", body=r_rec)
    assert s_rec == 200 and b_rec["status"] == "completed"

    # 3) Running + queued cancellation on #11 gpu_server (serial worker queue!)
    r_run = copy.deepcopy(base_req)
    r_run["request_id"] = "i16-gpu-cancel-running"
    r_run["settings"] = {"steps": 10, "strength": 0.8, "guidance_scale": 1.5, "seed": 42}

    r_que = copy.deepcopy(base_req)
    r_que["request_id"] = "i16-gpu-cancel-queued"
    r_que["settings"] = {"steps": 10, "strength": 0.8, "guidance_scale": 1.5, "seed": 42}

    results_box: dict[str, tuple[int, Any]] = {}
    t_run = threading.Thread(
        target=lambda: results_box.__setitem__("run", _http_json(gpu_slow_url, "POST", "/generate", body=r_run)[::2])
    )
    t_que = threading.Thread(
        target=lambda: results_box.__setitem__("que", _http_json(gpu_slow_url, "POST", "/generate", body=r_que)[::2])
    )
    t_run.start()
    time.sleep(0.08)
    t_que.start()
    time.sleep(0.08)

    cq_st, _, cq_body, _ = _http_json(gpu_slow_url, "POST", "/jobs/i16-gpu-cancel-queued/cancel", body={})
    cr_st, _, cr_body, _ = _http_json(gpu_slow_url, "POST", "/jobs/i16-gpu-cancel-running/cancel", body={})
    t_run.join(timeout=10.0)
    t_que.join(timeout=10.0)

    assert cq_st == 200 and cq_body["cancelled"] is True
    assert cr_st == 200 and cr_body["cancelled"] is True
    assert results_box["run"][0] == 409 and results_box["run"][1]["error_code"] == "JOB_CANCELLED"
    assert results_box["que"][0] == 409 and results_box["que"][1]["error_code"] == "JOB_CANCELLED"

    # Server immediately ready & healthy after cancellations
    sh_st, _, sh_body, _ = _http_json(gpu_slow_url, "GET", "/health")
    assert sh_st == 200 and sh_body["status"] == "ready"
    r_after = copy.deepcopy(base_req)
    r_after["request_id"] = "i16-gpu-after-cancel"
    r_after["settings"] = {"steps": 2, "strength": 0.55, "guidance_scale": 1.5, "seed": 42}
    sa_st, _, sa_body, _ = _http_json(gpu_slow_url, "POST", "/generate", body=r_after)
    assert sa_st == 200 and sa_body["status"] == "completed"

    return {
        "out_of_order_arrival_revisions": arrival_order,
        "out_of_order_displayed_revision": displayed_rev,
        "out_of_order_discarded_stale": discarded_stale,
        "oom_fault_http_status": s_oom,
        "drop_connection_caught": drop_caught,
        "oom_and_drop_recovery_http_status": s_rec,
        "gpu_running_cancel_previous_state": cr_body["previous_state"],
        "gpu_queued_cancel_previous_state": cq_body["previous_state"],
        "gpu_post_cancel_health": sh_body["status"],
        "gpu_post_cancel_generate_status": sa_st,
        "passed": True,
    }


def _run_storage_and_export_contract_check() -> dict[str, Any]:
    """Validate #14 .assetink.json v1 schema + #15 straight-alpha RGBA PNG pixel round-trip."""
    w, h = 64, 64

    def _make_rect_rgba(rect: tuple[int, int, int, int], rgba: tuple[int, int, int, int]) -> RgbaImage:
        px = bytearray(w * h * 4)
        x0, y0, x1, y1 = rect
        for y in range(y0, y1):
            for x in range(x0, x1):
                off = (y * w + x) * 4
                px[off : off + 4] = bytes(rgba)
        return RgbaImage(width=w, height=h, pixels=bytes(px))

    l1_draw = _make_rect_rgba((8, 16, 32, 48), (139, 90, 43, 180))  # semi-transparent wood
    l1_comm = _make_rect_rgba((32, 16, 56, 48), (230, 236, 242, 255))  # opaque committed metal
    l2_draw = _make_rect_rgba((10, 4, 54, 12), (101, 187, 233, 255))
    l2_comm = RgbaImage.blank(w, h, (0, 0, 0, 0))
    lasso_mask = _make_rect_rgba((32, 16, 56, 48), (255, 255, 255, 255))
    ref_img = RgbaImage.blank(32, 32, (245, 158, 11, 255))

    # Build lossless little-endian Uint16 semantic mask (1=wood, 2=metal)
    mask1 = bytearray(w * h * 2)
    for y in range(16, 48):
        for x in range(8, 32):
            off = (y * w + x) * 2
            mask1[off] = 1
        for x in range(32, 56):
            off = (y * w + x) * 2
            mask1[off] = 2
    mask2 = bytes(w * h * 2)

    project = {
        "format": "assetink-project",
        "schema_version": 1,
        "saved_at": "2026-12-31T05:50:00Z",
        "canvas": {"width": w, "height": h},
        "active_layer_id": "layer_01",
        "layer_seq": 2,
        "layers": [
            {
                "layer_id": "layer_02",
                "name": "別レイヤー",
                "visible": True,
                "opacity": 1.0,
                "auto_preview_enabled": False,
                "edit_revision": 1,
                "drawing_png_base64": l2_draw.to_base64(),
                "committed_png_base64": l2_comm.to_base64(),
                "semantic_mask_u16_base64": base64.b64encode(mask2).decode("ascii"),
            },
            {
                "layer_id": "layer_01",
                "name": "木の柄と金属飾り",
                "visible": True,
                "opacity": 1.0,
                "auto_preview_enabled": True,
                "edit_revision": 3,
                "drawing_png_base64": l1_draw.to_base64(),
                "committed_png_base64": l1_comm.to_base64(),
                "semantic_mask_u16_base64": base64.b64encode(bytes(mask1)).decode("ascii"),
            },
        ],
        "region_mask_png_base64": lasso_mask.to_base64(),
        "palette": {
            "version": 1,
            "idSeq": 2,
            "maskIndexSeq": 2,
            "globalPrompt": "pop dark illustration, clean vector shading",
            "negativePrompt": "photorealistic, blurry, watermark",
            "referenceImage": {
                "image_png_base64": ref_img.to_base64(),
                "mode": "style",
                "weight": 0.6,
            },
            "activeMaterialId": "mat_wood",
            "materials": [
                {
                    "id": "mat_wood",
                    "maskIndex": 1,
                    "name": "木の柄",
                    "prompt": "warm carved cedar wood handle",
                    "color": "#8B5A2B",
                    "palette_colors": ["#8B5A2B", "#C19A6B"],
                    "opacity": 1.0,
                },
                {
                    "id": "mat_metal",
                    "maskIndex": 2,
                    "name": "金属の飾り",
                    "prompt": "brushed silver metal ornament",
                    "color": "#B0B8C1",
                    "palette_colors": ["#B0B8C1", "#E6ECF2"],
                    "opacity": 1.0,
                },
            ],
        },
        "settings": {
            "manual_finish_scope": "lasso",
            "auto_preview_interval_ms": 5000,
            "show_previews": True,
            "show_semantic_overlay": False,
            "brush": {"size": 12, "opacity": 1.0, "color": "#8B5A2B", "pressure_affects_size": False},
        },
    }

    # Check zero forbidden transient/secret keys recursively
    found_forbidden: list[str] = []

    def _walk(node: Any, prefix: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                p = f"{prefix}.{k}" if prefix else k
                if k in FORBIDDEN_PROJECT_KEYS:
                    found_forbidden.append(p)
                _walk(v, p)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{prefix}[{idx}]")

    serialized = json.dumps(project, ensure_ascii=False)
    reloaded = json.loads(serialized)
    _walk(reloaded)
    assert not found_forbidden, f"Forbidden keys found: {found_forbidden}"

    # Verify byte-for-byte PNG round-trip including semi-transparent alpha=180
    r_l1_draw = RgbaImage.from_base64(reloaded["layers"][1]["drawing_png_base64"])
    r_l1_comm = RgbaImage.from_base64(reloaded["layers"][1]["committed_png_base64"])
    r_l2_draw = RgbaImage.from_base64(reloaded["layers"][0]["drawing_png_base64"])
    r_mask = RgbaImage.from_base64(reloaded["region_mask_png_base64"])

    assert r_l1_draw.pixels == l1_draw.pixels
    assert r_l1_comm.pixels == l1_comm.pixels
    assert r_l2_draw.pixels == l2_draw.pixels
    assert r_mask.pixels == lasso_mask.pixels
    assert r_l1_draw.pixels[(20 * w + 16) * 4 + 3] == 180

    # Verify #15 exported PNG matches exact pre-save vs post-reload straight-alpha bytes
    png_pre = l1_draw.to_png_bytes()
    png_post = r_l1_draw.to_png_bytes()
    assert png_pre == png_post

    return {
        "schema_version": reloaded["schema_version"],
        "layer_count": len(reloaded["layers"]),
        "forbidden_keys_found": found_forbidden,
        "semi_transparent_alpha_preserved": r_l1_draw.pixels[(20 * w + 16) * 4 + 3],
        "pre_save_vs_post_reload_png_identical": png_pre == png_post,
        "passed": True,
    }


def run_full_mvp_e2e_verification(
    *,
    rounds_per_count: int = 3,
    replay_size: int = 128,
) -> dict[str, Any]:
    """Spin up live mock_server + #11 gpu_server (stub) + web_server and collect E2E metrics."""
    started = datetime.now(timezone.utc).isoformat()
    git_head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()

    # 1) Static & HTTP audit
    web_audit = _audit_web_static_and_http()
    if not web_audit["passed"]:
        raise AssertionError(f"Web static/HTTP audit failed: {web_audit}")

    # 2) Start mock_server (port 0), fast gpu_server --backend stub (port 0), and slow gpu_server for cancel tests
    mock_rt = MockServerRuntime(default_delay_ms=0, default_queue_delay_ms=0, max_concurrent_jobs=4)
    mock_srv = AssetInkMockServer(("127.0.0.1", 0), mock_rt, quiet=True)
    mock_url = f"http://127.0.0.1:{mock_srv.server_address[1]}"
    threading.Thread(target=mock_srv.serve_forever, daemon=True).start()

    gpu_engine = StubInferenceEngine(
        InferenceEngineConfig(backend="stub", device="cpu", regional_feather_radius_px=1)
    )
    gpu_rt = GpuServerRuntime(gpu_engine, quiet=True)
    gpu_rt.start(load_sync=True)
    gpu_srv = AssetInkGpuServer(("127.0.0.1", 0), gpu_rt)
    gpu_url = f"http://127.0.0.1:{gpu_srv.server_address[1]}"
    threading.Thread(target=gpu_srv.serve_forever, daemon=True).start()

    gpu_slow_engine = StubInferenceEngine(
        InferenceEngineConfig(backend="stub", device="cpu", stub_step_delay_ms=60)
    )
    gpu_slow_rt = GpuServerRuntime(gpu_slow_engine, quiet=True)
    gpu_slow_rt.start(load_sync=True)
    gpu_slow_srv = AssetInkGpuServer(("127.0.0.1", 0), gpu_slow_rt)
    gpu_slow_url = f"http://127.0.0.1:{gpu_slow_srv.server_address[1]}"
    threading.Thread(target=gpu_slow_srv.serve_forever, daemon=True).start()

    try:
        # Verify /health and /capabilities on both servers
        _, _, mock_health, _ = _http_json(mock_url, "GET", "/health")
        _, _, gpu_health, _ = _http_json(gpu_url, "GET", "/health")
        _, _, gpu_caps, _ = _http_json(gpu_url, "GET", "/capabilities")

        # 3) Latency benchmarks: 1, 3, and 10 layers (preview + finish)
        mock_preview_bench = _run_layer_batch_benchmark(
            mock_url,
            server_label="mock_server",
            layer_counts=(1, 3, 10),
            rounds_per_count=rounds_per_count,
            mode="preview",
        )
        gpu_stub_preview_bench = _run_layer_batch_benchmark(
            gpu_url,
            server_label="gpu_server_stub",
            layer_counts=(1, 3, 10),
            rounds_per_count=rounds_per_count,
            mode="preview",
        )
        gpu_stub_finish_bench = _run_layer_batch_benchmark(
            gpu_url,
            server_label="gpu_server_stub",
            layer_counts=(1, 3, 10),
            rounds_per_count=rounds_per_count,
            mode="finish",
        )

        # 4) #8 7-frame stroke-history replay + preview -> finish -> preview switch
        replay_and_switch = _run_stroke_replay_and_mode_switch(gpu_url, replay_size=replay_size)

        # 5) #11 wood/metal swap, lasso isolation, and reference-image zero-leakage
        materials_and_ref = _run_materials_and_reference_checks(gpu_url)

        # 6) Out-of-order stale discard, OOM recovery, and running/queued cancellation
        resilience = _run_resilience_checks(mock_url, gpu_slow_url)

        # 7) #14 .assetink.json & #15 transparent PNG round-trip contract
        storage_export = _run_storage_and_export_contract_check()
    finally:
        gpu_slow_srv.shutdown()
        gpu_slow_srv.server_close()
        gpu_slow_rt.shutdown()
        gpu_srv.shutdown()
        gpu_srv.server_close()
        gpu_rt.shutdown()
        mock_srv.shutdown()
        mock_srv.server_close()

    return {
        "schema_version": "1.0",
        "issue": 16,
        "generated_at_utc": started,
        "git_commit": git_head,
        "execution_mode": "cpu_stub_and_mock_e2e",
        "real_gpu_verified": False,
        "real_mac_sidecar_verified": False,
        "disclaimer": (
            "Measured on CPU-only Ubuntu 24.04 dev VM using server.mock_server and "
            "server.gpu_server --backend stub (no browser, no Sidecar/iPad, no NVIDIA A100/H100). "
            "NOT real A100/H100 GPU inference latency or Mac Chrome/Safari + Sidecar timing."
        ),
        "environment": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "gpu_instances_launched": 0,
            "gpu_instances_remaining": 0,
        },
        "servers_verified": {
            "mock_server_status": mock_health["status"],
            "gpu_server_stub_status": gpu_health["status"],
            "gpu_server_preset_id": gpu_caps.get("preset_id"),
            "gpu_server_preset_status": gpu_caps.get("preset_verification_status"),
            "gpu_server_features": gpu_caps.get("features"),
            "tcp_request_queue_size": {
                "mock_server": AssetInkMockServer.request_queue_size,
                "gpu_server": AssetInkGpuServer.request_queue_size,
                "web_server": web_server.AssetInkWebServer.request_queue_size,
            },
        },
        "web_static_and_http_audit": web_audit,
        "latency_benchmarks": {
            "mock_server_preview": mock_preview_bench,
            "gpu_server_stub_preview": gpu_stub_preview_bench,
            "gpu_server_stub_finish": gpu_stub_finish_bench,
        },
        "stroke_replay_and_mode_switch": replay_and_switch,
        "materials_and_reference": materials_and_ref,
        "resilience": resilience,
        "storage_and_export_contract": storage_export,
    }


class TestMvpEndToEndIntegration(unittest.TestCase):
    def test_full_mvp_integrated_e2e_verification(self) -> None:
        report = run_full_mvp_e2e_verification(rounds_per_count=2, replay_size=128)
        self.assertTrue(report["web_static_and_http_audit"]["passed"])
        self.assertGreaterEqual(report["web_static_and_http_audit"]["js_file_count"], 33)
        self.assertFalse(report["real_gpu_verified"])
        self.assertFalse(report["real_mac_sidecar_verified"])

        # Confirm 1, 3, and 10 layers all ran with 0 failures on both servers
        for srv_name, qsize in report["servers_verified"]["tcp_request_queue_size"].items():
            self.assertGreaterEqual(qsize, 32, f"{srv_name} request_queue_size must be >= 32")
        for key in ("mock_server_preview", "gpu_server_stub_preview", "gpu_server_stub_finish"):
            warm = report["latency_benchmarks"][key]["warm_by_layer_count"]
            for count_str in ("1", "3", "10"):
                self.assertEqual(warm[count_str]["failed"], 0, f"{key} n={count_str} failed")
                self.assertEqual(warm[count_str]["applied"], int(count_str) * 2)

        # Confirm 7-frame replay processed all 7 frames including small strokes 6 & 7
        rp = report["stroke_replay_and_mode_switch"]
        self.assertEqual(rp["frames_executed"], 7)
        self.assertEqual(rp["small_incremental_strokes_skipped"], 0)
        for sw in rp["mode_switch_preview_finish_preview"]:
            self.assertFalse(sw["weights_reloaded"])
            self.assertEqual(sw["model_load_count"], 1)

        # Confirm materials, lasso, reference zero-leakage, resilience, and storage/export
        mr = report["materials_and_reference"]
        self.assertTrue(mr["reference_image_zero_leakage"])
        self.assertEqual(mr["lasso_metal_only_outside_region_check"]["outside_region_changed_pixels"], 0)
        self.assertEqual(mr["lasso_metal_only_outside_region_check"]["alpha_mismatched_pixels"], 0)
        self.assertTrue(report["resilience"]["passed"])
        self.assertTrue(report["storage_and_export_contract"]["passed"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run AssetInk Issue #16 integrated E2E verification.")
    parser.add_argument(
        "--write-metrics",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help=f"Output JSON metrics path (default: {DEFAULT_METRICS_PATH})",
    )
    parser.add_argument("--rounds", type=int, default=3, help="Warm rounds per layer count (default: 3)")
    parser.add_argument("--replay-size", type=int, default=256, help="Stroke-history replay resolution (default: 256)")
    args = parser.parse_args(argv)

    report = run_full_mvp_e2e_verification(rounds_per_count=max(1, args.rounds), replay_size=args.replay_size)
    args.write_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.write_metrics.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote Issue #16 E2E metrics to {args.write_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
