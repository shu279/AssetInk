"""Live HTTP burst regression tests for Issue #108 StreamPreview server path.

Spins up an ephemeral ``python3 -B -m server.gpu_server --backend stub --enable-stream-preview``
process and exercises realistic mid-stroke bursts, ``pen_up_final`` handoffs,
multi-layer and ``POST /stream/reset`` project-switch isolation, and thin-stroke /
eraser non-skipping over real HTTP/1.1.

Run with:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/api/test_stream_preview_live_108.py -v
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import unittest
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from server.png_codec import RgbaImage, decode_png_rgba, encode_png_rgba

_NO_PROXY_OPENER = build_opener(ProxyHandler({}))


REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | bytes | None = None,
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    data: bytes | None
    headers: dict[str, str] = {}
    if isinstance(payload, bytes):
        data = payload
        headers["Content-Type"] = "application/json"
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    else:
        data = None

    req = Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return int(resp.status), json.loads(body) if body else {}
    except HTTPError as exc:
        body = exc.read().decode("utf-8")
        return int(exc.code), json.loads(body) if body else {}


def _make_canvas(width: int = 64, height: int = 64) -> bytearray:
    return bytearray(width * height * 4)


def _draw_rect(
    buf: bytearray,
    width: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgba: tuple[int, int, int, int],
) -> None:
    r, g, b, a = rgba
    for y in range(y0, y1):
        for x in range(x0, x1):
            idx = (y * width + x) * 4
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
            buf[idx + 3] = a


def _encode_canvas_b64(buf: bytearray, width: int = 64, height: int = 64) -> str:
    png_bytes = encode_png_rgba(RgbaImage(width=width, height=height, pixels=bytes(buf)))
    return base64.b64encode(png_bytes).decode("ascii")


def _decode_response_rgba(resp: dict[str, Any]) -> RgbaImage:
    png_bytes = base64.b64decode(resp["image_png_base64"])
    return decode_png_rgba(png_bytes)


def _make_generate_payload(
    *,
    request_id: str,
    image_b64: str,
    layer_id: str = "layer_01",
    edit_revision: int = 1,
    mode: str = "preview",
    phase: str | None = "stroke_stream",
    stream_mode: str | None = "stream_diffusion",
    prompt: str = "carved dark oak wood handle, painterly game asset",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "request_id": request_id,
        "mode": mode,
        "layer_id": layer_id,
        "edit_revision": edit_revision,
        "image_png_base64": image_b64,
        "global_prompt": prompt,
        "negative_prompt": "blurry, watermark",
        "settings": {
            "steps": 4 if mode == "preview" else 10,
            "strength": 0.55,
            "guidance_scale": 1.5,
            "seed": 42,
        },
    }
    if phase is not None:
        payload["phase"] = phase
    if stream_mode is not None:
        payload["stream_mode"] = stream_mode
    return payload


class TestStreamPreviewLive108(unittest.TestCase):
    """End-to-end live HTTP burst regression suite against ephemeral gpu_server."""

    _proc: subprocess.Popen[bytes] | None = None
    _base_url: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        port = _find_free_port()
        cls._base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cls._proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "server.gpu_server",
                "--backend",
                "stub",
                "--enable-stream-preview",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--wait-ready",
                "--quiet",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        deadline = time.monotonic() + 20.0
        last_err: str = ""
        while time.monotonic() < deadline:
            if cls._proc.poll() is not None:
                stderr_out = (
                    cls._proc.stderr.read().decode("utf-8", errors="replace")
                    if cls._proc.stderr is not None
                    else ""
                )
                raise RuntimeError(
                    f"gpu_server exited early with code {cls._proc.returncode}: {stderr_out}"
                )
            try:
                status, body = _http_json(cls._base_url, "GET", "/health", timeout=1.0)
                if status == 200 and body.get("status") == "ready" and body.get("model_loaded") is True:
                    break
            except (URLError, OSError, TimeoutError) as exc:
                last_err = str(exc)
            time.sleep(0.05)
        else:
            cls.tearDownClass()
            raise RuntimeError(f"Timed out waiting for gpu_server /health: {last_err}")

        # Reset stream state before each test suite run
        status, caps = _http_json(cls._base_url, "GET", "/capabilities")
        if status != 200 or not caps.get("features", {}).get("stream_diffusion"):
            cls.tearDownClass()
            raise AssertionError(f"Expected stream_diffusion capability enabled, got: {caps}")

    @classmethod
    def tearDownClass(cls) -> None:
        proc = cls._proc
        cls._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        if proc.stderr is not None:
            proc.stderr.close()

    def setUp(self) -> None:
        status, body = _http_json(
            self._base_url,
            "POST",
            "/stream/reset",
            {"reason": "test_setup", "clear_prompt_cache": True},
        )
        self.assertEqual(status, 200, f"Failed to reset stream state in setUp: {body}")

    def test_1_rapid_8_frame_stroke_burst_and_pen_up_final(self) -> None:
        """8 rapid stroke_stream frames + pen_up_final: monotonic revisions, RGBA alpha==0 bg, zero rollback."""
        buf = _make_canvas(64, 64)
        emitted_revisions: list[int] = []
        stream_epochs: list[int] = []

        for rev in range(1, 9):
            # Grow stroke across frames 1..8
            _draw_rect(buf, 64, 10 + rev * 4, 20, 14 + rev * 4, 42, (120 + rev * 10, 75, 45, 255))
            img_b64 = _encode_canvas_b64(buf)
            payload = _make_generate_payload(
                request_id=f"burst-stroke-{rev}",
                image_b64=img_b64,
                layer_id="layer_burst",
                edit_revision=rev,
                mode="preview",
                phase="stroke_stream",
                stream_mode="stream_diffusion",
            )
            status, body = _http_json(self._base_url, "POST", "/generate", payload)
            self.assertEqual(status, 200, f"Frame {rev} failed: {body}")

            applied = body["applied_settings"]
            self.assertTrue(applied["stream_preview_applied"], f"Frame {rev} did not use stream preview")
            self.assertFalse(applied["stream_skipped"], f"Frame {rev} unexpectedly skipped")
            self.assertEqual(applied["stream_phase"], "stroke_stream")

            emitted_rev = int(applied["stream_emitted_edit_revision"])
            if emitted_revisions:
                self.assertGreaterEqual(
                    emitted_rev,
                    emitted_revisions[-1],
                    f"Stale rollback detected: {emitted_rev} < {emitted_revisions[-1]}",
                )
            emitted_revisions.append(emitted_rev)
            stream_epochs.append(int(applied["stream_epoch"]))

            out_img = _decode_response_rgba(body)
            self.assertEqual((out_img.width, out_img.height), (64, 64))
            # Transparent background preserved
            self.assertEqual(out_img.get_pixel(0, 0)[3], 0)
            self.assertEqual(out_img.get_pixel(63, 63)[3], 0)
            # Stroke interior has opaque alpha
            self.assertEqual(out_img.get_pixel(15, 25)[3], 255)

        # All 8 stroke frames should stay in the same stream epoch
        self.assertEqual(len(set(stream_epochs)), 1)

        # Out-of-order stale frame (edit_revision=3 < 8) must NOT roll back output
        stale_payload = _make_generate_payload(
            request_id="burst-stroke-stale",
            image_b64=_encode_canvas_b64(buf),
            layer_id="layer_burst",
            edit_revision=3,
            mode="preview",
            phase="stroke_stream",
            stream_mode="stream_diffusion",
        )
        stale_status, stale_body = _http_json(self._base_url, "POST", "/generate", stale_payload)
        self.assertEqual(stale_status, 200)
        stale_applied = stale_body["applied_settings"]
        self.assertTrue(stale_applied["stream_skipped"])
        self.assertEqual(stale_applied["stream_skipped_reason"], "stale_edit_revision")
        self.assertGreaterEqual(
            int(stale_applied["stream_emitted_edit_revision"]),
            emitted_revisions[-1],
        )

        # Immediately follow with pen_up_final
        final_payload = _make_generate_payload(
            request_id="burst-pen-up-final",
            image_b64=_encode_canvas_b64(buf),
            layer_id="layer_burst",
            edit_revision=8,
            mode="preview",
            phase="pen_up_final",
            stream_mode="stream_diffusion",
        )
        fin_status, fin_body = _http_json(self._base_url, "POST", "/generate", final_payload)
        self.assertEqual(fin_status, 200, f"pen_up_final failed: {fin_body}")
        fin_applied = fin_body["applied_settings"]
        self.assertFalse(fin_applied["stream_preview_applied"])
        self.assertEqual(fin_applied["stream_phase"], "pen_up_final")
        self.assertEqual(int(fin_body["edit_revision"]), 8)
        self.assertGreater(int(fin_applied["stream_epoch"]), stream_epochs[-1])

        fin_img = _decode_response_rgba(fin_body)
        self.assertEqual((fin_img.width, fin_img.height), (64, 64))
        self.assertEqual(fin_img.get_pixel(0, 0)[3], 0)
        self.assertEqual(fin_img.get_pixel(44, 30)[3], 255)

    def test_2_multi_layer_and_project_switch_reset_isolation(self) -> None:
        """Mid-stroke layer switch and POST /stream/reset project switch have zero pixel/state leakage."""
        # Project A, Layer 1: draw only in top-left quadrant [4..20, 4..20]
        buf_l1 = _make_canvas(64, 64)
        _draw_rect(buf_l1, 64, 4, 4, 20, 20, (220, 60, 40, 255))
        for rev in (1, 2, 3):
            p_l1 = _make_generate_payload(
                request_id=f"iso-l1-{rev}",
                image_b64=_encode_canvas_b64(buf_l1),
                layer_id="layer_01",
                edit_revision=rev,
            )
            st, body = _http_json(self._base_url, "POST", "/generate", p_l1)
            self.assertEqual(st, 200)
            self.assertTrue(body["applied_settings"]["stream_preview_applied"])
            epoch_l1 = int(body["applied_settings"]["stream_epoch"])

        # Mid-stroke switch to Layer 2: draw only in bottom-right quadrant [40..58, 40..58]
        buf_l2 = _make_canvas(64, 64)
        _draw_rect(buf_l2, 64, 40, 40, 58, 58, (40, 140, 220, 255))
        p_l2 = _make_generate_payload(
            request_id="iso-l2-1",
            image_b64=_encode_canvas_b64(buf_l2),
            layer_id="layer_02",
            edit_revision=1,
        )
        st2, body2 = _http_json(self._base_url, "POST", "/generate", p_l2)
        self.assertEqual(st2, 200)
        applied2 = body2["applied_settings"]
        self.assertTrue(applied2["stream_preview_applied"])
        self.assertGreater(int(applied2["stream_epoch"]), epoch_l1)
        self.assertEqual(int(applied2["stream_emitted_edit_revision"]), 1)

        out_l2 = _decode_response_rgba(body2)
        # Layer 1's region must remain completely transparent in Layer 2 output
        self.assertEqual(out_l2.get_pixel(10, 10), (0, 0, 0, 0))
        # Layer 2's region must be drawn
        self.assertEqual(out_l2.get_pixel(48, 48)[3], 255)

        # Explicit project switch via POST /stream/reset
        rst_status, rst_body = _http_json(
            self._base_url,
            "POST",
            "/stream/reset",
            {"reason": "project_switch", "clear_prompt_cache": True},
        )
        self.assertEqual(rst_status, 200)
        self.assertEqual(rst_body["status"], "reset")
        self.assertEqual(rst_body["reason"], "project_switch")
        self.assertGreater(int(rst_body["stream_epoch"]), int(applied2["stream_epoch"]))

        # Project B starts on layer_01 with edit_revision=1 in center [24..36, 24..36]
        buf_proj_b = _make_canvas(64, 64)
        _draw_rect(buf_proj_b, 64, 24, 24, 36, 36, (80, 200, 110, 255))
        p_proj_b = _make_generate_payload(
            request_id="iso-proj-b-1",
            image_b64=_encode_canvas_b64(buf_proj_b),
            layer_id="layer_01",
            edit_revision=1,
            prompt="emerald crystal flask, painterly game asset",
        )
        stb, bodyb = _http_json(self._base_url, "POST", "/generate", p_proj_b)
        self.assertEqual(stb, 200)
        applied_b = bodyb["applied_settings"]
        self.assertTrue(applied_b["stream_preview_applied"])
        self.assertEqual(int(applied_b["stream_emitted_edit_revision"]), 1)
        self.assertGreater(int(applied_b["stream_epoch"]), int(applied2["stream_epoch"]))

        out_b = _decode_response_rgba(bodyb)
        # Neither Project A layer_01 nor layer_02 pixels may leak into Project B
        self.assertEqual(out_b.get_pixel(10, 10), (0, 0, 0, 0))
        self.assertEqual(out_b.get_pixel(48, 48), (0, 0, 0, 0))
        self.assertEqual(out_b.get_pixel(30, 30)[3], 255)

    def test_3_thin_stroke_and_eraser_never_skipped(self) -> None:
        """Thin 1px stroke and small eraser edits must never be similarity-skipped."""
        buf = _make_canvas(64, 64)
        _draw_rect(buf, 64, 16, 16, 48, 48, (150, 100, 70, 255))

        # Frame 1: base stroke
        st1, b1 = _http_json(
            self._base_url,
            "POST",
            "/generate",
            _make_generate_payload(
                request_id="thin-1",
                image_b64=_encode_canvas_b64(buf),
                layer_id="layer_thin",
                edit_revision=1,
            ),
        )
        self.assertEqual(st1, 200)
        self.assertFalse(b1["applied_settings"]["stream_skipped"])
        self.assertFalse(b1["applied_settings"]["similarity_skip_enabled"])

        # Frame 2: single 1px thin stroke detail
        _draw_rect(buf, 64, 8, 32, 16, 33, (255, 255, 255, 255))
        st2, b2 = _http_json(
            self._base_url,
            "POST",
            "/generate",
            _make_generate_payload(
                request_id="thin-2",
                image_b64=_encode_canvas_b64(buf),
                layer_id="layer_thin",
                edit_revision=2,
            ),
        )
        self.assertEqual(st2, 200)
        self.assertTrue(b2["applied_settings"]["stream_preview_applied"])
        self.assertFalse(b2["applied_settings"]["stream_skipped"])
        self.assertFalse(b2["applied_settings"]["similarity_skip_enabled"])

        # Frame 3: small eraser stroke clearing a 2x2 patch inside the rectangle
        _draw_rect(buf, 64, 30, 30, 32, 32, (0, 0, 0, 0))
        st3, b3 = _http_json(
            self._base_url,
            "POST",
            "/generate",
            _make_generate_payload(
                request_id="eraser-3",
                image_b64=_encode_canvas_b64(buf),
                layer_id="layer_thin",
                edit_revision=3,
            ),
        )
        self.assertEqual(st3, 200)
        self.assertTrue(b3["applied_settings"]["stream_preview_applied"])
        self.assertFalse(b3["applied_settings"]["stream_skipped"])

        out3 = _decode_response_rgba(b3)
        self.assertEqual(out3.get_pixel(0, 0)[3], 0)

    def test_4_duplicate_revision_coalesced_and_final_commit_never_dropped(self) -> None:
        """Duplicate mid-stroke revision coalesces, while final commit at same revision runs."""
        buf = _make_canvas(64, 64)
        _draw_rect(buf, 64, 18, 18, 46, 46, (180, 120, 70, 255))
        img_b64 = _encode_canvas_b64(buf)

        st1, b1 = _http_json(
            self._base_url,
            "POST",
            "/generate",
            _make_generate_payload(
                request_id="coal-1",
                image_b64=img_b64,
                layer_id="layer_coal",
                edit_revision=5,
            ),
        )
        self.assertEqual(st1, 200)
        self.assertFalse(b1["applied_settings"]["stream_skipped"])

        st2, b2 = _http_json(
            self._base_url,
            "POST",
            "/generate",
            _make_generate_payload(
                request_id="coal-2",
                image_b64=img_b64,
                layer_id="layer_coal",
                edit_revision=5,
            ),
        )
        self.assertEqual(st2, 200)
        self.assertTrue(b2["applied_settings"]["stream_skipped"])

        st_fin, b_fin = _http_json(
            self._base_url,
            "POST",
            "/generate",
            _make_generate_payload(
                request_id="coal-final",
                image_b64=img_b64,
                layer_id="layer_coal",
                edit_revision=5,
                mode="finish",
                phase="pen_up_final",
                stream_mode=None,
            ),
        )
        self.assertEqual(st_fin, 200)
        self.assertFalse(b_fin["applied_settings"]["stream_preview_applied"])
        self.assertFalse(b_fin["applied_settings"].get("stream_skipped", False))
        out_fin = _decode_response_rgba(b_fin)
        self.assertEqual(out_fin.get_pixel(0, 0)[3], 0)
        self.assertEqual(out_fin.get_pixel(30, 30)[3], 255)


if __name__ == "__main__":
    unittest.main()
