"""Regression tests for Issue #75 / #72: `--preview-preset` and `--enable-texture-prior` CLI flags.

Verifies:
1. CLI defaults (`preview_preset == "lcm_default"`, `enable_texture_prior == False`).
2. CLI parsing for `--preview-preset nonlcm_karras_fast`, `--preview-preset nonlcm_karras_detail`,
   `--enable-texture-prior`, and rejection of invalid `--preview-preset` values.
3. Forwarding of `preview_preset` and `enable_texture_prior` in `create_engine_from_config`
   for `diffusers` and clean handling for `stub`.
4. `GpuServerRuntime.health_snapshot()` exposes `preview_preset` and `texture_prior_enabled`
   non-blockingly with backward-compatible defaults.
5. Ephemeral `python3 -m server.gpu_server --backend stub --preview-preset nonlcm_karras_fast
   --enable-texture-prior` `/health` returns HTTP 200 with `preview_preset == "nonlcm_karras_fast"`
   and `texture_prior_enabled is True`.
"""

from __future__ import annotations

import contextlib
from io import StringIO
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from typing import Any
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from server.gpu_server import (
    GpuServerRuntime,
    build_arg_parser,
    create_engine_from_config,
)
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import DEFAULT_PREVIEW_PRESET, VALID_PREVIEW_PRESETS
from server.inference.stub_engine import StubInferenceEngine

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_get_json(url: str, *, timeout: float = 2.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _wait_for_health_200(base_url: str, *, timeout_s: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            status, body = _http_get_json(f"{base_url}/health", timeout=1.0)
            if status == 200:
                return body
        except Exception as exc:
            last_err = exc
        time.sleep(0.05)
    raise AssertionError(f"Server at {base_url} did not return /health 200 within {timeout_s}s: {last_err}")


class TestPreviewPresetCli75(unittest.TestCase):
    def test_01_cli_defaults_and_parsing(self) -> None:
        parser = build_arg_parser()

        args_default = parser.parse_args([])
        self.assertEqual(args_default.preview_preset, DEFAULT_PREVIEW_PRESET)
        self.assertEqual(args_default.preview_preset, "lcm_default")
        self.assertFalse(args_default.enable_texture_prior)

        args_fast = parser.parse_args(["--preview-preset", "nonlcm_karras_fast"])
        self.assertEqual(args_fast.preview_preset, "nonlcm_karras_fast")
        self.assertFalse(args_fast.enable_texture_prior)

        args_detail = parser.parse_args(
            ["--preview-preset", "nonlcm_karras_detail", "--enable-texture-prior"]
        )
        self.assertEqual(args_detail.preview_preset, "nonlcm_karras_detail")
        self.assertTrue(args_detail.enable_texture_prior)

        with contextlib.redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["--preview-preset", "invalid_preset"])
            self.assertNotEqual(ctx.exception.code, 0)

    def test_02_runtime_health_snapshot_defaults_and_overrides(self) -> None:
        stub_engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime_default = GpuServerRuntime(stub_engine, quiet=True)
        runtime_default.start(load_sync=True)
        try:
            status, body = runtime_default.health_snapshot()
            self.assertEqual(status, 200)
            self.assertEqual(body["preview_preset"], "lcm_default")
            self.assertIs(body["texture_prior_enabled"], False)
        finally:
            runtime_default.shutdown()

        runtime_custom = GpuServerRuntime(
            stub_engine,
            preview_preset="nonlcm_karras_detail",
            enable_texture_prior=True,
            quiet=True,
        )
        runtime_custom.start(load_sync=True)
        try:
            status, body = runtime_custom.health_snapshot()
            self.assertEqual(status, 200)
            self.assertEqual(body["preview_preset"], "nonlcm_karras_detail")
            self.assertIs(body["texture_prior_enabled"], True)
        finally:
            runtime_custom.shutdown()

        with self.assertRaises(ValueError):
            GpuServerRuntime(stub_engine, preview_preset="nonexistent_preset", quiet=True)

    def test_03_create_engine_from_config_forwarding(self) -> None:
        stub_cfg = InferenceEngineConfig(backend="stub", device="cpu")
        stub_eng = create_engine_from_config(
            stub_cfg,
            preview_preset="nonlcm_karras_fast",
            enable_texture_prior=True,
        )
        self.assertIsInstance(stub_eng, StubInferenceEngine)

        diffusers_cfg = InferenceEngineConfig(backend="diffusers", device="cuda")
        with patch("server.gpu_server.DiffusersInferenceEngine") as mock_diffusers_cls:
            create_engine_from_config(
                diffusers_cfg,
                preload_ip_adapter=True,
                preview_preset="nonlcm_karras_fast",
                enable_texture_prior=True,
            )
            mock_diffusers_cls.assert_called_once_with(
                diffusers_cfg,
                preload_ip_adapter=True,
                preview_preset="nonlcm_karras_fast",
                enable_texture_prior=True,
            )

    def test_04_ephemeral_cli_server_health_reports_flags(self) -> None:
        self.assertIn("lcm_default", VALID_PREVIEW_PRESETS)
        self.assertIn("nonlcm_karras_fast", VALID_PREVIEW_PRESETS)
        self.assertIn("nonlcm_karras_detail", VALID_PREVIEW_PRESETS)

        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "-m",
                "server.gpu_server",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--backend",
                "stub",
                "--preview-preset",
                "nonlcm_karras_fast",
                "--enable-texture-prior",
                "--quiet",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            body = _wait_for_health_200(base_url, timeout_s=10.0)
            self.assertEqual(body["preview_preset"], "nonlcm_karras_fast")
            self.assertIs(body["texture_prior_enabled"], True)
            self.assertIn("prompt_embed_cache", body)
            self.assertIsInstance(body["prompt_embed_cache"], dict)
            self.assertIn("hits", body["prompt_embed_cache"])
            self.assertIn("misses", body["prompt_embed_cache"])
            self.assertIn("entries", body["prompt_embed_cache"])
            self.assertIn("maxsize", body["prompt_embed_cache"])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
