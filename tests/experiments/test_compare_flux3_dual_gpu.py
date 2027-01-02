"""Tests for updated Issue #159 engineering & reporting requirements in `experiments/compare_flux3_dual_gpu.py`.

Covers:
1. Elimination of hardcoded "H100" headings in CPU dry-run and NVIDIA A100 summaries
   (including `--tracks sdxl_1gpu_baseline,flux3_1gpu`).
2. Pre-flight Hugging Face gated-repo access check (`probe_hf_model_access` and `--check-access`)
   with mocked HTTP 401 GatedRepo vs HTTP 200 OK, plus automatic guard on `--backend flux3`.
3. Raw-vs-Transparent & Game-Display-Size evaluation panel emission (`*_eval_panel.png`)
   with mock provisional backdrop vs `--game-bg-image`.
4. Per-asset verdict ledger accounting (`usable_as_is` / `needs_touchup` / `unusable`)
   where `needs_touchup` is strictly excluded from `usable_pass_count`.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
from typing import Any
import unittest
from unittest import mock
import urllib.error

from experiments.compare_flux3_dual_gpu import (
    _resolve_hf_token,
    build_asset_eval_panel,
    classify_asset_verdict,
    format_hardware_label,
    main as cli_main,
    probe_flux3_access_bundle,
    probe_hf_model_access,
    render_summary_markdown,
    resolve_provenance_revisions,
    run_flux3_dual_gpu_comparison,
    summarize_verdict_ledger,
)
from experiments.hf_revision import resolve_hf_commit_hash
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    DEFAULT_FLUX3_PUP_MODEL_ID,
)
from server.png_codec import RgbaImage

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "compare_flux3_dual_gpu.py"


def _run_cli(args: list[str], *, offline: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    else:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)
    return subprocess.run(
        [sys.executable, "-B", str(CLI_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60.0,
    )


class TestIssue159HardwareHeadings(unittest.TestCase):
    def test_cpu_dry_run_1gpu_tracks_has_no_hardcoded_h100_headings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i159_no_h100_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--dry-run",
                    "--size",
                    "32",
                    "--seeds",
                    "42",
                    "--fixtures",
                    "wood_metal_prop",
                    "--ref-conditions",
                    "no_ref",
                    "--tracks",
                    "sdxl_1gpu_baseline,flux3_1gpu",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")

            self.assertEqual(manifest["hardware_label"], "CPU dry-run")
            self.assertNotIn("H100", summary)
            self.assertIn("CPU dry-run", summary)
            self.assertIn("## CPU dry-run Track Summary", summary)
            self.assertNotIn("H100", manifest["disclaimer"] or "")

    def test_a100_summary_uses_detected_a100_label_and_no_h100(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i159_a100_") as td:
            out_dir = Path(td) / "run"
            manifest = run_flux3_dual_gpu_comparison(
                backend="dry-run",
                device="cpu",
                size=32,
                seeds=(42,),
                fixtures=("wood_metal_prop",),
                ref_conditions=("no_ref",),
                tracks=("sdxl_1gpu_baseline", "flux3_1gpu"),
                output_dir=out_dir,
            )
            simulated_a100 = dict(manifest)
            simulated_a100["real_gpu_verified"] = True
            simulated_a100["execution_mode"] = "gpu_diffusers"
            simulated_a100["gpu_device_name"] = "NVIDIA A100-SXM4-80GB"
            simulated_a100["hardware_label"] = format_hardware_label(
                is_real_gpu=True, gpu_device_name="NVIDIA A100-SXM4-80GB"
            )

            summary = render_summary_markdown(
                simulated_a100, tracks=("sdxl_1gpu_baseline", "flux3_1gpu")
            )
            self.assertIn("NVIDIA A100-SXM4-80GB", summary)
            self.assertIn("## NVIDIA A100-SXM4-80GB Track Summary", summary)
            self.assertNotIn("H100", summary)


class TestIssue159HfAccessProbe(unittest.TestCase):
    def test_probe_hf_model_access_401_gated_repo(self) -> None:
        http_err = urllib.error.HTTPError(
            url="https://huggingface.co/black-forest-labs/flux-3-image-klein/resolve/main/model_index.json",
            code=401,
            msg="Unauthorized",
            hdrs={"X-Error-Code": "GatedRepo"},  # type: ignore[arg-type]
            fp=io.BytesIO(b"GatedRepo"),
        )
        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}, clear=False):
            with mock.patch("urllib.request.urlopen", side_effect=http_err):
                res = probe_hf_model_access("black-forest-labs/flux-3-image-klein")

        self.assertFalse(res["accessible"])
        self.assertEqual(res["http_status"], 401)
        self.assertTrue(res["gated"])
        self.assertEqual(res["error_code"], "GatedRepo")
        self.assertIn("401", res["message"])

    def test_probe_hf_model_access_200_ok(self) -> None:
        fake_resp = mock.MagicMock()
        fake_resp.status = 200
        fake_resp.__enter__.return_value = fake_resp
        fake_resp.__exit__.return_value = False

        with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}, clear=False):
            with mock.patch("urllib.request.urlopen", return_value=fake_resp):
                res = probe_hf_model_access("black-forest-labs/flux-3-image-klein")

        self.assertTrue(res["accessible"])
        self.assertEqual(res["http_status"], 200)
        self.assertFalse(res["gated"])
        self.assertIsNone(res["error_code"])

    def test_cli_check_access_returns_nonzero_on_gated_401_and_zero_on_200(self) -> None:
        with mock.patch(
            "experiments.compare_flux3_dual_gpu.probe_hf_model_access",
            return_value={
                "accessible": False,
                "http_status": 401,
                "gated": True,
                "error_code": "GatedRepo",
                "message": "Access denied (HTTP 401 GatedRepo)",
            },
        ):
            rc_fail = cli_main(["--check-access"])
            self.assertNotEqual(rc_fail, 0)

        with mock.patch(
            "experiments.compare_flux3_dual_gpu.probe_hf_model_access",
            return_value={
                "accessible": True,
                "http_status": 200,
                "gated": False,
                "error_code": None,
                "message": "Repository accessible.",
            },
        ):
            rc_ok = cli_main(["--check-access"])
            self.assertEqual(rc_ok, 0)

    def test_backend_flux3_runs_access_guard_when_not_local_files_only(self) -> None:
        fake_avail = mock.MagicMock(ready=True, cuda_device_count=1)
        with tempfile.TemporaryDirectory(prefix="assetink_i159_guard_") as td:
            with mock.patch(
                "experiments.compare_flux3_dual_gpu.probe_flux3_runtime",
                return_value=fake_avail,
            ), mock.patch(
                "experiments.compare_flux3_dual_gpu.probe_hf_model_access",
                return_value={
                    "accessible": False,
                    "http_status": 403,
                    "gated": True,
                    "error_code": "GatedRepo",
                    "message": "403 GatedRepo",
                },
            ) as mocked_probe:
                with self.assertRaises(RuntimeError) as ctx:
                    run_flux3_dual_gpu_comparison(
                        backend="flux3",
                        device="cuda",
                        size=32,
                        seeds=(42,),
                        fixtures=("wood_metal_prop",),
                        ref_conditions=("no_ref",),
                        tracks=("flux3_1gpu",),
                        local_files_only=False,
                        output_dir=Path(td) / "run",
                    )
                mocked_probe.assert_called_once()
                self.assertIn("GatedRepo", str(ctx.exception))


class TestIssue159EvalPanelsAndVerdictLedger(unittest.TestCase):
    def test_eval_panel_emitted_with_4_columns_and_mock_vs_real_backdrop(self) -> None:
        sample = RgbaImage.blank(32, 32, (200, 120, 80, 255))
        panel_mock = build_asset_eval_panel(sample, tile_size=48)
        self.assertEqual(panel_mock.width, 8 + 4 * (48 + 8))
        self.assertEqual(panel_mock.height, 8 + 16 + 48 + 8)

        with tempfile.TemporaryDirectory(prefix="assetink_i159_panels_") as td:
            root = Path(td)
            bg_path = root / "game_bg.png"
            bg_path.write_bytes(RgbaImage.blank(32, 32, (40, 90, 50, 255)).to_png_bytes())

            out_mock = root / "mock_run"
            m_mock = run_flux3_dual_gpu_comparison(
                backend="dry-run",
                size=32,
                seeds=(42, 101),
                fixtures=("wood_metal_prop",),
                ref_conditions=("no_ref",),
                tracks=("sdxl_1gpu_baseline",),
                output_dir=out_mock,
            )
            self.assertEqual(m_mock["game_backdrop_kind"], "mock_provisional_backdrop")
            eval_panels = [p for p in m_mock["artifacts"]["png_files"] if p.endswith("_eval_panel.png")]
            self.assertGreaterEqual(len(eval_panels), 1)
            for rel in eval_panels:
                self.assertTrue((out_mock / rel).is_file())

            out_real = root / "real_bg_run"
            m_real = run_flux3_dual_gpu_comparison(
                backend="dry-run",
                size=32,
                seeds=(42,),
                fixtures=("wood_metal_prop",),
                ref_conditions=("no_ref",),
                tracks=("sdxl_1gpu_baseline",),
                game_bg_image=bg_path,
                output_dir=out_real,
            )
            self.assertEqual(m_real["game_backdrop_kind"], "real_game_screenshot")

    def test_verdict_ledger_excludes_needs_touchup_from_usable_pass(self) -> None:
        v_usable, r_usable = classify_asset_verdict(
            status="completed", accepted=True, output_present=True
        )
        self.assertEqual(v_usable, "usable_as_is")
        self.assertEqual(r_usable, [])

        v_touchup, r_touchup = classify_asset_verdict(
            status="completed",
            accepted=True,
            output_present=True,
            alpha_fringe_pixels=12,
        )
        self.assertEqual(v_touchup, "needs_touchup")
        self.assertIn("alpha_fringe_pixels=12", r_touchup)

        v_unusable, _ = classify_asset_verdict(
            status="completed",
            accepted=True,
            output_present=True,
            outside_lasso_changed=5,
        )
        self.assertEqual(v_unusable, "unusable")

        ledger = summarize_verdict_ledger(
            [
                {
                    "track_id": "flux3_1gpu",
                    "fixture_id": "wood_metal_prop",
                    "ref_condition": "no_ref",
                    "seed": 42,
                    "verdict": "usable_as_is",
                    "reasons": [],
                },
                {
                    "track_id": "flux3_1gpu",
                    "fixture_id": "wood_metal_prop",
                    "ref_condition": "no_ref",
                    "seed": 101,
                    "verdict": "needs_touchup",
                    "reasons": ["alpha_fringe_pixels=12"],
                },
                {
                    "track_id": "flux3_1gpu",
                    "fixture_id": "floral_lace_parasol",
                    "ref_condition": "no_ref",
                    "seed": 42,
                    "verdict": "unusable",
                    "reasons": ["lace_transparent_hole_mismatches=3"],
                },
            ]
        )
        self.assertFalse(ledger["needs_touchup_counts_as_pass"])
        self.assertEqual(ledger["total_samples"], 3)
        self.assertEqual(ledger["usable_as_is_count"], 1)
        self.assertEqual(ledger["needs_touchup_count"], 1)
        self.assertEqual(ledger["unusable_count"], 1)
        # Strictly 1 usable pass (needs_touchup is NOT counted!)
        self.assertEqual(ledger["usable_pass_count"], 1)
        self.assertAlmostEqual(ledger["usable_pass_rate"], round(1 / 3, 4))
        self.assertEqual(len(ledger["by_subject"]["wood_metal_prop"]["failures"]), 1)
        self.assertEqual(len(ledger["by_subject"]["floral_lace_parasol"]["failures"]), 1)


def _make_http_error(
    url: str,
    code: int,
    *,
    x_error_code: str | None = None,
    body: bytes = b"",
) -> urllib.error.HTTPError:
    hdrs: dict[str, str] = {}
    if x_error_code is not None:
        hdrs["X-Error-Code"] = x_error_code
    return urllib.error.HTTPError(
        url=url,
        code=code,
        msg=f"HTTP {code}",
        hdrs=hdrs,  # type: ignore[arg-type]
        fp=io.BytesIO(body),
    )


def _make_ok_response(status: int = 200) -> mock.MagicMock:
    resp = mock.MagicMock()
    resp.status = status
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def _clean_hf_token_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HF_TOKEN_PATH",
            "HF_HOME",
            "XDG_CACHE_HOME",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        )
    }
    env["HF_HUB_OFFLINE"] = "0"
    if extra:
        env.update(extra)
    return env


class TestIssue159HfTokenResolutionAndModularProbe(unittest.TestCase):
    def test_resolve_hf_token_from_env_vars(self) -> None:
        with mock.patch.dict(
            os.environ,
            _clean_hf_token_env({"HF_TOKEN": "hf_env_primary_159"}),
            clear=True,
        ):
            tok, src = _resolve_hf_token()
            self.assertEqual(tok, "hf_env_primary_159")
            self.assertEqual(src, "env:HF_TOKEN")

        with mock.patch.dict(
            os.environ,
            _clean_hf_token_env({"HUGGING_FACE_HUB_TOKEN": "hf_env_legacy_159"}),
            clear=True,
        ):
            tok, src = _resolve_hf_token()
            self.assertEqual(tok, "hf_env_legacy_159")
            self.assertEqual(src, "env:HUGGING_FACE_HUB_TOKEN")

    def test_resolve_hf_token_from_mocked_huggingface_hub_get_token(self) -> None:
        fake_hub = types.SimpleNamespace(get_token=lambda: "  hf_hub_api_token_159  ")
        with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True):
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                tok, src = _resolve_hf_token()
        self.assertEqual(tok, "hf_hub_api_token_159")
        self.assertEqual(src, "huggingface_hub")

    def test_resolve_hf_token_from_hf_auth_login_token_files(self) -> None:
        no_hub = types.SimpleNamespace(get_token=lambda: None)
        with tempfile.TemporaryDirectory(prefix="assetink_i159_tokfiles_") as td:
            root = Path(td)
            fake_home = root / "home"
            fake_home.mkdir()

            # 1. HF_TOKEN_PATH
            explicit_tok = root / "explicit_token"
            explicit_tok.write_text("\n  hf_from_token_path_159  \n", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                _clean_hf_token_env({"HF_TOKEN_PATH": str(explicit_tok)}),
                clear=True,
            ), mock.patch.dict(sys.modules, {"huggingface_hub": no_hub}), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ):
                tok, src = _resolve_hf_token()
                self.assertEqual(tok, "hf_from_token_path_159")
                self.assertEqual(src, "token_file")

            # 2. HF_HOME/token
            hf_home = root / "hf_home"
            hf_home.mkdir()
            (hf_home / "token").write_text("hf_from_hf_home_159\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                _clean_hf_token_env({"HF_HOME": str(hf_home)}),
                clear=True,
            ), mock.patch.dict(sys.modules, {"huggingface_hub": no_hub}), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ):
                tok, src = _resolve_hf_token()
                self.assertEqual(tok, "hf_from_hf_home_159")
                self.assertEqual(src, "token_file")

            # 3. XDG_CACHE_HOME/huggingface/token
            xdg_cache = root / "xdg_cache"
            (xdg_cache / "huggingface").mkdir(parents=True)
            (xdg_cache / "huggingface" / "token").write_text(
                "hf_from_xdg_cache_159\n", encoding="utf-8"
            )
            with mock.patch.dict(
                os.environ,
                _clean_hf_token_env({"XDG_CACHE_HOME": str(xdg_cache)}),
                clear=True,
            ), mock.patch.dict(sys.modules, {"huggingface_hub": no_hub}), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ):
                tok, src = _resolve_hf_token()
                self.assertEqual(tok, "hf_from_xdg_cache_159")
                self.assertEqual(src, "token_file")

            # 4. ~/.cache/huggingface/token
            (fake_home / ".cache" / "huggingface").mkdir(parents=True)
            (fake_home / ".cache" / "huggingface" / "token").write_text(
                "hf_from_home_cache_159\n", encoding="utf-8"
            )
            seen_auth_headers: list[str | None] = []

            def _fake_urlopen(req: Any, timeout: float = 10.0) -> Any:
                _ = timeout
                seen_auth_headers.append(req.get_header("Authorization"))
                return _make_ok_response(200)

            with mock.patch.dict(
                os.environ, _clean_hf_token_env(), clear=True
            ), mock.patch.dict(sys.modules, {"huggingface_hub": no_hub}), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                tok, src = _resolve_hf_token()
                self.assertEqual(tok, "hf_from_home_cache_159")
                self.assertEqual(src, "token_file")
                res = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
                self.assertTrue(res["accessible"])
                self.assertTrue(res["token_present"])
                self.assertEqual(res["token_source"], "token_file")
                self.assertEqual(seen_auth_headers, ["Bearer hf_from_home_cache_159"])

    def test_probe_prefers_modular_model_index_and_falls_back_to_model_index(self) -> None:
        # Case A: modular_model_index.json is HTTP 200 while model_index.json is 404 EntryNotFound
        seen_urls_a: list[str] = []

        def _urlopen_modular(req: Any, timeout: float = 10.0) -> Any:
            _ = timeout
            seen_urls_a.append(req.full_url)
            if req.full_url.endswith("/modular_model_index.json"):
                return _make_ok_response(200)
            raise _make_http_error(req.full_url, 404, x_error_code="EntryNotFound")

        with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=_urlopen_modular):
                res_mod = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)

        self.assertTrue(res_mod["accessible"])
        self.assertTrue(res_mod["auth_ok"])
        self.assertTrue(res_mod["file_found"])
        self.assertEqual(res_mod["index_file"], "modular_model_index.json")
        self.assertEqual(res_mod["pipeline_architecture"], "modular")
        self.assertEqual(len(seen_urls_a), 1)

        # Case B: modular_model_index.json returns 404 EntryNotFound, fallback model_index.json returns 200
        seen_urls_b: list[str] = []

        def _urlopen_legacy(req: Any, timeout: float = 10.0) -> Any:
            _ = timeout
            seen_urls_b.append(req.full_url)
            if req.full_url.endswith("/modular_model_index.json"):
                raise _make_http_error(req.full_url, 404, x_error_code="EntryNotFound")
            if req.full_url.endswith("/model_index.json"):
                return _make_ok_response(200)
            raise AssertionError(f"Unexpected URL: {req.full_url}")

        with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True):
            with mock.patch("urllib.request.urlopen", side_effect=_urlopen_legacy):
                res_leg = probe_hf_model_access("stabilityai/stable-diffusion-xl-base-1.0")

        self.assertTrue(res_leg["accessible"])
        self.assertTrue(res_leg["auth_ok"])
        self.assertTrue(res_leg["file_found"])
        self.assertEqual(res_leg["index_file"], "model_index.json")
        self.assertEqual(res_leg["pipeline_architecture"], "diffusers")
        self.assertEqual(res_leg["missing_files"], ["modular_model_index.json"])
        self.assertEqual(len(seen_urls_b), 2)

    def test_probe_distinguishes_auth_errors_repo_not_found_and_index_file_missing(self) -> None:
        no_hub = types.SimpleNamespace(get_token=lambda: None)
        with tempfile.TemporaryDirectory(prefix="assetink_i159_emptyhome_") as td:
            empty_home = Path(td)

            # 1. HTTP 401 without token -> AuthRequired (auth_ok=False)
            with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch.dict(
                sys.modules, {"huggingface_hub": no_hub}
            ), mock.patch("pathlib.Path.home", return_value=empty_home), mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=10.0: (_ for _ in ()).throw(
                    _make_http_error(req.full_url, 401)
                ),
            ):
                res_auth_req = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
            self.assertFalse(res_auth_req["accessible"])
            self.assertFalse(res_auth_req["auth_ok"])
            self.assertEqual(res_auth_req["error_code"], "AuthRequired")
            self.assertEqual(res_auth_req["http_status"], 401)

            # 2. HTTP 401 WITH token (no gated header) -> AuthError (auth_ok=False)
            with mock.patch.dict(
                os.environ,
                _clean_hf_token_env({"HF_TOKEN": "hf_invalid_tok_159"}),
                clear=True,
            ), mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=10.0: (_ for _ in ()).throw(
                    _make_http_error(req.full_url, 401)
                ),
            ):
                res_auth_err = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
            self.assertFalse(res_auth_err["accessible"])
            self.assertFalse(res_auth_err["auth_ok"])
            self.assertEqual(res_auth_err["error_code"], "AuthError")

            # 3. HTTP 403 -> GatedRepo (auth_ok=False, gated=True)
            with mock.patch.dict(
                os.environ,
                _clean_hf_token_env({"HF_TOKEN": "hf_valid_not_accepted_159"}),
                clear=True,
            ), mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=10.0: (_ for _ in ()).throw(
                    _make_http_error(req.full_url, 403, x_error_code="GatedRepo")
                ),
            ):
                res_gated = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
            self.assertFalse(res_gated["accessible"])
            self.assertFalse(res_gated["auth_ok"])
            self.assertTrue(res_gated["gated"])
            self.assertEqual(res_gated["error_code"], "GatedRepo")

            # 4. HTTP 404 RepoNotFound -> auth_ok=False, error_code="RepoNotFound"
            with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch.dict(
                sys.modules, {"huggingface_hub": no_hub}
            ), mock.patch("pathlib.Path.home", return_value=empty_home), mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=10.0: (_ for _ in ()).throw(
                    _make_http_error(req.full_url, 404, x_error_code="RepoNotFound")
                ),
            ):
                res_no_repo = probe_hf_model_access("black-forest-labs/does-not-exist-159")
            self.assertFalse(res_no_repo["accessible"])
            self.assertFalse(res_no_repo["auth_ok"])
            self.assertFalse(res_no_repo["file_found"])
            self.assertEqual(res_no_repo["error_code"], "RepoNotFound")

            # 5a. Accessible repo (config.json 200) missing BOTH modular_model_index.json and model_index.json
            def _urlopen_cfg_200(req: Any, timeout: float = 10.0) -> Any:
                _ = timeout
                if req.full_url.endswith("/config.json"):
                    return _make_ok_response(200)
                raise _make_http_error(req.full_url, 404, x_error_code="EntryNotFound")

            with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch(
                "urllib.request.urlopen", side_effect=_urlopen_cfg_200
            ):
                res_idx_cfg = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
            self.assertFalse(res_idx_cfg["accessible"])
            self.assertTrue(res_idx_cfg["auth_ok"])
            self.assertFalse(res_idx_cfg["file_found"])
            self.assertEqual(res_idx_cfg["error_code"], "IndexFileMissing")
            self.assertEqual(
                res_idx_cfg["missing_files"],
                ["modular_model_index.json", "model_index.json"],
            )

            # 5b. Accessible repo (config.json 404, /api/models/ 200) missing BOTH index files
            def _urlopen_api_200(req: Any, timeout: float = 10.0) -> Any:
                _ = timeout
                if "/api/models/" in req.full_url:
                    return _make_ok_response(200)
                raise _make_http_error(req.full_url, 404, x_error_code="EntryNotFound")

            with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch(
                "urllib.request.urlopen", side_effect=_urlopen_api_200
            ):
                res_idx_api = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
            self.assertFalse(res_idx_api["accessible"])
            self.assertTrue(res_idx_api["auth_ok"])
            self.assertFalse(res_idx_api["file_found"])
            self.assertEqual(res_idx_api["error_code"], "IndexFileMissing")

    def test_probe_flux3_access_bundle_and_cli_check_access_main_and_pup(self) -> None:
        # 1. Both main (modular_model_index.json) and PUP (config.json) succeed
        probed_urls: list[str] = []

        def _urlopen_both_ok(req: Any, timeout: float = 10.0) -> Any:
            _ = timeout
            probed_urls.append(req.full_url)
            if f"/{DEFAULT_FLUX3_MODEL_ID}/resolve/main/modular_model_index.json" in req.full_url:
                return _make_ok_response(200)
            if f"/{DEFAULT_FLUX3_PUP_MODEL_ID}/resolve/main/config.json" in req.full_url:
                return _make_ok_response(200)
            raise _make_http_error(req.full_url, 404, x_error_code="EntryNotFound")

        with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch(
            "urllib.request.urlopen", side_effect=_urlopen_both_ok
        ):
            bundle_ok = probe_flux3_access_bundle(DEFAULT_FLUX3_MODEL_ID)
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc_ok = cli_main(["--check-access"])

        self.assertTrue(bundle_ok["accessible"])
        self.assertEqual(bundle_ok["index_file"], "modular_model_index.json")
        self.assertEqual(bundle_ok["pipeline_architecture"], "modular")
        self.assertIn("prompt_upsampler", bundle_ok["companion_models"])
        self.assertTrue(bundle_ok["companion_models"]["prompt_upsampler"]["accessible"])
        self.assertEqual(rc_ok, 0)
        cli_payload = json.loads(stdout_buf.getvalue())
        self.assertTrue(cli_payload["accessible"])
        self.assertEqual(
            cli_payload["companion_models"]["prompt_upsampler"]["model_id"],
            DEFAULT_FLUX3_PUP_MODEL_ID,
        )

        # 2. Main succeeds, PUP fails with 403 GatedRepo -> bundle & CLI fail
        def _urlopen_pup_gated(req: Any, timeout: float = 10.0) -> Any:
            _ = timeout
            if f"/{DEFAULT_FLUX3_MODEL_ID}/resolve/main/modular_model_index.json" in req.full_url:
                return _make_ok_response(200)
            if f"/{DEFAULT_FLUX3_PUP_MODEL_ID}/" in req.full_url:
                raise _make_http_error(req.full_url, 403, x_error_code="GatedRepo")
            raise _make_http_error(req.full_url, 404, x_error_code="EntryNotFound")

        with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch(
            "urllib.request.urlopen", side_effect=_urlopen_pup_gated
        ):
            bundle_fail = probe_flux3_access_bundle(DEFAULT_FLUX3_MODEL_ID)
            stdout_fail = io.StringIO()
            with contextlib.redirect_stdout(stdout_fail):
                rc_fail = cli_main(["--check-access"])

        self.assertFalse(bundle_fail["accessible"])
        self.assertFalse(bundle_fail["auth_ok"])
        self.assertTrue(bundle_fail["gated"])
        self.assertEqual(bundle_fail["error_code"], "GatedRepo")
        self.assertFalse(bundle_fail["companion_models"]["prompt_upsampler"]["accessible"])
        self.assertEqual(rc_fail, 2)
        self.assertFalse(json.loads(stdout_fail.getvalue())["accessible"])

        # 3. --flux3-disable-prompt-upsampler skips PUP completely even when PUP would 403!
        seen_skip_urls: list[str] = []

        def _urlopen_skip_pup(req: Any, timeout: float = 10.0) -> Any:
            _ = timeout
            seen_skip_urls.append(req.full_url)
            if f"/{DEFAULT_FLUX3_MODEL_ID}/resolve/main/modular_model_index.json" in req.full_url:
                return _make_ok_response(200)
            raise AssertionError(f"PUP should not be probed when disabled: {req.full_url}")

        with mock.patch.dict(os.environ, _clean_hf_token_env(), clear=True), mock.patch(
            "urllib.request.urlopen", side_effect=_urlopen_skip_pup
        ):
            stdout_skip = io.StringIO()
            with contextlib.redirect_stdout(stdout_skip):
                rc_skip = cli_main(["--check-access", "--flux3-disable-prompt-upsampler"])

        self.assertEqual(rc_skip, 0)
        skip_payload = json.loads(stdout_skip.getvalue())
        self.assertTrue(skip_payload["accessible"])
        self.assertNotIn("companion_models", skip_payload)
        self.assertTrue(all(DEFAULT_FLUX3_PUP_MODEL_ID not in u for u in seen_skip_urls))

    def test_strict_zero_secret_leakage_via_env_and_token_file(self) -> None:
        env_sentinel = "hf_SENTINEL_ENV_TOKEN_NEVER_LEAK_15999"
        file_sentinel = "hf_SENTINEL_FILE_TOKEN_NEVER_LEAK_15988"
        no_hub = types.SimpleNamespace(get_token=lambda: None)

        def _assert_no_secret(sentinel: str, *blobs: str) -> None:
            for blob in blobs:
                self.assertNotIn(sentinel, blob)

        # Scenario A: sentinel via HF_TOKEN across 200, 401/403, NetworkError echoing token, CLI & RuntimeError
        with mock.patch.dict(
            os.environ,
            _clean_hf_token_env({"HF_TOKEN": env_sentinel}),
            clear=True,
        ):
            # A1. 200 OK
            with mock.patch("urllib.request.urlopen", return_value=_make_ok_response(200)):
                res_ok = probe_flux3_access_bundle(DEFAULT_FLUX3_MODEL_ID)
                out_ok, err_ok = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_ok), contextlib.redirect_stderr(err_ok):
                    cli_main(["--check-access"])
            _assert_no_secret(env_sentinel, json.dumps(res_ok), out_ok.getvalue(), err_ok.getvalue())

            # A2. 401 GatedRepo + CLI + run_flux3_dual_gpu_comparison RuntimeError
            err_401 = lambda req, timeout=10.0: (_ for _ in ()).throw(
                _make_http_error(req.full_url, 401, x_error_code=f"GatedRepo:{env_sentinel}")
            )
            with mock.patch("urllib.request.urlopen", side_effect=err_401):
                res_401 = probe_flux3_access_bundle(DEFAULT_FLUX3_MODEL_ID)
                out_401, err_buf_401 = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_401), contextlib.redirect_stderr(err_buf_401):
                    rc = cli_main(["--check-access"])
                self.assertEqual(rc, 2)

                fake_avail = mock.MagicMock(ready=True, cuda_device_count=1)
                with tempfile.TemporaryDirectory(prefix="assetink_i159_noleak_") as td:
                    with mock.patch(
                        "experiments.compare_flux3_dual_gpu.probe_flux3_runtime",
                        return_value=fake_avail,
                    ):
                        with self.assertRaises(RuntimeError) as ctx:
                            run_flux3_dual_gpu_comparison(
                                backend="flux3",
                                device="cuda",
                                size=32,
                                seeds=(42,),
                                fixtures=("wood_metal_prop",),
                                ref_conditions=("no_ref",),
                                tracks=("flux3_1gpu",),
                                local_files_only=False,
                                output_dir=Path(td) / "run",
                            )
            _assert_no_secret(
                env_sentinel,
                json.dumps(res_401),
                out_401.getvalue(),
                err_buf_401.getvalue(),
                str(ctx.exception),
            )

            # A3. NetworkError whose underlying exception tries to include the token
            with mock.patch(
                "urllib.request.urlopen",
                side_effect=urllib.error.URLError(f"proxy rejected Bearer {env_sentinel}"),
            ):
                res_net = probe_hf_model_access(DEFAULT_FLUX3_MODEL_ID)
            self.assertEqual(res_net["error_code"], "NetworkError")
            _assert_no_secret(env_sentinel, json.dumps(res_net))

        # Scenario B: sentinel via HF_TOKEN_PATH token file
        with tempfile.TemporaryDirectory(prefix="assetink_i159_tokleak_") as td:
            tok_file = Path(td) / "hf_token"
            tok_file.write_text(f"{file_sentinel}\n", encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                _clean_hf_token_env({"HF_TOKEN_PATH": str(tok_file)}),
                clear=True,
            ), mock.patch.dict(sys.modules, {"huggingface_hub": no_hub}), mock.patch(
                "urllib.request.urlopen",
                side_effect=lambda req, timeout=10.0: (_ for _ in ()).throw(
                    _make_http_error(req.full_url, 403, x_error_code="GatedRepo")
                ),
            ):
                res_file = probe_flux3_access_bundle(DEFAULT_FLUX3_MODEL_ID)
                out_f, err_f = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out_f), contextlib.redirect_stderr(err_f):
                    rc_f = cli_main(["--check-access"])
            self.assertEqual(rc_f, 2)
            self.assertEqual(res_file["token_source"], "token_file")
            _assert_no_secret(
                file_sentinel,
                json.dumps(res_file),
                out_f.getvalue(),
                err_f.getvalue(),
            )

    def test_by_material_count_latency_breakdown_emitted_in_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i159_matcount_") as td:
            out_dir = Path(td) / "run"
            manifest = run_flux3_dual_gpu_comparison(
                backend="dry-run",
                device="cpu",
                size=32,
                seeds=(42,),
                fixtures=("wood_metal_prop", "apothecary_bottles_shelf"),
                ref_conditions=("no_ref",),
                tracks=("sdxl_1gpu_baseline", "flux3_1gpu"),
                output_dir=out_dir,
            )
            disk_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            for tid in ("sdxl_1gpu_baseline", "flux3_1gpu"):
                by_mc = disk_manifest["h100_tracks"][tid]["latencies"]["by_material_count"]
                self.assertEqual(list(by_mc.keys()), ["2", "3"])
                for bucket in ("2", "3"):
                    self.assertGreaterEqual(by_mc[bucket]["preview"]["count"], 1)
                    self.assertIsNotNone(by_mc[bucket]["preview"]["median_ms"])
                    self.assertGreaterEqual(by_mc[bucket]["finish"]["count"], 1)
                    self.assertIsNotNone(by_mc[bucket]["finish"]["median_ms"])
            self.assertIn("flux3_pup", manifest["auxiliary_model_revisions"])
            self.assertIsNone(manifest["auxiliary_model_revisions"]["flux3_pup"]["model_revision"])

    def test_hf_revision_resolves_offline_from_modular_model_index_and_flux3_backend(self) -> None:
        sha_main = "a" * 40
        sha_empty = "0" * 40
        sha_pup = "b" * 40
        with tempfile.TemporaryDirectory(prefix="assetink_i159_hfrev_") as td:
            hub_dir = Path(td)
            # Create an empty markerless snapshot + a modular_model_index.json-only snapshot
            empty_snap = hub_dir / "models--black-forest-labs--flux-3-image-klein" / "snapshots" / sha_empty
            empty_snap.mkdir(parents=True, exist_ok=True)
            mod_snap = hub_dir / "models--black-forest-labs--flux-3-image-klein" / "snapshots" / sha_main
            mod_snap.mkdir(parents=True, exist_ok=True)
            (mod_snap / "modular_model_index.json").write_text("{}", encoding="utf-8")

            pup_snap = hub_dir / "models--black-forest-labs--flux-3-image-klein-pup" / "snapshots" / sha_pup
            pup_snap.mkdir(parents=True, exist_ok=True)
            (pup_snap / "config.json").write_text("{}", encoding="utf-8")

            # Direct cache inspection resolves modular_model_index.json snapshot offline (no model_index.json)
            resolved = resolve_hf_commit_hash(DEFAULT_FLUX3_MODEL_ID, cache_dir=hub_dir)
            self.assertEqual(resolved, sha_main)

            # huggingface_hub.try_to_load_from_cache probes modular_model_index.json first
            probed_filenames: list[str] = []

            def _fake_try_load(*, repo_id: str, filename: str, **kwargs: Any) -> str | None:
                _ = (repo_id, kwargs)
                probed_filenames.append(filename)
                if filename == "modular_model_index.json":
                    return str(mod_snap / "modular_model_index.json")
                return None

            fake_hub = types.SimpleNamespace(try_to_load_from_cache=_fake_try_load)
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                resolved_hub = resolve_hf_commit_hash(DEFAULT_FLUX3_MODEL_ID, cache_dir=hub_dir)
            self.assertEqual(resolved_hub, sha_main)
            self.assertEqual(probed_filenames, ["modular_model_index.json"])

            # Regression test (#724 #1): backend="flux3" MUST resolve model_revision & flux3_pup!
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_dir)}, clear=False):
                rev_flux3, aux_flux3 = resolve_provenance_revisions(
                    backend="flux3",
                    flux3_model_id=DEFAULT_FLUX3_MODEL_ID,
                    sdxl_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                )
                self.assertEqual(rev_flux3, sha_main)
                self.assertEqual(aux_flux3["flux3_klein"]["model_revision"], sha_main)
                self.assertEqual(aux_flux3["flux3_pup"]["model_revision"], sha_pup)

                rev_dry, aux_dry = resolve_provenance_revisions(
                    backend="dry-run",
                    flux3_model_id=DEFAULT_FLUX3_MODEL_ID,
                    sdxl_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                )
                self.assertIsNone(rev_dry)
                self.assertIsNone(aux_dry["flux3_pup"]["model_revision"])

    def test_sdxl_only_track_skips_flux3_runtime_and_access_probes(self) -> None:
        # Regression test (#724 #4): --backend diffusers --tracks sdxl_1gpu_baseline must work in .venv-gpu
        with tempfile.TemporaryDirectory(prefix="assetink_i159_sdxlonly_") as td:
            with mock.patch(
                "experiments.compare_flux3_dual_gpu.probe_flux3_runtime",
                side_effect=AssertionError("probe_flux3_runtime must not run for SDXL-only track"),
            ) as mocked_rt, mock.patch(
                "experiments.compare_flux3_dual_gpu.probe_flux3_access_bundle",
                side_effect=AssertionError("probe_flux3_access_bundle must not run for SDXL-only track"),
            ) as mocked_acc, mock.patch(
                "experiments.compare_flux3_dual_gpu._build_track_scheduler",
                side_effect=RuntimeError("expected_sdxl_load_checkpoint"),
            ):
                with self.assertRaisesRegex(RuntimeError, "expected_sdxl_load_checkpoint"):
                    run_flux3_dual_gpu_comparison(
                        backend="diffusers",
                        device="cuda",
                        size=32,
                        seeds=(42,),
                        fixtures=("wood_metal_prop",),
                        ref_conditions=("no_ref",),
                        tracks=("sdxl_1gpu_baseline",),
                        local_files_only=False,
                        output_dir=Path(td) / "run",
                    )
                mocked_rt.assert_not_called()
                mocked_acc.assert_not_called()

    def test_bbox_vs_regional_cli_dry_run_material_counts_blinding_and_summary_table(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i159_bbox_vs_reg_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--dry-run",
                    "--size",
                    "32",
                    "--seeds",
                    "42",
                    "--ref-conditions",
                    "no_ref",
                    "--tracks",
                    "flux3_1gpu,flux3_1gpu_regional",
                    "--fixtures",
                    "single_material_baseline,wood_metal_leather_prop",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cli_payload = json.loads(proc.stdout)
            self.assertEqual(cli_payload["status"], "ok")
            self.assertIs(cli_payload["all_invariants_passed"], True)

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")
            blind_key = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
            blind_rubric_raw = (out_dir / "blinded" / "blind_rubric.json").read_text(encoding="utf-8")

            tracks = manifest["h100_tracks"]
            self.assertEqual(set(tracks.keys()), {"flux3_1gpu", "flux3_1gpu_regional"})
            self.assertEqual(tracks["flux3_1gpu"]["execution_strategy"], "single_pass_native")
            self.assertEqual(tracks["flux3_1gpu_regional"]["execution_strategy"], "regional_multidiffusion")
            self.assertEqual(tracks["flux3_1gpu_regional"]["gpu_count"], 1)

            expected_calls = {
                "flux3_1gpu": {"1": 1.0, "3": 1.0},
                "flux3_1gpu_regional": {"1": 1.0, "3": 3.0},
            }
            for tid, by_k in expected_calls.items():
                by_mc = tracks[tid]["latencies"]["by_material_count"]
                self.assertEqual(list(by_mc.keys()), ["1", "3"])
                for k, expected_mean in by_k.items():
                    for mode_name in ("preview", "finish"):
                        bucket = by_mc[k][mode_name]
                        for req_key in (
                            "count",
                            "median_ms",
                            "p95_ms",
                            "min_ms",
                            "max_ms",
                            "gpu_median_ms",
                            "gpu_p95_ms",
                            "model_call_count_mean",
                            "failure_count",
                        ):
                            self.assertIn(req_key, bucket, f"{tid}.{k}.{mode_name} missing {req_key}")
                        self.assertEqual(bucket["count"], 1)
                        self.assertEqual(bucket["failure_count"], 0)
                        self.assertIsNotNone(bucket["median_ms"])
                        self.assertIsNotNone(bucket["p95_ms"])
                        self.assertIsNotNone(bucket["gpu_median_ms"])
                        self.assertIsNotNone(bucket["gpu_p95_ms"])
                        self.assertEqual(
                            bucket["model_call_count_mean"],
                            expected_mean,
                            f"{tid} materials={k} {mode_name} expected {expected_mean} calls",
                        )

            # Blinded contact sheet & rubric MUST hide flux3_1gpu_regional & flux3_1gpu
            self.assertTrue((out_dir / "blinded" / "contact_sheet_blind.png").is_file())
            for leaked in ("flux3_1gpu_regional", "flux3_1gpu", "black-forest-labs"):
                self.assertNotIn(leaked, blind_rubric_raw)
            for p in (out_dir / "blinded").rglob("*"):
                rel = str(p.relative_to(out_dir / "blinded"))
                self.assertNotIn("flux3_1gpu_regional", rel)
                self.assertNotIn("flux3_1gpu", rel)
            self.assertEqual(
                set(blind_key["track_to_blind"].keys()),
                {"flux3_1gpu", "flux3_1gpu_regional"},
            )
            self.assertEqual(set(blind_key["blind_ids"]), {"track_A", "track_B"})

            # Summary renders Latency & Model Calls by Material Count table without H100
            self.assertIn("## Latency & Model Calls by Material Count", summary)
            self.assertIn("| `flux3_1gpu` | 3 | `finish` | 1 | 1.0 |", summary)
            self.assertIn("| `flux3_1gpu_regional` | 3 | `finish` | 1 | 3.0 |", summary)
            self.assertNotIn("H100", summary)


if __name__ == "__main__":
    unittest.main()
