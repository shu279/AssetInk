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

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any
import unittest
from unittest import mock
import urllib.error

from experiments.compare_flux3_dual_gpu import (
    build_asset_eval_panel,
    classify_asset_verdict,
    format_hardware_label,
    main as cli_main,
    probe_hf_model_access,
    render_summary_markdown,
    run_flux3_dual_gpu_comparison,
    summarize_verdict_ledger,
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


if __name__ == "__main__":
    unittest.main()
