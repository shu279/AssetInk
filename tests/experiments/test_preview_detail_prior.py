"""Unit and CLI contract tests for Issue #75 Material Texture Prior integration.

Verifies `experiments/compare_preview_detail.py` wiring of
`server.inference.material_texture_prior.apply_material_texture_prior_with_report`:
  1. Backward compatibility: `--enable-texture-prior` and
     `--include-texture-prior-comparison` default to `False`; existing conditions
     leave `texture_prior_applied=False` unless opted in.
  2. `--dry-run --include-texture-prior-comparison` appends
     `nonlcm_dpmpp_s10_cfg5_str070_512_prior` alongside existing conditions,
     passes all invariants (0px alpha/bg drift), and records `texture_prior_applied`
     in `manifest.json` and `summary.md`.
  3. Honest A/B control: `plain_control` (`plain pastel pink silk, no floral pattern,
     no lace embroidery` and `DEFAULT_PLAIN_CLOTH_PROMPT`) receives ZERO texture
     prior (`kind="none"`, `applied=False`, `0` bytes mutated in `mat_lace`), while
     `floral`, `wood`, and `metal` flat fills receive deterministic prior activation.
  4. `--enable-texture-prior` opt-in activates the prior on selected conditions.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.compare_preview_detail import (
    BASELINE_CONDITION_ID,
    TEXTURE_PRIOR_COMPARISON_CONDITION_IDS,
    build_detail_sweep_conditions,
    render_three_material_canvas,
)
from server.inference.latent_multidiffusion import LatentRegionSpec
from server.inference.material_texture_prior import apply_material_texture_prior_with_report

SCRIPT_PATH = REPO_ROOT / "experiments" / "compare_preview_detail.py"
PYTHON_EXE = sys.executable


class TestPreviewDetailTexturePrior(unittest.TestCase):
    """Tests for opt-in flat-region texture prior in compare_preview_detail.py."""

    def test_default_conditions_keep_texture_prior_disabled(self) -> None:
        default_conds = build_detail_sweep_conditions()
        self.assertNotIn("nonlcm_dpmpp_s10_cfg5_str070_512_prior", [c.condition_id for c in default_conds])
        for cond in default_conds:
            self.assertIsNone(cond.enable_texture_prior)

        with_prior_cmp = build_detail_sweep_conditions(include_texture_prior_comparison=True)
        ids = [c.condition_id for c in with_prior_cmp]
        self.assertEqual(
            ids,
            [c.condition_id for c in default_conds] + list(TEXTURE_PRIOR_COMPARISON_CONDITION_IDS),
        )
        prior_cond = next(
            c for c in with_prior_cmp if c.condition_id == "nonlcm_dpmpp_s10_cfg5_str070_512_prior"
        )
        self.assertIs(prior_cond.enable_texture_prior, True)
        self.assertEqual(prior_cond.scheduler, "dpmpp_2m_karras")
        self.assertEqual(prior_cond.num_inference_steps, 10)
        self.assertEqual(prior_cond.guidance_scale, 5.0)
        self.assertEqual(prior_cond.strength_override, 0.70)
        self.assertEqual(prior_cond.vae_kind, "full")
        self.assertFalse(prior_cond.use_lcm_lora)

    def test_help_documents_texture_prior_flags(self) -> None:
        proc = subprocess.run(
            [PYTHON_EXE, "-B", str(SCRIPT_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--enable-texture-prior", proc.stdout)
        self.assertIn("--include-texture-prior-comparison", proc.stdout)

    def test_plain_control_untouched_while_floral_wood_metal_activate(self) -> None:
        fx = render_three_material_canvas(size=128)
        floral_regions = [
            LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
            LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
            LatentRegionSpec("mat_lace", fx.lace_prompt, fx.mat_lace_mask),
        ]
        plain_prompt = "plain pastel pink silk, no floral pattern, no lace embroidery"
        plain_regions = [
            LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
            LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
            LatentRegionSpec("mat_lace", plain_prompt, fx.mat_lace_mask),
        ]

        floral_res = apply_material_texture_prior_with_report(
            fx.image,
            floral_regions,
            enable_texture_prior=True,
        )
        plain_res = apply_material_texture_prior_with_report(
            fx.image,
            plain_regions,
            enable_texture_prior=True,
        )

        self.assertTrue(floral_res.applied)
        floral_by_id = {e.material_id: e for e in floral_res.entries}
        self.assertEqual(floral_by_id["mat_wood"].kind, "wood")
        self.assertTrue(floral_by_id["mat_wood"].applied)
        self.assertGreater(floral_by_id["mat_wood"].luma_std_after, floral_by_id["mat_wood"].luma_std_before)

        self.assertEqual(floral_by_id["mat_metal"].kind, "metal")
        self.assertTrue(floral_by_id["mat_metal"].applied)
        self.assertGreater(floral_by_id["mat_metal"].luma_std_after, floral_by_id["mat_metal"].luma_std_before)

        self.assertEqual(floral_by_id["mat_lace"].kind, "lace")
        self.assertTrue(floral_by_id["mat_lace"].applied)
        self.assertGreater(floral_by_id["mat_lace"].luma_std_after, floral_by_id["mat_lace"].luma_std_before)

        plain_by_id = {e.material_id: e for e in plain_res.entries}
        self.assertEqual(plain_by_id["mat_wood"].kind, "wood")
        self.assertTrue(plain_by_id["mat_wood"].applied)
        self.assertEqual(plain_by_id["mat_metal"].kind, "metal")
        self.assertTrue(plain_by_id["mat_metal"].applied)
        self.assertEqual(plain_by_id["mat_lace"].kind, "none")
        self.assertFalse(plain_by_id["mat_lace"].applied)
        self.assertEqual(plain_by_id["mat_lace"].skip_reason, "kind_none")

        # Verify zero bytes mutated inside mat_lace for plain_control
        orig_px = fx.image.pixels
        plain_px = plain_res.image.pixels
        for idx, weight in enumerate(fx.mat_lace_mask):
            if weight > 0:
                off = idx * 4
                self.assertEqual(
                    plain_px[off : off + 4],
                    orig_px[off : off + 4],
                    f"plain_control mat_lace pixel {idx} was mutated!",
                )

    def test_dry_run_include_texture_prior_comparison_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            cmd = [
                PYTHON_EXE,
                "-B",
                str(SCRIPT_PATH),
                "--dry-run",
                "--flat-output",
                "--base-size",
                "128",
                "--high-size",
                "128",
                "--repeats",
                "1",
                "--no-warmup",
                "--include-texture-prior-comparison",
                "--output-dir",
                str(out_dir),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(
                proc.returncode,
                0,
                f"CLI failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )

            manifest_path = out_dir / "manifest.json"
            summary_path = out_dir / "summary.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(summary_path.is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "ok")
            self.assertIs(manifest["real_gpu_verified"], False)
            self.assertIs(manifest["config"]["enable_texture_prior"], False)
            self.assertIs(manifest["config"]["include_texture_prior_comparison"], True)
            self.assertIn(
                "nonlcm_dpmpp_s10_cfg5_str070_512_prior",
                manifest["sweeps"]["texture_prior"],
            )

            by_id = {c["condition_id"]: c for c in manifest["conditions"]}
            self.assertIn(BASELINE_CONDITION_ID, by_id)
            self.assertIn("nonlcm_dpmpp_s10_cfg5_str070_512_prior", by_id)

            # Baseline remains untouched (backward-compatible)
            base_rec = by_id[BASELINE_CONDITION_ID]
            self.assertIs(base_rec["enable_texture_prior"], False)
            self.assertIs(base_rec["texture_prior_applied"], False)
            self.assertIsNone(base_rec["texture_prior_report"])

            # Prior comparison condition activates prior on floral/wood/metal, NOT plain_control
            prior_rec = by_id["nonlcm_dpmpp_s10_cfg5_str070_512_prior"]
            self.assertIs(prior_rec["enable_texture_prior"], True)
            self.assertIs(prior_rec["texture_prior_applied"], True)
            self.assertEqual(prior_rec["invariants"]["transparent_bg_changed_pixels"], 0)
            self.assertEqual(prior_rec["invariants"]["alpha_mismatched_pixels"], 0)

            report = prior_rec["texture_prior_report"]
            self.assertIsNotNone(report)
            self.assertIs(report["floral"]["applied"], True)
            self.assertEqual(
                report["floral"]["materials"],
                {"mat_wood": "wood", "mat_metal": "metal", "mat_lace": "lace"},
            )
            self.assertEqual(
                report["plain_control"]["materials"],
                {"mat_wood": "wood", "mat_metal": "metal"},
            )
            plain_entries = {e["material_id"]: e for e in report["plain_control"]["entries"]}
            self.assertIs(plain_entries["mat_lace"]["applied"], False)
            self.assertEqual(plain_entries["mat_lace"]["kind"], "none")
            self.assertEqual(plain_entries["mat_lace"]["skip_reason"], "kind_none")

            summary_md = summary_path.read_text(encoding="utf-8")
            self.assertIn("nonlcm_dpmpp_s10_cfg5_str070_512_prior", summary_md)
            self.assertIn("texture_prior_applied", summary_md)
            self.assertIn("Sweep 7: Flat-Region Material Texture Prior", summary_md)

    def test_dry_run_enable_texture_prior_flag_applies_to_selected_condition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run"
            cmd = [
                PYTHON_EXE,
                "-B",
                str(SCRIPT_PATH),
                "--dry-run",
                "--flat-output",
                "--base-size",
                "128",
                "--high-size",
                "128",
                "--repeats",
                "1",
                "--no-warmup",
                "--enable-texture-prior",
                "--conditions",
                BASELINE_CONDITION_ID,
                "--output-dir",
                str(out_dir),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertIs(manifest["config"]["enable_texture_prior"], True)
            rec = manifest["conditions"][0]
            self.assertEqual(rec["condition_id"], BASELINE_CONDITION_ID)
            self.assertIs(rec["enable_texture_prior"], True)
            self.assertIs(rec["texture_prior_applied"], True)


if __name__ == "__main__":
    unittest.main()
