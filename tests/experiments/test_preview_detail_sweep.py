"""Unit, CPU `--dry-run`, and mocked-CUDA Diffusers tests for Issue #75 enhancements.

Verifies `experiments/compare_preview_detail.py`:
  1. Backward-compatible default condition matrix (11 conditions; 17 with
     `--full-steps-cfg-grid`) and opt-in `--include-strength-sweep` / named
     `full_vae` + higher preview strength (`0.65`, `0.70`, `0.75`) conditions
     with distinct Diffusers denoising schedules.
  2. Offline HF commit-SHA provenance (`model_revision`, `resolved_model_revision`,
     and `auxiliary_model_revisions` for `lcm_lora_sdxl` and `taesdxl`):
     - Strictly `None` (with `loaded=False`) on CPU `--dry-run` / `--backend stub`,
       even when local HF cache SHAs or explicit CLI revision flags are provided.
     - Populated via `experiments.hf_revision.resolve_hf_commit_hash` on real
       Diffusers/CUDA runs (verified with mocked NVIDIA A100-SXM4-40GB).
  3. Individual PNG path + SHA-256 artifact tracking in `manifest["artifacts"]`
     (`png_files` and `sha256`) and per-condition `output_sha256`, matching every
     `.png` written on disk 1-to-1 while preserving backward-compatible string keys.
  4. Opt-in fast non-LCM high-CFG preview conditions (`nonlcm_dpmpp_s8_cfg5_str065_512`,
     `nonlcm_dpmpp_s10_cfg5_str070_512`, `nonlcm_dpmpp_s10_cfg5_str075_512`) using
     `DPMSolverMultistepScheduler` (Karras sigmas), `CFG=5.0`, Full SDXL VAE, and
     clean zero-reload LCM-LoRA disable/re-enable + scheduler switching.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/experiments/test_preview_detail_sweep.py -v
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any
from unittest import mock

from experiments.compare_preview_detail import (
    BASELINE_CONDITION_ID,
    DiffusersPreviewDetailBackend,
    NONLCM_PREVIEW_CONDITION_IDS,
    PreviewDetailConfig,
    STRENGTH_SWEEP_CONDITION_IDS,
    _build_arg_parser,
    build_detail_sweep_conditions,
    main as preview_detail_cli_main,
    resolve_preview_detail_auxiliary_revisions,
    resolve_preview_detail_model_revision,
    run_preview_detail_benchmark,
    validate_preview_detail_config,
)
from experiments.sdxl_baseline import EXIT_OK, EXIT_RUNTIME_ERROR, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "experiments" / "compare_preview_detail.py"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_all_disk_pngs_recorded_with_sha256(
    test: unittest.TestCase,
    run_dir: Path,
    manifest: dict[str, Any],
) -> None:
    """Assert 1-to-1 parity between every PNG on disk and `manifest["artifacts"]`."""
    artifacts = manifest["artifacts"]
    # Backward-compatible string path keys remain strings pointing to real files
    for key in ("manifest_json", "summary_md", "contact_sheet_png"):
        test.assertIsInstance(artifacts[key], str)
        test.assertTrue(Path(artifacts[key]).is_file(), f"Missing {key}: {artifacts[key]}")

    disk_pngs = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*.png"))
    png_records = artifacts["png_files"]
    sha_map = artifacts["sha256"]

    test.assertIsInstance(png_records, list)
    test.assertIsInstance(sha_map, dict)
    test.assertEqual(sorted(sha_map.keys()), disk_pngs)
    test.assertEqual(sorted(rec["relative_path"] for rec in png_records), disk_pngs)
    test.assertEqual(len(png_records), len(disk_pngs))

    for rec in png_records:
        path = Path(rec["path"])
        rel = rec["relative_path"]
        test.assertTrue(path.is_file(), f"Recorded PNG missing on disk: {path}")
        test.assertEqual(path.resolve(), (run_dir / rel).resolve())
        actual_sha = _sha256_file(path)
        test.assertEqual(len(rec["sha256"]), 64)
        test.assertEqual(rec["sha256"], actual_sha)
        test.assertEqual(sha_map[rel], actual_sha)
        test.assertGreater(rec["width"], 0)
        test.assertGreater(rec["height"], 0)

    # Contact sheet SHA agrees with layout metadata
    test.assertEqual(
        sha_map["contact_sheet.png"],
        manifest["contact_sheet_layout"]["sha256"],
    )

    # Every succeeded condition's 3 PNGs agree with `output_sha256` and `artifacts["sha256"]`
    for cond in manifest["conditions"]:
        if cond["status"] != "ok":
            continue
        for pkey in ("floral_png", "plain_control_png", "stroke_step2_png"):
            png_path = Path(cond["output_paths"][pkey])
            rel = png_path.relative_to(run_dir).as_posix()
            actual_sha = _sha256_file(png_path)
            test.assertEqual(cond["output_sha256"][pkey], actual_sha)
            test.assertEqual(sha_map[rel], actual_sha)


class TestStrengthSweepMatrixAndValidation(unittest.TestCase):
    def test_default_matrix_backward_compatible_and_strength_sweep_opt_in(self) -> None:
        default_conds = build_detail_sweep_conditions()
        grid_conds = build_detail_sweep_conditions(full_steps_cfg_grid=True)
        with_strength = build_detail_sweep_conditions(include_strength_sweep=True)
        with_both = build_detail_sweep_conditions(
            full_steps_cfg_grid=True, include_strength_sweep=True
        )

        self.assertEqual(len(default_conds), 11)
        self.assertEqual(len(grid_conds), 17)
        self.assertEqual(len(with_strength), 11 + len(STRENGTH_SWEEP_CONDITION_IDS))
        self.assertEqual(len(with_both), 17 + len(STRENGTH_SWEEP_CONDITION_IDS))

        # Default conditions keep strength_override=None (respecting --strength)
        self.assertTrue(all(c.strength_override is None for c in default_conds))

        # Opt-in strength sweep covers full_vae with 0.65, 0.70, and 0.75
        by_id = {c.condition_id: c for c in with_strength}
        self.assertEqual(
            STRENGTH_SWEEP_CONDITION_IDS,
            (
                "full_vae_str065_lcm8",
                "full_vae_str070_lcm6",
                "full_vae_str075_lcm4",
                "full_vae_str075",
            ),
        )
        observed_strengths: set[float] = set()
        observed_schedules: set[tuple[int, int]] = set()
        cfg = PreviewDetailConfig()
        for cid in STRENGTH_SWEEP_CONDITION_IDS:
            cond = by_id[cid]
            self.assertEqual(cond.vae_kind, "full")
            self.assertEqual(cond.role, "preview")
            self.assertEqual(cond.size_tier, "base")
            self.assertTrue(cond.use_lcm_lora)
            self.assertEqual(cond.scheduler, "lcm")
            self.assertEqual(cond.guidance_scale, 1.5)
            self.assertIn("strength_vae", cond.sweep_groups)
            strength = cond.resolve_strength(cfg)
            self.assertIsNotNone(cond.strength_override)
            observed_strengths.add(strength)
            eff_steps = int(cond.num_inference_steps * strength)
            # None of the opt-in schedules may collapse onto the (6, 3) str=0.55 anchor
            self.assertNotEqual((cond.num_inference_steps, eff_steps), (6, 3))
            observed_schedules.add((cond.num_inference_steps, eff_steps))

        self.assertEqual(observed_strengths, {0.65, 0.70, 0.75})
        self.assertEqual(len(observed_schedules), len(STRENGTH_SWEEP_CONDITION_IDS))

    def test_validate_config_allows_named_strength_conditions_without_flag(self) -> None:
        cfg = PreviewDetailConfig(
            include_strength_sweep=False,
            conditions=(
                BASELINE_CONDITION_ID,
                "full_vae_str070_lcm6",
                "full_vae_str075",
            ),
        )
        selected = validate_preview_detail_config(cfg)
        self.assertEqual(
            [c.condition_id for c in selected],
            [BASELINE_CONDITION_ID, "full_vae_str070_lcm6", "full_vae_str075"],
        )
        self.assertEqual(selected[0].resolve_strength(cfg), 0.55)
        self.assertEqual(selected[1].resolve_strength(cfg), 0.70)
        self.assertEqual(selected[2].resolve_strength(cfg), 0.75)

        with self.assertRaises(ValidationError):
            validate_preview_detail_config(PreviewDetailConfig(conditions=("nonexistent_cond",)))

    def test_cli_help_exposes_include_strength_sweep_cleanly(self) -> None:
        parser = _build_arg_parser()
        default_args = parser.parse_args([])
        self.assertFalse(default_args.include_strength_sweep)
        opt_in_args = parser.parse_args(["--include-strength-sweep"])
        self.assertTrue(opt_in_args.include_strength_sweep)

        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPT_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        self.assertIn("--include-strength-sweep", proc.stdout)


class TestNonLcmPreviewSweepMatrixAndValidation(unittest.TestCase):
    def test_nonlcm_conditions_opt_in_and_match_exact_specs(self) -> None:
        default_conds = build_detail_sweep_conditions()
        strength_conds = build_detail_sweep_conditions(include_strength_sweep=True)
        nonlcm_conds = build_detail_sweep_conditions(include_nonlcm_preview_sweep=True)
        all_conds = build_detail_sweep_conditions(
            full_steps_cfg_grid=True,
            include_strength_sweep=True,
            include_nonlcm_preview_sweep=True,
        )

        # Default and strength-sweep matrices remain 100% unchanged
        self.assertEqual(len(default_conds), 11)
        self.assertEqual(len(strength_conds), 11 + len(STRENGTH_SWEEP_CONDITION_IDS))
        self.assertEqual(len(nonlcm_conds), 11 + len(NONLCM_PREVIEW_CONDITION_IDS))
        self.assertEqual(
            len(all_conds),
            17 + len(STRENGTH_SWEEP_CONDITION_IDS) + len(NONLCM_PREVIEW_CONDITION_IDS),
        )

        default_ids = {c.condition_id for c in default_conds}
        strength_ids = {c.condition_id for c in strength_conds}
        for cid in NONLCM_PREVIEW_CONDITION_IDS:
            self.assertNotIn(cid, default_ids)
            self.assertNotIn(cid, strength_ids)

        self.assertEqual(
            NONLCM_PREVIEW_CONDITION_IDS,
            (
                "nonlcm_dpmpp_s8_cfg5_str065_512",
                "nonlcm_dpmpp_s10_cfg5_str070_512",
                "nonlcm_dpmpp_s10_cfg5_str075_512",
            ),
        )

        expected_specs = {
            "nonlcm_dpmpp_s8_cfg5_str065_512": (8, 0.65, 5),
            "nonlcm_dpmpp_s10_cfg5_str070_512": (10, 0.70, 7),
            "nonlcm_dpmpp_s10_cfg5_str075_512": (10, 0.75, 7),
        }
        by_id = {c.condition_id: c for c in nonlcm_conds}
        cfg = PreviewDetailConfig()
        for cid, (exp_steps, exp_strength, exp_eff) in expected_specs.items():
            cond = by_id[cid]
            self.assertEqual(cond.role, "preview")
            self.assertEqual(cond.size_tier, "base")
            self.assertEqual(cond.resolve_size(cfg), 512)
            self.assertEqual(cond.num_inference_steps, exp_steps)
            self.assertEqual(cond.strength_override, exp_strength)
            self.assertEqual(cond.resolve_strength(cfg), exp_strength)
            self.assertEqual(int(cond.num_inference_steps * cond.resolve_strength(cfg)), exp_eff)
            self.assertEqual(cond.guidance_scale, 5.0)
            self.assertEqual(cond.vae_kind, "full")
            self.assertFalse(cond.use_lcm_lora)
            self.assertEqual(cond.scheduler, "dpmpp_2m_karras")
            self.assertIn("nonlcm_preview", cond.sweep_groups)

    def test_validate_config_allows_named_nonlcm_conditions_without_flag(self) -> None:
        cfg = PreviewDetailConfig(
            include_nonlcm_preview_sweep=False,
            conditions=(
                BASELINE_CONDITION_ID,
                *NONLCM_PREVIEW_CONDITION_IDS,
            ),
        )
        selected = validate_preview_detail_config(cfg)
        self.assertEqual(
            [c.condition_id for c in selected],
            [BASELINE_CONDITION_ID, *NONLCM_PREVIEW_CONDITION_IDS],
        )
        self.assertEqual(
            [c.resolve_strength(cfg) for c in selected],
            [0.55, 0.65, 0.70, 0.75],
        )

    def test_cli_help_exposes_include_nonlcm_preview_sweep_cleanly(self) -> None:
        parser = _build_arg_parser()
        default_args = parser.parse_args([])
        self.assertFalse(default_args.include_nonlcm_preview_sweep)
        opt_in_args = parser.parse_args(["--include-nonlcm-preview-sweep"])
        self.assertTrue(opt_in_args.include_nonlcm_preview_sweep)

        proc = subprocess.run(
            [sys.executable, "-B", str(SCRIPT_PATH), "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr.strip(), "")
        self.assertIn("--include-nonlcm-preview-sweep", proc.stdout)


class TestHfRevisionProvenanceHelpers(unittest.TestCase):
    def test_stub_and_dry_run_revisions_strictly_none_even_with_cached_shas(self) -> None:
        base_sha = "a" * 40
        lcm_sha = "b" * 40
        tae_sha = "c" * 40
        with tempfile.TemporaryDirectory() as td:
            hub_dir = Path(td)
            for repo_folder, sha in (
                ("models--stabilityai--stable-diffusion-xl-base-1.0", base_sha),
                ("models--latent-consistency--lcm-lora-sdxl", lcm_sha),
                ("models--madebyollin--taesdxl", tae_sha),
            ):
                ref_file = hub_dir / repo_folder / "refs" / "main"
                ref_file.parent.mkdir(parents=True, exist_ok=True)
                ref_file.write_text(sha + "\n", encoding="utf-8")

            with mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None):
                for non_diffusers_backend in ("dry-run", "stub", "cpu_stub"):
                    self.assertIsNone(
                        resolve_preview_detail_model_revision(
                            backend=non_diffusers_backend,
                            model_id="stabilityai/stable-diffusion-xl-base-1.0",
                            requested_revision=base_sha,
                            pipe=types.SimpleNamespace(_commit_hash=base_sha),
                            cache_dir=hub_dir,
                        )
                    )
                    aux = resolve_preview_detail_auxiliary_revisions(
                        backend=non_diffusers_backend,
                        lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                        taesdxl_repo="madebyollin/taesdxl",
                        lcm_lora_revision=lcm_sha,
                        taesdxl_revision=tae_sha,
                        lcm_lora_loaded=True,
                        taesdxl_loaded=True,
                        taesdxl_vae=types.SimpleNamespace(_commit_hash=tae_sha),
                        cache_dir=hub_dir,
                    )
                    self.assertEqual(
                        aux,
                        {
                            "lcm_lora_sdxl": {
                                "repo_id": "latent-consistency/lcm-lora-sdxl",
                                "revision": None,
                                "loaded": False,
                            },
                            "taesdxl": {
                                "repo_id": "madebyollin/taesdxl",
                                "revision": None,
                                "loaded": False,
                            },
                        },
                    )

                # Under diffusers, resolves loaded repos and keeps unloaded repos None
                self.assertEqual(
                    resolve_preview_detail_model_revision(
                        backend="diffusers",
                        model_id="stabilityai/stable-diffusion-xl-base-1.0",
                        cache_dir=hub_dir,
                    ),
                    base_sha,
                )
                partial_aux = resolve_preview_detail_auxiliary_revisions(
                    backend="diffusers",
                    lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                    taesdxl_repo="madebyollin/taesdxl",
                    lcm_lora_loaded=True,
                    taesdxl_loaded=False,
                    cache_dir=hub_dir,
                )
                self.assertEqual(partial_aux["lcm_lora_sdxl"]["revision"], lcm_sha)
                self.assertIs(partial_aux["lcm_lora_sdxl"]["loaded"], True)
                self.assertIsNone(partial_aux["taesdxl"]["revision"])
                self.assertIs(partial_aux["taesdxl"]["loaded"], False)


class TestDryRunStrengthSweepAndArtifacts(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="assetink_i75_sweep_")
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_default_provenance_none_and_complete_png_sha256_artifacts(self) -> None:
        out_dir = self.tmp_dir / "default_dry"
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            code = preview_detail_cli_main(
                [
                    "--dry-run",
                    "--flat-output",
                    "--base-size",
                    "64",
                    "--high-size",
                    "64",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--tile-size",
                    "64",
                    "--model-revision",
                    "462165984030d82259a11f4367a4eed129e94a7b",
                    "--lcm-lora-revision",
                    "1" * 40,
                    "--taesdxl-revision",
                    "2" * 40,
                    "--conditions",
                    "baseline_lcm_s6_cfg1p5_512_taesdxl,vae_full_lcm_s6_cfg1p5_512",
                    "--output-dir",
                    str(out_dir),
                    "--json-summary",
                ]
            )
        finally:
            sys.stdout = old_stdout

        self.assertEqual(code, EXIT_OK)
        manifest = json.loads(stdout_buf.getvalue())
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertIs(manifest["real_gpu_verified"], False)
        self.assertIs(manifest["config"]["include_strength_sweep"], False)
        self.assertEqual(manifest["sweeps"]["strength_vae"], [])
        self.assertIs(manifest["config"]["include_nonlcm_preview_sweep"], False)
        self.assertEqual(manifest["sweeps"]["nonlcm_preview"], [])

        # CPU dry-run must keep all HF revisions strictly None even when CLI flags were passed
        self.assertIsNone(manifest["model_revision"])
        self.assertIsNone(manifest["resolved_model_revision"])
        aux = manifest["auxiliary_model_revisions"]
        self.assertEqual(set(aux.keys()), {"lcm_lora_sdxl", "taesdxl"})
        self.assertIsNone(aux["lcm_lora_sdxl"]["revision"])
        self.assertIs(aux["lcm_lora_sdxl"]["loaded"], False)
        self.assertIsNone(aux["taesdxl"]["revision"])
        self.assertIs(aux["taesdxl"]["loaded"], False)

        # 2 inputs + 2 conditions * 3 passes + 1 contact sheet = 9 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 9)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_dir, manifest)

        summary_text = (out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertNotIn("Sweep 5:", summary_text)
        self.assertNotIn("Sweep 6:", summary_text)

    def test_dry_run_include_strength_sweep_end_to_end_and_determinism(self) -> None:
        out_a = self.tmp_dir / "sweep_a"
        out_b = self.tmp_dir / "sweep_b"

        manifests: list[dict[str, Any]] = []
        for out_dir in (out_a, out_b):
            stdout_buf = io.StringIO()
            old_stdout = sys.stdout
            try:
                sys.stdout = stdout_buf
                code = preview_detail_cli_main(
                    [
                        "--dry-run",
                        "--flat-output",
                        "--include-strength-sweep",
                        "--base-size",
                        "64",
                        "--high-size",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                        "--tile-size",
                        "64",
                        "--output-dir",
                        str(out_dir),
                        "--json-summary",
                    ]
                )
            finally:
                sys.stdout = old_stdout
            self.assertEqual(code, EXIT_OK)
            manifests.append(json.loads(stdout_buf.getvalue()))

        manifest = manifests[0]
        self.assertIs(manifest["config"]["include_strength_sweep"], True)
        self.assertEqual(manifest["counts"], {"total": 15, "succeeded": 15, "failed": 0})
        self.assertEqual(
            manifest["sweeps"]["strength_vae"],
            [
                "vae_full_lcm_s6_cfg1p5_512",
                "full_vae_str065_lcm8",
                "full_vae_str070_lcm6",
                "full_vae_str075_lcm4",
                "full_vae_str075",
            ],
        )

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        self.assertEqual(by_id["vae_full_lcm_s6_cfg1p5_512"]["strength"], 0.55)
        self.assertEqual(by_id["vae_full_lcm_s6_cfg1p5_512"]["effective_steps"], 3)
        self.assertEqual(by_id["full_vae_str065_lcm8"]["strength"], 0.65)
        self.assertEqual(by_id["full_vae_str065_lcm8"]["effective_steps"], 5)
        self.assertEqual(by_id["full_vae_str070_lcm6"]["strength"], 0.70)
        self.assertEqual(by_id["full_vae_str070_lcm6"]["effective_steps"], 4)
        self.assertEqual(by_id["full_vae_str075_lcm4"]["strength"], 0.75)
        self.assertEqual(by_id["full_vae_str075_lcm4"]["effective_steps"], 3)
        self.assertEqual(by_id["full_vae_str075"]["strength"], 0.75)
        self.assertEqual(by_id["full_vae_str075"]["effective_steps"], 6)

        # Every strength-sweep condition uses full VAE, zero alpha/bg drift, zero adjacent bleed
        for cid in STRENGTH_SWEEP_CONDITION_IDS:
            rec = by_id[cid]
            self.assertEqual(rec["vae_kind"], "full")
            self.assertEqual(rec["vae_active"], "full")
            self.assertEqual(rec["invariants"]["transparent_bg_changed_pixels"], 0)
            self.assertEqual(rec["invariants"]["alpha_mismatched_pixels"], 0)
            self.assertEqual(rec["invariants"]["adjacent_wood_bleed_l1"], 0.0)
            self.assertEqual(rec["invariants"]["adjacent_metal_bleed_l1"], 0.0)

        # Stub higher-strength full_vae_str075 outperforms 0.55 anchor on lace detail
        anchor_hf = by_id["vae_full_lcm_s6_cfg1p5_512"]["detail_report"]["summary"][
            "lace_high_freq_energy"
        ]
        str075_hf = by_id["full_vae_str075"]["detail_report"]["summary"]["lace_high_freq_energy"]
        self.assertGreater(str075_hf, anchor_hf)

        # 2 inputs + 15 conditions * 3 passes + 1 contact sheet = 48 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 48)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_a, manifest)

        # Deterministic SHA-256 across repeated dry-runs for all 48 PNGs
        self.assertEqual(manifests[0]["artifacts"]["sha256"], manifests[1]["artifacts"]["sha256"])

        summary_text = (out_a / "summary.md").read_text(encoding="utf-8")
        self.assertIn("Sweep 5: Full SDXL VAE + Higher Preview Strength (64x64)", summary_text)
        self.assertIn("full_vae_str075", summary_text)
        self.assertIn("full_vae_str070_lcm6", summary_text)

    def test_named_strength_conditions_subset_without_flag(self) -> None:
        out_dir = self.tmp_dir / "named_subset"
        code, manifest, mpath = run_preview_detail_benchmark(
            PreviewDetailConfig(
                output_dir=out_dir,
                flat_output=True,
                base_size=64,
                high_size=64,
                repeats=1,
                warmup=False,
                tile_size=64,
                backend="stub",
                include_strength_sweep=False,
                conditions=(
                    BASELINE_CONDITION_ID,
                    "full_vae_str070_lcm6",
                    "full_vae_str075",
                ),
            )
        )
        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()
        self.assertEqual(manifest["execution_mode"], "cpu_stub")
        self.assertIsNone(manifest["model_revision"])
        self.assertIsNone(manifest["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"])
        self.assertIsNone(manifest["auxiliary_model_revisions"]["taesdxl"]["revision"])
        self.assertEqual(
            manifest["sweeps"]["strength_vae"],
            ["full_vae_str070_lcm6", "full_vae_str075"],
        )
        # 2 inputs + 3 * 3 outputs + 1 contact sheet = 12 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 12)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_dir, manifest)

    def test_dry_run_nonlcm_conditions_via_cli_manifest_and_png_sha256(self) -> None:
        out_a = self.tmp_dir / "nonlcm_a"
        out_b = self.tmp_dir / "nonlcm_b"
        cond_arg = ",".join((BASELINE_CONDITION_ID, *NONLCM_PREVIEW_CONDITION_IDS))

        manifests: list[dict[str, Any]] = []
        for out_dir in (out_a, out_b):
            stdout_buf = io.StringIO()
            old_stdout = sys.stdout
            try:
                sys.stdout = stdout_buf
                code = preview_detail_cli_main(
                    [
                        "--dry-run",
                        "--flat-output",
                        "--base-size",
                        "64",
                        "--high-size",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                        "--tile-size",
                        "64",
                        "--conditions",
                        cond_arg,
                        "--output-dir",
                        str(out_dir),
                        "--json-summary",
                    ]
                )
            finally:
                sys.stdout = old_stdout
            self.assertEqual(code, EXIT_OK)
            manifests.append(json.loads(stdout_buf.getvalue()))

        manifest = manifests[0]
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertIs(manifest["real_gpu_verified"], False)
        self.assertIs(manifest["config"]["include_nonlcm_preview_sweep"], False)
        self.assertIsNone(manifest["model_revision"])
        self.assertIsNone(manifest["resolved_model_revision"])
        self.assertIsNone(manifest["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"])
        self.assertIs(manifest["auxiliary_model_revisions"]["lcm_lora_sdxl"]["loaded"], False)
        self.assertIsNone(manifest["auxiliary_model_revisions"]["taesdxl"]["revision"])
        self.assertIs(manifest["auxiliary_model_revisions"]["taesdxl"]["loaded"], False)
        self.assertEqual(manifest["counts"], {"total": 4, "succeeded": 4, "failed": 0})
        self.assertEqual(
            manifest["sweeps"]["nonlcm_preview"],
            [BASELINE_CONDITION_ID, *NONLCM_PREVIEW_CONDITION_IDS],
        )

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        expected_nonlcm = {
            "nonlcm_dpmpp_s8_cfg5_str065_512": (8, 0.65, 5),
            "nonlcm_dpmpp_s10_cfg5_str070_512": (10, 0.70, 7),
            "nonlcm_dpmpp_s10_cfg5_str075_512": (10, 0.75, 7),
        }
        for cid, (exp_steps, exp_str, exp_eff) in expected_nonlcm.items():
            rec = by_id[cid]
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["num_inference_steps"], exp_steps)
            self.assertEqual(rec["strength"], exp_str)
            self.assertEqual(rec["effective_steps"], exp_eff)
            self.assertEqual(rec["guidance_scale"], 5.0)
            self.assertEqual(rec["vae_kind"], "full")
            self.assertEqual(rec["vae_active"], "full")
            self.assertFalse(rec["use_lcm_lora"])
            self.assertFalse(rec["lora_active"])
            self.assertEqual(rec["scheduler"], "dpmpp_2m_karras")
            self.assertEqual(rec["scheduler_active"], "dpmpp_2m_karras")
            self.assertEqual(rec["invariants"]["transparent_bg_changed_pixels"], 0)
            self.assertEqual(rec["invariants"]["alpha_mismatched_pixels"], 0)
            self.assertEqual(rec["invariants"]["adjacent_wood_bleed_l1"], 0.0)
            self.assertEqual(rec["invariants"]["adjacent_metal_bleed_l1"], 0.0)

        # Stub lace detail improves over baseline LCM and rises monotonically with steps/strength
        base_hf = by_id[BASELINE_CONDITION_ID]["detail_report"]["summary"]["lace_high_freq_energy"]
        hf_s8 = by_id["nonlcm_dpmpp_s8_cfg5_str065_512"]["detail_report"]["summary"][
            "lace_high_freq_energy"
        ]
        hf_s10_70 = by_id["nonlcm_dpmpp_s10_cfg5_str070_512"]["detail_report"]["summary"][
            "lace_high_freq_energy"
        ]
        hf_s10_75 = by_id["nonlcm_dpmpp_s10_cfg5_str075_512"]["detail_report"]["summary"][
            "lace_high_freq_energy"
        ]
        self.assertGreater(hf_s8, base_hf)
        self.assertGreater(hf_s10_70, hf_s8)
        self.assertGreater(hf_s10_75, hf_s10_70)

        # 2 inputs + 4 conditions * 3 passes + 1 contact sheet = 15 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 15)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_a, manifest)
        self.assertEqual(manifests[0]["artifacts"]["sha256"], manifests[1]["artifacts"]["sha256"])

        summary_text = (out_a / "summary.md").read_text(encoding="utf-8")
        self.assertIn(
            "Sweep 6: Fast Non-LCM High-CFG Preview (DPM++ 2M Karras, Full VAE, 64x64)",
            summary_text,
        )
        for cid in NONLCM_PREVIEW_CONDITION_IDS:
            self.assertIn(cid, summary_text)

    def test_dry_run_include_nonlcm_preview_sweep_flag_appends_opt_in_conditions(self) -> None:
        out_dir = self.tmp_dir / "nonlcm_flag"
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            code = preview_detail_cli_main(
                [
                    "--dry-run",
                    "--flat-output",
                    "--include-nonlcm-preview-sweep",
                    "--base-size",
                    "64",
                    "--high-size",
                    "64",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--tile-size",
                    "64",
                    "--output-dir",
                    str(out_dir),
                    "--json-summary",
                ]
            )
        finally:
            sys.stdout = old_stdout

        self.assertEqual(code, EXIT_OK)
        manifest = json.loads(stdout_buf.getvalue())
        self.assertIs(manifest["config"]["include_nonlcm_preview_sweep"], True)
        self.assertEqual(manifest["counts"], {"total": 14, "succeeded": 14, "failed": 0})
        self.assertEqual(
            manifest["sweeps"]["nonlcm_preview"],
            [
                BASELINE_CONDITION_ID,
                "vae_full_lcm_s6_cfg1p5_512",
                *NONLCM_PREVIEW_CONDITION_IDS,
            ],
        )
        # 2 inputs + 14 conditions * 3 passes + 1 contact sheet = 45 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 45)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_dir, manifest)


class TestMockedCudaDiffusersProvenanceAndStrengthSweep(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="assetink_i75_cuda_mock_")
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_fake_cuda_modules(
        self,
        *,
        base_sha: str,
        tae_sha: str,
        include_dpmpp_scheduler: bool = True,
    ) -> tuple[types.SimpleNamespace, types.SimpleNamespace, Any, dict[str, Any]]:
        trace: dict[str, Any] = {
            "base_loads": 0,
            "taesdxl_loads": 0,
            "lora_loads": 0,
            "lora_toggle_events": [],
            "scheduler_builds": [],
            "scheduler_calls": [],
            "begin_indices": [],
            "vae_decode_kinds": [],
        }

        def _zeros(shape: tuple[int, ...], val: float = 0.0) -> Any:
            if len(shape) == 1:
                return [val for _ in range(shape[0])]
            return [_zeros(shape[1:], val) for _ in range(shape[0])]

        def _shape(d: Any) -> tuple[int, ...]:
            if isinstance(d, list) and d:
                return (len(d),) + _shape(d[0])
            return ()

        def _binop(a: Any, b: Any, fn: Any) -> Any:
            if isinstance(a, list) and isinstance(b, list):
                if len(a) == len(b):
                    return [_binop(x, y, fn) for x, y in zip(a, b)]
                if len(b) == 1:
                    return [_binop(x, b[0], fn) for x in a]
                if len(a) == 1:
                    return [_binop(a[0], y, fn) for y in b]
            if isinstance(a, list):
                return [_binop(x, b, fn) for x in a]
            if isinstance(b, list):
                return [_binop(a, y, fn) for y in b]
            return fn(a, b)

        class FakeTensor:
            def __init__(self, data: Any, *, device: str = "cuda", dtype: str = "bf16") -> None:
                self.data = data
                self.device = device
                self.dtype = dtype
                self.shape = _shape(data)

            def to(self, device: Any = None, dtype: Any = None) -> "FakeTensor":
                return FakeTensor(
                    self.data,
                    device=str(device) if device is not None else self.device,
                    dtype=str(dtype) if dtype is not None else self.dtype,
                )

            def detach(self) -> "FakeTensor":
                return self

            def float(self) -> "FakeTensor":
                return FakeTensor(self.data, device=self.device, dtype="fp32")

            def chunk(self, n: int, dim: int = 0) -> tuple["FakeTensor", "FakeTensor"]:
                half = len(self.data) // 2
                return (
                    FakeTensor(self.data[:half], device=self.device, dtype=self.dtype),
                    FakeTensor(self.data[half:], device=self.device, dtype=self.dtype),
                )

            def __add__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x + y), device=self.device, dtype=self.dtype)

            def __sub__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x - y), device=self.device, dtype=self.dtype)

            def __mul__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x * y), device=self.device, dtype=self.dtype)

            def __rmul__(self, o: Any) -> "FakeTensor":
                return self.__mul__(o)

            def __truediv__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x / y), device=self.device, dtype=self.dtype)

        class FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.recorded = False

            def record(self) -> None:
                self.recorded = True

            def elapsed_time(self, other: "FakeEvent") -> float:
                assert self.recorded and other.recorded
                return 92.5

        class FakeGenerator:
            def __init__(self, device: str = "cuda") -> None:
                self.device = device
                self.seed = 0

            def manual_seed(self, seed: int) -> "FakeGenerator":
                self.seed = seed
                return self

        class FakePilImage:
            def __init__(self, size: tuple[int, int], raw: bytes) -> None:
                self.size = size
                self._raw = raw

            def convert(self, mode: str) -> "FakePilImage":
                return self

            def tobytes(self) -> bytes:
                return self._raw

        class FakePilMod:
            @staticmethod
            def frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakePilImage:
                return FakePilImage(size, data)

        class FakeImageProcessor:
            def preprocess(self, img: FakePilImage) -> FakeTensor:
                w, h = img.size
                raw = img.tobytes()
                c0 = [[(raw[(y * w + x) * 3] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
                c1 = [[(raw[(y * w + x) * 3 + 1] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
                c2 = [[(raw[(y * w + x) * 3 + 2] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
                return FakeTensor([[c0, c1, c2]], device="cpu", dtype="fp32")

            def postprocess(self, tensor: FakeTensor, output_type: str = "pil") -> list[FakePilImage]:
                _, _, h, w = tensor.shape
                c0, c1, c2 = tensor.data[0][0], tensor.data[0][1], tensor.data[0][2]
                out = bytearray(w * h * 3)
                for y in range(h):
                    ro = y * w * 3
                    for x in range(w):
                        for ci, ch in enumerate((c0, c1, c2)):
                            iv = int(round((ch[y][x] * 0.5 + 0.5) * 255.0))
                            out[ro + x * 3 + ci] = 0 if iv < 0 else (255 if iv > 255 else iv)
                return [FakePilImage((w, h), bytes(out))]

        class FakeVae:
            def __init__(self, kind: str, scaling_factor: float, commit_hash: str | None = None) -> None:
                self.kind = kind
                self.dtype = "bf16"
                self._commit_hash = commit_hash
                self.config = types.SimpleNamespace(scaling_factor=scaling_factor)

            def to(self, device: Any = None, dtype: Any = None) -> "FakeVae":
                if dtype is not None:
                    self.dtype = str(dtype)
                return self

            def eval(self) -> "FakeVae":
                return self

            def encode(self, image_tensor: FakeTensor) -> Any:
                _, _, h, w = image_tensor.shape
                lh, lw = h // 8, w // 8
                lat = [
                    [
                        [image_tensor.data[0][min(ch, 2)][ly * 8][lx * 8] for lx in range(lw)]
                        for ly in range(lh)
                    ]
                    for ch in range(4)
                ]
                t = FakeTensor([lat], device=image_tensor.device, dtype=image_tensor.dtype)
                if self.kind == "tiny":
                    return types.SimpleNamespace(latents=t)
                return types.SimpleNamespace(
                    latent_dist=types.SimpleNamespace(sample=lambda generator=None: t)
                )

            def decode(self, latents: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
                trace["vae_decode_kinds"].append(self.kind)
                _, _, lh, lw = latents.shape
                h, w = lh * 8, lw * 8
                rgb = [
                    [[latents.data[0][ch][y // 8][x // 8] for x in range(w)] for y in range(h)]
                    for ch in range(3)
                ]
                return (FakeTensor([rgb], device=latents.device, dtype=latents.dtype),)

        class FakeAutoencoderTiny:
            @classmethod
            def from_pretrained(cls, repo: str, **kwargs: Any) -> FakeVae:
                trace["taesdxl_loads"] += 1
                return FakeVae("tiny", scaling_factor=1.0, commit_hash=tae_sha)

        class FakeUNet:
            def __init__(self) -> None:
                self.dtype = "bf16"

            def __call__(
                self,
                sample: FakeTensor,
                timestep: Any,
                *,
                encoder_hidden_states: FakeTensor,
                added_cond_kwargs: dict[str, Any],
                return_dict: bool = False,
            ) -> tuple[FakeTensor]:
                sig = encoder_hidden_states.data[-1][0][0]
                lh, lw = sample.shape[2], sample.shape[3]
                cond = [_zeros((lh, lw), sig if ch < 3 else 0.0) for ch in range(4)]
                if sample.shape[0] == 2:
                    uncond = _zeros((4, lh, lw), 0.0)
                    return (FakeTensor([uncond, cond], device=sample.device, dtype=sample.dtype),)
                return (FakeTensor([cond], device=sample.device, dtype=sample.dtype),)

        class FakeScheduler:
            order = 1
            init_noise_sigma = 1.0

            def __init__(self, name: str, *, use_karras_sigmas: bool = False) -> None:
                self.name = name
                self.use_karras_sigmas = use_karras_sigmas
                self.config = {"num_train_timesteps": 1000}
                self.timesteps: list[int] = []

            @classmethod
            def from_config(cls, cfg: dict[str, Any], **kwargs: Any) -> "FakeScheduler":
                trace["scheduler_builds"].append((cls.__name__, dict(kwargs)))
                return cls(cls.__name__, use_karras_sigmas=bool(kwargs.get("use_karras_sigmas", False)))

            def set_timesteps(self, n: int, device: str = "cuda") -> None:
                trace["scheduler_calls"].append((self.name, n, self.use_karras_sigmas))
                step = max(1, 1000 // n)
                self.timesteps = [1000 - i * step for i in range(n)]

            def set_begin_index(self, idx: int) -> None:
                trace["begin_indices"].append(idx)

            def scale_model_input(self, sample: FakeTensor, t: Any) -> FakeTensor:
                return sample

            def add_noise(self, orig: FakeTensor, noise: FakeTensor, t: Any) -> FakeTensor:
                return orig + noise * 0.01

            def step(
                self,
                model_output: FakeTensor,
                t: Any,
                sample: FakeTensor,
                return_dict: bool = False,
                generator: Any = None,
            ) -> tuple[FakeTensor]:
                return (sample - model_output * 0.01,)

        class EulerDiscreteScheduler(FakeScheduler):
            pass

        class LCMScheduler(FakeScheduler):
            pass

        class DPMSolverMultistepScheduler(FakeScheduler):
            def step(
                self,
                model_output: FakeTensor,
                t: Any,
                sample: FakeTensor,
                return_dict: bool = False,
            ) -> tuple[FakeTensor]:
                return (sample - model_output * 0.01,)

        class FakePipe:
            _commit_hash = base_sha
            vae_scale_factor = 8

            def __init__(self) -> None:
                self.scheduler: FakeScheduler = EulerDiscreteScheduler("EulerDiscreteScheduler")
                self.vae = FakeVae("full", scaling_factor=0.13025)
                self.unet = FakeUNet()
                self.image_processor = FakeImageProcessor()
                self.config = types.SimpleNamespace(requires_aesthetics_score=False)
                self.dtype = "fp16"
                self.lora_enabled = False
                self.active_adapters: list[str] = []

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakePipe":
                trace["base_loads"] += 1
                return cls()

            def to(self, device: Any = None, dtype: Any = None) -> "FakePipe":
                if dtype is not None:
                    self.dtype = str(dtype)
                    self.vae.dtype = str(dtype)
                    self.unet.dtype = str(dtype)
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                return None

            def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
                trace["lora_loads"] += 1
                self.lora_enabled = True

            def enable_lora(self) -> None:
                self.lora_enabled = True
                trace["lora_toggle_events"].append(("enable",))

            def disable_lora(self) -> None:
                self.lora_enabled = False
                trace["lora_toggle_events"].append(("disable",))

            def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
                self.active_adapters = list(names)
                trace["lora_toggle_events"].append(
                    ("set_adapters", list(names), list(adapter_weights) if adapter_weights else None)
                )

            def encode_prompt(
                self,
                *,
                prompt: str,
                prompt_2: Any = None,
                device: str = "cuda",
                num_images_per_prompt: int = 1,
                do_classifier_free_guidance: bool = True,
                negative_prompt: str | None = None,
                negative_prompt_2: Any = None,
            ) -> tuple[FakeTensor, FakeTensor | None, FakeTensor, FakeTensor | None]:
                pl = prompt.lower()
                sig = 0.18 if "lace" in pl else (0.04 if "plain" in pl else 0.10)
                pos = FakeTensor([[[sig] * 4]], device=device, dtype=self.unet.dtype)
                pool = FakeTensor([[sig] * 4], device=device, dtype=self.unet.dtype)
                if do_classifier_free_guidance:
                    neg = FakeTensor([[[0.0] * 4]], device=device, dtype=self.unet.dtype)
                    npool = FakeTensor([[0.0] * 4], device=device, dtype=self.unet.dtype)
                    return pos, neg, pool, npool
                return pos, None, pool, None

        cuda_ns = types.SimpleNamespace(
            OutOfMemoryError=RuntimeError,
            Event=FakeEvent,
            is_available=lambda: True,
            get_device_name=lambda idx: "NVIDIA A100-SXM4-40GB",
            get_device_properties=lambda idx: types.SimpleNamespace(total_memory=40 * 1024**3),
            synchronize=lambda idx=0: None,
            reset_peak_memory_stats=lambda idx=0: None,
            empty_cache=lambda: None,
            memory_allocated=lambda idx=0: 12 * 1024**3,
            max_memory_allocated=lambda idx=0: 16 * 1024**3,
            max_memory_reserved=lambda idx=0: 18 * 1024**3,
        )
        torch_ns = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=cuda_ns,
            version=types.SimpleNamespace(cuda="12.4"),
            backends=types.SimpleNamespace(
                cudnn=types.SimpleNamespace(version=lambda: 90100),
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            ),
            Generator=FakeGenerator,
            inference_mode=lambda: nullcontext(),
            tensor=lambda data, device="cuda", dtype="bf16": FakeTensor(data, device=device, dtype=dtype),
            cat=lambda ts, dim=0: FakeTensor(
                [row for t in ts for row in t.data], device=ts[0].device, dtype=ts[0].dtype
            ),
            randn=lambda shape, generator=None, device="cuda", dtype="bf16": FakeTensor(
                _zeros(shape, 0.01), device=device, dtype=dtype
            ),
        )
        diffusers_kwargs: dict[str, Any] = {
            "StableDiffusionXLImg2ImgPipeline": FakePipe,
            "AutoencoderKL": FakePipe,
            "AutoencoderTiny": FakeAutoencoderTiny,
            "EulerDiscreteScheduler": EulerDiscreteScheduler,
            "LCMScheduler": LCMScheduler,
        }
        if include_dpmpp_scheduler:
            diffusers_kwargs["DPMSolverMultistepScheduler"] = DPMSolverMultistepScheduler
        diffusers_ns = types.SimpleNamespace(**diffusers_kwargs)
        return torch_ns, diffusers_ns, FakePilMod, trace

    def test_mocked_a100_resolves_all_hf_revisions_strengths_and_png_sha256s(self) -> None:
        base_sha = "462165984030d82259a11f4367a4eed129e94a7b"
        lcm_sha = "1" * 40
        tae_sha = "2" * 40

        hub_dir = self.tmp_dir / "hf_hub"
        lcm_ref = hub_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs" / "main"
        lcm_ref.parent.mkdir(parents=True, exist_ok=True)
        lcm_ref.write_text(lcm_sha + "\n", encoding="utf-8")

        torch_ns, diffusers_ns, pil_mod, trace = self._build_fake_cuda_modules(
            base_sha=base_sha,
            tae_sha=tae_sha,
        )
        backend = DiffusersPreviewDetailBackend(
            torch_module=torch_ns,
            diffusers_module=diffusers_ns,
            pil_image_module=pil_mod,
        )
        out_dir = self.tmp_dir / "a100_sweep"
        selected_ids = (
            BASELINE_CONDITION_ID,
            "vae_full_lcm_s6_cfg1p5_512",
            "full_vae_str065_lcm8",
            "full_vae_str070_lcm6",
            "full_vae_str075_lcm4",
            "full_vae_str075",
        )
        cfg = PreviewDetailConfig(
            output_dir=out_dir,
            flat_output=True,
            base_size=32,
            high_size=32,
            repeats=1,
            warmup=False,
            tile_size=64,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            include_strength_sweep=True,
            conditions=selected_ids,
        )

        # Spy on run_latent_multidiffusion_rgba to assert exact per-condition strength passed
        observed_strengths: list[tuple[str, float, int]] = []
        import experiments.compare_preview_detail as cpd_mod

        orig_md = cpd_mod.run_latent_multidiffusion_rgba

        def _spy_md(*args: Any, **kwargs: Any) -> Any:
            out_rgba, md_res = orig_md(*args, **kwargs)
            observed_strengths.append(
                (
                    str(kwargs["num_inference_steps"]),
                    float(kwargs["strength"]),
                    int(md_res.steps_executed),
                )
            )
            return out_rgba, md_res

        with (
            mock.patch.object(cpd_mod, "run_latent_multidiffusion_rgba", side_effect=_spy_md),
            mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            mock.patch.dict(
                os.environ,
                {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(self.tmp_dir)},
                clear=False,
            ),
        ):
            code, manifest, mpath = run_preview_detail_benchmark(cfg, backend=backend)

        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()
        self.assertEqual(manifest["execution_mode"], "gpu_diffusers")
        self.assertIs(manifest["real_gpu_verified"], True)

        # Full HF commit-SHA provenance populated for base SDXL + both auxiliary repos
        self.assertEqual(manifest["model_revision"], base_sha)
        self.assertEqual(manifest["resolved_model_revision"], base_sha)
        self.assertEqual(
            manifest["auxiliary_model_revisions"],
            {
                "lcm_lora_sdxl": {
                    "repo_id": "latent-consistency/lcm-lora-sdxl",
                    "revision": lcm_sha,
                    "loaded": True,
                },
                "taesdxl": {
                    "repo_id": "madebyollin/taesdxl",
                    "revision": tae_sha,
                    "loaded": True,
                },
            },
        )
        self.assertEqual(manifest["model_load"]["cold_lcm_lora_load"]["resolved_revision"], lcm_sha)
        self.assertEqual(manifest["model_load"]["cold_taesdxl_load"]["resolved_revision"], tae_sha)

        # Zero weight reloads across TAESDXL -> full VAE transitions
        self.assertEqual(trace["taesdxl_loads"], 1)
        self.assertEqual(trace["lora_loads"], 1)
        self.assertFalse(manifest["vae_manager_stats"]["weights_reloaded"])

        # Each condition runs 3 passes (warm_1, plain_control, stroke_step2) with exact strength & eff_steps
        expected_per_cond = [
            ("6", 0.55, 3),  # baseline_lcm_s6_cfg1p5_512_taesdxl
            ("6", 0.55, 3),  # vae_full_lcm_s6_cfg1p5_512
            ("8", 0.65, 5),  # full_vae_str065_lcm8
            ("6", 0.70, 4),  # full_vae_str070_lcm6
            ("4", 0.75, 3),  # full_vae_str075_lcm4
            ("8", 0.75, 6),  # full_vae_str075
        ]
        expected_all_calls = [item for item in expected_per_cond for _ in range(3)]
        self.assertEqual(observed_strengths, expected_all_calls)

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        self.assertEqual(by_id[BASELINE_CONDITION_ID]["vae_active"], "tiny")
        for cid in selected_ids[1:]:
            self.assertEqual(by_id[cid]["vae_active"], "full")
            self.assertTrue(by_id[cid]["lora_active"])
            self.assertEqual(by_id[cid]["timings"]["timing_method"], "cuda_event")

        # 2 inputs + 6 conditions * 3 passes + 1 contact sheet = 21 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 21)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_dir, manifest)

        summary_text = (out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn(base_sha, summary_text)
        self.assertIn(lcm_sha, summary_text)
        self.assertIn(tae_sha, summary_text)
        self.assertIn("Sweep 5: Full SDXL VAE + Higher Preview Strength (32x32)", summary_text)

    def test_mocked_a100_nonlcm_dpmpp_karras_and_lcm_roundtrip_zero_reload(self) -> None:
        base_sha = "462165984030d82259a11f4367a4eed129e94a7b"
        lcm_sha = "1" * 40
        tae_sha = "2" * 40

        hub_dir = self.tmp_dir / "hf_hub_nonlcm"
        lcm_ref = hub_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs" / "main"
        lcm_ref.parent.mkdir(parents=True, exist_ok=True)
        lcm_ref.write_text(lcm_sha + "\n", encoding="utf-8")

        torch_ns, diffusers_ns, pil_mod, trace = self._build_fake_cuda_modules(
            base_sha=base_sha,
            tae_sha=tae_sha,
        )
        backend = DiffusersPreviewDetailBackend(
            torch_module=torch_ns,
            diffusers_module=diffusers_ns,
            pil_image_module=pil_mod,
        )
        out_dir = self.tmp_dir / "a100_nonlcm_roundtrip"
        # Interleave LCM and non-LCM conditions to verify clean bidirectional LoRA + scheduler + VAE toggles
        selected_ids = (
            BASELINE_CONDITION_ID,
            "nonlcm_dpmpp_s8_cfg5_str065_512",
            "vae_full_lcm_s6_cfg1p5_512",
            "nonlcm_dpmpp_s10_cfg5_str070_512",
            "nonlcm_dpmpp_s10_cfg5_str075_512",
            "full_vae_str075",
        )
        cfg = PreviewDetailConfig(
            output_dir=out_dir,
            flat_output=True,
            base_size=32,
            high_size=32,
            repeats=1,
            warmup=False,
            tile_size=64,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            conditions=selected_ids,
        )

        observed_passes: list[tuple[str, bool, bool, str, int, float, float, int]] = []
        import experiments.compare_preview_detail as cpd_mod

        orig_md = cpd_mod.run_latent_multidiffusion_rgba

        def _spy_md(pipe: Any, *args: Any, **kwargs: Any) -> Any:
            out_rgba, md_res = orig_md(pipe, *args, **kwargs)
            observed_passes.append(
                (
                    pipe.scheduler.name,
                    bool(pipe.scheduler.use_karras_sigmas),
                    bool(pipe.lora_enabled),
                    str(pipe.vae.kind),
                    int(kwargs["num_inference_steps"]),
                    float(kwargs["strength"]),
                    float(kwargs["guidance_scale"]),
                    int(md_res.steps_executed),
                )
            )
            return out_rgba, md_res

        with (
            mock.patch.object(cpd_mod, "run_latent_multidiffusion_rgba", side_effect=_spy_md),
            mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            mock.patch.dict(
                os.environ,
                {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(self.tmp_dir)},
                clear=False,
            ),
        ):
            code, manifest, mpath = run_preview_detail_benchmark(cfg, backend=backend)

        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()
        self.assertEqual(manifest["execution_mode"], "gpu_diffusers")
        self.assertIs(manifest["real_gpu_verified"], True)

        # ZERO weight reloads across base SDXL, LCM-LoRA, TAESDXL, and schedulers
        self.assertEqual(trace["base_loads"], 1)
        self.assertEqual(trace["lora_loads"], 1)
        self.assertEqual(trace["taesdxl_loads"], 1)
        self.assertFalse(manifest["vae_manager_stats"]["weights_reloaded"])
        self.assertEqual(
            trace["scheduler_builds"],
            [
                ("EulerDiscreteScheduler", {}),
                ("LCMScheduler", {}),
                ("DPMSolverMultistepScheduler", {"use_karras_sigmas": True}),
            ],
        )

        # Exact LoRA toggle sequence: init disable -> LCM enable -> non-LCM disable -> LCM enable -> non-LCM disable -> LCM enable
        self.assertEqual(
            trace["lora_toggle_events"],
            [
                ("disable",),
                ("enable",),
                ("set_adapters", ["lcm"], [1.0]),
                ("disable",),
                ("enable",),
                ("set_adapters", ["lcm"], [1.0]),
                ("disable",),
                ("enable",),
                ("set_adapters", ["lcm"], [1.0]),
            ],
        )

        # Each condition runs 3 passes (warm_1, plain_control, stroke_step2) with exact live pipe state
        expected_per_cond = [
            ("LCMScheduler", False, True, "tiny", 6, 0.55, 1.5, 3),
            ("DPMSolverMultistepScheduler", True, False, "full", 8, 0.65, 5.0, 5),
            ("LCMScheduler", False, True, "full", 6, 0.55, 1.5, 3),
            ("DPMSolverMultistepScheduler", True, False, "full", 10, 0.70, 5.0, 7),
            ("DPMSolverMultistepScheduler", True, False, "full", 10, 0.75, 5.0, 7),
            ("LCMScheduler", False, True, "full", 8, 0.75, 1.5, 6),
        ]
        expected_all_passes = [item for item in expected_per_cond for _ in range(3)]
        self.assertEqual(observed_passes, expected_all_passes)

        # HF revision provenance stays completely intact
        self.assertEqual(manifest["model_revision"], base_sha)
        self.assertEqual(manifest["resolved_model_revision"], base_sha)
        self.assertEqual(
            manifest["auxiliary_model_revisions"],
            {
                "lcm_lora_sdxl": {
                    "repo_id": "latent-consistency/lcm-lora-sdxl",
                    "revision": lcm_sha,
                    "loaded": True,
                },
                "taesdxl": {
                    "repo_id": "madebyollin/taesdxl",
                    "revision": tae_sha,
                    "loaded": True,
                },
            },
        )

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        for cid in NONLCM_PREVIEW_CONDITION_IDS:
            rec = by_id[cid]
            self.assertFalse(rec["use_lcm_lora"])
            self.assertFalse(rec["lora_active"])
            self.assertEqual(rec["vae_active"], "full")
            self.assertEqual(rec["scheduler"], "dpmpp_2m_karras")
            self.assertEqual(rec["scheduler_active"], "dpmpp_2m_karras")
            self.assertEqual(rec["guidance_scale"], 5.0)
            self.assertEqual(rec["timings"]["timing_method"], "cuda_event")

        for cid in (BASELINE_CONDITION_ID, "vae_full_lcm_s6_cfg1p5_512", "full_vae_str075"):
            rec = by_id[cid]
            self.assertTrue(rec["use_lcm_lora"])
            self.assertTrue(rec["lora_active"])
            self.assertEqual(rec["scheduler"], "lcm")
            self.assertEqual(rec["scheduler_active"], "lcm")

        # 2 inputs + 6 conditions * 3 passes + 1 contact sheet = 21 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 21)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_dir, manifest)

        summary_text = (out_dir / "summary.md").read_text(encoding="utf-8")
        self.assertIn(base_sha, summary_text)
        self.assertIn(lcm_sha, summary_text)
        self.assertIn(tae_sha, summary_text)
        self.assertIn(
            "Sweep 6: Fast Non-LCM High-CFG Preview (DPM++ 2M Karras, Full VAE, 32x32)",
            summary_text,
        )

    def test_mocked_a100_nonlcm_only_sweep_keeps_lora_disabled_and_records_provenance(self) -> None:
        base_sha = "462165984030d82259a11f4367a4eed129e94a7b"
        lcm_sha = "3" * 40
        tae_sha = "4" * 40

        hub_dir = self.tmp_dir / "hf_hub_nonlcm_only"
        lcm_ref = hub_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs" / "main"
        lcm_ref.parent.mkdir(parents=True, exist_ok=True)
        lcm_ref.write_text(lcm_sha + "\n", encoding="utf-8")

        torch_ns, diffusers_ns, pil_mod, trace = self._build_fake_cuda_modules(
            base_sha=base_sha,
            tae_sha=tae_sha,
        )
        backend = DiffusersPreviewDetailBackend(
            torch_module=torch_ns,
            diffusers_module=diffusers_ns,
            pil_image_module=pil_mod,
        )
        out_dir = self.tmp_dir / "a100_nonlcm_only"
        cfg = PreviewDetailConfig(
            output_dir=out_dir,
            flat_output=True,
            base_size=32,
            high_size=32,
            repeats=1,
            warmup=False,
            tile_size=64,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            conditions=NONLCM_PREVIEW_CONDITION_IDS,
        )

        with (
            mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            mock.patch.dict(
                os.environ,
                {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(self.tmp_dir)},
                clear=False,
            ),
        ):
            code, manifest, mpath = run_preview_detail_benchmark(cfg, backend=backend)

        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()
        self.assertEqual(trace["base_loads"], 1)
        self.assertEqual(trace["lora_loads"], 1)
        self.assertEqual(trace["taesdxl_loads"], 1)
        # LoRA disabled right after load and never re-enabled for non-LCM-only sweep
        self.assertEqual(trace["lora_toggle_events"], [("disable",)])
        self.assertTrue(
            all(
                sched == "DPMSolverMultistepScheduler" and use_karras is True
                for sched, _, use_karras in trace["scheduler_calls"]
            )
        )
        self.assertTrue(all(kind == "full" for kind in trace["vae_decode_kinds"]))
        self.assertEqual(manifest["model_revision"], base_sha)
        self.assertEqual(manifest["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"], lcm_sha)
        self.assertEqual(manifest["auxiliary_model_revisions"]["taesdxl"]["revision"], tae_sha)
        # 2 inputs + 3 conditions * 3 passes + 1 contact sheet = 12 PNGs
        self.assertEqual(len(manifest["artifacts"]["png_files"]), 12)
        _assert_all_disk_pngs_recorded_with_sha256(self, out_dir, manifest)

    def test_mocked_a100_missing_dpmpp_scheduler_reports_clear_runtime_error(self) -> None:
        torch_ns, diffusers_ns, pil_mod, _ = self._build_fake_cuda_modules(
            base_sha="a" * 40,
            tae_sha="b" * 40,
            include_dpmpp_scheduler=False,
        )
        backend = DiffusersPreviewDetailBackend(
            torch_module=torch_ns,
            diffusers_module=diffusers_ns,
            pil_image_module=pil_mod,
        )
        out_dir = self.tmp_dir / "a100_missing_dpmpp"
        cfg = PreviewDetailConfig(
            output_dir=out_dir,
            flat_output=True,
            base_size=32,
            high_size=32,
            repeats=1,
            warmup=False,
            tile_size=64,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            conditions=("nonlcm_dpmpp_s8_cfg5_str065_512",),
        )
        code, manifest, _ = run_preview_detail_benchmark(cfg, backend=backend)
        self.assertEqual(code, EXIT_RUNTIME_ERROR)
        self.assertEqual(manifest["counts"], {"total": 1, "succeeded": 0, "failed": 1})
        self.assertEqual(manifest["conditions"][0]["status"], "failed")
        self.assertIn("DPMSolverMultistepScheduler", manifest["conditions"][0]["error"]["message"])


if __name__ == "__main__":
    unittest.main()
