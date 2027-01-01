"""Unit tests for AssetInk Issue #78 blinded material-model comparison framework.

Runnable with Python 3.12 stdlib only (zero extra pip dependencies):
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/experiments/test_material_model_comparison.py -v
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from experiments.compare_material_models import (
    CONTRAST_PAIRS,
    CpuSyntheticModelBackend,
    DEFAULT_SEEDS,
    DEFAULT_TRACKS,
    DiffusersMaterialModelBackend,
    GenerationCallResult,
    MODEL_CANDIDATES,
    MODEL_CANDIDATES_BY_ID,
    ModelComparisonConfig,
    REQUIRED_CANDIDATE_KEYS,
    SDXL_VERIFIED_REVISION,
    apply_strict_rgba_and_lasso,
    build_blind_key,
    build_material_benchmark_suite,
    main as cli_main,
    run_material_model_comparison,
    verify_output_invariants,
)
from experiments.png_utils import RgbaImage, read_png_file
from experiments.sdxl_baseline import (
    CudaOomError,
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_VALIDATION_ERROR,
    EnvironmentPolicyError,
    InferenceRuntimeError,
)


class TestModelCandidatesRegistry(unittest.TestCase):
    def test_required_metadata_fields_complete_for_all_candidates(self) -> None:
        self.assertGreaterEqual(len(MODEL_CANDIDATES), 8)
        seen_ids: set[str] = set()
        for entry in MODEL_CANDIDATES:
            for key in REQUIRED_CANDIDATE_KEYS:
                self.assertIn(key, entry, f"Missing key '{key}' in candidate {entry}")

            cid = entry["candidate_id"]
            self.assertIsInstance(cid, str)
            self.assertTrue(cid.strip())
            self.assertNotIn(cid, seen_ids, f"Duplicate candidate_id '{cid}'")
            seen_ids.add(cid)

            for str_key in ("label", "model_id", "license", "recommended_dtype", "notes"):
                self.assertIsInstance(entry[str_key], str, f"{cid}.{str_key} must be str")
                self.assertTrue(entry[str_key].strip(), f"{cid}.{str_key} must be non-empty")

            self.assertIsInstance(entry["min_vram_gb"], (int, float))
            self.assertGreater(float(entry["min_vram_gb"]), 0.0)
            self.assertIn(entry["recommended_dtype"], ("bf16", "fp16", "fp32"))

            for flag in (
                "supports_material_masks",
                "supports_reference_image",
                "supports_region_mask",
                "supports_negative_prompt",
            ):
                self.assertIsInstance(entry[flag], bool, f"{cid}.{flag} must be bool")

    def test_expected_model_families_and_verified_sdxl_revision(self) -> None:
        expected = {
            "sdxl_baseline",
            "sdxl_tuned",
            "animagine_xl_4",
            "illustrious_xl",
            "kohaku_xl_zeta",
            "sd35_medium",
            "sd35_large",
            "flux1_schnell",
            "flux1_dev",
            "flux2_klein_4b",
            "flux2_dev",
        }
        self.assertTrue(expected.issubset(set(MODEL_CANDIDATES_BY_ID.keys())))

        for sdxl_id in ("sdxl_baseline", "sdxl_tuned"):
            spec = MODEL_CANDIDATES_BY_ID[sdxl_id]
            self.assertEqual(spec["model_id"], "stabilityai/stable-diffusion-xl-base-1.0")
            self.assertEqual(spec["model_revision"], SDXL_VERIFIED_REVISION)
            self.assertTrue(spec["supports_material_masks"])
            self.assertTrue(spec["supports_reference_image"])
            self.assertTrue(spec["supports_region_mask"])
            self.assertTrue(spec["supports_negative_prompt"])

        # Distilled FLUX candidates must honestly advertise negative_prompt=False
        self.assertEqual(MODEL_CANDIDATES_BY_ID["flux1_schnell"]["license"], "Apache-2.0")
        self.assertFalse(MODEL_CANDIDATES_BY_ID["flux1_schnell"]["supports_negative_prompt"])
        self.assertEqual(MODEL_CANDIDATES_BY_ID["flux2_klein_4b"]["license"], "Apache-2.0")
        self.assertTrue(MODEL_CANDIDATES_BY_ID["flux2_klein_4b"]["supports_reference_image"])


class TestSameColorContrastFixtures(unittest.TestCase):
    def test_single_material_contrast_pairs_have_identical_rgb_and_exact_hex(self) -> None:
        suite1 = build_material_benchmark_suite(size=512, layouts=("single",))
        suite2 = build_material_benchmark_suite(size=512, layouts=("single",))
        self.assertEqual(len(suite1.cases), 6)  # 3 contrast pairs * (detailed + control)

        expected_rgb = {
            "lace": ("#FFD4D4", (255, 212, 212)),
            "wood": ("#8B5A2B", (139, 90, 43)),
            "metal": ("#B0B8C1", (176, 184, 193)),
        }

        for pair in CONTRAST_PAIRS:
            det = suite1.get_case(f"single_{pair.material_slot}_detailed")
            ctl = suite1.get_case(f"single_{pair.material_slot}_control")
            det2 = suite2.get_case(f"single_{pair.material_slot}_detailed")

            # Deterministic generation across repeated calls
            self.assertEqual(det.image.pixels, det2.image.pixels)
            self.assertEqual(det.regions[0].mask, det2.regions[0].mask)

            # Exact 512x512 RGBA and byte-for-byte identical RGB/mask across detailed vs control
            self.assertEqual((det.image.width, det.image.height), (512, 512))
            self.assertEqual(det.image.pixels, ctl.image.pixels)
            self.assertEqual(det.regions[0].mask, ctl.regions[0].mask)

            # Prompts must genuinely differ between detailed and control in both JP and EN
            self.assertNotEqual(det.prompts_jp[pair.material_slot], ctl.prompts_jp[pair.material_slot])
            self.assertNotEqual(det.prompts_en[pair.material_slot], ctl.prompts_en[pair.material_slot])

            # Every masked pixel matches exact target flat RGB; every unmasked pixel is (0,0,0,0)
            exp_hex, (er, eg, eb) = expected_rgb[pair.material_slot]
            self.assertEqual(pair.hex_color, exp_hex)
            mask = det.regions[0].mask
            px = det.image.pixels
            opaque_count = 0
            for idx, m in enumerate(mask):
                p = idx * 4
                if m > 0:
                    self.assertEqual((px[p], px[p + 1], px[p + 2], px[p + 3]), (er, eg, eb, 255))
                    opaque_count += 1
                else:
                    self.assertEqual((px[p], px[p + 1], px[p + 2], px[p + 3]), (0, 0, 0, 0))
            self.assertEqual(opaque_count, det.regions[0].pixel_count)
            self.assertGreater(opaque_count, 0)

    def test_adjacent_3_material_masks_are_strictly_disjoint_and_adjacent(self) -> None:
        suite = build_material_benchmark_suite(size=512, layouts=("adjacent_3mat",))
        det = suite.get_case("adjacent_3mat_detailed")
        ctl = suite.get_case("adjacent_3mat_control")
        swap = suite.get_case("adjacent_3mat_lace_swap")
        stroke = suite.get_case("adjacent_3mat_stroke_added")
        lasso = suite.get_case("adjacent_3mat_lasso_lace")

        # Same-color invariance across detailed, control, and lace-swap inputs
        self.assertEqual(det.image.pixels, ctl.image.pixels)
        self.assertEqual(det.image.pixels, swap.image.pixels)
        self.assertEqual(det.image.pixels, lasso.image.pixels)

        self.assertEqual(len(det.regions), 3)
        by_slot = {r.slot: r for r in det.regions}
        m_wood = by_slot["wood"].mask
        m_metal = by_slot["metal"].mask
        m_lace = by_slot["lace"].mask

        # Zero overlap across all 3 masks, and exact coverage of opaque pixels + exact RGBs
        px = det.image.pixels
        for idx in range(512 * 512):
            w = 1 if m_wood[idx] > 0 else 0
            m = 1 if m_metal[idx] > 0 else 0
            l = 1 if m_lace[idx] > 0 else 0
            self.assertLessEqual(w + m + l, 1, f"Mask overlap at pixel index {idx}")
            p = idx * 4
            rgba = (px[p], px[p + 1], px[p + 2], px[p + 3])
            if w:
                self.assertEqual(rgba, (139, 90, 43, 255))
            elif m:
                self.assertEqual(rgba, (176, 184, 193, 255))
            elif l:
                self.assertEqual(rgba, (255, 212, 212, 255))
            else:
                self.assertEqual(rgba, (0, 0, 0, 0))

        # Direct 0-pixel-gap adjacency at both seams: wood|metal and metal|lace
        self.assertEqual(by_slot["wood"].bbox[2], by_slot["metal"].bbox[0])
        self.assertEqual(by_slot["metal"].bbox[2], by_slot["lace"].bbox[0])

        # Stroke-added fixture modifies ONLY inside wood mask, leaving metal/lace/bg untouched
        spx = stroke.image.pixels
        wood_changed = 0
        for idx in range(512 * 512):
            p = idx * 4
            same = px[p : p + 4] == spx[p : p + 4]
            if m_wood[idx] > 0:
                if not same:
                    wood_changed += 1
            else:
                self.assertTrue(same, f"Stroke-added fixture modified pixel outside wood at {idx}")
        self.assertGreater(wood_changed, 0)

        # Lasso mask covers strictly the lace band
        self.assertEqual(lasso.region_mask, m_lace)

    def test_strict_rgba_and_invariant_verifier_detect_exact_pixel_violations(self) -> None:
        suite = build_material_benchmark_suite(size=64, layouts=("adjacent_3mat",))
        lasso = suite.get_case("adjacent_3mat_lasso_lace")
        noisy_rgb = bytes([200, 100, 50] * (64 * 64))

        cleaned = apply_strict_rgba_and_lasso(lasso.image, noisy_rgb, region_mask=lasso.region_mask)
        inv_ok = verify_output_invariants(lasso.image, cleaned, region_mask=lasso.region_mask)
        self.assertEqual(inv_ok["transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv_ok["alpha_mismatch_pixels"], 0)
        self.assertEqual(inv_ok["outside_lasso_changed_pixels"], 0)

        # Corrupt 1 transparent background pixel (0,0) and 1 outside-lasso wood pixel
        corrupt = bytearray(cleaned.pixels)
        corrupt[0:4] = bytes((12, 34, 56, 0))  # transparent bg non-zero RGB
        wood_x, wood_y = lasso.regions[0].bbox[0], lasso.regions[0].bbox[1]
        wp = (wood_y * 64 + wood_x) * 4
        corrupt[wp] = (corrupt[wp] + 17) & 0xFF  # outside-lasso wood pixel altered
        corrupt[wp + 3] = 200  # alpha mismatch
        bad_img = RgbaImage(width=64, height=64, pixels=bytes(corrupt), source_color_type=6)

        inv_bad = verify_output_invariants(lasso.image, bad_img, region_mask=lasso.region_mask)
        self.assertEqual(inv_bad["transparent_bg_changed_pixels"], 1)
        self.assertEqual(inv_bad["alpha_mismatch_pixels"], 1)
        self.assertEqual(inv_bad["outside_lasso_changed_pixels"], 2)


class TestBlindedKeyDeterminism(unittest.TestCase):
    def test_blind_key_is_deterministic_order_invariant_and_bijective(self) -> None:
        cands_a = ["sdxl_baseline", "sdxl_tuned", "animagine_xl_4", "flux1_schnell", "flux2_klein_4b"]
        cands_b = list(reversed(cands_a))

        key1 = build_blind_key(cands_a, blind_seed=7801)
        key2 = build_blind_key(cands_b, blind_seed=7801)
        self.assertEqual(key1, key2)

        # Exact bijection with candidate_A .. candidate_E
        self.assertEqual(
            key1["blind_ids"],
            ["candidate_A", "candidate_B", "candidate_C", "candidate_D", "candidate_E"],
        )
        for bid, meta in key1["blind_to_candidate"].items():
            cid = meta["candidate_id"]
            self.assertEqual(key1["candidate_to_blind"][cid], bid)

        # Distinct blind seed yields a different permutation
        key_other = build_blind_key(cands_a, blind_seed=9999)
        self.assertNotEqual(key1["candidate_to_blind"], key_other["candidate_to_blind"])


class TestEndToEndCliAndBackends(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_cli_produces_valid_manifest_blind_key_rubric_and_summary(self) -> None:
        out_dir = self.tmp_dir / "runs"
        selected = ["sdxl_baseline", "sdxl_tuned", "animagine_xl_4", "flux1_schnell", "flux2_klein_4b"]
        code = cli_main(
            [
                "--dry-run",
                "--output-dir",
                str(out_dir),
                "--run-id",
                "i78-dryrun-test",
                "--size",
                "64",
                "--candidates",
                *selected,
                "--tracks",
                "jp_only",
                "en_equivalent",
                "with_reference",
                "--modes",
                "preview",
                "finish",
                "--seeds",
                "42",
                "101",
                "202",
            ]
        )
        self.assertEqual(code, EXIT_OK)

        run_dir = out_dir / "i78-dryrun-test"
        manifest_path = run_dir / "manifest.json"
        blind_key_path = run_dir / "blind_key.json"
        rubric_path = run_dir / "blinded" / "blind_rubric.json"
        summary_path = run_dir / "summary.md"

        for p in (manifest_path, blind_key_path, rubric_path, summary_path):
            self.assertTrue(p.is_file(), f"Missing expected artifact: {p}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        blind_key = json.loads(blind_key_path.read_text(encoding="utf-8"))
        rubric_text = rubric_path.read_text(encoding="utf-8")
        summary_text = summary_path.read_text(encoding="utf-8")

        # Non-GPU verification fields
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertTrue(manifest["disclaimer"])
        self.assertEqual(manifest["config"]["seeds"], list(DEFAULT_SEEDS))
        self.assertEqual(manifest["config"]["tracks"], list(DEFAULT_TRACKS))

        # Blinded rubric MUST NOT leak real candidate IDs or model IDs
        for cid in selected:
            self.assertNotIn(cid, rubric_text)
            self.assertNotIn(MODEL_CANDIDATES_BY_ID[cid]["model_id"], rubric_text)
        for bid in blind_key["blind_ids"]:
            self.assertIn(bid, rubric_text)

        # Verify track separation & honest skipping of unsupported reference_image candidate
        flux_ref = manifest["candidates"]["flux1_schnell"]["tracks"]["with_reference"]
        self.assertEqual(flux_ref["status"], "skipped_unsupported")
        self.assertTrue(flux_ref["skip_reason"])
        self.assertEqual(manifest["candidates"]["flux1_schnell"]["tracks"]["jp_only"]["status"], "ok")
        self.assertEqual(manifest["candidates"]["flux2_klein_4b"]["tracks"]["with_reference"]["status"], "ok")

        # Verify cold/first/warm latency separation, invariants (0 errors), and blinded PNG files
        for cid in selected:
            crec = manifest["candidates"][cid]
            self.assertGreaterEqual(crec["cold_model_load_ms"], 0.0)
            self.assertGreaterEqual(crec["first_inference_ms"], 0.0)
            for track in ("jp_only", "en_equivalent"):
                for mode in ("preview", "finish"):
                    mrec = crec["tracks"][track]["modes"][mode]
                    wstats = mrec["warm_latency_stats"]
                    self.assertEqual(wstats["count"], 11 * 3)  # 11 cases * 3 seeds
                    self.assertGreaterEqual(wstats["p95_gpu_ms"], wstats["median_gpu_ms"])

                    # Strict 0-pixel invariant errors
                    inv = mrec["invariants"]
                    self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
                    self.assertEqual(inv["alpha_mismatch_pixels_total"], 0)
                    self.assertEqual(inv["outside_lasso_changed_pixels_total"], 0)

                    # Same-color contrast & stroke stability metrics populated
                    self.assertIn("single_lace_vs_plain_cloth", mrec["same_color_contrasts"])
                    self.assertIn("adjacent_3mat_wood_vs_brown_resin", mrec["same_color_contrasts"])
                    self.assertIsNotNone(mrec["cross_material_bleed"])
                    self.assertIsNotNone(mrec["stroke_addition_stability"])
                    self.assertGreater(mrec["stroke_addition_stability"]["touched_stroke_box_l1_mean"], 0.0)
                    self.assertEqual(mrec["stroke_addition_stability"]["untouched_regions_l1_mean"], 0.0)

                    # Verify sample blinded PNG decodes cleanly at exact 64x64
                    first_case = mrec["cases"][0]
                    self.assertTrue(first_case["blinded_output_path"].startswith("blinded/candidate_"))
                    self.assertNotIn(cid, first_case["blinded_output_path"])
                    decoded = read_png_file(run_dir / first_case["blinded_output_path"])
                    self.assertEqual((decoded.width, decoded.height), (64, 64))

        # Verify blinded contact sheets exist and decode cleanly
        sheets = manifest["artifacts"]["contact_sheets"]
        self.assertIn("jp_only_preview", sheets)
        self.assertIn("en_equivalent_finish", sheets)
        for sheet_path_str in sheets.values():
            sheet_img = read_png_file(Path(sheet_path_str))
            self.assertGreater(sheet_img.width, 64)
            self.assertGreater(sheet_img.height, 32)

        # Verify deltas separate tuned SDXL vs baseline from alternative models
        deltas = manifest["comparison_deltas"]
        self.assertIn("jp_only:preview", deltas["tuned_sdxl_vs_baseline"])
        self.assertIn("jp_only:finish", deltas["tuned_sdxl_vs_baseline"])
        self.assertIn("animagine_xl_4", deltas["alternatives_vs_baseline_and_tuned"])
        self.assertIn("flux1_schnell", deltas["alternatives_vs_baseline_and_tuned"])

        # Verify summary.md includes all required sections
        self.assertIn("Cold Load vs Warm Inference Latency & Peak VRAM", summary_text)
        self.assertIn("Track: `jp_only`", summary_text)
        self.assertIn("Track: `en_equivalent`", summary_text)
        self.assertIn("Track: `with_reference`", summary_text)
        self.assertIn("Tuned-SDXL vs Alternative-Model Deltas", summary_text)
        self.assertIn("real_gpu_verified=false", summary_text)

    def test_stub_backend_subprocess_and_validation_errors(self) -> None:
        out_dir = self.tmp_dir / "stub_runs"
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                "experiments/compare_material_models.py",
                "--backend",
                "stub",
                "--output-dir",
                str(out_dir),
                "--run-id",
                "stub-e2e",
                "--size",
                "64",
                "--candidates",
                "sdxl_baseline",
                "sdxl_tuned",
                "--tracks",
                "jp_only",
                "--modes",
                "preview",
                "--seeds",
                "42",
                "101",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, EXIT_OK, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["execution_mode"], "stub")
        self.assertFalse(payload["real_gpu_verified"])

        # Unknown candidate returns EXIT_VALIDATION_ERROR
        bad_code = cli_main(
            [
                "--dry-run",
                "--output-dir",
                str(out_dir),
                "--candidates",
                "nonexistent_model",
            ]
        )
        self.assertEqual(bad_code, EXIT_VALIDATION_ERROR)

    def test_diffusers_backend_enforces_a100_h100_gpu_policy_and_records_vram(self) -> None:
        def _build_fake_modules(gpu_name: str):
            class _FakeEvent:
                def __init__(self, enable_timing: bool = True) -> None:
                    self._t = 0.0

                def record(self) -> None:
                    self._t = 12.5

                def elapsed_time(self, other: _FakeEvent) -> float:
                    return 45.25

            class _FakeGenerator:
                def __init__(self, device: str = "cuda") -> None:
                    self.seed = 0

                def manual_seed(self, seed: int) -> _FakeGenerator:
                    self.seed = seed
                    return self

            fake_cuda = types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda idx: gpu_name,
                reset_peak_memory_stats=lambda idx: None,
                Event=_FakeEvent,
                synchronize=lambda idx: None,
                max_memory_allocated=lambda idx: 9 * 1024 * 1024 * 1024,
                max_memory_reserved=lambda idx: 11 * 1024 * 1024 * 1024,
                empty_cache=lambda: None,
            )
            fake_torch = types.SimpleNamespace(
                cuda=fake_cuda,
                bfloat16="bf16_dtype",
                float16="fp16_dtype",
                float32="fp32_dtype",
                Generator=_FakeGenerator,
                inference_mode=lambda: nullcontext(),
            )

            class _FakePilImg:
                def __init__(self, size: tuple[int, int], raw: bytes) -> None:
                    self.size = size
                    self._raw = raw

                def convert(self, mode: str) -> _FakePilImg:
                    return self

                def resize(self, size: tuple[int, int]) -> _FakePilImg:
                    return self

                def tobytes(self) -> bytes:
                    return self._raw

            fake_pil = types.SimpleNamespace(
                frombytes=lambda mode, size, data: _FakePilImg(size, data)
            )

            class _FakePipe:
                _commit_hash = SDXL_VERIFIED_REVISION

                def __init__(self) -> None:
                    self.scheduler = types.SimpleNamespace(config={"num_train_timesteps": 1000})

                @classmethod
                def from_pretrained(cls, model_id: str, **kwargs):
                    return cls()

                def to(self, **kwargs):
                    return self

                def __call__(self, **kwargs):
                    img = kwargs["image"]
                    return types.SimpleNamespace(images=[img])

            fake_diffusers = types.SimpleNamespace(
                StableDiffusionXLImg2ImgPipeline=_FakePipe,
                AutoPipelineForImage2Image=_FakePipe,
                LCMScheduler=types.SimpleNamespace(from_config=lambda cfg: types.SimpleNamespace(config=cfg)),
                DPMSolverMultistepScheduler=types.SimpleNamespace(
                    from_config=lambda cfg: types.SimpleNamespace(config=cfg)
                ),
            )
            return fake_torch, fake_diffusers, fake_pil

        # 1. Disallowed GPU (NVIDIA L4) MUST be rejected with EXIT_ENV_POLICY_ERROR
        ft_l4, fd_l4, fp_l4 = _build_fake_modules("NVIDIA L4")
        bad_backend = DiffusersMaterialModelBackend(
            device="cuda",
            dtype="bf16",
            torch_module=ft_l4,
            diffusers_module=fd_l4,
            pil_image_module=fp_l4,
        )
        with self.assertRaises(EnvironmentPolicyError) as ctx:
            bad_backend.load_candidate(MODEL_CANDIDATES_BY_ID["sdxl_baseline"])
        self.assertEqual(ctx.exception.exit_code, EXIT_ENV_POLICY_ERROR)

        # 2. Allowed NVIDIA A100 succeeds and marks real_gpu_verified=True with peak VRAM
        ft_a100, fd_a100, fp_a100 = _build_fake_modules("NVIDIA A100-SXM4-40GB")
        ok_backend = DiffusersMaterialModelBackend(
            device="cuda",
            dtype="bf16",
            torch_module=ft_a100,
            diffusers_module=fd_a100,
            pil_image_module=fp_a100,
        )
        cfg = ModelComparisonConfig(
            output_dir=self.tmp_dir / "gpu_mock",
            run_id="mock-a100",
            candidates=("sdxl_baseline",),
            tracks=("jp_only",),
            modes=("preview",),
            layouts=("single",),
            seeds=(42,),
            size=64,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            save_contact_sheets=False,
        )
        code, manifest, _ = run_material_model_comparison(cfg, backend_override=ok_backend)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(manifest["execution_mode"], "gpu_diffusers")
        self.assertTrue(manifest["real_gpu_verified"])
        self.assertIsNone(manifest["disclaimer"])
        self.assertEqual(manifest["candidates"]["sdxl_baseline"]["peak_vram_allocated_mib"], 9216.0)
        self.assertEqual(manifest["candidates"]["sdxl_baseline"]["peak_vram_reserved_mib"], 11264.0)

    def test_continue_on_error_handles_load_failure_and_mid_run_oom_in_summary(self) -> None:
        class _PartialFailBackend(CpuSyntheticModelBackend):
            def __init__(self) -> None:
                super().__init__(mode_name="dry_run")
                self._oom_calls = 0

            def load_candidate(self, candidate: dict) -> object:
                if candidate["candidate_id"] == "sd35_medium":
                    raise InferenceRuntimeError(
                        "401 Gated repo access required",
                        stage="load_candidate",
                    )
                return super().load_candidate(candidate)

            def generate_case(self, candidate: dict, case, **kwargs):
                if candidate["candidate_id"] == "flux2_dev":
                    self._oom_calls += 1
                    if self._oom_calls >= 2:  # fail midway through inference after warmup
                        raise CudaOomError(
                            "CUDA out of memory during flux2_dev inference",
                            stage="generate_case",
                        )
                return super().generate_case(candidate, case, **kwargs)

        cfg = ModelComparisonConfig(
            output_dir=self.tmp_dir / "partial_runs",
            run_id="i78-partial",
            candidates=("sd35_medium", "flux2_dev", "sdxl_baseline"),
            tracks=("jp_only", "en_equivalent"),
            modes=("preview", "finish"),
            layouts=("single",),
            seeds=(42,),
            size=64,
            backend="dry-run",
            continue_on_error=True,
            save_contact_sheets=True,
        )
        code, manifest, mpath = run_material_model_comparison(
            cfg,
            backend_override=_PartialFailBackend(),
        )
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(manifest["status"], "partial")
        assert mpath is not None and mpath.is_file()

        self.assertEqual(manifest["candidates"]["sd35_medium"]["status"], "failed")
        self.assertEqual(
            manifest["candidates"]["sd35_medium"]["error"]["error_code"],
            "INFERENCE_RUNTIME_ERROR",
        )
        self.assertEqual(manifest["candidates"]["flux2_dev"]["status"], "failed")
        self.assertEqual(
            manifest["candidates"]["flux2_dev"]["error"]["error_code"],
            "CUDA_OUT_OF_MEMORY",
        )
        self.assertEqual(manifest["candidates"]["sdxl_baseline"]["status"], "ok")

        summary_path = Path(manifest["artifacts"]["summary_md"])
        self.assertTrue(summary_path.is_file())
        summary_text = summary_path.read_text(encoding="utf-8")
        self.assertIn("INFERENCE_RUNTIME_ERROR", summary_text)
        self.assertIn("CUDA_OUT_OF_MEMORY", summary_text)
        self.assertIn("`sdxl_baseline`", summary_text)

    def test_sdxl_derivative_loads_without_fp16_variant_and_tiny_vae_toggles_per_mode(self) -> None:
        recorded_calls: list[tuple[str, dict]] = []
        tiny_vae_sentinel = object()
        full_vae_sentinel = object()

        class _FakeEvent:
            def __init__(self, enable_timing: bool = True) -> None:
                pass

            def record(self) -> None:
                pass

            def elapsed_time(self, other: _FakeEvent) -> float:
                return 25.0

        class _FakeGenerator:
            def __init__(self, device: str = "cuda") -> None:
                pass

            def manual_seed(self, seed: int) -> _FakeGenerator:
                return self

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx: "NVIDIA A100-SXM4-40GB",
            reset_peak_memory_stats=lambda idx: None,
            Event=_FakeEvent,
            synchronize=lambda idx: None,
            max_memory_allocated=lambda idx: 8 * 1024 * 1024 * 1024,
            max_memory_reserved=lambda idx: 9 * 1024 * 1024 * 1024,
            empty_cache=lambda: None,
        )
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            bfloat16="bf16_dtype",
            float16="fp16_dtype",
            float32="fp32_dtype",
            Generator=_FakeGenerator,
            inference_mode=lambda: nullcontext(),
        )

        class _FakePilImg:
            def __init__(self, size: tuple[int, int], raw: bytes) -> None:
                self.size = size
                self._raw = raw

            def convert(self, mode: str) -> _FakePilImg:
                return self

            def resize(self, size: tuple[int, int]) -> _FakePilImg:
                return self

            def tobytes(self) -> bytes:
                return self._raw

        fake_pil = types.SimpleNamespace(frombytes=lambda mode, size, data: _FakePilImg(size, data))
        observed_vaes: list[tuple[str, object]] = []

        class _FakeSdxlPipe:
            _commit_hash = SDXL_VERIFIED_REVISION

            def __init__(self, model_id: str) -> None:
                self.model_id = model_id
                self.vae = full_vae_sentinel
                self.scheduler = types.SimpleNamespace(config={"num_train_timesteps": 1000})

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                recorded_calls.append((model_id, dict(kwargs)))
                if "animagine" in model_id and "variant" in kwargs:
                    raise ValueError("No fp16 variant files found in animagine repo")
                return cls(model_id)

            def to(self, **kwargs):
                return self

            def __call__(self, **kwargs):
                observed_vaes.append((self.model_id, self.vae))
                return types.SimpleNamespace(images=[kwargs["image"]])

        class _FakeTinyVae:
            @classmethod
            def from_pretrained(cls, repo_id: str, **kwargs):
                return tiny_vae_sentinel

        fake_diffusers = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=_FakeSdxlPipe,
            AutoPipelineForImage2Image=_FakeSdxlPipe,
            AutoencoderTiny=_FakeTinyVae,
            LCMScheduler=types.SimpleNamespace(from_config=lambda cfg: types.SimpleNamespace(config=cfg)),
            DPMSolverMultistepScheduler=types.SimpleNamespace(
                from_config=lambda cfg: types.SimpleNamespace(config=cfg)
            ),
            EulerAncestralDiscreteScheduler=types.SimpleNamespace(
                from_config=lambda cfg: types.SimpleNamespace(config=cfg)
            ),
            EulerDiscreteScheduler=types.SimpleNamespace(
                from_config=lambda cfg: types.SimpleNamespace(config=cfg)
            ),
        )

        backend = DiffusersMaterialModelBackend(
            device="cuda",
            dtype="bf16",
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        suite = build_material_benchmark_suite(size=64, layouts=("single",))
        case = suite.cases[0]

        # 1. Community SDXL derivative (animagine_xl_4) loads cleanly WITHOUT variant="fp16"
        backend.load_candidate(MODEL_CANDIDATES_BY_ID["animagine_xl_4"])
        self.assertNotIn("variant", recorded_calls[-1][1])
        backend.unload_candidate()

        # 2. sdxl_baseline loads WITH variant="fp16", swaps to TAESDXL in preview, restores full VAE in finish
        backend.load_candidate(MODEL_CANDIDATES_BY_ID["sdxl_baseline"])
        self.assertEqual(recorded_calls[-1][1].get("variant"), "fp16")
        backend.generate_case(
            MODEL_CANDIDATES_BY_ID["sdxl_baseline"],
            case,
            track="jp_only",
            mode="preview",
            seed=42,
            reference_image=None,
        )
        self.assertIs(observed_vaes[-1][1], tiny_vae_sentinel)
        backend.generate_case(
            MODEL_CANDIDATES_BY_ID["sdxl_baseline"],
            case,
            track="jp_only",
            mode="finish",
            seed=42,
            reference_image=None,
        )
        self.assertIs(observed_vaes[-1][1], full_vae_sentinel)
        backend.unload_candidate()

        # 3. sdxl_tuned keeps full VAE in preview too (use_tiny_vae=False)
        backend.load_candidate(MODEL_CANDIDATES_BY_ID["sdxl_tuned"])
        backend.generate_case(
            MODEL_CANDIDATES_BY_ID["sdxl_tuned"],
            case,
            track="jp_only",
            mode="preview",
            seed=42,
            reference_image=None,
        )
        self.assertIs(observed_vaes[-1][1], full_vae_sentinel)
        backend.unload_candidate()

    def test_split_latency_by_fixture_kind_and_all_tracks_in_manifest_and_summary(self) -> None:
        class _BimodalLatencyBackend(CpuSyntheticModelBackend):
            def __init__(self) -> None:
                super().__init__(mode_name="dry_run")
                self._counters: dict[tuple[str, str, str, str], int] = {}

            def generate_case(self, candidate: dict, case, *, track: str, mode: str, seed: int, reference_image):
                base_res = super().generate_case(
                    candidate,
                    case,
                    track=track,
                    mode=mode,
                    seed=seed,
                    reference_image=reference_image,
                )
                key = (candidate["candidate_id"], track, mode, case.layout)
                idx = self._counters.get(key, 0)
                self._counters[key] = idx + 1
                track_offset = {"jp_only": 0.0, "en_equivalent": 10.0, "with_reference": 20.0}[track]
                cand_offset = {
                    "sdxl_baseline": 0.0,
                    "sdxl_tuned": 30.0,
                    "flux1_schnell": 50.0,
                }.get(candidate["candidate_id"], 0.0)
                mode_base = 100.0 if mode == "preview" else 200.0
                mult = 1.0 if case.layout == "single" else 3.0
                # Distinct deterministic latencies: single (~100-180ms) vs adjacent_3mat (~300-750ms)
                gpu_ms = round((mode_base + cand_offset + track_offset) * mult + (idx % 5), 3)
                return GenerationCallResult(
                    image=base_res.image,
                    gpu_ms=gpu_ms,
                    wall_ms=gpu_ms,
                    peak_vram_allocated_mib=None,
                    peak_vram_reserved_mib=None,
                    timing_method=base_res.timing_method,
                    effective_steps=base_res.effective_steps,
                )

        cfg = ModelComparisonConfig(
            output_dir=self.tmp_dir / "bimodal_runs",
            run_id="i78-bimodal",
            candidates=("sdxl_baseline", "sdxl_tuned", "flux1_schnell"),
            tracks=("jp_only", "en_equivalent", "with_reference"),
            modes=("preview", "finish"),
            layouts=("single", "adjacent_3mat"),
            seeds=(42, 101, 202),
            size=48,
            backend="dry-run",
            save_contact_sheets=False,
        )
        code, manifest, _ = run_material_model_comparison(cfg, backend_override=_BimodalLatencyBackend())
        self.assertEqual(code, EXIT_OK)
        summary_text = Path(manifest["artifacts"]["summary_md"]).read_text(encoding="utf-8")

        # Verify split single vs adjacent_3mat stats across ALL evaluated tracks and modes
        for cid in ("sdxl_baseline", "sdxl_tuned"):
            for track in ("jp_only", "en_equivalent", "with_reference"):
                for mode in ("preview", "finish"):
                    mrec = manifest["candidates"][cid]["tracks"][track]["modes"][mode]
                    wstats = mrec["warm_latency_stats"]
                    self.assertEqual(wstats["count"], 33)
                    by_kind = wstats["by_fixture_kind"]
                    self.assertEqual(list(by_kind.keys()), ["single", "adjacent_3mat"])

                    single_s = by_kind["single"]
                    adj_s = by_kind["adjacent_3mat"]
                    self.assertEqual(single_s["count"], 18)
                    self.assertEqual(single_s["passes_per_case"], 1)
                    self.assertEqual(adj_s["count"], 15)
                    self.assertEqual(adj_s["passes_per_case"], 3)

                    # Bimodal separation: adjacent_3mat median is ~3x single median; p95 of single stays < adj median
                    self.assertLess(single_s["p95_gpu_ms"], adj_s["median_gpu_ms"])
                    self.assertGreater(adj_s["median_gpu_ms"], single_s["median_gpu_ms"] * 2.5)
                    # Pooled p95 was previously polluted by adjacent_3mat while pooled median reflected single
                    self.assertAlmostEqual(wstats["p95_gpu_ms"], adj_s["p95_gpu_ms"], delta=5.0)
                    self.assertLess(wstats["median_gpu_ms"], single_s["p95_gpu_ms"] + 5.0)

                    # Every case record records explicit layout and passes_per_case
                    self.assertTrue(all("layout" in c and "passes_per_case" in c for c in mrec["cases"]))

                    # Summary §1.2 prints BOTH single and adjacent_3mat Med / p95 for EVERY track & mode
                    expected_row_prefix = f"| `{cid}` | `{track}` | `{mode}` | `ok` |"
                    self.assertIn(expected_row_prefix, summary_text)
                    expected_split_cols = (
                        f"| {single_s['median_gpu_ms']:.2f} / {single_s['p95_gpu_ms']:.2f} "
                        f"| {adj_s['median_gpu_ms']:.2f} / {adj_s['p95_gpu_ms']:.2f} |"
                    )
                    self.assertIn(expected_split_cols, summary_text)

                    # Tuning delta records per-fixture-kind median deltas for every track:mode
                    if cid == "sdxl_tuned":
                        delta_entry = manifest["comparison_deltas"]["tuned_sdxl_vs_baseline"][f"{track}:{mode}"]
                        kind_deltas = delta_entry["warm_median_gpu_ms_delta_by_fixture_kind"]
                        self.assertIn("single", kind_deltas)
                        self.assertIn("adjacent_3mat", kind_deltas)
                        self.assertGreater(kind_deltas["adjacent_3mat"], kind_deltas["single"] * 2.0)

        # Unsupported track renders skipped_unsupported cleanly in §1.2
        self.assertIn("| `flux1_schnell` | `with_reference` | all | `skipped_unsupported` |", summary_text)

        # Single-layout-only run populates only "single" and marks adjacent_3mat N/A in summary.md
        single_only_cfg = ModelComparisonConfig(
            output_dir=self.tmp_dir / "single_only_runs",
            run_id="i78-single-only",
            candidates=("sdxl_baseline",),
            tracks=("jp_only", "en_equivalent"),
            modes=("preview",),
            layouts=("single",),
            seeds=(42,),
            size=48,
            backend="dry-run",
            save_contact_sheets=False,
        )
        code2, manifest2, _ = run_material_model_comparison(single_only_cfg)
        self.assertEqual(code2, EXIT_OK)
        wstats2 = manifest2["candidates"]["sdxl_baseline"]["tracks"]["en_equivalent"]["modes"]["preview"][
            "warm_latency_stats"
        ]
        self.assertEqual(list(wstats2["by_fixture_kind"].keys()), ["single"])
        summary2 = Path(manifest2["artifacts"]["summary_md"]).read_text(encoding="utf-8")
        self.assertIn("| `sdxl_baseline` | `en_equivalent` | `preview` | `ok` |", summary2)
        self.assertIn("| N/A |", summary2)

    def test_dry_run_leaves_model_and_auxiliary_revisions_none_even_with_local_hf_cache(self) -> None:
        hub_dir = self.tmp_dir / "fake_hf_hub_dry_run"
        for repo_folder, sha in (
            ("models--cagliostrolab--animagine-xl-4.0", "1111111111111111111111111111111111111111"),
            ("models--latent-consistency--lcm-lora-sdxl", "2222222222222222222222222222222222222222"),
            ("models--madebyollin--taesdxl", "3333333333333333333333333333333333333333"),
        ):
            refs_dir = hub_dir / repo_folder / "refs"
            refs_dir.mkdir(parents=True)
            (refs_dir / "main").write_text(sha + "\n", encoding="utf-8")

        cfg = ModelComparisonConfig(
            output_dir=self.tmp_dir / "dryrun_rev",
            run_id="i78-dryrun-rev",
            candidates=("sdxl_baseline", "animagine_xl_4"),
            tracks=("jp_only",),
            modes=("preview",),
            layouts=("single",),
            seeds=(42,),
            size=48,
            backend="dry-run",
            save_contact_sheets=False,
        )
        with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_dir)}, clear=False):
            code, manifest, _ = run_material_model_comparison(cfg)
        self.assertEqual(code, EXIT_OK)
        self.assertFalse(manifest["real_gpu_verified"])

        # CPU dry-run must keep runtime model_revision & resolved_revision strictly None (never read cache)
        for cid in ("sdxl_baseline", "animagine_xl_4"):
            crec = manifest["candidates"][cid]
            self.assertIsNone(crec["model_revision"])
            self.assertIsNone(crec["model_metadata"]["model_revision"])
            self.assertIsNone(crec["model_metadata"]["resolved_revision"])
            for role in ("lcm_lora", "taesdxl"):
                self.assertFalse(crec["auxiliary_model_revisions"][role]["used"])
                self.assertIsNone(crec["auxiliary_model_revisions"][role]["model_revision"])

        # Static catalog requested_revision is preserved accurately
        self.assertEqual(
            manifest["candidates"]["sdxl_baseline"]["model_metadata"]["requested_revision"],
            SDXL_VERIFIED_REVISION,
        )
        self.assertIsNone(
            manifest["candidates"]["animagine_xl_4"]["model_metadata"]["requested_revision"]
        )
        # Top-level auxiliary_model_revisions stays unused / None on CPU dry-run
        self.assertFalse(manifest["auxiliary_model_revisions"]["lcm_lora"]["used"])
        self.assertIsNone(manifest["auxiliary_model_revisions"]["lcm_lora"]["model_revision"])
        self.assertFalse(manifest["auxiliary_model_revisions"]["taesdxl"]["used"])
        self.assertIsNone(manifest["auxiliary_model_revisions"]["taesdxl"]["model_revision"])

    def test_diffusers_resolves_community_model_and_auxiliary_revisions_from_hf_cache(self) -> None:
        animagine_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"
        lcm_lora_sha = "b2c3d4e5f60718293a4b5c6d7e8f901234567890"
        taesdxl_sha = "c3d4e5f60718293a4b5c6d7e8f901234567890ab"
        ip_adapter_sha = "d4e5f60718293a4b5c6d7e8f901234567890abcd"

        hub_dir = self.tmp_dir / "fake_hf_hub_gpu"
        # animagine_xl_4: snapshot directory only (no refs/main, no pipe._commit_hash)
        anim_snap = hub_dir / "models--cagliostrolab--animagine-xl-4.0" / "snapshots" / animagine_sha
        anim_snap.mkdir(parents=True)
        (anim_snap / "model_index.json").write_text("{}", encoding="utf-8")
        # lcm-lora-sdxl: refs/main
        lcm_refs = hub_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs"
        lcm_refs.mkdir(parents=True)
        (lcm_refs / "main").write_text(lcm_lora_sha + "\n", encoding="utf-8")
        # taesdxl: snapshot directory only
        tae_snap = hub_dir / "models--madebyollin--taesdxl" / "snapshots" / taesdxl_sha
        tae_snap.mkdir(parents=True)
        (tae_snap / "config.json").write_text("{}", encoding="utf-8")
        # ip-adapter: refs/main
        ip_refs = hub_dir / "models--h94--IP-Adapter" / "refs"
        ip_refs.mkdir(parents=True)
        (ip_refs / "main").write_text(ip_adapter_sha + "\n", encoding="utf-8")

        class _FakeEvent:
            def __init__(self, enable_timing: bool = True) -> None:
                pass

            def record(self) -> None:
                pass

            def elapsed_time(self, other: _FakeEvent) -> float:
                return 31.5

        class _FakeGenerator:
            def __init__(self, device: str = "cuda") -> None:
                pass

            def manual_seed(self, seed: int) -> _FakeGenerator:
                return self

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx: "NVIDIA A100-SXM4-40GB",
            reset_peak_memory_stats=lambda idx: None,
            Event=_FakeEvent,
            synchronize=lambda idx: None,
            max_memory_allocated=lambda idx: 8 * 1024 * 1024 * 1024,
            max_memory_reserved=lambda idx: 9 * 1024 * 1024 * 1024,
            empty_cache=lambda: None,
        )
        fake_torch = types.SimpleNamespace(
            cuda=fake_cuda,
            bfloat16="bf16_dtype",
            float16="fp16_dtype",
            float32="fp32_dtype",
            Generator=_FakeGenerator,
            inference_mode=lambda: nullcontext(),
        )

        class _FakePilImg:
            def __init__(self, size: tuple[int, int], raw: bytes) -> None:
                self.size = size
                self._raw = raw

            def convert(self, mode: str) -> _FakePilImg:
                return self

            def resize(self, size: tuple[int, int]) -> _FakePilImg:
                return self

            def tobytes(self) -> bytes:
                return self._raw

        fake_pil = types.SimpleNamespace(frombytes=lambda mode, size, data: _FakePilImg(size, data))

        class _FakeSdxlPipeNoCommit:
            _commit_hash = None  # Simulate Diffusers pipeline without _commit_hash on community models

            def __init__(self, model_id: str) -> None:
                self.model_id = model_id
                self.vae = object()
                self.scheduler = types.SimpleNamespace(config={"num_train_timesteps": 1000})

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs):
                return cls(model_id)

            def to(self, **kwargs):
                return self

            def load_lora_weights(self, repo_id: str, **kwargs) -> None:
                pass

            def enable_lora(self) -> None:
                pass

            def disable_lora(self) -> None:
                pass

            def load_ip_adapter(self, repo_id: str, **kwargs) -> None:
                pass

            def set_ip_adapter_scale(self, scale) -> None:
                pass

            def unload_ip_adapter(self) -> None:
                pass

            def __call__(self, **kwargs):
                img = kwargs["image"]
                return types.SimpleNamespace(images=[img])

        class _FakeTinyVaeNoCommit:
            _commit_hash = None

            @classmethod
            def from_pretrained(cls, repo_id: str, **kwargs):
                return cls()

            def to(self, **kwargs):
                return self

        fake_diffusers = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=_FakeSdxlPipeNoCommit,
            AutoPipelineForImage2Image=_FakeSdxlPipeNoCommit,
            AutoencoderTiny=_FakeTinyVaeNoCommit,
            LCMScheduler=types.SimpleNamespace(from_config=lambda cfg: types.SimpleNamespace(config=cfg)),
            DPMSolverMultistepScheduler=types.SimpleNamespace(
                from_config=lambda cfg: types.SimpleNamespace(config=cfg)
            ),
            EulerAncestralDiscreteScheduler=types.SimpleNamespace(
                from_config=lambda cfg: types.SimpleNamespace(config=cfg)
            ),
            EulerDiscreteScheduler=types.SimpleNamespace(
                from_config=lambda cfg: types.SimpleNamespace(config=cfg)
            ),
        )

        backend = DiffusersMaterialModelBackend(
            device="cuda",
            dtype="bf16",
            cache_dir=hub_dir,
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        cfg = ModelComparisonConfig(
            output_dir=self.tmp_dir / "gpu_rev_mock",
            run_id="mock-a100-rev",
            candidates=("sdxl_baseline", "animagine_xl_4"),
            tracks=("jp_only", "with_reference"),
            modes=("preview", "finish"),
            layouts=("single", "adjacent_3mat"),
            seeds=(42,),
            size=48,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            save_contact_sheets=False,
        )
        code, manifest, _ = run_material_model_comparison(cfg, backend_override=backend)
        self.assertEqual(code, EXIT_OK)
        self.assertTrue(manifest["real_gpu_verified"])

        # Community model animagine_xl_4 resolves exact 40-char snapshot SHA cleanly into manifest & blind_key
        anim_rec = manifest["candidates"]["animagine_xl_4"]
        self.assertEqual(anim_rec["model_revision"], animagine_sha)
        self.assertEqual(anim_rec["model_metadata"]["model_revision"], animagine_sha)
        self.assertEqual(anim_rec["model_metadata"]["resolved_revision"], animagine_sha)
        self.assertIsNone(anim_rec["model_metadata"]["requested_revision"])

        base_rec = manifest["candidates"]["sdxl_baseline"]
        self.assertEqual(base_rec["model_revision"], SDXL_VERIFIED_REVISION)
        self.assertEqual(base_rec["model_metadata"]["model_revision"], SDXL_VERIFIED_REVISION)
        self.assertEqual(base_rec["model_metadata"]["resolved_revision"], SDXL_VERIFIED_REVISION)

        blind_key = json.loads(Path(manifest["blind_key_path"]).read_text(encoding="utf-8"))
        anim_bid = blind_key["candidate_to_blind"]["animagine_xl_4"]
        self.assertEqual(blind_key["blind_to_candidate"][anim_bid]["model_revision"], animagine_sha)

        # Per-candidate auxiliary model provenance
        self.assertTrue(base_rec["auxiliary_model_revisions"]["lcm_lora"]["used"])
        self.assertEqual(base_rec["auxiliary_model_revisions"]["lcm_lora"]["model_revision"], lcm_lora_sha)
        self.assertTrue(base_rec["auxiliary_model_revisions"]["taesdxl"]["used"])
        self.assertEqual(base_rec["auxiliary_model_revisions"]["taesdxl"]["model_revision"], taesdxl_sha)
        self.assertTrue(base_rec["auxiliary_model_revisions"]["ip_adapter"]["used"])
        self.assertEqual(base_rec["auxiliary_model_revisions"]["ip_adapter"]["model_revision"], ip_adapter_sha)

        self.assertTrue(anim_rec["auxiliary_model_revisions"]["lcm_lora"]["used"])
        self.assertEqual(anim_rec["auxiliary_model_revisions"]["lcm_lora"]["model_revision"], lcm_lora_sha)
        self.assertFalse(anim_rec["auxiliary_model_revisions"]["taesdxl"]["used"])
        self.assertIsNone(anim_rec["auxiliary_model_revisions"]["taesdxl"]["model_revision"])

        # Top-level aggregated auxiliary_model_revisions in manifest.json
        top_aux = manifest["auxiliary_model_revisions"]
        self.assertEqual(top_aux["lcm_lora"]["repo_id"], "latent-consistency/lcm-lora-sdxl")
        self.assertTrue(top_aux["lcm_lora"]["used"])
        self.assertEqual(top_aux["lcm_lora"]["used_by_candidates"], ["sdxl_baseline", "animagine_xl_4"])
        self.assertEqual(top_aux["lcm_lora"]["model_revision"], lcm_lora_sha)

        self.assertEqual(top_aux["taesdxl"]["repo_id"], "madebyollin/taesdxl")
        self.assertTrue(top_aux["taesdxl"]["used"])
        self.assertEqual(top_aux["taesdxl"]["used_by_candidates"], ["sdxl_baseline"])
        self.assertEqual(top_aux["taesdxl"]["model_revision"], taesdxl_sha)

        self.assertEqual(top_aux["ip_adapter"]["repo_id"], "h94/IP-Adapter")
        self.assertTrue(top_aux["ip_adapter"]["used"])
        self.assertEqual(top_aux["ip_adapter"]["model_revision"], ip_adapter_sha)

        # Summary markdown includes resolved SHAs and Auxiliary Model Revisions table
        summary_text = Path(manifest["artifacts"]["summary_md"]).read_text(encoding="utf-8")
        self.assertIn("Auxiliary Model Revisions", summary_text)
        self.assertIn(animagine_sha, summary_text)
        self.assertIn(lcm_lora_sha, summary_text)
        self.assertIn(taesdxl_sha, summary_text)
        self.assertIn(ip_adapter_sha, summary_text)


if __name__ == "__main__":
    unittest.main()
