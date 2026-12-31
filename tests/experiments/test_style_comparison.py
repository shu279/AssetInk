"""Unit tests for AssetInk Issue #7 reference-style comparison tooling.

Runnable with Python 3.12 stdlib only:
    python3 -m unittest discover -s tests/experiments -v
"""

from __future__ import annotations

from contextlib import nullcontext
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest

from experiments.compare_reference_style import (
    ALL_CONDITIONS,
    DiffusersStyleComparisonBackend,
    StyleComparisonConfig,
    build_contact_sheet_rgb,
    build_instantstyle_scale_spec,
    extract_edge_contour,
    main as style_cli_main,
    run_style_comparison,
)
from experiments.generate_test_assets import (
    DEFAULT_OUTPUT as DEFAULT_SKETCH_PATH,
    DEFAULT_REFERENCE_OUTPUT,
    generate_baseline_asset,
    generate_reference_style_asset,
)
from experiments.png_utils import (
    read_png_file,
    sha256_file,
    write_png_file,
)
from experiments.sdxl_baseline import (
    EXIT_CUDA_OOM,
    EXIT_DIMENSION_ERROR,
    EXIT_ENV_POLICY_ERROR,
    EXIT_INVALID_IMAGE,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
    EXIT_VALIDATION_ERROR,
)


def _make_sketch_and_ref(tmp_dir: Path, size: int = 96) -> tuple[Path, Path]:
    sketch_path = tmp_dir / "sketch.png"
    ref_path = tmp_dir / "reference.png"
    generate_baseline_asset(sketch_path, size=size)
    generate_reference_style_asset(ref_path, size=size)
    return sketch_path, ref_path


class TestReferenceStyleAsset(unittest.TestCase):
    def test_committed_reference_asset_matches_metadata(self) -> None:
        ref_path = Path(DEFAULT_REFERENCE_OUTPUT)
        meta_path = ref_path.with_suffix(".json")
        self.assertTrue(ref_path.is_file(), f"Missing reference style asset: {ref_path}")
        self.assertTrue(meta_path.is_file(), f"Missing reference style metadata: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        decoded = read_png_file(ref_path)
        self.assertEqual((decoded.width, decoded.height), (1024, 1024))
        self.assertEqual(decoded.source_color_type, 6)
        self.assertEqual(meta["sha256"], sha256_file(ref_path))
        self.assertIn("teacup", meta["intentional_unrelated_subject"].lower())
        self.assertGreaterEqual(len(meta["subject_leakage_cues"]), 3)

    def test_reference_generator_is_deterministic_and_extracts_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "r1.png"
            p2 = Path(tmp) / "r2.png"
            m1 = generate_reference_style_asset(p1, size=96)
            m2 = generate_reference_style_asset(p2, size=96)
            self.assertEqual(m1["sha256"], m2["sha256"])
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

            # Verify contour extraction on synthetic sketch produces non-empty edges with exact size
            sk = Path(tmp) / "sk.png"
            generate_baseline_asset(sk, size=96)
            img = read_png_file(sk)
            rgb = bytearray(96 * 96 * 3)
            for i in range(96 * 96):
                a = img.pixels[i * 4 + 3]
                inv = 255 - a
                rgb[i * 3] = (img.pixels[i * 4] * a + 255 * inv) // 255
                rgb[i * 3 + 1] = (img.pixels[i * 4 + 1] * a + 255 * inv) // 255
                rgb[i * 3 + 2] = (img.pixels[i * 4 + 2] * a + 255 * inv) // 255
            contour = extract_edge_contour(bytes(rgb), 96, 96)
            self.assertEqual(len(contour), 96 * 96 * 3)
            edge_pixels = sum(1 for i in range(0, len(contour), 3) if contour[i] > 0)
            self.assertGreater(edge_pixels, 100)


class TestStyleComparisonDryRun(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.sketch_path, self.ref_path = _make_sketch_and_ref(self.tmp_dir, size=96)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_img2img_only_track_compares_all_three_conditions_and_writes_artifacts(self) -> None:
        out_dir = self.tmp_dir / "runs"
        cfg = StyleComparisonConfig(
            input_path=self.sketch_path,
            reference_image_path=self.ref_path,
            output_dir=out_dir,
            run_id="i7-img2img",
            conditions=ALL_CONDITIONS,
            strength=0.55,
            seed=42,
            repeats=3,
            backend="dry-run",
        )
        code, manifest, mpath = run_style_comparison(cfg)
        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()

        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["comparison_track"], "img2img_only")
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertIn("NOT real SDXL", manifest["disclaimer"])
        self.assertIsNone(manifest["input"]["shared_contour_path"])

        # All 3 conditions succeeded with exact dimensions and distinct outputs
        self.assertEqual(len(manifest["results"]), 3)
        hashes: list[str] = []
        for cond, item in zip(ALL_CONDITIONS, manifest["results"]):
            self.assertEqual(item["condition"], cond)
            self.assertEqual(item["status"], "ok")
            self.assertEqual(item["output_resolution"], {"width": 96, "height": 96})
            self.assertEqual(item["stats"]["count"], 3)
            self.assertGreaterEqual(item["stats"]["p95_gpu_ms"], item["stats"]["median_gpu_ms"])
            self.assertIn("edge_iou_vs_sketch", item["pixel_proxy_metrics"])
            self.assertIn("palette_cosine_vs_reference", item["pixel_proxy_metrics"])
            out_img = read_png_file(Path(item["output_path"]))
            self.assertEqual((out_img.width, out_img.height), (96, 96))
            hashes.append(item["output_sha256"])
        self.assertEqual(len(set(hashes)), 3)

        # Verify InstantStyle recorded exact style-only UNet block routing spec
        instant_rec = manifest["results"][2]
        self.assertEqual(
            instant_rec["adapter_config"]["scale_spec"],
            {"up": {"block_0": [0.0, 0.8, 0.0]}},
        )

        # Verify contact sheet, HTML report, summary, and rubric + #8 handoff templates
        sheet_path = Path(manifest["artifacts"]["contact_sheet_png"])
        html_path = Path(manifest["artifacts"]["comparison_html"])
        rubric_path = Path(manifest["artifacts"]["evaluation_rubric_json"])
        summary_path = Path(manifest["artifacts"]["summary_md"])
        for p in (sheet_path, html_path, rubric_path, summary_path):
            self.assertTrue(p.is_file(), f"Missing artifact: {p}")

        sheet_img = read_png_file(sheet_path)
        # 5 tiles: input sketch + ref style + 3 conditions
        self.assertEqual(sheet_img.width, 5 * 256 + 6 * 8)
        self.assertEqual(sheet_img.height, 256 + 30 + 16)

        rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
        self.assertEqual(rubric["adoption_decision"]["status"], "pending_real_gpu_evaluation")
        self.assertIn("contour_and_layout_preservation", rubric["evaluation_criteria"])
        self.assertIn("color_and_texture_transfer", rubric["evaluation_criteria"])
        self.assertIn("subject_leakage_suppression", rubric["evaluation_criteria"])
        self.assertIn("reference_image_adopted", rubric["issue_8_handoff_templates"])
        self.assertIn("text_only_fallback", rubric["issue_8_handoff_templates"])
        self.assertEqual(rubric["issue_8_handoff_templates"]["text_only_fallback"]["method"], "text_only")
        self.assertIn("DRY-RUN", html_path.read_text(encoding="utf-8"))

    def test_with_controlnet_is_separate_track_with_shared_contour_across_all_conditions(self) -> None:
        cfg = StyleComparisonConfig(
            input_path=self.sketch_path,
            reference_image_path=self.ref_path,
            output_dir=self.tmp_dir / "cn_runs",
            run_id="i7-controlnet",
            with_controlnet=True,
            controlnet_scale=0.6,
            backend="dry-run",
        )
        code, manifest, _ = run_style_comparison(cfg)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(manifest["comparison_track"], "with_controlnet")

        contour_path = Path(manifest["input"]["shared_contour_path"])
        self.assertTrue(contour_path.is_file())
        contour_img = read_png_file(contour_path)
        self.assertEqual((contour_img.width, contour_img.height), (96, 96))
        contour_sha = manifest["input"]["shared_contour_sha256"]
        self.assertEqual(contour_sha, sha256_file(contour_path))

        # Every condition received the exact same shared contour hash
        for item in manifest["results"]:
            self.assertEqual(item["shared_contour_sha256"], contour_sha)

        # Contact sheet has 6 tiles (input + ref + shared contour + 3 conditions)
        sheet_img = read_png_file(Path(manifest["artifacts"]["contact_sheet_png"]))
        self.assertEqual(sheet_img.width, 6 * 256 + 7 * 8)

    def test_partial_failure_recording_and_nonzero_exit(self) -> None:
        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            code = style_cli_main(
                [
                    "--dry-run",
                    "--input",
                    str(self.sketch_path),
                    "--reference-image",
                    str(self.ref_path),
                    "--output-dir",
                    str(self.tmp_dir / "fail_runs"),
                    "--run-id",
                    "sim-oom",
                    "--simulate-failure-condition",
                    "ip_adapter",
                    "--simulate-failure-kind",
                    "oom",
                ]
            )
        finally:
            sys.stderr = old_stderr

        self.assertEqual(code, EXIT_CUDA_OOM)
        payload = json.loads(stderr_buf.getvalue())
        self.assertEqual(payload["status"], "partial_failure")
        self.assertEqual(len(payload["failed_conditions"]), 1)
        self.assertEqual(payload["failed_conditions"][0]["condition"], "ip_adapter")

        manifest = json.loads(Path(payload["manifest_path"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["overall"]["completed_conditions"], 2)
        self.assertEqual(manifest["overall"]["failed_count"], 1)
        self.assertEqual(manifest["overall"]["oom_count"], 1)

        rubric = json.loads(Path(manifest["artifacts"]["evaluation_rubric_json"]).read_text(encoding="utf-8"))
        self.assertEqual(len(rubric["failed_examples"]), 1)
        self.assertEqual(rubric["failed_examples"][0]["error_code"], "CUDA_OUT_OF_MEMORY")
        self.assertIn("FAILED", Path(manifest["artifacts"]["comparison_html"]).read_text(encoding="utf-8"))

    def test_validation_and_missing_input_errors(self) -> None:
        # Missing reference image -> EXIT_INVALID_IMAGE
        code, manifest, _ = run_style_comparison(
            StyleComparisonConfig(
                input_path=self.sketch_path,
                reference_image_path=self.tmp_dir / "no_ref.png",
                output_dir=self.tmp_dir / "err1",
                run_id="e1",
                backend="dry-run",
            )
        )
        self.assertEqual(code, EXIT_INVALID_IMAGE)
        self.assertEqual(manifest["error"]["error_code"], "INVALID_IMAGE")

        # Invalid IP-Adapter scale > 2.0 -> EXIT_VALIDATION_ERROR
        code2, manifest2, _ = run_style_comparison(
            StyleComparisonConfig(
                input_path=self.sketch_path,
                reference_image_path=self.ref_path,
                output_dir=self.tmp_dir / "err2",
                run_id="e2",
                ip_adapter_scale=3.5,
                backend="dry-run",
            )
        )
        self.assertEqual(code2, EXIT_VALIDATION_ERROR)

        # Mismatched explicit contour dimensions -> EXIT_DIMENSION_ERROR
        bad_contour = self.tmp_dir / "bad_contour.png"
        generate_baseline_asset(bad_contour, size=64)
        code3, manifest3, _ = run_style_comparison(
            StyleComparisonConfig(
                input_path=self.sketch_path,
                reference_image_path=self.ref_path,
                output_dir=self.tmp_dir / "err3",
                run_id="e3",
                with_controlnet=True,
                contour_image_path=bad_contour,
                backend="dry-run",
            )
        )
        self.assertEqual(code3, EXIT_DIMENSION_ERROR)

    def test_instantstyle_scale_spec_variants_and_contact_sheet_failed_tile(self) -> None:
        s_only = build_instantstyle_scale_spec(
            StyleComparisonConfig(instantstyle_mode="style_only", instantstyle_scale=0.75)
        )
        self.assertEqual(s_only, {"up": {"block_0": [0.0, 0.75, 0.0]}})

        s_layout = build_instantstyle_scale_spec(
            StyleComparisonConfig(
                instantstyle_mode="style_and_layout",
                instantstyle_scale=0.8,
                instantstyle_layout_scale=0.35,
            )
        )
        self.assertEqual(
            s_layout,
            {"down": {"block_2": [0.0, 0.35]}, "up": {"block_0": [0.0, 0.8, 0.0]}},
        )

        # Contact sheet gracefully renders failed placeholder tiles
        rgb, w, h = build_contact_sheet_rgb([("OK TILE", bytes(64 * 64 * 3), 64, 64), ("FAIL", None, 64, 64)], tile_size=64)
        self.assertEqual(len(rgb), w * h * 3)


class TestMockedCudaStyleDiffusersBackend(unittest.TestCase):
    def _build_fake_modules(
        self,
        *,
        device_name: str = "NVIDIA A100-SXM4-40GB",
        oom_on_scale: object | None = None,
    ) -> tuple[types.SimpleNamespace, types.SimpleNamespace, types.SimpleNamespace, dict[str, object]]:
        trace: dict[str, object] = {
            "loaded_ip_adapters": [],
            "unloaded_ip_adapters": 0,
            "scales_set": [],
            "call_kwargs": [],
            "empty_cache": 0,
            "controlnet_loaded": False,
        }

        class FakeOomError(RuntimeError):
            pass

        class FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.recorded = False

            def record(self) -> None:
                self.recorded = True

            def elapsed_time(self, other: "FakeEvent") -> float:
                assert self.recorded and other.recorded
                return 210.5

        class FakeGenerator:
            def __init__(self, device: str = "cuda") -> None:
                self.device = device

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

        class FakePilModule:
            @staticmethod
            def frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakePilImage:
                return FakePilImage(size, data)

        class FakeScheduler:
            config = {"num_train_timesteps": 1000}

            @classmethod
            def from_config(cls, cfg: dict[str, object], **kwargs: object) -> "FakeScheduler":
                return cls()

        class FakeControlNet:
            _commit_hash = "cnrev999"

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> "FakeControlNet":
                trace["controlnet_loaded"] = True
                return cls()

        class FakePipeline:
            _commit_hash = "sdxlrev111"

            def __init__(self) -> None:
                self.scheduler = FakeScheduler()
                self._current_scale: object = None

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> "FakePipeline":
                return cls()

            def to(self, device: str | None = None, dtype: Any = None) -> "FakePipeline":
                self.last_to = (device, dtype)
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                return None

            def load_ip_adapter(self, repo: str, **kwargs: object) -> None:
                trace["loaded_ip_adapters"].append((repo, kwargs))  # type: ignore[union-attr]

            def unload_ip_adapter(self) -> None:
                trace["unloaded_ip_adapters"] = int(trace["unloaded_ip_adapters"]) + 1  # type: ignore[arg-type]

            def set_ip_adapter_scale(self, scale: object) -> None:
                self._current_scale = scale
                trace["scales_set"].append(scale)  # type: ignore[union-attr]

            def __call__(self, **kwargs: object) -> types.SimpleNamespace:
                trace["call_kwargs"].append(  # type: ignore[union-attr]
                    {
                        "has_ip_image": "ip_adapter_image" in kwargs,
                        "has_control_image": "control_image" in kwargs,
                        "scale": self._current_scale,
                    }
                )
                if oom_on_scale is not None and self._current_scale == oom_on_scale:
                    raise FakeOomError("CUDA out of memory during IP-Adapter forward")
                img: FakePilImage = kwargs["image"]  # type: ignore[assignment]
                return types.SimpleNamespace(images=[img])

        cuda_ns = types.SimpleNamespace(
            OutOfMemoryError=FakeOomError,
            Event=FakeEvent,
            is_available=lambda: True,
            get_device_name=lambda idx: device_name,
            get_device_properties=lambda idx: types.SimpleNamespace(total_memory=40 * 1024**3),
            synchronize=lambda idx=0: None,
            reset_peak_memory_stats=lambda idx=0: None,
            empty_cache=lambda: trace.__setitem__("empty_cache", int(trace["empty_cache"]) + 1),  # type: ignore[arg-type]
            memory_allocated=lambda idx=0: 15 * 1024**3,
            memory_reserved=lambda idx=0: 17 * 1024**3,
            max_memory_allocated=lambda idx=0: 21 * 1024**3,
            max_memory_reserved=lambda idx=0: 23 * 1024**3,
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
        )
        diffusers_ns = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=FakePipeline,
            StableDiffusionXLControlNetImg2ImgPipeline=FakePipeline,
            ControlNetModel=FakeControlNet,
            AutoencoderKL=FakePipeline,
            EulerDiscreteScheduler=FakeScheduler,
            EulerAncestralDiscreteScheduler=FakeScheduler,
            DPMSolverMultistepScheduler=FakeScheduler,
            DDIMScheduler=FakeScheduler,
            LCMScheduler=FakeScheduler,
        )
        return torch_ns, diffusers_ns, FakePilModule, trace  # type: ignore[return-value]

    def test_diffusers_backend_ip_adapter_instantstyle_controlnet_and_gpu_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sketch, ref = _make_sketch_and_ref(Path(tmp), size=64)

            # 1) A100 + ControlNet runs all 3 conditions with proper IP-Adapter & InstantStyle block routing
            t, d, p, trace = self._build_fake_modules(device_name="NVIDIA A100-SXM4-40GB")
            code, manifest, _ = run_style_comparison(
                StyleComparisonConfig(
                    input_path=sketch,
                    reference_image_path=ref,
                    output_dir=Path(tmp) / "a100_cn",
                    run_id="a100-cn",
                    with_controlnet=True,
                    ip_adapter_scale=0.6,
                    instantstyle_scale=0.85,
                    warmup=False,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersStyleComparisonBackend(
                    torch_module=t, diffusers_module=d, pil_image_module=p
                ),
            )
            self.assertEqual(code, EXIT_OK)
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["gpu"]["gpu_policy_matched"], "A100")
            self.assertTrue(trace["controlnet_loaded"])
            self.assertEqual(len(trace["loaded_ip_adapters"]), 1)  # type: ignore[arg-type]
            self.assertEqual(
                trace["scales_set"],
                [0.6, {"up": {"block_0": [0.0, 0.85, 0.0]}}],
            )
            calls: list[dict[str, object]] = trace["call_kwargs"]  # type: ignore[assignment]
            self.assertEqual(len(calls), 3)
            # text_only: no ip_adapter_image, yes control_image
            self.assertFalse(calls[0]["has_ip_image"])
            self.assertTrue(calls[0]["has_control_image"])
            # ip_adapter & instantstyle: both ip_adapter_image and control_image
            self.assertTrue(calls[1]["has_ip_image"])
            self.assertTrue(calls[2]["has_ip_image"])
            self.assertEqual(manifest["overall"]["overall_peak_gpu_memory_bytes"], 21 * 1024**3)

            # 2) Non-A100/H100 GPU (T4) rejected with EXIT_ENV_POLICY_ERROR
            t_bad, d_bad, p_bad, _ = self._build_fake_modules(device_name="Tesla T4")
            code_bad, manifest_bad, _ = run_style_comparison(
                StyleComparisonConfig(
                    input_path=sketch,
                    reference_image_path=ref,
                    output_dir=Path(tmp) / "t4_reject",
                    run_id="t4",
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersStyleComparisonBackend(
                    torch_module=t_bad, diffusers_module=d_bad, pil_image_module=p_bad
                ),
            )
            self.assertEqual(code_bad, EXIT_ENV_POLICY_ERROR)
            self.assertEqual(manifest_bad["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

            # 3) Per-condition OOM on H100 records failure, calls empty_cache, finishes other conditions, exits 6
            t_oom, d_oom, p_oom, tr_oom = self._build_fake_modules(
                device_name="NVIDIA H100 80GB HBM3", oom_on_scale=0.6
            )
            code_oom, manifest_oom, _ = run_style_comparison(
                StyleComparisonConfig(
                    input_path=sketch,
                    reference_image_path=ref,
                    output_dir=Path(tmp) / "h100_oom",
                    run_id="h100-oom",
                    ip_adapter_scale=0.6,
                    warmup=False,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersStyleComparisonBackend(
                    torch_module=t_oom, diffusers_module=d_oom, pil_image_module=p_oom
                ),
            )
            self.assertEqual(code_oom, EXIT_CUDA_OOM)
            self.assertEqual(manifest_oom["status"], "partial_failure")
            self.assertEqual(manifest_oom["overall"]["completed_conditions"], 2)
            self.assertEqual(manifest_oom["overall"]["oom_count"], 1)
            self.assertGreaterEqual(int(tr_oom["empty_cache"]), 1)  # type: ignore[arg-type]

            # 4) Running text_only AFTER instantstyle cleanly calls unload_ip_adapter()
            t_ord, d_ord, p_ord, tr_ord = self._build_fake_modules(device_name="NVIDIA A100-SXM4-40GB")
            code_ord, manifest_ord, _ = run_style_comparison(
                StyleComparisonConfig(
                    input_path=sketch,
                    reference_image_path=ref,
                    output_dir=Path(tmp) / "a100_order",
                    run_id="a100-order",
                    conditions=("instantstyle", "text_only"),
                    warmup=False,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersStyleComparisonBackend(
                    torch_module=t_ord, diffusers_module=d_ord, pil_image_module=p_ord
                ),
            )
            self.assertEqual(code_ord, EXIT_OK)
            self.assertEqual(tr_ord["unloaded_ip_adapters"], 1)
            ord_calls: list[dict[str, object]] = tr_ord["call_kwargs"]  # type: ignore[assignment]
            self.assertTrue(ord_calls[0]["has_ip_image"])
            self.assertFalse(ord_calls[1]["has_ip_image"])

    def test_cli_subprocess_rejects_diffusers_without_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "experiments/compare_reference_style.py",
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--input",
                    str(DEFAULT_SKETCH_PATH),
                    "--reference-image",
                    str(DEFAULT_REFERENCE_OUTPUT),
                    "--output-dir",
                    str(Path(tmp) / "nogpu"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, EXIT_ENV_POLICY_ERROR)
            err = json.loads(proc.stderr)
            self.assertEqual(err["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")


if __name__ == "__main__":
    unittest.main()
