"""Unit tests for AssetInk Issue #8 preview vs finish benchmark & presets.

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

from experiments.compare_preview_finish import (
    DEFAULT_PRESETS_PATH,
    DEFAULT_STATIC_SETTINGS,
    DiffusersPreviewFinishBackend,
    PreviewFinishConfig,
    cosine_similarity_rgb,
    main as pf_cli_main,
    run_preview_finish_benchmark,
)
from experiments.generate_test_assets import (
    DEFAULT_OUTPUT as DEFAULT_SKETCH_PATH,
    DEFAULT_STROKE_HISTORY_SPEC,
    render_baseline_sketch,
    render_stroke_history_frames,
)
from experiments.png_utils import read_png_file
from experiments.sdxl_baseline import (
    EXIT_CUDA_OOM,
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_VALIDATION_ERROR,
)


class TestStrokeHistoryAndPresets(unittest.TestCase):
    def test_committed_stroke_history_spec_and_frame6_equals_baseline(self) -> None:
        spec_path = Path(DEFAULT_STROKE_HISTORY_SPEC)
        self.assertTrue(spec_path.is_file(), f"Missing stroke history spec: {spec_path}")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        self.assertEqual(spec["frame_count"], 7)
        self.assertEqual(spec["small_incremental_frame_indices"], [6, 7])
        self.assertEqual(spec["baseline_equivalent_frame_index"], 6)
        self.assertEqual(len(spec["frames"]), 7)
        # Small incremental frames have cosine similarity > 0.999 vs previous frame
        self.assertGreater(spec["frames"][5]["cosine_similarity_vs_prev"], 0.999)
        self.assertGreater(spec["frames"][6]["cosine_similarity_vs_prev"], 0.999)

        # Frame 6 at 128x128 is byte-identical to render_baseline_sketch(128)
        frames = render_stroke_history_frames(size=128, max_frame=7)
        self.assertEqual(len(frames), 7)
        self.assertEqual(frames[5]["pixels"], render_baseline_sketch(size=128))
        # Frame 7 differs slightly from Frame 6 (small highlight addition)
        self.assertNotEqual(frames[6]["pixels"], frames[5]["pixels"])

    def test_committed_mvp_presets_json_matches_api_capabilities_contract(self) -> None:
        presets_path = Path(DEFAULT_PRESETS_PATH)
        self.assertTrue(presets_path.is_file(), f"Missing presets JSON: {presets_path}")
        presets = json.loads(presets_path.read_text(encoding="utf-8"))
        self.assertEqual(presets["verification_status"], "verified_a100_40gb")
        self.assertEqual(presets["hardware_policy"]["allowed_gpus"], ["NVIDIA A100", "NVIDIA H100"])

        # Preview & Finish structures align with docs/api/spec.md GET /capabilities
        preview = presets["modes"]["preview"]
        finish = presets["modes"]["finish"]
        self.assertTrue(preview["supported"])
        self.assertTrue(preview["lcm_lora"]["enabled"])
        self.assertEqual(preview["scheduler"], "lcm")
        self.assertTrue(preview["supports_negative_prompt"])
        self.assertGreater(preview["defaults"]["guidance_scale"], 1.0)
        self.assertFalse(preview["alternative_no_cfg_fastest"]["supports_negative_prompt"])
        self.assertEqual(preview["alternative_no_cfg_fastest"]["guidance_scale"], 1.0)

        self.assertTrue(finish["supported"])
        self.assertFalse(finish["lcm_lora"]["enabled"])
        self.assertEqual(finish["scheduler"], "dpmpp_2m_karras")
        self.assertTrue(finish["supports_negative_prompt"])
        self.assertFalse(presets["switch_strategy"]["reloads_base_weights"])
        self.assertFalse(presets["switch_strategy"]["reloads_lora_weights"])
        self.assertGreaterEqual(len(presets["unsupported_combinations"]), 4)
        self.assertEqual(
            presets["issue_16_replay"]["stroke_history_spec"],
            str(DEFAULT_STROKE_HISTORY_SPEC),
        )


class TestPreviewFinishDryRun(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_dry_run_static_replay_switch_and_compatibility_matrix(self) -> None:
        cfg = PreviewFinishConfig(
            output_dir=self.tmp_dir / "runs",
            run_id="i8-dry",
            size=96,
            repeats=3,
            backend="dry-run",
            similarity_filter_threshold=0.98,
        )
        code, manifest, mpath = run_preview_finish_benchmark(cfg)
        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()

        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertIn("NOT real SDXL", manifest["disclaimer"])

        # 1) Static comparison covers all 5 settings (1 normal SDXL + 4 LCM-LoRA variants)
        self.assertEqual(len(manifest["static_comparison"]), len(DEFAULT_STATIC_SETTINGS))
        by_id = {item["setting_id"]: item for item in manifest["static_comparison"]}
        self.assertTrue(by_id["sdxl_finish_30step"]["negative_prompt_effective"])
        self.assertFalse(by_id["sdxl_lcm_4step_cfg1p0"]["negative_prompt_effective"])
        self.assertTrue(by_id["sdxl_lcm_6step_cfg1p5"]["negative_prompt_effective"])
        for item in manifest["static_comparison"]:
            self.assertEqual(item["stats"]["count"], 3)
            self.assertGreaterEqual(item["stats"]["p95_gpu_ms"], item["stats"]["median_gpu_ms"])
            self.assertIn("thin_line_recall", item["quality_proxy_metrics"])
            img = read_png_file(Path(item["output_path"]))
            self.assertEqual((img.width, img.height), (96, 96))

        # 2) Stroke-history replay proves StreamDiffusion default similarity filter skips small edits
        tracks = {t["track_id"]: t for t in manifest["stroke_history_replay"]["tracks"]}
        self.assertEqual(tracks["diffusers_lcm_per_frame_no_streamdiffusion"]["frames_executed"], 7)
        self.assertEqual(
            tracks["diffusers_lcm_per_frame_no_streamdiffusion"]["small_incremental_strokes_skipped"], 0
        )
        # With threshold=0.98, both small incremental strokes (frames 6 & 7) are skipped!
        self.assertEqual(
            tracks["streamdiffusion_similar_image_filter_on"]["small_incremental_strokes_skipped"], 2
        )
        self.assertGreaterEqual(
            tracks["streamdiffusion_similar_image_filter_on"]["frames_skipped_by_similarity_filter"], 2
        )
        # Disabling similarity filter eliminates small-stroke skips
        self.assertEqual(
            tracks["streamdiffusion_similar_image_filter_off"]["small_incremental_strokes_skipped"], 0
        )

        # 3) Mode switch benchmark (preview -> finish -> preview) reloads zero base/LoRA weights
        sw = manifest["mode_switch_benchmark"]
        self.assertFalse(sw["preview_to_finish"]["base_weights_reloaded"])
        self.assertFalse(sw["preview_to_finish"]["lora_weights_reloaded"])
        self.assertFalse(sw["preview_to_finish"]["lora_enabled_after"])
        self.assertEqual(sw["preview_to_finish"]["scheduler_after"], "euler")

        self.assertFalse(sw["finish_to_preview"]["base_weights_reloaded"])
        self.assertFalse(sw["finish_to_preview"]["lora_weights_reloaded"])
        self.assertTrue(sw["finish_to_preview"]["lora_enabled_after"])
        self.assertEqual(sw["finish_to_preview"]["scheduler_after"], "lcm")

        # 4) Compatibility matrix explicitly documents negative prompt, unprobed ControlNet, & StreamDiffusion limits
        self.assertGreaterEqual(len(manifest["compatibility_matrix"]), 4)
        self.assertTrue(
            any(not c["negative_prompt_supported"] for c in manifest["compatibility_matrix"])
        )
        self.assertTrue(
            any(c["status"] == "unsupported" for c in manifest["compatibility_matrix"])
        )
        # When --probe-controlnet is False, LCM/SDXL entries MUST NOT falsely claim controlnet_supported=True
        for entry in manifest["compatibility_matrix"]:
            if entry["combination"].startswith("sdxl_"):
                self.assertIsNone(entry["controlnet_supported"])

        # 5) Replay frames 1..7 were saved to disk with matching dimensions & hashes,
        # and contact_sheet_replay.png stacks both Input (Row 1) and Generated Output (Row 2)
        b1_frames = tracks["diffusers_lcm_per_frame_no_streamdiffusion"]["frames"]
        self.assertEqual(len(b1_frames), 7)
        for idx, fr_rec in enumerate(b1_frames, start=1):
            rp = Path(fr_rec["output_path"])
            self.assertEqual(rp.name, f"replay_frame_{idx:02d}.png")
            self.assertTrue(rp.is_file(), f"Missing replay frame PNG: {rp}")
            rp_img = read_png_file(rp)
            self.assertEqual((rp_img.width, rp_img.height), (96, 96))
            self.assertTrue(fr_rec["output_sha256"])

        for key in (
            "contact_sheet_static_png",
            "contact_sheet_replay_png",
            "comparison_html",
            "summary_md",
        ):
            p = Path(manifest["artifacts"][key])
            self.assertTrue(p.is_file(), f"Missing artifact {key}: {p}")
        read_png_file(Path(manifest["artifacts"]["contact_sheet_static_png"]))
        replay_sheet = read_png_file(Path(manifest["artifacts"]["contact_sheet_replay_png"]))
        self.assertEqual(replay_sheet.width, 7 * 192 + 8 * 8)
        self.assertEqual(replay_sheet.height, 2 * (192 + 30 + 16))
        self.assertIn("DRY-RUN", Path(manifest["artifacts"]["comparison_html"]).read_text(encoding="utf-8"))
        self.assertIn("Unprobed", Path(manifest["artifacts"]["comparison_html"]).read_text(encoding="utf-8"))

    def test_simulated_oom_on_switch_and_validation_errors(self) -> None:
        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            code = pf_cli_main(
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--no-warmup",
                    "--simulate-oom-on-switch",
                    "--output-dir",
                    str(self.tmp_dir / "oom_sw"),
                    "--run-id",
                    "oom-sw",
                ]
            )
        finally:
            sys.stderr = old_stderr
        self.assertEqual(code, EXIT_CUDA_OOM)
        payload = json.loads(stderr_buf.getvalue())
        self.assertEqual(payload["error"]["error_code"], "CUDA_OUT_OF_MEMORY")

        # Invalid strength causing effective steps == 0 for 4-step LCM fails with EXIT_VALIDATION_ERROR
        code2, manifest2, _ = run_preview_finish_benchmark(
            PreviewFinishConfig(
                output_dir=self.tmp_dir / "val_err",
                run_id="val",
                size=64,
                strength=0.1,  # int(4 * 0.1) == 0
                backend="dry-run",
            )
        )
        self.assertEqual(code2, EXIT_VALIDATION_ERROR)
        self.assertEqual(manifest2["error"]["error_code"], "VALIDATION_ERROR")

    def test_cosine_similarity_helper(self) -> None:
        a = bytes([200, 150, 100] * 16)
        self.assertAlmostEqual(cosine_similarity_rgb(a, a), 1.0)


class TestMockedCudaPreviewFinishDiffusersBackend(unittest.TestCase):
    def _build_fake_modules(
        self,
        *,
        device_name: str = "NVIDIA A100-SXM4-40GB",
        oom_on_lora_enable: bool = False,
        fail_ip_adapter_call: bool = False,
        fail_controlnet_probe: bool = False,
    ) -> tuple[types.SimpleNamespace, types.SimpleNamespace, types.SimpleNamespace, dict[str, object]]:
        trace: dict[str, object] = {
            "lora_loaded": 0,
            "lora_enable_calls": 0,
            "lora_disable_calls": 0,
            "ip_adapter_loaded": 0,
            "ip_adapter_unloaded": 0,
            "controlnet_probe_calls": 0,
            "schedulers_used": [],
            "neg_prompt_flags": [],
            "empty_cache": 0,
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
                return 88.5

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

            def __init__(self, kind: str = "euler") -> None:
                self.kind = kind

            @classmethod
            def from_config(cls, cfg: dict[str, object], **kwargs: object) -> "FakeScheduler":
                return cls(cls.__name__)

        class FakeEulerScheduler(FakeScheduler):
            pass

        class FakeLcmScheduler(FakeScheduler):
            pass

        class FakePipeline:
            _commit_hash = "sdxlrev888"

            def __init__(self) -> None:
                self.scheduler = FakeEulerScheduler("euler")

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> "FakePipeline":
                return cls()

            def to(self, device: str | None = None, dtype: Any = None) -> "FakePipeline":
                self.last_to = (device, dtype)
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                return None

            def load_lora_weights(self, repo: str, **kwargs: object) -> None:
                trace["lora_loaded"] = int(trace["lora_loaded"]) + 1  # type: ignore[arg-type]

            def enable_lora(self) -> None:
                if oom_on_lora_enable:
                    raise FakeOomError("CUDA OOM enabling LCM-LoRA")
                trace["lora_enable_calls"] = int(trace["lora_enable_calls"]) + 1  # type: ignore[arg-type]

            def disable_lora(self) -> None:
                trace["lora_disable_calls"] = int(trace["lora_disable_calls"]) + 1  # type: ignore[arg-type]

            def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
                return None

            def load_ip_adapter(self, repo: str, **kwargs: object) -> None:
                trace["ip_adapter_loaded"] = int(trace["ip_adapter_loaded"]) + 1  # type: ignore[arg-type]

            def unload_ip_adapter(self) -> None:
                trace["ip_adapter_unloaded"] = int(trace["ip_adapter_unloaded"]) + 1  # type: ignore[arg-type]

            def set_ip_adapter_scale(self, scale: object) -> None:
                return None

            def __call__(self, **kwargs: object) -> types.SimpleNamespace:
                if fail_ip_adapter_call and "ip_adapter_image" in kwargs:
                    raise RuntimeError("Simulated IP-Adapter forward failure")
                trace["schedulers_used"].append(type(self.scheduler).__name__)  # type: ignore[union-attr]
                trace["neg_prompt_flags"].append("negative_prompt" in kwargs)  # type: ignore[union-attr]
                img: FakePilImage = kwargs["image"]  # type: ignore[assignment]
                return types.SimpleNamespace(images=[img])

        class FakeControlNet:
            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> "FakeControlNet":
                return cls()

            def to(self, device: str | None = None, dtype: Any = None) -> "FakeControlNet":
                self.last_to = (device, dtype)
                return self

        class FakeControlNetPipeline:
            @classmethod
            def from_pipe(cls, pipe: FakePipeline, controlnet: FakeControlNet) -> "FakeControlNetPipeline":
                return cls()

            def __call__(self, **kwargs: object) -> types.SimpleNamespace:
                trace["controlnet_probe_calls"] = int(trace["controlnet_probe_calls"]) + 1  # type: ignore[arg-type]
                if fail_controlnet_probe:
                    raise FakeOomError("CUDA OOM during LCM + ControlNet probe")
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
            max_memory_allocated=lambda idx=0: 19 * 1024**3,
            max_memory_reserved=lambda idx=0: 21 * 1024**3,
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
            StableDiffusionXLControlNetImg2ImgPipeline=FakeControlNetPipeline,
            ControlNetModel=FakeControlNet,
            AutoencoderKL=FakePipeline,
            EulerDiscreteScheduler=FakeEulerScheduler,
            LCMScheduler=FakeLcmScheduler,
        )
        return torch_ns, diffusers_ns, FakePilModule, trace  # type: ignore[return-value]

    def test_diffusers_backend_single_unet_toggle_gpu_policy_and_oom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) A100 loads base + LCM-LoRA once and toggles via enable_lora/disable_lora without reloading
            t, d, p, trace = self._build_fake_modules(device_name="NVIDIA A100-SXM4-40GB")
            code, manifest, _ = run_preview_finish_benchmark(
                PreviewFinishConfig(
                    output_dir=Path(tmp) / "a100",
                    run_id="a100-i8",
                    size=64,
                    warmup=False,
                    repeats=1,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewFinishBackend(
                    torch_module=t, diffusers_module=d, pil_image_module=p
                ),
            )
            self.assertEqual(code, EXIT_OK)
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["gpu"]["gpu_policy_matched"], "A100")
            self.assertEqual(trace["lora_loaded"], 1)  # Loaded once, never reloaded!
            self.assertGreaterEqual(int(trace["lora_enable_calls"]), 2)  # type: ignore[arg-type]
            self.assertGreaterEqual(int(trace["lora_disable_calls"]), 2)  # type: ignore[arg-type]
            self.assertIn("FakeEulerScheduler", trace["schedulers_used"])  # type: ignore[operator]
            self.assertIn("FakeLcmScheduler", trace["schedulers_used"])  # type: ignore[operator]
            # Verify negative_prompt was omitted for guidance_scale=1.0 (sdxl_lcm_4step_cfg1p0)
            self.assertIn(False, trace["neg_prompt_flags"])  # type: ignore[operator]
            self.assertIn(True, trace["neg_prompt_flags"])  # type: ignore[operator]
            # Verify joint LCM-LoRA + IP-Adapter probe ran cleanly and unloaded IP-Adapter
            self.assertEqual(trace["ip_adapter_loaded"], 1)
            self.assertEqual(trace["ip_adapter_unloaded"], 1)
            self.assertEqual(manifest["mode_switch_benchmark"]["overall_switch_peak_vram_bytes"], 19 * 1024**3)

            # 2) Disallowed GPU (L4) rejected with EXIT_ENV_POLICY_ERROR
            t_bad, d_bad, p_bad, _ = self._build_fake_modules(device_name="NVIDIA L4")
            code_bad, manifest_bad, _ = run_preview_finish_benchmark(
                PreviewFinishConfig(
                    output_dir=Path(tmp) / "l4",
                    run_id="l4",
                    size=64,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewFinishBackend(
                    torch_module=t_bad, diffusers_module=d_bad, pil_image_module=p_bad
                ),
            )
            self.assertEqual(code_bad, EXIT_ENV_POLICY_ERROR)
            self.assertEqual(manifest_bad["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

            # 3) OOM during LoRA toggle exits EXIT_CUDA_OOM and calls empty_cache()
            t_oom, d_oom, p_oom, tr_oom = self._build_fake_modules(
                device_name="NVIDIA H100 80GB HBM3", oom_on_lora_enable=True
            )
            code_oom, manifest_oom, _ = run_preview_finish_benchmark(
                PreviewFinishConfig(
                    output_dir=Path(tmp) / "oom",
                    run_id="oom",
                    size=64,
                    warmup=False,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewFinishBackend(
                    torch_module=t_oom, diffusers_module=d_oom, pil_image_module=p_oom
                ),
            )
            self.assertEqual(code_oom, EXIT_CUDA_OOM)
            self.assertEqual(manifest_oom["error"]["error_code"], "CUDA_OUT_OF_MEMORY")
            self.assertGreaterEqual(int(tr_oom["empty_cache"]), 1)  # type: ignore[arg-type]

            # 4) --probe-controlnet executes ControlNet probe (success) & IP-Adapter failure still unloads in finally
            t_p, d_p, p_p, tr_p = self._build_fake_modules(
                device_name="NVIDIA A100-SXM4-40GB", fail_ip_adapter_call=True, fail_controlnet_probe=False
            )
            code_p, manifest_p, _ = run_preview_finish_benchmark(
                PreviewFinishConfig(
                    output_dir=Path(tmp) / "probe_cn_ok",
                    run_id="probe-cn-ok",
                    size=64,
                    warmup=False,
                    repeats=1,
                    probe_controlnet=True,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewFinishBackend(
                    torch_module=t_p, diffusers_module=d_p, pil_image_module=p_p
                ),
            )
            self.assertEqual(code_p, EXIT_OK)
            # Even though IP-Adapter probe raised, unload_ip_adapter() ran in finally!
            self.assertEqual(tr_p["ip_adapter_loaded"], 1)
            self.assertEqual(tr_p["ip_adapter_unloaded"], 1)
            self.assertEqual(tr_p["controlnet_probe_calls"], 1)
            ip_entry = next(
                c for c in manifest_p["compatibility_matrix"] if "instantstyle_ip_adapter" in c["combination"]
            )
            self.assertEqual(ip_entry["status"], "failed")
            self.assertFalse(ip_entry["reference_image_supported"])
            cn_entry = next(
                c for c in manifest_p["compatibility_matrix"] if "sdxl_lcm_6step_cfg1p5 + controlnet" in c["combination"]
            )
            self.assertEqual(cn_entry["status"], "supported")
            self.assertTrue(cn_entry["controlnet_supported"])

            # 5) --probe-controlnet OOM is captured cleanly as failed compatibility entry (controlnet_supported=False)
            t_cf, d_cf, p_cf, tr_cf = self._build_fake_modules(
                device_name="NVIDIA A100-SXM4-40GB", fail_controlnet_probe=True
            )
            code_cf, manifest_cf, _ = run_preview_finish_benchmark(
                PreviewFinishConfig(
                    output_dir=Path(tmp) / "probe_cn_fail",
                    run_id="probe-cn-fail",
                    size=64,
                    warmup=False,
                    repeats=1,
                    probe_controlnet=True,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewFinishBackend(
                    torch_module=t_cf, diffusers_module=d_cf, pil_image_module=p_cf
                ),
            )
            self.assertEqual(code_cf, EXIT_OK)
            cn_fail = next(
                c for c in manifest_cf["compatibility_matrix"] if "sdxl_lcm_6step_cfg1p5 + controlnet" in c["combination"]
            )
            self.assertEqual(cn_fail["status"], "failed")
            self.assertFalse(cn_fail["controlnet_supported"])
            self.assertEqual(cn_fail["error_code"], "CUDA_OUT_OF_MEMORY")
            self.assertGreaterEqual(int(tr_cf["empty_cache"]), 1)  # type: ignore[arg-type]

    def test_cli_subprocess_rejects_diffusers_without_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "experiments/compare_preview_finish.py",
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--size",
                    "64",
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
