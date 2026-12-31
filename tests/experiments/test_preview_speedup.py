"""Unit tests for AssetInk Issue #47 preview acceleration primitives & A100 benchmark CLI.

Covers:
  - `server.inference.preview_accel.PromptEmbedCache`
  - `server.inference.preview_accel.TinyVaePreviewManager`
  - `server.inference.preview_accel.PreviewResolutionAdapter`
  - `experiments.benchmark_preview_speedup` `--dry-run` CLI & quality/replay outputs
  - Mocked-CUDA Diffusers backend (bf16 casts, TAESDXL zero-reload, PromptEmbedCache,
    channels_last toggle/revert, SDXL-Lightning trailing Euler, torch.compile timing,
    graceful per-condition failure recording, and strict non-A100/H100 rejection)

Runnable with Python 3.12 stdlib only:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests/experiments -v
"""

from __future__ import annotations

from contextlib import nullcontext
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest

from experiments.benchmark_preview_speedup import (
    ALL_CONDITIONS,
    DiffusersPreviewSpeedupBackend,
    PreviewSpeedupConfig,
    main as speedup_cli_main,
    run_preview_speedup_benchmark,
)
from experiments.png_utils import read_png_file
from experiments.sdxl_baseline import (
    EXIT_CUDA_OOM,
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_VALIDATION_ERROR,
)
from server.inference.preview_accel import (
    DEFAULT_TAESDXL_REPO,
    PreviewResolutionAdapter,
    PromptEmbedCache,
    PromptEmbeddings,
    TinyVaePreviewManager,
    prompt_kwargs_for_pipe,
)


class _FakeTensor:
    def __init__(self, tag: str, *, device: str = "cuda", dtype: str = "fp16") -> None:
        self.tag = tag
        self.device = device
        self.dtype = dtype
        self.cast_history: list[tuple[object, object]] = []

    def to(self, device: object = None, dtype: object = None) -> "_FakeTensor":
        self.cast_history.append((device, dtype))
        return _FakeTensor(
            self.tag,
            device=str(device) if device is not None else self.device,
            dtype=str(dtype) if dtype is not None else self.dtype,
        )


class TestPromptEmbedCache(unittest.TestCase):
    def _make_pipe(self) -> tuple[object, list[dict[str, object]]]:
        calls: list[dict[str, object]] = []

        class _Pipe:
            def encode_prompt(
                self,
                prompt: str,
                prompt_2: str | None = None,
                device: object = None,
                num_images_per_prompt: int = 1,
                do_classifier_free_guidance: bool = True,
                negative_prompt: str | None = None,
                negative_prompt_2: str | None = None,
            ) -> tuple[object, object, object, object]:
                calls.append(
                    {
                        "prompt": prompt,
                        "device": device,
                        "do_cfg": do_classifier_free_guidance,
                        "negative_prompt": negative_prompt,
                    }
                )
                pe = _FakeTensor(f"pe:{prompt}")
                ppe = _FakeTensor(f"ppe:{prompt}")
                if do_classifier_free_guidance:
                    npe = _FakeTensor(f"npe:{negative_prompt}")
                    nppe = _FakeTensor(f"nppe:{negative_prompt}")
                    return (pe, npe, ppe, nppe)
                return (pe, None, ppe, None)

        return _Pipe(), calls

    def test_hit_miss_lru_eviction_key_isolation_and_dtype_cast(self) -> None:
        pipe, calls = self._make_pipe()
        cache = PromptEmbedCache(maxsize=2)

        # First call -> miss, caches bf16-casted tensors
        e1 = cache.get_or_encode(
            pipe,
            prompt="wood handle",
            negative_prompt="blurry",
            guidance_scale=1.5,
            do_cfg=True,
            model_id="sdxl-base",
            device="cuda",
            dtype="bf16",
            torch_dtype="bf16",
        )
        self.assertIsInstance(e1, PromptEmbeddings)
        assert e1 is not None
        self.assertEqual(e1.prompt_embeds.dtype, "bf16")
        self.assertEqual(e1.negative_prompt_embeds.dtype, "bf16")
        self.assertEqual(len(calls), 1)
        self.assertEqual(cache.stats()["misses"], 1)
        self.assertEqual(cache.stats()["hits"], 0)
        self.assertEqual(cache.stats()["entries"], 1)

        # Same key (with canonicalized torch.bfloat16) -> hit, no second encode_prompt call
        e1_hit = cache.get_or_encode(
            pipe,
            prompt="wood handle",
            negative_prompt="blurry",
            guidance_scale=1.5,
            do_cfg=True,
            model_id="sdxl-base",
            device="cuda",
            dtype="torch.bfloat16",
            torch_dtype="bf16",
        )
        self.assertIs(e1_hit, e1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(cache.stats()["hits"], 1)

        # Distinct key (do_cfg=False, guidance_scale=1.0) -> miss
        e2 = cache.get_or_encode(
            pipe,
            prompt="wood handle",
            negative_prompt="blurry",
            guidance_scale=1.0,
            do_cfg=False,
            model_id="sdxl-base",
            device="cuda",
            dtype="bf16",
        )
        assert e2 is not None
        self.assertIsNone(e2.negative_prompt_embeds)
        self.assertIsNone(e2.negative_pooled_prompt_embeds)
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[1]["do_cfg"])
        self.assertIsNone(calls[1]["negative_prompt"])

        # Touch e1 so e2 becomes LRU, then insert e3 -> e2 evicted, e1 retained
        cache.get_or_encode(
            pipe,
            prompt="wood handle",
            negative_prompt="blurry",
            guidance_scale=1.5,
            do_cfg=True,
            model_id="sdxl-base",
            device="cuda",
            dtype="bf16",
        )
        cache.get_or_encode(
            pipe,
            prompt="metal guard",
            negative_prompt="blurry",
            guidance_scale=1.5,
            do_cfg=True,
            model_id="sdxl-base",
            device="cuda",
            dtype="bf16",
        )
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertEqual(len(calls), 3)

        # e1 should still hit!
        e1_still_cached = cache.get_or_encode(
            pipe,
            prompt="wood handle",
            negative_prompt="blurry",
            guidance_scale=1.5,
            do_cfg=True,
            model_id="sdxl-base",
            device="cuda",
            dtype="bf16",
        )
        self.assertIs(e1_still_cached, e1)
        self.assertEqual(len(calls), 3)

        # Key differentiates dtype, device, model_id, negative_prompt
        k_base = cache.make_key(
            prompt="p", negative_prompt="n", guidance_scale=1.5, do_cfg=True, model_id="m1", device="cuda", dtype="bf16"
        )
        self.assertNotEqual(
            k_base,
            cache.make_key(
                prompt="p", negative_prompt="n2", guidance_scale=1.5, do_cfg=True, model_id="m1", device="cuda", dtype="bf16"
            ),
        )
        self.assertNotEqual(
            k_base,
            cache.make_key(
                prompt="p", negative_prompt="n", guidance_scale=1.5, do_cfg=True, model_id="m2", device="cuda", dtype="bf16"
            ),
        )
        self.assertNotEqual(
            k_base,
            cache.make_key(
                prompt="p", negative_prompt="n", guidance_scale=1.5, do_cfg=True, model_id="m1", device="cpu", dtype="bf16"
            ),
        )
        self.assertNotEqual(
            k_base,
            cache.make_key(
                prompt="p", negative_prompt="n", guidance_scale=1.5, do_cfg=True, model_id="m1", device="cuda", dtype="fp16"
            ),
        )

        # prompt_kwargs_for_pipe formats Diffusers kwargs cleanly without conflicting prompt keys
        kw_cfg = prompt_kwargs_for_pipe(e1, prompt="wood handle", negative_prompt="blurry", do_cfg=True)
        self.assertNotIn("prompt", kw_cfg)
        self.assertNotIn("negative_prompt", kw_cfg)
        self.assertIn("prompt_embeds", kw_cfg)
        self.assertIn("negative_prompt_embeds", kw_cfg)
        self.assertIn("pooled_prompt_embeds", kw_cfg)
        self.assertIn("negative_pooled_prompt_embeds", kw_cfg)

        kw_nocfg = prompt_kwargs_for_pipe(e2, prompt="wood handle", negative_prompt="blurry", do_cfg=False)
        self.assertIn("prompt_embeds", kw_nocfg)
        self.assertIn("pooled_prompt_embeds", kw_nocfg)
        self.assertNotIn("negative_prompt_embeds", kw_nocfg)
        self.assertNotIn("prompt", kw_nocfg)

        # clear() resets counters and entries
        cache.clear()
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["hits"], 0)
        self.assertEqual(cache.stats()["misses"], 0)

    def test_graceful_fallback_without_encode_prompt_and_thread_safety(self) -> None:
        cache = PromptEmbedCache(maxsize=4)
        bare_pipe = types.SimpleNamespace()  # No encode_prompt attribute
        res = cache.get_or_encode(
            bare_pipe,
            prompt="carved wood",
            negative_prompt="blurry",
            guidance_scale=1.5,
        )
        self.assertIsNone(res)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["fallbacks"], 1)

        fb_kw = prompt_kwargs_for_pipe(
            None, prompt="carved wood", negative_prompt="blurry", do_cfg=True
        )
        self.assertEqual(fb_kw, {"prompt": "carved wood", "negative_prompt": "blurry"})

        # Concurrent threads hammering cache
        pipe, _ = self._make_pipe()
        errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                for step in range(25):
                    cache.get_or_encode(
                        pipe,
                        prompt=f"prompt_{(tid + step) % 6}",
                        negative_prompt="neg",
                        guidance_scale=1.5,
                        do_cfg=True,
                        model_id="sdxl",
                        device="cuda",
                        dtype="bf16",
                    )
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        st = cache.stats()
        self.assertLessEqual(st["entries"], 4)
        self.assertEqual(st["hits"] + st["misses"], 150)


class TestTinyVaePreviewManager(unittest.TestCase):
    def test_zero_reload_swap_and_explicit_bf16_device_cast(self) -> None:
        load_calls: list[tuple[str, dict[str, object]]] = []

        class _FakeVae:
            def __init__(self, label: str) -> None:
                self.label = label
                self.to_calls: list[tuple[object, object]] = []
                self.eval_called = False

            def to(self, device: object = None, dtype: object = None) -> "_FakeVae":
                self.to_calls.append((device, dtype))
                return self

            def eval(self) -> "_FakeVae":
                self.eval_called = True
                return self

        class _FakeAutoencoderTiny:
            @classmethod
            def from_pretrained(cls, repo: str, **kwargs: object) -> _FakeVae:
                load_calls.append((repo, dict(kwargs)))
                return _FakeVae(f"tiny:{repo}")

        fake_diffusers = types.SimpleNamespace(AutoencoderTiny=_FakeAutoencoderTiny)
        full_vae = _FakeVae("full_sdxl_vae")
        pipe = types.SimpleNamespace(vae=full_vae, device="cuda", dtype="bf16")

        mgr = TinyVaePreviewManager(
            taesdxl_repo=DEFAULT_TAESDXL_REPO,
            local_files_only=True,
            diffusers_module=fake_diffusers,
        )
        load_ms = mgr.load_tiny_vae(pipe, device="cuda", torch_dtype="bf16")
        self.assertGreaterEqual(load_ms, 0.0)
        self.assertEqual(mgr.load_count, 1)
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(load_calls[0][0], DEFAULT_TAESDXL_REPO)
        self.assertEqual(load_calls[0][1]["torch_dtype"], "bf16")
        self.assertTrue(load_calls[0][1]["local_files_only"])
        self.assertNotIn("variant", load_calls[0][1])  # taesdxl has no fp16 variant!
        self.assertIs(pipe.vae, full_vae)  # load_tiny_vae does not mutate active pipe.vae
        assert mgr.tiny_vae is not None
        self.assertEqual(mgr.tiny_vae.to_calls, [("cuda", "bf16")])
        self.assertTrue(mgr.tiny_vae.eval_called)

        # Repeated preview <-> finish swaps incur ZERO weight reloads
        for _ in range(4):
            sw_p = mgr.use_preview_vae(pipe)
            self.assertGreaterEqual(sw_p, 0.0)
            self.assertIs(pipe.vae, mgr.tiny_vae)
            self.assertEqual(mgr.active_vae, "tiny")

            sw_f = mgr.use_finish_vae(pipe)
            self.assertGreaterEqual(sw_f, 0.0)
            self.assertIs(pipe.vae, full_vae)
            self.assertEqual(mgr.active_vae, "full")

        self.assertEqual(mgr.load_count, 1)
        self.assertEqual(len(load_calls), 1)
        self.assertFalse(mgr.stats()["weights_reloaded"])


class TestPreviewResolutionAdapter(unittest.TestCase):
    def test_target_size_aspect_ratio_multiple_of_8(self) -> None:
        adapter = PreviewResolutionAdapter(max_side=768, multiple=8)
        self.assertEqual(adapter.compute_target_size(1024, 1024), (768, 768))
        self.assertEqual(adapter.compute_target_size(1024, 512), (768, 384))
        self.assertEqual(adapter.compute_target_size(1000, 750), (768, 576))
        self.assertEqual(adapter.compute_target_size(1024, 600), (768, 448))
        self.assertEqual(adapter.compute_target_size(512, 512), (512, 512))
        w, h = adapter.compute_target_size(1200, 777)
        self.assertEqual(w % 8, 0)
        self.assertEqual(h % 8, 0)
        self.assertLessEqual(max(w, h), 768)

    def test_stdlib_bilinear_and_pil_lanczos_roundtrip_exact_dimensions(self) -> None:
        # Construct non-multiple-of-8 101x77 RGB gradient buffer
        orig_w, orig_h = 101, 77
        buf = bytearray(orig_w * orig_h * 3)
        for y in range(orig_h):
            for x in range(orig_w):
                p = (y * orig_w + x) * 3
                buf[p] = (x * 255) // (orig_w - 1)
                buf[p + 1] = (y * 255) // (orig_h - 1)
                buf[p + 2] = 128
        rgb = bytes(buf)

        # 1) Stdlib bilinear fallback
        adapter_std = PreviewResolutionAdapter(
            max_side=72, min_side=16, multiple=8, force_stdlib_fallback=True
        )
        down = adapter_std.downscale_for_preview(rgb, orig_w, orig_h)
        self.assertEqual(down.method, "stdlib_bilinear")
        self.assertTrue(down.resized)
        self.assertEqual(down.width % 8, 0)
        self.assertEqual(down.height % 8, 0)
        self.assertLessEqual(max(down.width, down.height), 72)
        self.assertEqual(len(down.rgb_bytes), down.width * down.height * 3)

        up = adapter_std.upscale_to_original(down.rgb_bytes, down.width, down.height, orig_w, orig_h)
        self.assertEqual(up.method, "stdlib_bilinear")
        self.assertEqual((up.width, up.height), (orig_w, orig_h))
        self.assertEqual(len(up.rgb_bytes), orig_w * orig_h * 3)
        # Smooth gradient roundtrip stays very close to original
        mean_err = sum(abs(a - b) for a, b in zip(rgb, up.rgb_bytes)) / len(rgb)
        self.assertLess(mean_err, 5.0)

        # 2) Pillow LANCZOS path via mocked PIL.Image
        lanczos_calls: list[tuple[tuple[int, int], object]] = []

        class _FakePilImg:
            def __init__(self, size: tuple[int, int], data: bytes) -> None:
                self.size = size
                self._data = data

            def resize(self, new_size: tuple[int, int], resample: object = None) -> "_FakePilImg":
                lanczos_calls.append((new_size, resample))
                return _FakePilImg(new_size, bytes([120, 130, 140]) * (new_size[0] * new_size[1]))

            def tobytes(self) -> bytes:
                return self._data

        class _FakePilMod:
            class Resampling:
                LANCZOS = "LANCZOS_TOKEN"

            @staticmethod
            def frombytes(mode: str, size: tuple[int, int], data: bytes) -> _FakePilImg:
                return _FakePilImg(size, data)

        adapter_pil = PreviewResolutionAdapter(
            max_side=72, min_side=16, multiple=8, pil_image_module=_FakePilMod
        )
        down_p = adapter_pil.downscale_for_preview(rgb, orig_w, orig_h)
        self.assertEqual(down_p.method, "pil_lanczos")
        up_p = adapter_pil.upscale_to_original(
            down_p.rgb_bytes, down_p.width, down_p.height, orig_w, orig_h
        )
        self.assertEqual(up_p.method, "pil_lanczos")
        self.assertEqual((up_p.width, up_p.height), (orig_w, orig_h))
        self.assertEqual(len(lanczos_calls), 2)
        self.assertEqual(lanczos_calls[0][1], "LANCZOS_TOKEN")
        self.assertEqual(lanczos_calls[1][0], (orig_w, orig_h))


class TestPreviewSpeedupDryRunCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_dry_run_all_8_conditions_replay_metrics_and_artifacts(self) -> None:
        cfg = PreviewSpeedupConfig(
            output_dir=self.tmp_dir / "runs",
            run_id="i47-dry-all",
            size=128,
            preview_res=96,
            repeats=3,
            include_lightning=True,
            include_compile=True,
            compile_warmup_passes=2,
            backend="dry-run",
        )
        code, manifest, mpath = run_preview_speedup_benchmark(cfg)
        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()

        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertEqual(len(manifest["conditions"]), len(ALL_CONDITIONS))

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        for cond in ALL_CONDITIONS:
            rec = by_id[cond.condition_id]
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["stats"]["count"], 3)
            self.assertGreaterEqual(rec["stats"]["p95_gpu_ms"], rec["stats"]["median_gpu_ms"])
            out_img = read_png_file(Path(rec["output_path"]))
            self.assertEqual((out_img.width, out_img.height), (128, 128))
            qm = rec["quality_metrics"]
            self.assertIn("thin_line_recall", qm)
            self.assertIn("l1_diff_vs_baseline", qm)
            self.assertIn("psnr_vs_baseline_db", qm)
            self.assertIn("edge_iou_vs_baseline", qm)

        # Baseline is bit-exact with itself; res768 actually ran at 96x96 and upscaled to 128x128
        self.assertEqual(by_id["baseline_lcm_6step_cfg1p5"]["quality_metrics"]["l1_diff_vs_baseline"], 0.0)
        self.assertEqual(by_id["baseline_lcm_6step_cfg1p5"]["quality_metrics"]["edge_iou_vs_baseline"], 1.0)
        self.assertEqual(by_id["lcm_6step_res768_taesdxl_cache"]["infer_resolution"], "96x96")
        self.assertEqual(by_id["lcm_6step_taesdxl_channels_last"]["memory_format"], "channels_last")
        self.assertFalse(by_id["sdxl_lightning_4step_taesdxl_cache"]["negative_prompt_effective"])

        # Compile condition records separate cold compile timings
        ct = by_id["lcm_6step_taesdxl_compiled"]["compile_timings"]
        self.assertIsNotNone(ct)
        self.assertEqual(len(ct["warmup_passes_gpu_ms"]), 2)
        self.assertGreaterEqual(ct["compile_total_cold_ms"], 0.0)

        # Cache & TAESDXL manager stats prove reuse & zero reload
        self.assertGreater(manifest["prompt_cache_stats"]["hits"], 0)
        self.assertEqual(manifest["vae_manager_stats"]["load_count"], 1)
        self.assertFalse(manifest["vae_manager_stats"]["weights_reloaded"])

        # 7-frame stroke-history replay ran on a CFG-enabled candidate & verified frames 6 & 7
        replay = manifest["stroke_history_replay"]
        self.assertEqual(replay["status"], "ok")
        self.assertTrue(replay["negative_prompt_effective"])
        self.assertNotEqual(replay["selected_condition_id"], "sdxl_lightning_4step_taesdxl_cache")
        self.assertEqual(replay["frames_executed"], 7)
        self.assertEqual(replay["small_incremental_strokes_skipped"], 0)
        self.assertTrue(replay["small_edits_verified"])
        for idx, fr in enumerate(replay["frames"], start=1):
            rp = Path(fr["output_path"])
            self.assertEqual(rp.name, f"replay_frame_{idx:02d}.png")
            rp_img = read_png_file(rp)
            self.assertEqual((rp_img.width, rp_img.height), (128, 128))

        # Contact sheet, replay sheet, and summary.md exist and are valid
        for art_key in ("input_sketch_png", "contact_sheet_png", "contact_sheet_replay_png", "summary_md"):
            p = Path(manifest["artifacts"][art_key])
            self.assertTrue(p.is_file(), f"Missing artifact {art_key}: {p}")
        read_png_file(Path(manifest["artifacts"]["contact_sheet_png"]))
        read_png_file(Path(manifest["artifacts"]["contact_sheet_replay_png"]))
        summary_text = Path(manifest["artifacts"]["summary_md"]).read_text(encoding="utf-8")
        self.assertIn("baseline_lcm_6step_cfg1p5", summary_text)
        self.assertIn("lcm_6step_taesdxl_compiled", summary_text)
        self.assertIn("Small Edits Verified", summary_text)

    def test_dry_run_cli_simulated_failure_and_validation_errors(self) -> None:
        # Simulated failure on Lightning records failure cleanly without aborting remaining conditions
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            code = speedup_cli_main(
                [
                    "--dry-run",
                    "--size",
                    "96",
                    "--preview-res",
                    "64",
                    "--repeats",
                    "2",
                    "--simulate-fail-condition",
                    "sdxl_lightning_4step_taesdxl_cache",
                    "--output-dir",
                    str(self.tmp_dir / "simfail"),
                    "--run-id",
                    "simfail",
                    "--json-summary",
                ]
            )
        finally:
            sys.stdout = old_stdout
        self.assertEqual(code, EXIT_OK)
        payload = json.loads(stdout_buf.getvalue())
        by_id = {c["condition_id"]: c for c in payload["conditions"]}
        self.assertEqual(by_id["sdxl_lightning_4step_taesdxl_cache"]["status"], "failed")
        self.assertEqual(by_id["baseline_lcm_6step_cfg1p5"]["status"], "ok")
        self.assertEqual(payload["summary_ranking"]["failed_count"], 1)
        self.assertEqual(payload["summary_ranking"]["succeeded_count"], 6)
        read_png_file(Path(payload["artifacts"]["contact_sheet_png"]))

        # Invalid strength causing effective steps == 0 for 4-step conditions
        code_bad, manifest_bad, _ = run_preview_speedup_benchmark(
            PreviewSpeedupConfig(
                output_dir=self.tmp_dir / "bad_val",
                run_id="bad-val",
                size=64,
                strength=0.1,
                backend="dry-run",
            )
        )
        self.assertEqual(code_bad, EXIT_VALIDATION_ERROR)
        self.assertEqual(manifest_bad["error"]["error_code"], "VALIDATION_ERROR")

    def test_cli_subprocess_rejects_diffusers_without_gpu(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "experiments/benchmark_preview_speedup.py",
                "--backend",
                "diffusers",
                "--device",
                "cuda",
                "--size",
                "64",
                "--output-dir",
                str(self.tmp_dir / "nogpu"),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, EXIT_ENV_POLICY_ERROR)
        err = json.loads(proc.stderr)
        self.assertEqual(err["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")


class TestMockedCudaPreviewSpeedupBackend(unittest.TestCase):
    def _build_fake_modules(
        self,
        *,
        device_name: str = "NVIDIA A100-SXM4-40GB",
        fail_base_oom: bool = False,
        fail_lightning_load: bool = False,
        fail_compile: bool = False,
    ) -> tuple[types.SimpleNamespace, types.SimpleNamespace, types.SimpleNamespace, dict[str, object]]:
        trace: dict[str, object] = {
            "pipe_to_calls": [],
            "lora_loads": [],
            "adapters_set": [],
            "taesdxl_loads": 0,
            "taesdxl_to_calls": [],
            "encode_prompt_calls": 0,
            "pipe_calls": [],
            "unet_mem_formats": [],
            "vae_mem_formats": [],
            "scheduler_from_config": [],
            "compile_calls": [],
            "cudagraph_marks": 0,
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
                # Distinguish simulated timings cleanly so fastest CFG selection is deterministic
                last_call = trace["pipe_calls"][-1] if trace["pipe_calls"] else {}  # type: ignore[index]
                steps = int(last_call.get("num_inference_steps", 6))  # type: ignore[union-attr]
                vae_kind = str(last_call.get("vae_kind", "full"))  # type: ignore[union-attr]
                has_embeds = bool(last_call.get("has_prompt_embeds", False))  # type: ignore[union-attr]
                res_w = int(last_call.get("width", 128))  # type: ignore[union-attr]
                compiled = bool(last_call.get("compiled", False))  # type: ignore[union-attr]
                base = 400.0 if vae_kind == "full" else 220.0
                if has_embeds:
                    base -= 35.0
                if steps == 4:
                    base -= 60.0
                if res_w < 128:
                    base -= 75.0
                if compiled:
                    base -= 25.0
                return base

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

            def resize(self, new_size: tuple[int, int], resample: object = None) -> "FakePilImage":
                # Deterministic simple resize preserving pixel changes across frames 6 & 7
                sw, sh = self.size
                dw, dh = new_size
                out = bytearray(dw * dh * 3)
                for y in range(dh):
                    sy = min(sh - 1, (y * sh) // dh)
                    for x in range(dw):
                        sx = min(sw - 1, (x * sw) // dw)
                        s = (sy * sw + sx) * 3
                        d = (y * dw + x) * 3
                        out[d : d + 3] = self._raw[s : s + 3]
                return FakePilImage(new_size, bytes(out))

            def tobytes(self) -> bytes:
                return self._raw

        class FakePilModule:
            class Resampling:
                LANCZOS = "LANCZOS"

            @staticmethod
            def frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakePilImage:
                return FakePilImage(size, data)

        class FakeModule:
            def __init__(self, kind: str, bucket: str) -> None:
                self.kind = kind
                self.bucket = bucket
                self.compiled = False

            def to(
                self,
                device: object = None,
                dtype: object = None,
                *,
                memory_format: object = None,
            ) -> "FakeModule":
                if memory_format is not None:
                    trace[self.bucket].append(str(memory_format))  # type: ignore[union-attr]
                if self.kind == "taesdxl" and (device is not None or dtype is not None):
                    trace["taesdxl_to_calls"].append((device, dtype))  # type: ignore[union-attr]
                return self

            def eval(self) -> "FakeModule":
                return self

        class FakeScheduler:
            config = {"num_train_timesteps": 1000, "timestep_spacing": "leading"}

            def __init__(self, kind: str, kwargs: dict[str, object]) -> None:
                self.kind = kind
                self.kwargs = kwargs

            @classmethod
            def from_config(cls, cfg: dict[str, object], **kwargs: object) -> "FakeScheduler":
                trace["scheduler_from_config"].append((cls.__name__, dict(kwargs)))  # type: ignore[union-attr]
                return cls(cls.__name__, dict(kwargs))

        class FakeEulerScheduler(FakeScheduler):
            pass

        class FakeLcmScheduler(FakeScheduler):
            pass

        class FakeAutoencoderTiny:
            @classmethod
            def from_pretrained(cls, repo: str, **kwargs: object) -> FakeModule:
                trace["taesdxl_loads"] = int(trace["taesdxl_loads"]) + 1  # type: ignore[arg-type]
                return FakeModule("taesdxl", "vae_mem_formats")

        class FakePipeline:
            _commit_hash = "sdxlrev47"

            def __init__(self) -> None:
                self.scheduler: FakeScheduler = FakeEulerScheduler("euler", {})
                self.vae: FakeModule = FakeModule("full", "vae_mem_formats")
                self.unet: FakeModule = FakeModule("unet", "unet_mem_formats")

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> "FakePipeline":
                if fail_base_oom:
                    raise FakeOomError("CUDA OOM loading base SDXL")
                return cls()

            def to(self, device: object = None, dtype: object = None) -> "FakePipeline":
                trace["pipe_to_calls"].append((device, dtype))  # type: ignore[union-attr]
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                return None

            def load_lora_weights(self, repo: str, **kwargs: object) -> None:
                trace["lora_loads"].append((repo, dict(kwargs)))  # type: ignore[union-attr]
                if fail_lightning_load and kwargs.get("adapter_name") == "lightning":
                    raise OSError("ByteDance/SDXL-Lightning weights unavailable offline")

            def enable_lora(self) -> None:
                return None

            def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
                trace["adapters_set"].append(list(names))  # type: ignore[union-attr]

            def encode_prompt(
                self,
                prompt: str,
                prompt_2: str | None = None,
                device: object = None,
                num_images_per_prompt: int = 1,
                do_classifier_free_guidance: bool = True,
                negative_prompt: str | None = None,
                negative_prompt_2: str | None = None,
            ) -> tuple[object, object, object, object]:
                trace["encode_prompt_calls"] = int(trace["encode_prompt_calls"]) + 1  # type: ignore[arg-type]
                pe = _FakeTensor(f"pe:{prompt}", dtype="fp16")
                ppe = _FakeTensor(f"ppe:{prompt}", dtype="fp16")
                if do_classifier_free_guidance:
                    return (pe, _FakeTensor("npe", dtype="fp16"), ppe, _FakeTensor("nppe", dtype="fp16"))
                return (pe, None, ppe, None)

            def __call__(self, **kwargs: object) -> types.SimpleNamespace:
                # Enforce Diffusers check_inputs contract: never both prompt and prompt_embeds!
                if "prompt" in kwargs and "prompt_embeds" in kwargs:
                    raise ValueError("Cannot forward both prompt and prompt_embeds")
                img: FakePilImage = kwargs["image"]  # type: ignore[assignment]
                trace["pipe_calls"].append(  # type: ignore[union-attr]
                    {
                        "scheduler": type(self.scheduler).__name__,
                        "scheduler_kwargs": dict(self.scheduler.kwargs),
                        "vae_kind": self.vae.kind,
                        "compiled": bool(getattr(self.unet, "compiled", False)),
                        "has_prompt": "prompt" in kwargs,
                        "has_prompt_embeds": "prompt_embeds" in kwargs,
                        "has_neg_prompt": "negative_prompt" in kwargs,
                        "has_neg_embeds": "negative_prompt_embeds" in kwargs,
                        "guidance_scale": kwargs["guidance_scale"],
                        "num_inference_steps": kwargs["num_inference_steps"],
                        "width": img.size[0],
                        "height": img.size[1],
                    }
                )
                return types.SimpleNamespace(images=[img])

        def fake_compile(mod: FakeModule, *, mode: str = "default") -> FakeModule:
            trace["compile_calls"].append(mode)  # type: ignore[union-attr]
            if fail_compile:
                raise RuntimeError("Simulated torch.compile inductor backend failure")
            wrapped = FakeModule("unet_compiled", "unet_mem_formats")
            wrapped.compiled = True
            return wrapped

        cuda_ns = types.SimpleNamespace(
            OutOfMemoryError=FakeOomError,
            Event=FakeEvent,
            is_available=lambda: True,
            get_device_name=lambda idx: device_name,
            get_device_properties=lambda idx: types.SimpleNamespace(total_memory=40 * 1024**3),
            synchronize=lambda idx=0: None,
            reset_peak_memory_stats=lambda idx=0: None,
            empty_cache=lambda: trace.__setitem__("empty_cache", int(trace["empty_cache"]) + 1),  # type: ignore[arg-type]
            memory_allocated=lambda idx=0: 11 * 1024**3,
            memory_reserved=lambda idx=0: 13 * 1024**3,
            max_memory_allocated=lambda idx=0: 14 * 1024**3,
            max_memory_reserved=lambda idx=0: 16 * 1024**3,
        )
        torch_ns = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            channels_last="channels_last",
            contiguous_format="contiguous_format",
            device=lambda s: f"device({s})",
            cuda=cuda_ns,
            version=types.SimpleNamespace(cuda="12.4"),
            backends=types.SimpleNamespace(
                cudnn=types.SimpleNamespace(version=lambda: 90100),
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            ),
            Generator=FakeGenerator,
            inference_mode=lambda: nullcontext(),
            no_grad=lambda: nullcontext(),
            compile=fake_compile,
            compiler=types.SimpleNamespace(
                cudagraph_mark_step_begin=lambda: trace.__setitem__(
                    "cudagraph_marks", int(trace["cudagraph_marks"]) + 1  # type: ignore[arg-type]
                )
            ),
        )
        diffusers_ns = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=FakePipeline,
            AutoencoderKL=FakePipeline,
            AutoencoderTiny=FakeAutoencoderTiny,
            EulerDiscreteScheduler=FakeEulerScheduler,
            LCMScheduler=FakeLcmScheduler,
        )
        return torch_ns, diffusers_ns, FakePilModule, trace  # type: ignore[return-value]

    def test_mocked_a100_all_8_conditions_bf16_casts_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t, d, p, trace = self._build_fake_modules(device_name="NVIDIA A100-SXM4-40GB")
            code, manifest, _ = run_preview_speedup_benchmark(
                PreviewSpeedupConfig(
                    output_dir=Path(tmp) / "a100_all",
                    run_id="a100-all",
                    size=128,
                    preview_res=96,
                    repeats=2,
                    warmup=True,
                    include_lightning=True,
                    include_compile=True,
                    compile_warmup_passes=2,
                    backend="diffusers",
                    device="cuda",
                    dtype="bf16",
                ),
                backend=DiffusersPreviewSpeedupBackend(
                    torch_module=t, diffusers_module=d, pil_image_module=p
                ),
            )
            self.assertEqual(code, EXIT_OK)
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["gpu"]["gpu_policy_matched"], "A100")
            self.assertEqual(manifest["summary_ranking"]["succeeded_count"], 8)
            self.assertEqual(manifest["summary_ranking"]["failed_count"], 0)

            # pipe.to(device="cuda", dtype="bf16") called after base load, LCM-LoRA load, AND Lightning LoRA load!
            self.assertEqual(trace["pipe_to_calls"], [("cuda", "bf16"), ("cuda", "bf16"), ("cuda", "bf16")])
            # TAESDXL loaded ONCE with explicit bf16 cast
            self.assertEqual(trace["taesdxl_loads"], 1)
            self.assertEqual(trace["taesdxl_to_calls"], [("cuda", "bf16")])
            self.assertFalse(manifest["vae_manager_stats"]["weights_reloaded"])

            # PromptEmbedCache only called encode_prompt twice total: once for CFG=1.5, once for Lightning CFG=1.0!
            self.assertEqual(trace["encode_prompt_calls"], 2)
            self.assertGreater(manifest["prompt_cache_stats"]["hits"], 10)

            # channels_last applied and then cleanly reverted to contiguous_format
            self.assertIn("channels_last", trace["unet_mem_formats"])  # type: ignore[operator]
            self.assertIn("contiguous_format", trace["unet_mem_formats"])  # type: ignore[operator]

            # EulerDiscreteScheduler constructed with timestep_spacing="trailing" for Lightning
            self.assertIn(
                ("FakeEulerScheduler", {"timestep_spacing": "trailing"}),
                trace["scheduler_from_config"],  # type: ignore[operator]
            )
            # torch.compile invoked once with mode="reduce-overhead" + cudagraph_mark_step_begin called
            self.assertEqual(trace["compile_calls"], ["reduce-overhead"])
            self.assertGreaterEqual(int(trace["cudagraph_marks"]), 4)  # type: ignore[arg-type]

            # Baseline used raw prompt + full VAE; Lightning used prompt_embeds without negative_prompt_embeds
            pipe_calls: list[dict[str, object]] = trace["pipe_calls"]  # type: ignore[assignment]
            self.assertTrue(pipe_calls[0]["has_prompt"])
            self.assertFalse(pipe_calls[0]["has_prompt_embeds"])
            self.assertEqual(pipe_calls[0]["vae_kind"], "full")
            lightning_calls = [c for c in pipe_calls if c["scheduler"] == "FakeEulerScheduler"]
            self.assertGreaterEqual(len(lightning_calls), 2)
            self.assertTrue(all(c["has_prompt_embeds"] and not c["has_neg_embeds"] for c in lightning_calls))

            # 7-frame replay selected fastest CFG-enabled candidate (NOT Lightning) and verified small edits
            replay = manifest["stroke_history_replay"]
            self.assertEqual(replay["status"], "ok")
            self.assertTrue(replay["negative_prompt_effective"])
            self.assertEqual(replay["frames_executed"], 7)
            self.assertTrue(replay["small_edits_verified"])

    def test_graceful_per_condition_failure_on_lightning_and_compile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t, d, p, trace = self._build_fake_modules(
                device_name="NVIDIA A100-SXM4-40GB",
                fail_lightning_load=True,
                fail_compile=True,
            )
            code, manifest, _ = run_preview_speedup_benchmark(
                PreviewSpeedupConfig(
                    output_dir=Path(tmp) / "partial_fail",
                    run_id="partial-fail",
                    size=96,
                    preview_res=64,
                    repeats=2,
                    warmup=True,
                    include_lightning=True,
                    include_compile=True,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewSpeedupBackend(
                    torch_module=t, diffusers_module=d, pil_image_module=p
                ),
            )
            self.assertEqual(code, EXIT_OK)
            by_id = {c["condition_id"]: c for c in manifest["conditions"]}
            self.assertEqual(by_id["sdxl_lightning_4step_taesdxl_cache"]["status"], "failed")
            self.assertIn("unavailable offline", by_id["sdxl_lightning_4step_taesdxl_cache"]["error"]["message"])
            self.assertEqual(by_id["lcm_6step_taesdxl_compiled"]["status"], "failed")
            self.assertIn("inductor", by_id["lcm_6step_taesdxl_compiled"]["error"]["message"])

            # All 6 core LCM conditions STILL succeeded cleanly and replay completed!
            self.assertEqual(manifest["summary_ranking"]["succeeded_count"], 6)
            self.assertEqual(manifest["summary_ranking"]["failed_count"], 2)
            self.assertEqual(manifest["stroke_history_replay"]["status"], "ok")
            self.assertEqual(manifest["stroke_history_replay"]["frames_executed"], 7)
            self.assertGreaterEqual(int(trace["empty_cache"]), 2)  # type: ignore[arg-type]

    def test_non_a100_gpu_rejected_and_base_oom_handled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1) NVIDIA L4 rejected with EXIT_ENV_POLICY_ERROR
            t_bad, d_bad, p_bad, _ = self._build_fake_modules(device_name="NVIDIA L4")
            code_bad, manifest_bad, _ = run_preview_speedup_benchmark(
                PreviewSpeedupConfig(
                    output_dir=Path(tmp) / "l4",
                    run_id="l4",
                    size=64,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewSpeedupBackend(
                    torch_module=t_bad, diffusers_module=d_bad, pil_image_module=p_bad
                ),
            )
            self.assertEqual(code_bad, EXIT_ENV_POLICY_ERROR)
            self.assertEqual(manifest_bad["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

            # 2) Tesla T4 also rejected
            t_t4, d_t4, p_t4, _ = self._build_fake_modules(device_name="Tesla T4")
            code_t4, manifest_t4, _ = run_preview_speedup_benchmark(
                PreviewSpeedupConfig(
                    output_dir=Path(tmp) / "t4",
                    run_id="t4",
                    size=64,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewSpeedupBackend(
                    torch_module=t_t4, diffusers_module=d_t4, pil_image_module=p_t4
                ),
            )
            self.assertEqual(code_t4, EXIT_ENV_POLICY_ERROR)
            self.assertEqual(manifest_t4["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

            # 3) Cold base SDXL OOM exits EXIT_CUDA_OOM and cleans CUDA cache
            t_oom, d_oom, p_oom, tr_oom = self._build_fake_modules(
                device_name="NVIDIA H100 80GB HBM3", fail_base_oom=True
            )
            code_oom, manifest_oom, _ = run_preview_speedup_benchmark(
                PreviewSpeedupConfig(
                    output_dir=Path(tmp) / "oom",
                    run_id="oom",
                    size=64,
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersPreviewSpeedupBackend(
                    torch_module=t_oom, diffusers_module=d_oom, pil_image_module=p_oom
                ),
            )
            self.assertEqual(code_oom, EXIT_CUDA_OOM)
            self.assertEqual(manifest_oom["error"]["error_code"], "CUDA_OUT_OF_MEMORY")
            self.assertGreaterEqual(int(tr_oom["empty_cache"]), 1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
