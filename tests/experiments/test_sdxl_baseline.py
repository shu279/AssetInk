"""Unit tests for AssetInk Issue #2 SDXL img2img baseline tooling.

Runnable with Python 3.12 stdlib only:
    python3 -m unittest discover -s tests/experiments -v
"""

from __future__ import annotations

from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import zlib

from experiments.generate_test_assets import (
    DEFAULT_OUTPUT,
    generate_baseline_asset,
    render_baseline_sketch,
)
from experiments.hf_revision import is_commit_sha, resolve_hf_commit_hash
from experiments.png_utils import (
    PNG_SIGNATURE,
    PngFormatError,
    decode_png_bytes,
    encode_png_bytes,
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
    EXIT_VALIDATION_ERROR,
    DiffusersSDXLBackend,
    EnvironmentPolicyError,
    RunConfig,
    check_allowed_gpu_name,
    compute_percentile,
    main as cli_main,
    run_baseline,
)


def _make_sample_rgba(width: int, height: int) -> bytes:
    """Create a deterministic RGBA image with transparent, semi-transparent, and opaque pixels."""
    buf = bytearray(width * height * 4)
    for y in range(height):
        for x in range(width):
            idx = (y * width + x) * 4
            if x < width // 4:
                # Fully transparent
                continue
            elif x < width // 3:
                # Semi-transparent anti-aliased band
                buf[idx] = 139
                buf[idx + 1] = 90
                buf[idx + 2] = 43
                buf[idx + 3] = 128
            else:
                # Opaque color gradient
                buf[idx] = (x * 3) & 0xFF
                buf[idx + 1] = (y * 5) & 0xFF
                buf[idx + 2] = ((x + y) * 2) & 0xFF
                buf[idx + 3] = 255
    return bytes(buf)


def _build_filtered_png(width: int, height: int, rgba: bytes, filter_type: int) -> bytes:
    """Construct a valid 8-bit RGBA PNG using a specific PNG scanline filter type (0..4)."""
    bpp = 4
    stride = width * bpp
    raw = bytearray()
    for y in range(height):
        raw.append(filter_type)
        row_start = y * stride
        prev_start = (y - 1) * stride
        for i in range(stride):
            val = rgba[row_start + i]
            left = rgba[row_start + i - bpp] if i >= bpp else 0
            up = rgba[prev_start + i] if y > 0 else 0
            up_left = rgba[prev_start + i - bpp] if (y > 0 and i >= bpp) else 0
            if filter_type == 0:
                pred = 0
            elif filter_type == 1:
                pred = left
            elif filter_type == 2:
                pred = up
            elif filter_type == 3:
                pred = (left + up) >> 1
            elif filter_type == 4:
                p = left + up - up_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - up_left)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else up_left)
            else:
                raise ValueError(filter_type)
            raw.append((val - pred) & 0xFF)

    def _chunk(ctype: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(payload, zlib.crc32(ctype)) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        PNG_SIGNATURE
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw)))
        + _chunk(b"IEND", b"")
    )


class TestPngUtils(unittest.TestCase):
    def test_roundtrip_rgba_and_rgb(self) -> None:
        rgba = _make_sample_rgba(32, 24)
        encoded = encode_png_bytes(32, 24, rgba, color_type=6)
        decoded = decode_png_bytes(encoded)
        self.assertEqual((decoded.width, decoded.height), (32, 24))
        self.assertEqual(decoded.source_color_type, 6)
        self.assertEqual(decoded.pixels, rgba)

        rgb = bytes(range(256))[: 16 * 12 * 3] + bytes((i * 7) & 0xFF for i in range(16 * 12 * 3 - 256))
        encoded_rgb = encode_png_bytes(16, 12, rgb, color_type=2)
        decoded_rgb = decode_png_bytes(encoded_rgb)
        self.assertEqual((decoded_rgb.width, decoded_rgb.height), (16, 12))
        self.assertEqual(decoded_rgb.source_color_type, 2)
        self.assertEqual(decoded_rgb.pixels[0::4], rgb[0::3])
        self.assertTrue(all(a == 255 for a in decoded_rgb.pixels[3::4]))

    def test_decode_all_five_png_filters(self) -> None:
        rgba = _make_sample_rgba(20, 16)
        for ftype in range(5):
            with self.subTest(filter_type=ftype):
                raw_png = _build_filtered_png(20, 16, rgba, ftype)
                decoded = decode_png_bytes(raw_png)
                self.assertEqual(decoded.pixels, rgba)

    def test_corrupted_signature_and_crc_raise(self) -> None:
        with self.assertRaises(PngFormatError):
            decode_png_bytes(b"NOT_A_PNG_DATA_AT_ALL")

        valid = bytearray(encode_png_bytes(8, 8, _make_sample_rgba(8, 8), color_type=6))
        # Corrupt one byte inside IDAT payload so CRC fails
        valid[-20] ^= 0xFF
        with self.assertRaises(PngFormatError):
            decode_png_bytes(bytes(valid))

        # Truncate before IEND
        with self.assertRaises(PngFormatError):
            decode_png_bytes(bytes(valid[:-10]))

    def test_decode_grayscale_grayalpha_and_indexed_png(self) -> None:
        def _chunk(ctype: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(payload, zlib.crc32(ctype)) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)

        # Grayscale (color_type=0): 2x1 pixels [10, 200]
        ihdr0 = struct.pack(">IIBBBBB", 2, 1, 8, 0, 0, 0, 0)
        png0 = PNG_SIGNATURE + _chunk(b"IHDR", ihdr0) + _chunk(b"IDAT", zlib.compress(b"\x00\x0a\xc8")) + _chunk(b"IEND", b"")
        img0 = decode_png_bytes(png0)
        self.assertEqual(img0.pixels, bytes([10, 10, 10, 255, 200, 200, 200, 255]))

        # Grayscale+Alpha (color_type=4): 2x1 pixels [(50, 0), (150, 128)]
        ihdr4 = struct.pack(">IIBBBBB", 2, 1, 8, 4, 0, 0, 0)
        png4 = PNG_SIGNATURE + _chunk(b"IHDR", ihdr4) + _chunk(b"IDAT", zlib.compress(b"\x00\x32\x00\x96\x80")) + _chunk(b"IEND", b"")
        img4 = decode_png_bytes(png4)
        self.assertEqual(img4.pixels, bytes([50, 50, 50, 0, 150, 150, 150, 128]))

        # Indexed palette (color_type=3) + tRNS: 2x1 pixels [0, 1]
        ihdr3 = struct.pack(">IIBBBBB", 2, 1, 8, 3, 0, 0, 0)
        plte = bytes([10, 20, 30, 40, 50, 60])
        trns = bytes([0, 200])
        png3 = (
            PNG_SIGNATURE
            + _chunk(b"IHDR", ihdr3)
            + _chunk(b"PLTE", plte)
            + _chunk(b"tRNS", trns)
            + _chunk(b"IDAT", zlib.compress(b"\x00\x00\x01"))
            + _chunk(b"IEND", b"")
        )
        img3 = decode_png_bytes(png3)
        self.assertEqual(img3.pixels, bytes([10, 20, 30, 0, 40, 50, 60, 200]))


class TestSyntheticBaselineAsset(unittest.TestCase):
    def test_committed_baseline_asset_matches_generator_and_metadata(self) -> None:
        asset_path = Path(DEFAULT_OUTPUT)
        meta_path = asset_path.with_suffix(".json")
        self.assertTrue(asset_path.is_file(), f"Missing baseline asset: {asset_path}")
        self.assertTrue(meta_path.is_file(), f"Missing baseline asset metadata: {meta_path}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        decoded = read_png_file(asset_path)
        self.assertEqual((decoded.width, decoded.height), (1024, 1024))
        self.assertEqual(decoded.source_color_type, 6)
        self.assertEqual(meta["sha256"], sha256_file(asset_path))
        self.assertEqual(meta["alpha_mode"], "straight")
        self.assertGreater(meta["pixel_stats"]["transparent"], 0)
        self.assertGreater(meta["pixel_stats"]["semi_transparent"], 0)
        self.assertGreater(meta["pixel_stats"]["opaque"], 0)

        # Verify transparent pixels are strictly normalized to (0, 0, 0, 0)
        px = decoded.pixels
        for i in range(0, len(px), 4):
            if px[i + 3] == 0:
                self.assertEqual(px[i : i + 3], b"\x00\x00\x00")
                break

    def test_generator_is_deterministic_at_custom_size(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.png"
            p2 = Path(tmp) / "b.png"
            m1 = generate_baseline_asset(p1, size=128)
            m2 = generate_baseline_asset(p2, size=128)
            self.assertEqual(m1["sha256"], m2["sha256"])
            self.assertEqual(p1.read_bytes(), p2.read_bytes())
            decoded = read_png_file(p1)
            self.assertEqual((decoded.width, decoded.height), (128, 128))
            # Check both wood-like warm pixels and metal-like cool/neutral pixels exist
            raw = render_baseline_sketch(size=128)
            has_wood = any(
                raw[i + 3] > 200 and raw[i] > raw[i + 1] > raw[i + 2] and raw[i] > 110
                for i in range(0, len(raw), 4)
            )
            has_metal = any(
                raw[i + 3] > 200 and abs(raw[i] - raw[i + 1]) < 20 and raw[i + 2] >= raw[i] and raw[i] > 140
                for i in range(0, len(raw), 4)
            )
            self.assertTrue(has_wood, "Expected wooden handle color pixels in baseline sketch")
            self.assertTrue(has_metal, "Expected metallic ornament color pixels in baseline sketch")


class TestSdxlBaselineDryRun(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.sketch_128 = self.tmp_dir / "sketch_128.png"
        write_png_file(self.sketch_128, 128, 96, _make_sample_rgba(128, 96), color_type=6)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_strength_sweep_manifest_and_determinism(self) -> None:
        out_dir = self.tmp_dir / "runs"
        cfg1 = RunConfig(
            input_path=self.sketch_128,
            output_dir=out_dir,
            run_id="run-a",
            strengths=(0.35, 0.55, 0.75),
            seed=42,
            repeats=3,
            backend="dry-run",
        )
        code1, manifest1, mpath1 = run_baseline(cfg1)
        self.assertEqual(code1, EXIT_OK)
        self.assertIsNotNone(mpath1)
        assert mpath1 is not None
        self.assertTrue(mpath1.is_file())
        self.assertTrue((mpath1.parent / "summary.md").is_file())

        # Check dry-run isolation flags
        self.assertEqual(manifest1["status"], "ok")
        self.assertEqual(manifest1["execution_mode"], "dry_run")
        self.assertFalse(manifest1["real_gpu_verified"])
        self.assertIn("NOT real SDXL", manifest1["disclaimer"])

        # Check cold load, warmup first inference, and warm results are separated
        self.assertIsNotNone(manifest1["cold_model_load"])
        self.assertIsNotNone(manifest1["first_inference"])
        self.assertEqual(len(manifest1["results"]), 3)

        hashes: list[str] = []
        for expected_s, res in zip((0.35, 0.55, 0.75), manifest1["results"]):
            self.assertAlmostEqual(res["strength"], expected_s)
            self.assertEqual(res["effective_steps"], int(30 * expected_s))
            self.assertEqual(res["output_resolution"], {"width": 128, "height": 96})
            self.assertEqual(res["stats"]["count"], 3)
            self.assertEqual(len(res["stats"]["individual_gpu_ms"]), 3)
            self.assertGreaterEqual(res["stats"]["p95_gpu_ms"], res["stats"]["median_gpu_ms"])
            out_png = Path(res["output_path"])
            self.assertTrue(out_png.is_file())
            decoded = read_png_file(out_png)
            self.assertEqual((decoded.width, decoded.height), (128, 96))
            hashes.append(res["output_sha256"])

        # Distinct strengths produce distinct output images
        self.assertEqual(len(set(hashes)), 3)

        # Identical second run produces bit-for-bit identical output PNG hashes
        cfg2 = RunConfig(
            input_path=self.sketch_128,
            output_dir=out_dir,
            run_id="run-b",
            strengths=(0.35, 0.55, 0.75),
            seed=42,
            repeats=1,
            backend="dry-run",
        )
        code2, manifest2, _ = run_baseline(cfg2)
        self.assertEqual(code2, EXIT_OK)
        hashes2 = [r["output_sha256"] for r in manifest2["results"]]
        self.assertEqual(hashes, hashes2)

    def test_non_multiple_of_8_pad_and_crop_preserves_exact_dimensions(self) -> None:
        odd_path = self.tmp_dir / "odd_130x110.png"
        write_png_file(odd_path, 130, 110, _make_sample_rgba(130, 110), color_type=6)

        cfg = RunConfig(
            input_path=odd_path,
            output_dir=self.tmp_dir / "odd_out",
            run_id="pad-crop",
            strengths=(0.55,),
            backend="dry-run",
        )
        code, manifest, _ = run_baseline(cfg)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(manifest["input"]["width"], 130)
        self.assertEqual(manifest["input"]["height"], 110)
        self.assertEqual(manifest["input"]["inference_resolution"], {"width": 136, "height": 112})
        self.assertEqual(manifest["input"]["padding_applied"], {"right": 6, "bottom": 2})

        out_png = Path(manifest["results"][0]["output_path"])
        decoded = read_png_file(out_png)
        self.assertEqual((decoded.width, decoded.height), (130, 110))

        # With --strict-multiple-of-8 enabled, reject with EXIT_DIMENSION_ERROR
        strict_cfg = RunConfig(
            input_path=odd_path,
            output_dir=self.tmp_dir / "odd_strict",
            run_id="strict-fail",
            strengths=(0.55,),
            backend="dry-run",
            strict_multiple_of_8=True,
        )
        code_strict, manifest_strict, _ = run_baseline(strict_cfg)
        self.assertEqual(code_strict, EXIT_DIMENSION_ERROR)
        self.assertEqual(manifest_strict["status"], "failed")
        self.assertEqual(manifest_strict["error"]["error_code"], "INVALID_DIMENSIONS")

    def test_alpha_preserve_mode_retains_exact_straight_alpha(self) -> None:
        cfg = RunConfig(
            input_path=self.sketch_128,
            output_dir=self.tmp_dir / "alpha_out",
            run_id="alpha-keep",
            strengths=(0.55,),
            alpha_mode="preserve",
            backend="dry-run",
        )
        code, manifest, _ = run_baseline(cfg)
        self.assertEqual(code, EXIT_OK)
        orig = read_png_file(self.sketch_128)
        out = read_png_file(Path(manifest["results"][0]["output_path"]))
        self.assertEqual((out.width, out.height), (orig.width, orig.height))
        self.assertEqual(out.source_color_type, 6)
        # Alpha channel matches bit-for-bit
        self.assertEqual(out.pixels[3::4], orig.pixels[3::4])
        # Transparent pixels normalized to (0, 0, 0, 0)
        for i in range(0, len(out.pixels), 4):
            if out.pixels[i + 3] == 0:
                self.assertEqual(out.pixels[i : i + 3], b"\x00\x00\x00")
                break

    def test_cfg_disabled_warning_recorded(self) -> None:
        cfg = RunConfig(
            input_path=self.sketch_128,
            output_dir=self.tmp_dir / "cfg_warn",
            run_id="warn",
            strengths=(0.55,),
            guidance_scale=1.0,
            negative_prompt="blurry, text",
            backend="dry-run",
        )
        code, manifest, _ = run_baseline(cfg)
        self.assertEqual(code, EXIT_OK)
        self.assertTrue(any("negative_prompt" in w for w in manifest["warnings"]))

    def test_error_diagnostics_missing_and_corrupt_image(self) -> None:
        missing_cfg = RunConfig(
            input_path=self.tmp_dir / "does_not_exist.png",
            output_dir=self.tmp_dir / "err_missing",
            run_id="missing",
            backend="dry-run",
        )
        code, manifest, mpath = run_baseline(missing_cfg)
        self.assertEqual(code, EXIT_INVALID_IMAGE)
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["error"]["error_code"], "INVALID_IMAGE")
        self.assertEqual(manifest["overall"]["failed_count"], 1)
        assert mpath is not None and mpath.is_file()

        corrupt_path = self.tmp_dir / "corrupt.png"
        corrupt_path.write_bytes(PNG_SIGNATURE + b"broken-chunks")
        corrupt_cfg = RunConfig(
            input_path=corrupt_path,
            output_dir=self.tmp_dir / "err_corrupt",
            run_id="corrupt",
            backend="dry-run",
        )
        code2, manifest2, _ = run_baseline(corrupt_cfg)
        self.assertEqual(code2, EXIT_INVALID_IMAGE)
        self.assertEqual(manifest2["error"]["stage"], "load_input_image")

    def test_error_diagnostics_invalid_dimensions_and_validation(self) -> None:
        tiny_path = self.tmp_dir / "tiny_16x16.png"
        write_png_file(tiny_path, 16, 16, _make_sample_rgba(16, 16), color_type=6)
        code, manifest, _ = run_baseline(
            RunConfig(
                input_path=tiny_path,
                output_dir=self.tmp_dir / "err_tiny",
                run_id="tiny",
                backend="dry-run",
            )
        )
        self.assertEqual(code, EXIT_DIMENSION_ERROR)
        self.assertEqual(manifest["error"]["error_code"], "INVALID_DIMENSIONS")

        # Effective steps == 0 should fail cleanly with EXIT_VALIDATION_ERROR
        code2, manifest2, _ = run_baseline(
            RunConfig(
                input_path=self.sketch_128,
                output_dir=self.tmp_dir / "err_steps",
                run_id="zero-steps",
                num_inference_steps=2,
                strengths=(0.35,),
                backend="dry-run",
            )
        )
        self.assertEqual(code2, EXIT_VALIDATION_ERROR)
        self.assertIn("Effective denoising steps", manifest2["error"]["message"])

        # Duplicate strength rejected
        code3, manifest3, _ = run_baseline(
            RunConfig(
                input_path=self.sketch_128,
                output_dir=self.tmp_dir / "err_dup",
                run_id="dup",
                strengths=(0.55, 0.55),
                backend="dry-run",
            )
        )
        self.assertEqual(code3, EXIT_VALIDATION_ERROR)
        self.assertIn("Duplicate strength", manifest3["error"]["message"])

    def test_simulated_oom_and_mid_sweep_oom_cli_exit_code(self) -> None:
        stderr_buf = io.StringIO()
        old_stderr = sys.stderr
        try:
            sys.stderr = stderr_buf
            exit_code = cli_main(
                [
                    "--dry-run",
                    "--simulate-oom",
                    "--input",
                    str(self.sketch_128),
                    "--output-dir",
                    str(self.tmp_dir / "oom_cli"),
                    "--run-id",
                    "oom-1",
                ]
            )
        finally:
            sys.stderr = old_stderr

        self.assertEqual(exit_code, EXIT_CUDA_OOM)
        err_payload = json.loads(stderr_buf.getvalue())
        self.assertEqual(err_payload["status"], "failed")
        self.assertEqual(err_payload["error"]["error_code"], "CUDA_OUT_OF_MEMORY")
        manifest = json.loads(Path(err_payload["manifest_path"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["overall"]["oom_count"], 1)

        # Mid-sweep OOM completes 0.35 then fails at 0.55
        code2, manifest2, _ = run_baseline(
            RunConfig(
                input_path=self.sketch_128,
                output_dir=self.tmp_dir / "oom_mid",
                run_id="oom-mid",
                strengths=(0.35, 0.55, 0.75),
                backend="dry-run",
                simulate_oom_at_strength=0.55,
            )
        )
        self.assertEqual(code2, EXIT_CUDA_OOM)
        self.assertEqual(manifest2["overall"]["completed_strengths"], 1)
        self.assertEqual(manifest2["overall"]["oom_count"], 1)
        self.assertIn("0.55", manifest2["error"]["stage"])

    def test_cli_subprocess_on_committed_1024_baseline_and_cpu_gpu_rejection(self) -> None:
        # 1) Full 1024x1024 dry-run via CLI subprocess
        out_dir = self.tmp_dir / "cli_1024"
        proc = subprocess.run(
            [
                sys.executable,
                "experiments/sdxl_baseline.py",
                "--dry-run",
                "--input",
                str(DEFAULT_OUTPUT),
                "--output-dir",
                str(out_dir),
                "--run-id",
                "subproc-1024",
                "--strengths",
                "0.35,0.55,0.75",
                "--seed",
                "42",
                "--json-summary",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, EXIT_OK, msg=proc.stderr)
        manifest = json.loads(proc.stdout)
        self.assertEqual(manifest["input"]["width"], 1024)
        self.assertEqual(manifest["input"]["height"], 1024)
        self.assertEqual(len(manifest["results"]), 3)
        for item in manifest["results"]:
            self.assertEqual(item["output_resolution"], {"width": 1024, "height": 1024})

        # 2) Non-dry-run on this CPU-only VM fails cleanly with EXIT_ENV_POLICY_ERROR (never silently succeeds)
        proc_gpu = subprocess.run(
            [
                sys.executable,
                "experiments/sdxl_baseline.py",
                "--backend",
                "diffusers",
                "--device",
                "cuda",
                "--input",
                str(DEFAULT_OUTPUT),
                "--output-dir",
                str(self.tmp_dir / "cli_nogpu"),
                "--run-id",
                "nogpu",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_gpu.returncode, EXIT_ENV_POLICY_ERROR)
        err = json.loads(proc_gpu.stderr)
        self.assertEqual(err["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")


class TestGpuPolicyAndMockedCudaDiffusersBackend(unittest.TestCase):
    def test_gpu_policy_allows_only_a100_and_h100(self) -> None:
        self.assertEqual(check_allowed_gpu_name("NVIDIA A100-SXM4-40GB"), "A100")
        self.assertEqual(check_allowed_gpu_name("NVIDIA H100 80GB HBM3"), "H100")
        for disallowed in ("Tesla T4", "NVIDIA L4", "NVIDIA V100-SXM2-16GB", "NVIDIA GeForce RTX 4090"):
            with self.subTest(gpu=disallowed):
                with self.assertRaises(EnvironmentPolicyError) as ctx:
                    check_allowed_gpu_name(disallowed)
                self.assertEqual(ctx.exception.exit_code, EXIT_ENV_POLICY_ERROR)

    def test_percentile_helper(self) -> None:
        self.assertEqual(compute_percentile([10.0], 95.0), 10.0)
        self.assertAlmostEqual(compute_percentile([10.0, 20.0, 30.0], 50.0), 20.0)
        self.assertAlmostEqual(compute_percentile([10.0, 20.0, 30.0], 95.0), 29.0)

    def _build_fake_cuda_modules(
        self,
        *,
        device_name: str = "NVIDIA A100-SXM4-40GB",
        raise_oom_on_call: int | None = None,
    ) -> tuple[types.SimpleNamespace, types.SimpleNamespace, types.SimpleNamespace, dict[str, int]]:
        counters = {"sync": 0, "reset_peak": 0, "empty_cache": 0, "pipe_calls": 0}

        class FakeOomError(RuntimeError):
            pass

        class FakeEvent:
            def __init__(self, enable_timing: bool = False) -> None:
                self.enable_timing = enable_timing
                self.recorded = False

            def record(self) -> None:
                self.recorded = True

            def elapsed_time(self, other: "FakeEvent") -> float:
                assert self.recorded and other.recorded
                return 123.45

        class FakeGenerator:
            def __init__(self, device: str = "cuda") -> None:
                self.device = device
                self.seed: int | None = None

            def manual_seed(self, seed: int) -> "FakeGenerator":
                self.seed = seed
                return self

        class FakePilImage:
            def __init__(self, size: tuple[int, int], raw: bytes) -> None:
                self.size = size
                self._raw = raw

            def convert(self, mode: str) -> "FakePilImage":
                assert mode == "RGB"
                return self

            def tobytes(self) -> bytes:
                return self._raw

        class FakePilModule:
            @staticmethod
            def frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakePilImage:
                assert mode == "RGB"
                return FakePilImage(size, data)

        class FakeScheduler:
            config = {"num_train_timesteps": 1000}

            @classmethod
            def from_config(cls, cfg: dict[str, object], **kwargs: object) -> "FakeScheduler":
                return cls()

        class FakePipeline:
            _commit_hash = "deadbeef12345678"

            def __init__(self) -> None:
                self.scheduler = FakeScheduler()

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: object) -> "FakePipeline":
                return cls()

            def to(self, device: str | None = None, dtype: Any = None) -> "FakePipeline":
                self.last_to = (device, dtype)
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                return None

            def __call__(self, **kwargs: object) -> types.SimpleNamespace:
                counters["pipe_calls"] += 1
                if raise_oom_on_call is not None and counters["pipe_calls"] == raise_oom_on_call:
                    raise FakeOomError("CUDA out of memory. Tried to allocate 2.00 GiB")
                img: FakePilImage = kwargs["image"]  # type: ignore[assignment]
                return types.SimpleNamespace(images=[img])

        cuda_ns = types.SimpleNamespace(
            OutOfMemoryError=FakeOomError,
            Event=FakeEvent,
            is_available=lambda: True,
            get_device_name=lambda idx: device_name,
            get_device_properties=lambda idx: types.SimpleNamespace(total_memory=40 * 1024**3),
            synchronize=lambda idx=0: counters.__setitem__("sync", counters["sync"] + 1),
            reset_peak_memory_stats=lambda idx=0: counters.__setitem__(
                "reset_peak", counters["reset_peak"] + 1
            ),
            empty_cache=lambda: counters.__setitem__("empty_cache", counters["empty_cache"] + 1),
            memory_allocated=lambda idx=0: 14 * 1024**3,
            memory_reserved=lambda idx=0: 16 * 1024**3,
            max_memory_allocated=lambda idx=0: 18 * 1024**3,
            max_memory_reserved=lambda idx=0: 20 * 1024**3,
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
            AutoencoderKL=FakePipeline,
            EulerDiscreteScheduler=FakeScheduler,
            EulerAncestralDiscreteScheduler=FakeScheduler,
            DPMSolverMultistepScheduler=FakeScheduler,
            DDIMScheduler=FakeScheduler,
            LCMScheduler=FakeScheduler,
        )
        return torch_ns, diffusers_ns, FakePilModule, counters  # type: ignore[return-value]

    def test_diffusers_backend_cuda_event_timing_memory_and_oom(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sketch = Path(tmp) / "s.png"
            write_png_file(sketch, 64, 64, _make_sample_rgba(64, 64), color_type=6)

            # 1) Allowed A100 succeeds with CUDA Event timing + peak VRAM tracking
            torch_ns, diffusers_ns, pil_mod, counters = self._build_fake_cuda_modules(
                device_name="NVIDIA A100-SXM4-40GB"
            )
            backend = DiffusersSDXLBackend(
                torch_module=torch_ns, diffusers_module=diffusers_ns, pil_image_module=pil_mod
            )
            code, manifest, _ = run_baseline(
                RunConfig(
                    input_path=sketch,
                    output_dir=Path(tmp) / "out_ok",
                    run_id="a100-mock",
                    strengths=(0.35, 0.75),
                    backend="diffusers",
                    device="cuda",
                ),
                backend=backend,
            )
            self.assertEqual(code, EXIT_OK)
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["gpu"]["gpu_policy_matched"], "A100")
            self.assertEqual(manifest["model"]["resolved_revision"], "deadbeef12345678")
            self.assertTrue(manifest["model"]["tf32_enabled"])
            self.assertEqual(manifest["first_inference"]["timing_method"], "cuda_event")
            self.assertAlmostEqual(manifest["first_inference"]["gpu_inference_ms"], 123.45)
            self.assertEqual(manifest["overall"]["overall_peak_gpu_memory_bytes"], 18 * 1024**3)
            self.assertGreaterEqual(counters["sync"], 5)
            self.assertGreaterEqual(counters["reset_peak"], 4)

            # 2) Disallowed GPU (L4) is rejected with EXIT_ENV_POLICY_ERROR
            t_bad, d_bad, p_bad, _ = self._build_fake_cuda_modules(device_name="NVIDIA L4")
            code_bad, manifest_bad, _ = run_baseline(
                RunConfig(
                    input_path=sketch,
                    output_dir=Path(tmp) / "out_bad_gpu",
                    run_id="l4-reject",
                    strengths=(0.55,),
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersSDXLBackend(
                    torch_module=t_bad, diffusers_module=d_bad, pil_image_module=p_bad
                ),
            )
            self.assertEqual(code_bad, EXIT_ENV_POLICY_ERROR)
            self.assertEqual(manifest_bad["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

            # 3) Real torch.cuda.OutOfMemoryError triggers empty_cache and exits EXIT_CUDA_OOM
            t_oom, d_oom, p_oom, c_oom = self._build_fake_cuda_modules(
                device_name="NVIDIA H100 80GB HBM3", raise_oom_on_call=2
            )
            code_oom, manifest_oom, _ = run_baseline(
                RunConfig(
                    input_path=sketch,
                    output_dir=Path(tmp) / "out_oom",
                    run_id="h100-oom",
                    strengths=(0.35, 0.75),
                    backend="diffusers",
                    device="cuda",
                ),
                backend=DiffusersSDXLBackend(
                    torch_module=t_oom, diffusers_module=d_oom, pil_image_module=p_oom
                ),
            )
            self.assertEqual(code_oom, EXIT_CUDA_OOM)
            self.assertEqual(manifest_oom["error"]["error_code"], "CUDA_OUT_OF_MEMORY")
            self.assertEqual(manifest_oom["overall"]["oom_count"], 1)
            self.assertEqual(c_oom["empty_cache"], 1)


class TestPlanGpuVmIntegration(unittest.TestCase):
    def test_plan_gpu_vm_script_supports_a100_and_h100(self) -> None:
        script = Path(".agents/skills/manage-gpu-resources/scripts/plan_gpu_vm.py")
        self.assertTrue(script.is_file())

        a100 = subprocess.run(
            [
                sys.executable,
                str(script),
                "--project",
                "gcp-samples-ic0",
                "--zone",
                "asia-northeast1-c",
                "--name",
                "assetink-gpu-test-a100",
                "--gpu",
                "a100",
                "--provisioning",
                "standard",
                "--minutes",
                "90",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--machine-type=a2-highgpu-1g", a100.stdout)
        self.assertIn("--labels=app=assetink,role=diffusion,temporary=true", a100.stdout)

        h100 = subprocess.run(
            [
                sys.executable,
                str(script),
                "--project",
                "gcp-samples-ic0",
                "--zone",
                "asia-northeast1-c",
                "--name",
                "assetink-gpu-test-h100",
                "--gpu",
                "h100",
                "--provisioning",
                "flex-start",
                "--minutes",
                "90",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("--machine-type=a3-highgpu-1g", h100.stdout)
        self.assertIn("nic-type=GVNIC", h100.stdout)
        self.assertIn("--provisioning-model=FLEX_START", h100.stdout)


class TestHfRevisionResolution(unittest.TestCase):
    SAMPLE_SHA = "462165984030d82259a11f4367a4eed129e94a7b"
    ALT_SHA = "a" * 40

    def test_pipe_commit_hash_and_component_snapshot_path(self) -> None:
        self.assertTrue(is_commit_sha(self.SAMPLE_SHA))
        self.assertFalse(is_commit_sha("main"))

        pipe_direct = types.SimpleNamespace(_commit_hash=self.SAMPLE_SHA)
        self.assertEqual(
            resolve_hf_commit_hash("stabilityai/stable-diffusion-xl-base-1.0", pipe=pipe_direct),
            self.SAMPLE_SHA,
        )

        # Component _name_or_path pointing into HF snapshot cache resolves SHA even when pipe._commit_hash is None
        pipe_comp = types.SimpleNamespace(
            _commit_hash=None,
            unet=types.SimpleNamespace(
                config={
                    "_name_or_path": (
                        f"/home/user/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0"
                        f"/snapshots/{self.SAMPLE_SHA}/unet"
                    )
                }
            ),
        )
        self.assertEqual(
            resolve_hf_commit_hash("stabilityai/stable-diffusion-xl-base-1.0", pipe=pipe_comp),
            self.SAMPLE_SHA,
        )

    def test_offline_local_hf_cache_refs_and_snapshot_fallback(self) -> None:
        repo_id = "stabilityai/stable-diffusion-xl-base-1.0"
        with tempfile.TemporaryDirectory() as tmp:
            hub_dir = Path(tmp) / "hub"
            model_dir = hub_dir / "models--stabilityai--stable-diffusion-xl-base-1.0"
            refs_dir = model_dir / "refs"
            snaps_dir = model_dir / "snapshots"
            refs_dir.mkdir(parents=True)
            (snaps_dir / self.SAMPLE_SHA).mkdir(parents=True)
            (snaps_dir / self.SAMPLE_SHA / "model_index.json").write_text("{}", encoding="utf-8")
            (refs_dir / "main").write_text(self.SAMPLE_SHA + "\n", encoding="utf-8")

            # 1) refs/main resolves both None and "main" via HF_HUB_CACHE env var
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_dir)}, clear=False):
                self.assertEqual(resolve_hf_commit_hash(repo_id), self.SAMPLE_SHA)
                self.assertEqual(resolve_hf_commit_hash(repo_id, requested_revision="main"), self.SAMPLE_SHA)
                # Unknown non-main branch falls back to requested_revision rather than main's SHA
                self.assertEqual(resolve_hf_commit_hash(repo_id, requested_revision="custom-tag"), "custom-tag")

            # 2) Explicit branch ref (refs/fp16) resolves its exact SHA
            (refs_dir / "fp16").write_text(self.ALT_SHA + "\n", encoding="utf-8")
            self.assertEqual(
                resolve_hf_commit_hash(repo_id, requested_revision="fp16", cache_dir=hub_dir),
                self.ALT_SHA,
            )

            # 3) Missing refs/main falls back cleanly to snapshots/<sha> folder name
            (refs_dir / "main").unlink()
            self.assertEqual(resolve_hf_commit_hash(repo_id, cache_dir=hub_dir), self.SAMPLE_SHA)

            # 4) Explicit 40-char requested_revision returned directly even without cache
            empty_cache = Path(tmp) / "empty_hub"
            empty_cache.mkdir()
            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(empty_cache), "HF_HOME": str(empty_cache)}, clear=False):
                self.assertEqual(
                    resolve_hf_commit_hash(repo_id, requested_revision=self.ALT_SHA, cache_dir=empty_cache),
                    self.ALT_SHA,
                )
                self.assertIsNone(
                    resolve_hf_commit_hash("nonexistent-org/nonexistent-model-xyz", cache_dir=empty_cache)
                )

    def test_huggingface_hub_try_to_load_from_cache_and_local_git_dir(self) -> None:
        repo_id = "stabilityai/stable-diffusion-xl-base-1.0"
        fake_path = f"/cache/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/{self.SAMPLE_SHA}/model_index.json"
        fake_hf = types.SimpleNamespace(
            try_to_load_from_cache=mock.Mock(return_value=fake_path)
        )
        with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
            self.assertEqual(resolve_hf_commit_hash(repo_id), self.SAMPLE_SHA)
            self.assertTrue(fake_hf.try_to_load_from_cache.called)

        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "local_sdxl"
            git_refs = repo_dir / ".git" / "refs" / "heads"
            git_refs.mkdir(parents=True)
            (repo_dir / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (git_refs / "main").write_text(self.ALT_SHA + "\n", encoding="utf-8")
            self.assertEqual(resolve_hf_commit_hash(str(repo_dir)), self.ALT_SHA)

    def test_sdxl_baseline_records_cache_commit_sha_when_pipe_lacks_commit_hash(self) -> None:
        helper = TestGpuPolicyAndMockedCudaDiffusersBackend()
        torch_ns, diffusers_ns, pil_mod, _ = helper._build_fake_cuda_modules(
            device_name="NVIDIA A100-SXM4-40GB"
        )
        # Simulate modern Diffusers pipeline where pipe._commit_hash is absent / None
        diffusers_ns.StableDiffusionXLImg2ImgPipeline._commit_hash = None

        with tempfile.TemporaryDirectory() as tmp:
            sketch = Path(tmp) / "s.png"
            write_png_file(sketch, 64, 64, _make_sample_rgba(64, 64), color_type=6)
            hub_dir = Path(tmp) / "hf_hub"
            refs_dir = hub_dir / "models--stabilityai--stable-diffusion-xl-base-1.0" / "refs"
            refs_dir.mkdir(parents=True)
            (refs_dir / "main").write_text(self.SAMPLE_SHA + "\n", encoding="utf-8")

            with mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_dir)}, clear=False):
                code, manifest, _ = run_baseline(
                    RunConfig(
                        input_path=sketch,
                        output_dir=Path(tmp) / "out_rev",
                        run_id="a100-cache-rev",
                        strengths=(0.55,),
                        backend="diffusers",
                        device="cuda",
                        local_files_only=True,
                    ),
                    backend=DiffusersSDXLBackend(
                        torch_module=torch_ns, diffusers_module=diffusers_ns, pil_image_module=pil_mod
                    ),
                )
            self.assertEqual(code, EXIT_OK)
            self.assertEqual(manifest["model"]["resolved_revision"], self.SAMPLE_SHA)


if __name__ == "__main__":
    unittest.main()
