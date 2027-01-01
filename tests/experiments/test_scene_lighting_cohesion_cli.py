"""Unit, CPU `--dry-run`, and mocked-Diffusers CUDA tests for Issue #156 comparison CLI.

Covers `experiments/compare_scene_lighting_cohesion.py`:
  1. `--help` contract (exit 0, clean usage, empty stderr).
  2. CPU `--dry-run` end-to-end execution strictly inside `TemporaryDirectory()`:
     - Zero writes under `experiments/runs/`.
     - Honest non-GPU provenance: `real_gpu_verified=False`, `device="cpu"`,
       `model_revision=None`, `auxiliary_model_revisions=None`, no fabricated VRAM.
     - Valid PNG headers, CRCs, zlib IDAT payloads, and SHA-256 integrity for EVERY
       file recorded in `manifest["artifacts"]`.
     - All 4 Issue #156 scenarios verified:
       (a) `warm_left_no_ref` (shared left-warm lighting + wood-vs-glass differentiation)
       (b) `cool_right_no_ref` (directional brightness & warmth reversal, base hue & placement preserved)
       (c) `single_bottle_frosted` + `single_bottle_frosted_lasso` (frosted diffusion on Bottle #2 only,
           Bottle #1 untouched clear glass, strictly `0 px` outside lasso!)
       (d) `global_ref_replace_and_clear` (Ref A != Ref B, strictly `0 px` residual leak after clear,
           strictly `0 px` transparent background leak!)
     - Deterministic byte-identical PNG output across repeated runs.
     - Zero secret/credential leakage under injected sentinel env vars.
     - Honest non-zero failure when `--backend diffusers --device cuda` runs on a CPU host.
  3. Mocked-Diffusers CUDA A100 execution verifying:
     - `real_gpu_verified=True`, `device="cuda"`, `gpu_policy_matched="A100"`
     - Offline Hugging Face commit SHA resolution for BOTH base `model_revision` AND
       `auxiliary_model_revisions["ip_adapter"]["revision"]` via `resolve_hf_commit_hash`
     - Strict `try/finally` IP-Adapter isolation across Ref A -> Ref B -> cleared
     - Every prompt passed to Diffusers fits within CLIP's 77-token budget
     - Disallowed GPU rejection (`EnvironmentPolicyError`)
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Sequence
import zlib

from experiments.compare_scene_lighting_cohesion import (
    BOTTLE_ROUND_ID,
    BOTTLE_TALL_ID,
    WOOD_SHELF_ID,
    DiffusersSceneCohesionBackend,
    run_scene_lighting_cohesion_comparison,
)
from experiments.sdxl_baseline import EnvironmentPolicyError
from server.inference.scene_cohesion import CLIP_MAX_TOKENS, estimate_clip_token_count

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "compare_scene_lighting_cohesion.py"
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

SECRET_ENV_SENTINELS: dict[str, str] = {
    "HF_TOKEN": "hf_SentinelTokenDoNotLeak156Scene",
    "HUGGING_FACE_HUB_TOKEN": "hf_HubSentinelDoNotLeak156Scene",
    "GITHUB_TOKEN": "ghp_SentinelGitHubTokenDoNotLeak156",
    "OPENAI_API_KEY": "sk-SentinelOpenAiKeyDoNotLeak156156",
}


def _snapshot_experiments_runs() -> frozenset[str]:
    if not EXPERIMENTS_RUNS_DIR.exists():
        return frozenset()
    return frozenset(
        str(p.relative_to(EXPERIMENTS_RUNS_DIR))
        for p in EXPERIMENTS_RUNS_DIR.rglob("*")
    )


def _has_cuda() -> bool:
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _run_cli(args: Sequence[str], *, timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(SECRET_ENV_SENTINELS)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return subprocess.run(
        [sys.executable, "-B", str(CLI_SCRIPT), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_png_strict(path: Path) -> tuple[int, int, int]:
    """Validate PNG signature, IHDR, CRC-32, decompressed IDAT scanlines, and IEND."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature in {path}")
    pos = 8
    ihdr = None
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on {ctype!r} in {path}")
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos = pos + 12 + length
            break
        pos = pos + 12 + length
    if ihdr is None or not saw_iend or pos != len(data) or not idat_parts:
        raise AssertionError(f"Incomplete PNG structure in {path}")
    width, height, bit_depth, color_type, comp, filt, interlace = ihdr
    if bit_depth != 8 or color_type not in (2, 6) or (comp, filt, interlace) != (0, 0, 0):
        raise AssertionError(f"Unexpected PNG IHDR {ihdr} in {path}")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) != height * (1 + width * channels):
        raise AssertionError(f"IDAT size mismatch in {path}")
    return width, height, color_type


class TestSceneLightingCohesionCliDryRun(unittest.TestCase):
    """End-to-end CPU `--dry-run` contract & scenario verification for Issue #156 CLI."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i156_cli_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            [
                "--dry-run",
                "--size",
                "96",
                "--seed",
                "42",
                "--steps",
                "6",
                "--output-dir",
                str(cls.out_dir),
            ]
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"CLI --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_help_exits_zero_with_clean_usage(self) -> None:
        proc = _run_cli(["--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("usage:", proc.stdout.lower())
        self.assertIn("--dry-run", proc.stdout)
        self.assertIn("--output-dir", proc.stdout)
        self.assertIn("--backend", proc.stdout)
        self.assertEqual(proc.stderr.strip(), "")

    def test_dry_run_honesty_provenance_and_no_repo_writes(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)

        stdout_payload = json.loads(self.proc.stdout)
        self.assertEqual(stdout_payload["status"], "ok")
        self.assertIs(stdout_payload["real_gpu_verified"], False)
        self.assertIsNone(stdout_payload["model_revision"])
        self.assertIsNone(stdout_payload["auxiliary_model_revisions"])

        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertIsNone(m["auxiliary_model_revisions"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertIn("cpu", m["gpu_device_name"].lower())
        self.assertRegex(m["git_sha"], GIT_SHA_RE)
        self.assertEqual(m["canvas_size"], {"width": 96, "height": 96})
        self.assertEqual(m["seed"], 42)
        self.assertIn("real_gpu_verified=False", self.summary_text)

    def test_all_artifacts_exist_valid_png_and_match_sha256(self) -> None:
        artifacts = self.manifest["artifacts"]
        expected_keys = {
            "input_fixture_png",
            "reference_a_png",
            "reference_b_png",
            "warm_left_no_ref_png",
            "cool_right_no_ref_png",
            "single_bottle_frosted_png",
            "single_bottle_frosted_lasso_png",
            "global_ref_a_png",
            "global_ref_b_png",
            "global_ref_cleared_png",
            "contact_sheet_png",
        }
        self.assertTrue(expected_keys.issubset(set(artifacts.keys())))

        for key, entry in artifacts.items():
            with self.subTest(artifact=key):
                path = self.out_dir / entry["path"]
                self.assertTrue(path.is_file(), f"Missing PNG artifact {path}")
                w, h, color_type = _validate_png_strict(path)
                self.assertEqual((w, h), (entry["width"], entry["height"]))
                self.assertEqual(color_type, 6)
                self.assertEqual(_sha256_file(path), entry["sha256"])

    def test_scenario_a_and_b_warm_left_to_cool_right_reversal_and_base_hue(self) -> None:
        inv = self.manifest["invariants"]
        self.assertTrue(inv["all_prompts_within_clip_77_tokens"])
        self.assertEqual(inv["max_transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv["max_alpha_mismatched_pixels"], 0)
        self.assertTrue(inv["all_objects_direction_reversed_warm_to_cool"])
        self.assertTrue(inv["all_objects_temperature_shifted_cooler"])
        self.assertTrue(inv["all_objects_base_hue_preserved"])
        self.assertEqual(inv["max_centroid_drift_px"], 0.0)
        self.assertTrue(inv["both_glass_more_specular_than_wood"])

        shift = self.manifest["comparisons"]["warm_left_vs_cool_right"]
        for oid in (BOTTLE_ROUND_ID, BOTTLE_TALL_ID, WOOD_SHELF_ID):
            rec = shift[oid]
            self.assertGreater(rec["warm_left_minus_right_luma"], 0.0)
            self.assertLess(rec["cool_left_minus_right_luma"], 0.0)
            self.assertGreater(rec["warmth_shift_delta"], 0.0)

    def test_scenario_c_frosted_override_isolation_and_lasso_zero_outside_change(self) -> None:
        frost = self.manifest["comparisons"]["single_bottle_frosted_and_lasso"]
        self.assertGreater(frost["bottle_tall_frosted_vs_clear_l1"], 0.0)
        self.assertGreater(frost["bottle_tall_changed_pixels"], 0)
        # Sibling clear bottle & wooden shelf stay completely unchanged
        self.assertEqual(frost["bottle_round_changed_pixels"], 0)
        self.assertEqual(frost["wood_shelf_changed_pixels"], 0)
        self.assertTrue(frost["frosted_more_diffused_than_clear"])
        self.assertTrue(frost["shared_lighting_preserved"])
        # Lasso finish variant guarantees strictly 0 px outside lasso
        self.assertEqual(frost["lasso_finish_outside_changed_pixels"], 0)
        self.assertGreater(frost["lasso_finish_inside_bottle_tall_changed_pixels"], 0)

    def test_scenario_d_global_ref_replace_and_clear_zero_leak(self) -> None:
        ref_cmp = self.manifest["comparisons"]["global_ref_replace_and_clear"]
        self.assertGreater(ref_cmp["ref_a_vs_no_ref_l1"], 0.0)
        self.assertGreater(ref_cmp["ref_b_vs_no_ref_l1"], 0.0)
        self.assertGreater(ref_cmp["ref_a_vs_ref_b_l1"], 0.0)
        self.assertEqual(ref_cmp["cleared_vs_no_ref_l1"], 0.0)
        self.assertEqual(ref_cmp["cleared_vs_no_ref_changed_pixels"], 0)
        self.assertTrue(ref_cmp["zero_residual_leak_after_clear"])
        self.assertEqual(ref_cmp["ref_a_transparent_bg_changed_pixels"], 0)
        self.assertEqual(ref_cmp["ref_b_transparent_bg_changed_pixels"], 0)
        self.assertEqual(ref_cmp["cleared_transparent_bg_changed_pixels"], 0)
        self.assertTrue(ref_cmp["ip_adapter_cleanup_verified"])

    def test_zero_secrets_leaked(self) -> None:
        sources = [
            self.proc.stdout,
            self.proc.stderr,
            (self.out_dir / "manifest.json").read_text(encoding="utf-8"),
            self.summary_text,
        ]
        for text in sources:
            for env_key, sentinel in SECRET_ENV_SENTINELS.items():
                self.assertNotIn(sentinel, text, f"Leaked {env_key}")

    def test_repeated_dry_run_deterministic_png_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i156_det_") as td:
            out_a = Path(td) / "a"
            out_b = Path(td) / "b"
            pa = _run_cli(["--dry-run", "--size", "64", "--seed", "7", "--steps", "4", "--output-dir", str(out_a)])
            pb = _run_cli(["--dry-run", "--size", "64", "--seed", "7", "--steps", "4", "--output-dir", str(out_b)])
            self.assertEqual(pa.returncode, 0, pa.stderr)
            self.assertEqual(pb.returncode, 0, pb.stderr)
            for fname in (
                "out_warm_left_no_ref.png",
                "out_cool_right_no_ref.png",
                "out_single_bottle_frosted.png",
                "out_global_ref_cleared.png",
                "contact_sheet_scene_cohesion.png",
            ):
                self.assertEqual((out_a / fname).read_bytes(), (out_b / fname).read_bytes(), fname)

    @unittest.skipIf(_has_cuda(), "Only runs on CPU-only hosts without CUDA")
    def test_diffusers_cuda_rejected_honestly_on_cpu_host(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i156_nocuda_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--size",
                    "64",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((out_dir / "manifest.json").exists())


# ---------------------------------------------------------------------------
# Mocked Diffusers CUDA A100 tests (verifying real_gpu_verified, HF revisions, IP-Adapter guard)
# ---------------------------------------------------------------------------


class _FakePilImage:
    def __init__(self, mode: str, size: tuple[int, int], raw: bytes) -> None:
        self.mode = mode
        self.size = size
        self._raw = raw

    def convert(self, mode: str) -> "_FakePilImage":
        return self

    def tobytes(self) -> bytes:
        return self._raw


class _FakePilModule:
    @staticmethod
    def frombytes(mode: str, size: tuple[int, int], data: bytes) -> _FakePilImage:
        return _FakePilImage(mode, size, bytes(data))


class _FakeCudaEvent:
    def __init__(self, enable_timing: bool = True) -> None:
        self.enable_timing = enable_timing

    def record(self) -> None:
        pass

    def elapsed_time(self, other: "_FakeCudaEvent") -> float:
        return 12.5


class _FakeGenerator:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self.seed = 0

    def manual_seed(self, seed: int) -> "_FakeGenerator":
        self.seed = seed
        return self


class _FakeCuda:
    def __init__(self, device_name: str = "NVIDIA A100-SXM4-80GB", available: bool = True) -> None:
        self._device_name = device_name
        self._available = available

    def is_available(self) -> bool:
        return self._available

    def get_device_name(self, idx: int = 0) -> str:
        return self._device_name

    def synchronize(self, idx: int = 0) -> None:
        pass

    def reset_peak_memory_stats(self, idx: int = 0) -> None:
        pass

    def max_memory_allocated(self, idx: int = 0) -> int:
        return 14 * 1024 * 1024 * 1024  # 14 GiB

    def max_memory_reserved(self, idx: int = 0) -> int:
        return 16 * 1024 * 1024 * 1024  # 16 GiB

    def Event(self, enable_timing: bool = True) -> _FakeCudaEvent:
        return _FakeCudaEvent(enable_timing=enable_timing)


class _FakeTorch:
    bfloat16 = "bf16"
    float16 = "fp16"
    float32 = "fp32"

    def __init__(self, device_name: str = "NVIDIA A100-SXM4-80GB", available: bool = True) -> None:
        self.cuda = _FakeCuda(device_name=device_name, available=available)

    def Generator(self, device: str = "cuda") -> _FakeGenerator:
        return _FakeGenerator(device=device)

    def inference_mode(self) -> Any:
        return nullcontext()


class _FakeResult:
    def __init__(self, image: _FakePilImage) -> None:
        self.images = [image]


class _FakeSdxlPipeline:
    """Deterministic prompt- & IP-Adapter-aware fake Diffusers pipeline."""

    def __init__(self, commit_hash: str) -> None:
        self._commit_hash = commit_hash
        self.ip_adapter_loaded = False
        self.ip_adapter_load_calls = 0
        self.ip_adapter_unload_calls = 0
        self.ip_adapter_scale: Any = None
        self.seen_prompts: list[str] = []
        self.seen_negative_prompts: list[str] = []
        self.seen_ip_images: list[bool] = []

    def to(self, *args: Any, **kwargs: Any) -> "_FakeSdxlPipeline":
        return self

    def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
        self.ip_adapter_loaded = True
        self.ip_adapter_load_calls += 1

    def set_ip_adapter_scale(self, scale: Any) -> None:
        self.ip_adapter_scale = scale

    def unload_ip_adapter(self) -> None:
        self.ip_adapter_loaded = False
        self.ip_adapter_scale = None
        self.ip_adapter_unload_calls += 1

    def __call__(
        self,
        *,
        prompt: str,
        image: _FakePilImage,
        strength: float,
        num_inference_steps: int,
        guidance_scale: float,
        generator: _FakeGenerator,
        negative_prompt: str | None = None,
        ip_adapter_image: _FakePilImage | None = None,
    ) -> _FakeResult:
        self.seen_prompts.append(prompt)
        if negative_prompt is not None:
            self.seen_negative_prompts.append(negative_prompt)
        self.seen_ip_images.append(ip_adapter_image is not None)

        w, h = image.size
        src = image.tobytes()
        out = bytearray(src)
        p_low = prompt.lower()
        is_left = "from left" in p_low or "on left" in p_low
        is_right = "from right" in p_low or "on right" in p_low
        is_warm = "warm" in p_low
        is_cool = "cool" in p_low
        is_frosted = "frosted" in p_low
        is_wood = "wood grain" in p_low

        ip_bias = (0, 0, 0)
        if ip_adapter_image is not None:
            ip_bytes = ip_adapter_image.tobytes()
            ip_w, ip_h = ip_adapter_image.size
            cx, cy = ip_w // 2, ip_h // 2
            off = (cy * ip_w + cx) * 3
            ip_bias = (
                (ip_bytes[off] - 128) // 6,
                (ip_bytes[off + 1] - 128) // 6,
                (ip_bytes[off + 2] - 128) // 6,
            )

        for y in range(h):
            for x in range(w):
                off = (y * w + x) * 3
                r, g, b = src[off], src[off + 1], src[off + 2]
                nx = (x / float(max(1, w - 1))) * 2.0 - 1.0
                dir_term = (-nx if is_left else (nx if is_right else 0.0))
                luma_delta = dir_term * (18.0 if is_wood else (14.0 if is_frosted else 26.0))
                # Sharp specular bump on lit edge for clear glass
                if not is_wood and not is_frosted and dir_term > 0.35:
                    luma_delta += 32.0 * (dir_term - 0.35)
                temp_r = 16.0 if is_warm else (-12.0 if is_cool else 0.0)
                temp_b = -14.0 if is_warm else (18.0 if is_cool else 0.0)
                nr = max(0, min(255, int(round(r + luma_delta + temp_r + ip_bias[0]))))
                ng = max(0, min(255, int(round(g + luma_delta + ip_bias[1]))))
                nb = max(0, min(255, int(round(b + luma_delta + temp_b + ip_bias[2]))))
                out[off] = nr
                out[off + 1] = ng
                out[off + 2] = nb

        return _FakeResult(_FakePilImage("RGB", (w, h), bytes(out)))


class _FakeDiffusersModule:
    def __init__(self, pipe: _FakeSdxlPipeline) -> None:
        self._pipe = pipe
        outer = self

        class _PipeCls:
            @staticmethod
            def from_pretrained(model_id: str, **kwargs: Any) -> _FakeSdxlPipeline:
                return outer._pipe

        self.StableDiffusionXLImg2ImgPipeline = _PipeCls


class TestSceneLightingCohesionMockedDiffusersCuda(unittest.TestCase):
    """Mocked-Diffusers CUDA A100 tests verifying real_gpu_verified, HF revisions & IP-Adapter isolation."""

    BASE_SHA = "1111111111222222222233333333334444444444"
    IP_ADAPTER_SHA = "abcdef0123456789abcdef0123456789abcdef01"

    def test_mocked_a100_diffusers_run_resolves_revisions_and_isolates_ip_adapter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i156_mock_gpu_") as td:
            root = Path(td)
            hub_cache = root / "hf_hub"
            # Populate offline HF cache ref for h94/IP-Adapter
            ip_ref = hub_cache / "models--h94--IP-Adapter" / "refs" / "main"
            ip_ref.parent.mkdir(parents=True, exist_ok=True)
            ip_ref.write_text(self.IP_ADAPTER_SHA + "\n", encoding="utf-8")

            fake_pipe = _FakeSdxlPipeline(commit_hash=self.BASE_SHA)
            backend = DiffusersSceneCohesionBackend(
                model_id="stabilityai/stable-diffusion-xl-base-1.0",
                dtype="bf16",
                device="cuda",
                local_files_only=True,
                cache_dir=hub_cache,
                torch_module=_FakeTorch("NVIDIA A100-SXM4-80GB", available=True),
                diffusers_module=_FakeDiffusersModule(fake_pipe),
                pil_image_module=_FakePilModule(),
            )

            out_dir = root / "out"
            manifest = run_scene_lighting_cohesion_comparison(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                model_id="stabilityai/stable-diffusion-xl-base-1.0",
                size=64,
                seed=42,
                steps=4,
                output_dir=out_dir,
                command_line="compare_scene_lighting_cohesion.py --backend diffusers --device cuda",
                backend_instance=backend,
            )

            # Provenance & HF revision checks
            self.assertIs(manifest["real_gpu_verified"], True)
            self.assertEqual(manifest["execution_mode"], "gpu_diffusers")
            self.assertEqual(manifest["backend"], "diffusers")
            self.assertEqual(manifest["device"], "cuda")
            self.assertEqual(manifest["gpu_policy_matched"], "A100")
            self.assertEqual(manifest["model_revision"], self.BASE_SHA)
            self.assertIsNotNone(manifest["auxiliary_model_revisions"])
            ip_aux = manifest["auxiliary_model_revisions"]["ip_adapter"]
            self.assertEqual(ip_aux["repo_id"], "h94/IP-Adapter")
            self.assertEqual(ip_aux["revision"], self.IP_ADAPTER_SHA)
            self.assertIs(ip_aux["loaded"], True)
            self.assertGreater(manifest["peak_vram_allocated_mb"], 0.0)
            self.assertGreater(manifest["peak_vram_reserved_mb"], 0.0)

            # IP-Adapter try/finally isolation: loaded twice (Ref A & Ref B), unloaded twice, NOT active at end!
            self.assertEqual(fake_pipe.ip_adapter_load_calls, 2)
            self.assertEqual(fake_pipe.ip_adapter_unload_calls, 2)
            self.assertFalse(fake_pipe.ip_adapter_loaded)
            self.assertTrue(manifest["invariants"]["ip_adapter_cleanup_verified"])
            self.assertTrue(manifest["invariants"]["zero_residual_ref_leak_after_clear"])
            self.assertEqual(manifest["invariants"]["lasso_outside_changed_pixels"], 0)
            self.assertEqual(manifest["invariants"]["max_transparent_bg_changed_pixels"], 0)

            # Every prompt passed into Diffusers strictly respected CLIP's 77-token budget!
            self.assertGreater(len(fake_pipe.seen_prompts), 0)
            for p in fake_pipe.seen_prompts:
                self.assertLessEqual(estimate_clip_token_count(p), CLIP_MAX_TOKENS)
            for np_text in fake_pipe.seen_negative_prompts:
                self.assertLessEqual(estimate_clip_token_count(np_text), CLIP_MAX_TOKENS)

            # Every emitted PNG in manifest["artifacts"] exists and matches sha256
            for key, entry in manifest["artifacts"].items():
                path = out_dir / entry["path"]
                self.assertTrue(path.is_file(), f"Missing artifact {key}")
                self.assertEqual(_sha256_file(path), entry["sha256"])

    def test_disallowed_gpu_is_rejected_by_agents_policy(self) -> None:
        fake_pipe = _FakeSdxlPipeline(commit_hash=self.BASE_SHA)
        backend = DiffusersSceneCohesionBackend(
            device="cuda",
            torch_module=_FakeTorch("NVIDIA Tesla T4", available=True),
            diffusers_module=_FakeDiffusersModule(fake_pipe),
            pil_image_module=_FakePilModule(),
        )
        with self.assertRaises(EnvironmentPolicyError):
            backend.load()
        self.assertFalse(backend.real_gpu_verified)


if __name__ == "__main__":
    unittest.main()
