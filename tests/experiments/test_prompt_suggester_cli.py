"""CPU `--dry-run` contract, provenance & PNG regression tests for Issue #158 CLI.

Verifies `experiments/benchmark_prompt_suggestions.py` with Python 3.12 stdlib only
(zero GPU, zero network, zero writes outside `tempfile.TemporaryDirectory()`):
1. `--help` exits 0 with clean usage and empty stderr.
2. CPU `--dry-run` exits 0, never touches `experiments/runs/`, and emits valid
   `manifest.json`, `summary.md`, `input_sketch.png`, per-condition preview/finish
   PNGs, and `contact_sheet_gpu_sharing.png`.
3. Honesty & provenance:
   - `real_gpu_verified` is strictly `False`, `execution_mode == "dry_run"`,
     `gpu.device_name == "cpu-stub"`, VRAM fields are strictly `None`.
   - `model_revision` is strictly `None` on CPU `--dry-run`, and
     `auxiliary_model_revisions["prompt_llm"]["revision"]` is strictly `None`
     (`loaded=False`); resolves actual commit SHA when `diffusers` + `transformers`
     are simulated with local cache/model metadata.
   - Zero leaked sentinel secrets across stdout, stderr, manifest, and summary.
4. Cold vs warm latency split for `no_suggestions`, `normal_order`, `input_priority`,
   0 manual finish cancellations, 0 failures, user-disabled auto-preview respected,
   and 100% passing suggestion quality checks (0 duplicates, 0 contradictions).
5. Strict PNG validation (signature, IHDR, CRC-32, decompressed IDAT size, IEND)
   and deterministic PNG output across repeated runs.
6. Honest non-zero failure when `--backend diffusers --device cuda` is requested
   on a CPU-only host without CUDA.
"""

from __future__ import annotations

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

from experiments.benchmark_prompt_suggestions import (
    resolve_benchmark_auxiliary_revisions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "benchmark_prompt_suggestions.py"
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

SECRET_ENV_SENTINELS: dict[str, str] = {
    "HF_TOKEN": "hf_SentinelTokenDoNotLeak158158158",
    "HUGGING_FACE_HUB_TOKEN": "hf_HubSentinelDoNotLeak158158158",
    "GITHUB_TOKEN": "ghp_SentinelGitHubTokenDoNotLeak158158",
    "OPENAI_API_KEY": "sk-SentinelOpenAiKeyDoNotLeak158158158",
    "AWS_SECRET_ACCESS_KEY": "AwsSentinelSecretKeyDoNotLeak158158",
    "GOOGLE_APPLICATION_CREDENTIALS": "/etc/sentinel-creds/application_default_credentials.json",
}

FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "credential_file_path",
        re.compile(
            r"(?:/\.ssh/id_|/\.netrc\b|application_default_credentials\.json|"
            r"/huggingface/token\b|/\.aws/credentials\b)",
            re.IGNORECASE,
        ),
    ),
)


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


def _run_cli(args: Sequence[str], *, timeout: float = 45.0) -> subprocess.CompletedProcess[str]:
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


def _validate_png(path: Path) -> tuple[int, int, int]:
    """Validate PNG signature, IHDR, CRC-32, decompressed IDAT size, and IEND."""
    if not path.is_file():
        raise AssertionError(f"Expected PNG file missing: {path}")
    data = path.read_bytes()
    if data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature in {path}")

    pos = 8
    ihdr = None
    idat_parts: list[bytes] = []
    saw_iend = False
    chunk_idx = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on chunk {ctype!r} in {path}")
        if chunk_idx == 0:
            if ctype != b"IHDR" or length != 13:
                raise AssertionError(f"First chunk must be 13-byte IHDR in {path}")
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos = pos + 12 + length
            break
        pos = pos + 12 + length
        chunk_idx += 1

    if ihdr is None or not saw_iend or pos != len(data) or not idat_parts:
        raise AssertionError(f"Incomplete or trailing PNG structure in {path}")

    w, h, bit_depth, color_type, comp, filt, interlace = ihdr
    if bit_depth != 8 or color_type not in (2, 6) or (comp, filt, interlace) != (0, 0, 0):
        raise AssertionError(f"Unexpected PNG IHDR flags in {path}: {ihdr}")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_parts))
    expected_len = h * (1 + w * channels)
    if len(raw) != expected_len:
        raise AssertionError(
            f"Decompressed IDAT size mismatch in {path}: expected {expected_len}, got {len(raw)}"
        )
    return w, h, color_type


class TestIssue158BenchmarkCliContract(unittest.TestCase):
    """End-to-end contract tests for `experiments/benchmark_prompt_suggestions.py`."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i158_cli_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--repeats",
                "2",
                "--json-summary",
                "--output-dir",
                str(cls.out_dir),
            ]
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"benchmark_prompt_suggestions.py --dry-run failed (rc={cls.proc.returncode})\n"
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
        self.assertIn("--conditions", proc.stdout)
        self.assertEqual(proc.stderr.strip(), "")

    def test_dry_run_outputs_and_no_repo_writes(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)

        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["status"], "ok")
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        self.assertTrue(cli_json["invariants"]["all_invariants_passed"])

        for rel in (
            "manifest.json",
            "summary.md",
            "input_sketch.png",
            "preview_no_suggestions.png",
            "finish_no_suggestions.png",
            "preview_normal_order.png",
            "finish_normal_order.png",
            "preview_input_priority.png",
            "finish_input_priority.png",
            "contact_sheet_gpu_sharing.png",
        ):
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing artifact: {rel}")

    def test_honesty_non_gpu_and_hf_revisions_none_on_dry_run(self) -> None:
        m = self.manifest
        self.assertEqual(m["issue"], 158)
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertIn("NOT real", str(m["disclaimer"]))
        self.assertRegex(m["git_sha"], GIT_SHA_RE)
        self.assertIsInstance(m["git_dirty"], bool)

        # GPU & VRAM must never be fabricated on CPU dry-run
        self.assertIs(m["gpu"]["available"], False)
        self.assertEqual(m["gpu"]["device_name"], "cpu-stub")
        self.assertIsNone(m["gpu"]["policy_matched"])

        # HF model_revision & auxiliary_model_revisions MUST be None on CPU dry-run
        self.assertIsNone(m["model_revision"])
        aux = m["auxiliary_model_revisions"]
        self.assertIn("prompt_llm", aux)
        self.assertIsNone(aux["prompt_llm"]["revision"])
        self.assertIs(aux["prompt_llm"]["loaded"], False)
        self.assertIsNone(aux["lcm_lora_sdxl"]["revision"])
        self.assertIs(aux["lcm_lora_sdxl"]["loaded"], False)
        self.assertIsNone(aux["taesdxl"]["revision"])
        self.assertIs(aux["taesdxl"]["loaded"], False)

        for cond in ("no_suggestions", "normal_order", "input_priority"):
            c = m["conditions"][cond]
            self.assertIsNone(c["peak_vram_allocated_mb"])
            self.assertIsNone(c["peak_vram_reserved_mb"])
            self.assertIsNone(c["cold"]["peak_vram_allocated_mb"])
            self.assertIsNone(c["warm"]["peak_vram_allocated_mb"])

        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertIn("`dry_run`", self.summary_text)

    def test_three_way_cold_warm_metrics_and_quality_report(self) -> None:
        m = self.manifest
        self.assertEqual(
            set(m["conditions"].keys()),
            {"no_suggestions", "normal_order", "input_priority"},
        )

        # Verify cold & warm trial counts and invariants across all 3 conditions
        for cond in ("no_suggestions", "normal_order", "input_priority"):
            c = m["conditions"][cond]
            self.assertEqual(c["cold"]["trial_count"], 1)
            self.assertEqual(c["warm"]["trial_count"], 2)
            self.assertEqual(c["failure_count"], 0)
            self.assertEqual(c["manual_finish_cancelled_count"], 0)
            self.assertTrue(c["disabled_auto_preview_respected"])
            self.assertGreater(c["cold"]["draw_resume_to_preview_ms"]["count"], 0)
            self.assertGreater(c["warm"]["draw_resume_to_preview_ms"]["count"], 0)
            self.assertIsNotNone(c["warm"]["draw_resume_to_preview_ms"]["median"])
            self.assertIsNotNone(c["warm"]["draw_resume_to_preview_ms"]["p95"])

            if cond == "no_suggestions":
                self.assertEqual(c["warm"]["input_confirm_to_chips_ms"]["count"], 0)
            else:
                self.assertGreater(c["cold"]["input_confirm_to_chips_ms"]["count"], 0)
                self.assertGreater(c["warm"]["input_confirm_to_chips_ms"]["count"], 0)
                self.assertIsNotNone(c["warm"]["input_confirm_to_chips_ms"]["median"])
                self.assertIsNotNone(c["warm"]["input_confirm_to_chips_ms"]["p95"])

        # input_priority should coalesce duplicate layer_bottle edits while typing hold is active
        prio_warm = m["conditions"]["input_priority"]["warm"]
        self.assertGreaterEqual(prio_warm["auto_preview_coalesced_count"], 2)

        # Quality report across all 8 scripted JP+EN steps
        q = m["quality_report"]
        self.assertEqual(q["total_steps"], 8)
        self.assertEqual(q["exact_count_3_rate"], 1.0)
        self.assertEqual(q["duplicate_count"], 0)
        self.assertEqual(q["contradiction_count"], 0)
        self.assertEqual(q["language_match_rate"], 1.0)
        self.assertEqual(q["empty_global_object_leak_count"], 0)
        self.assertTrue(q["all_passed"])
        self.assertTrue(m["invariants"]["all_invariants_passed"])

    def test_all_emitted_pngs_valid_and_sha_verified(self) -> None:
        arts = self.manifest["artifacts"]
        for key in (
            "input_sketch_png",
            "preview_no_suggestions_png",
            "finish_no_suggestions_png",
            "preview_normal_order_png",
            "finish_normal_order_png",
            "preview_input_priority_png",
            "finish_input_priority_png",
        ):
            rel = arts[key]["path"]
            p = self.out_dir / rel
            w, h, color_type = _validate_png(p)
            self.assertEqual((w, h, color_type), (64, 64, 6), f"Unexpected PNG dims for {rel}")
            self.assertEqual(_sha256_file(p), arts[key]["sha256"])

        sheet_meta = arts["contact_sheet_png"]
        sheet_path = self.out_dir / sheet_meta["path"]
        sw, sh, sct = _validate_png(sheet_path)
        self.assertEqual((sw, sh, sct), (sheet_meta["width"], sheet_meta["height"], 2))
        self.assertEqual(_sha256_file(sheet_path), sheet_meta["sha256"])

        # Strict 1-to-1 parity between PNG files on disk and PNG artifacts in manifest
        on_disk_pngs = {p.name for p in self.out_dir.rglob("*.png")}
        manifest_pngs = {
            meta["path"]
            for meta in arts.values()
            if isinstance(meta, dict) and str(meta.get("path", "")).endswith(".png")
        }
        self.assertEqual(on_disk_pngs, manifest_pngs)

    def test_zero_leaked_secrets(self) -> None:
        sources: list[tuple[str, str]] = [
            ("stdout", self.proc.stdout),
            ("stderr", self.proc.stderr),
        ]
        for path in sorted(self.out_dir.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".md", ".txt"):
                sources.append((path.name, path.read_text(encoding="utf-8")))
        for name, text in sources:
            for env_key, sentinel in SECRET_ENV_SENTINELS.items():
                self.assertNotIn(sentinel, text, f"Leaked {env_key} in {name}")
            for pat_name, pat in FORBIDDEN_SECRET_PATTERNS:
                self.assertIsNone(pat.search(text), f"Matched forbidden {pat_name} in {name}")

    def test_repeated_dry_run_png_determinism(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i158_det_") as td:
            out_a = Path(td) / "a"
            out_b = Path(td) / "b"
            common = [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--repeats",
                "1",
                "--no-warmup",
                "--conditions",
                "input_priority",
            ]
            pa = _run_cli([*common, "--output-dir", str(out_a)])
            pb = _run_cli([*common, "--output-dir", str(out_b)])
            self.assertEqual(pa.returncode, 0, pa.stderr)
            self.assertEqual(pb.returncode, 0, pb.stderr)
            for fname in (
                "input_sketch.png",
                "preview_input_priority.png",
                "finish_input_priority.png",
                "contact_sheet_gpu_sharing.png",
            ):
                self.assertEqual(
                    (out_a / fname).read_bytes(),
                    (out_b / fname).read_bytes(),
                    f"Non-deterministic PNG output for {fname}",
                )

    @unittest.skipIf(_has_cuda(), "Only runs on CPU-only hosts without CUDA")
    def test_diffusers_cuda_rejected_honestly_on_cpu_host(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i158_nogpu_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--size",
                    "64",
                    "--repeats",
                    "1",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertNotEqual(proc.returncode, 0)
            mpath = out_dir / "manifest.json"
            if mpath.is_file():
                data = json.loads(mpath.read_text(encoding="utf-8"))
                self.assertIsNot(data.get("real_gpu_verified"), True)

    def test_auxiliary_model_revisions_resolved_for_gpu_and_none_for_stub(self) -> None:
        llm_sha = "1" * 40
        lcm_sha = "2" * 40
        tae_sha = "3" * 40

        class _FakeLlm:
            resolved_model_revision = llm_sha
            _model = None

        class _FakeMeta:
            lcm_lora_loaded = True

        class _FakeVae:
            _commit_hash = tae_sha

        class _FakeTinyMgr:
            tiny_vae = _FakeVae()

        class _FakeImgEngine:
            _metadata = _FakeMeta()
            _tiny_vae_mgr = _FakeTinyMgr()
            _tiny_vae_loaded = True

        with tempfile.TemporaryDirectory(prefix="assetink_i158_hfcache_") as td:
            cache_dir = Path(td)
            lcm_refs = cache_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs"
            lcm_refs.mkdir(parents=True, exist_ok=True)
            (lcm_refs / "main").write_text(lcm_sha, encoding="utf-8")

            # Stub / dry-run stays strictly None / False
            stub_aux = resolve_benchmark_auxiliary_revisions(
                image_backend="stub",
                llm_backend="heuristic",
                llm_model_id="Qwen/Qwen2.5-1.5B-Instruct",
                llm_model_revision=None,
                llm_quantization="none",
                dtype="bf16",
                llm_suggester=_FakeLlm(),
                image_engine=_FakeImgEngine(),
                lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                taesdxl_repo="madebyollin/taesdxl",
                cache_dir=cache_dir,
            )
            self.assertIsNone(stub_aux["prompt_llm"]["revision"])
            self.assertFalse(stub_aux["prompt_llm"]["loaded"])
            self.assertIsNone(stub_aux["lcm_lora_sdxl"]["revision"])
            self.assertIsNone(stub_aux["taesdxl"]["revision"])

            # Diffusers + Transformers resolves exact offline commit SHAs
            gpu_aux = resolve_benchmark_auxiliary_revisions(
                image_backend="diffusers",
                llm_backend="transformers",
                llm_model_id="Qwen/Qwen2.5-1.5B-Instruct",
                llm_model_revision=None,
                llm_quantization="4bit",
                dtype="bf16",
                llm_suggester=_FakeLlm(),
                image_engine=_FakeImgEngine(),
                lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                taesdxl_repo="madebyollin/taesdxl",
                cache_dir=cache_dir,
            )
            self.assertEqual(gpu_aux["prompt_llm"]["revision"], llm_sha)
            self.assertTrue(gpu_aux["prompt_llm"]["loaded"])
            self.assertEqual(gpu_aux["prompt_llm"]["quantization"], "4bit")
            self.assertEqual(gpu_aux["lcm_lora_sdxl"]["revision"], lcm_sha)
            self.assertTrue(gpu_aux["lcm_lora_sdxl"]["loaded"])
            self.assertEqual(gpu_aux["taesdxl"]["revision"], tae_sha)
            self.assertTrue(gpu_aux["taesdxl"]["loaded"])


if __name__ == "__main__":
    unittest.main()
