"""Unit, CPU `--dry-run`, and mocked-Diffusers provenance/overhead tests for CLIs #74, #77, #79.

Covers:
  - Issue #74: `experiments/compare_material_fidelity.py`
  - Issue #77: `experiments/compare_interior_alpha.py`
  - Issue #79 / #149: `experiments/compare_material_reference.py`

Verifies with Python 3.12 stdlib only (zero GPU, zero network, zero writes outside
`tempfile.TemporaryDirectory()`):
  1. Clean `--help` output, validation errors, and honest CUDA rejection on CPU hosts.
  2. CPU `--dry-run` contract guarantees: `real_gpu_verified=False`, `device="cpu"`,
     strictly `None` HF `model_revision` and `auxiliary_model_revisions` even when
     `HF_HUB_CACHE` is populated with 40-char SHAs, deterministic PNG bytes, zero
     leaked secrets, and 1-to-1 PNG SHA-256 completeness in `manifest["artifacts"]`.
  3. Mocked-Diffusers CUDA runs resolving exact 40-char HF commit SHAs via
     `experiments.hf_revision.resolve_hf_commit_hash` for base SDXL and actually-loaded
     auxiliary repos (`lcm_lora_sdxl`, `taesdxl`, `ip_adapter`), keeping unloaded
     auxiliary repos strictly `loaded=False, revision=None`.
  4. Explicit Issue #79/#149 timing breakdown (`gpu_ms`, `wall_ms`, `wall_minus_gpu_ms`,
     `adapter_overhead_ms`, and instrumented `load_ip_adapter`/`pipe.to`/`unload_ip_adapter`
     hook timings + clean attribute restoration + 5s preview wall-budget flagging).

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \\
        tests/experiments/test_cli_provenance_74_77_79.py \\
        tests/experiments/test_experiment_cli_contracts.py -v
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
import time
import types
import unittest
from typing import Any, Sequence
from unittest import mock
import zlib

from experiments import (
    compare_interior_alpha as mod77,
    compare_material_fidelity as mod74,
    compare_material_reference as mod79,
)
from server.inference.base import InferenceEngineConfig, InferenceOutput, ModelMetadata
from server.inference.stub_engine import StubInferenceEngine

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

NEW_CLIS: dict[str, Path] = {
    "issue74_compare_material_fidelity": REPO_ROOT / "experiments" / "compare_material_fidelity.py",
    "issue77_compare_interior_alpha": REPO_ROOT / "experiments" / "compare_interior_alpha.py",
    "issue79_compare_material_reference": REPO_ROOT / "experiments" / "compare_material_reference.py",
}

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

BASE_SHA = "462165984030d82259a11f4367a4eed129e94a7b"
LCM_SHA = "1" * 40
TAE_SHA = "2" * 40
IP_SHA = "3" * 40

SECRET_ENV_SENTINELS: dict[str, str] = {
    "HF_TOKEN": "hf_SentinelTokenDoNotLeak747779000",
    "HUGGING_FACE_HUB_TOKEN": "hf_HubSentinelDoNotLeak747779000",
    "GITHUB_TOKEN": "ghp_SentinelGitHubTokenDoNotLeak747779",
    "OPENAI_API_KEY": "sk-SentinelOpenAiKeyDoNotLeak747779",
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


def _populate_fake_hf_cache(hub_dir: Path) -> None:
    entries = (
        ("models--stabilityai--stable-diffusion-xl-base-1.0", BASE_SHA),
        ("models--latent-consistency--lcm-lora-sdxl", LCM_SHA),
        ("models--madebyollin--taesdxl", TAE_SHA),
        ("models--h94--IP-Adapter", IP_SHA),
    )
    for folder, sha in entries:
        ref = hub_dir / folder / "refs" / "main"
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(sha + "\n", encoding="utf-8")
        snap = hub_dir / folder / "snapshots" / sha
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text("{}", encoding="utf-8")


def _subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env.update(SECRET_ENV_SENTINELS)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if extra:
        env.update(extra)
    return env


def _run_cli(
    script: Path,
    args: Sequence[str],
    *,
    extra_env: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=str(REPO_ROOT),
        env=_subprocess_env(extra_env),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_png_strict(path: Path) -> tuple[int, int, int]:
    """Validate PNG signature, IHDR, chunk CRCs, zlib IDAT payload size, and IEND."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG header in {path}")
    pos = 8
    idx = 0
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        p_start = pos + 8
        p_end = p_start + length
        crc_end = p_end + 4
        payload = data[p_start:p_end]
        expected_crc = struct.unpack(">I", data[p_end:crc_end])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on chunk {ctype!r} in {path}")
        if idx == 0:
            if ctype != b"IHDR" or length != 13:
                raise AssertionError(f"First chunk is not 13-byte IHDR in {path}")
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            if length != 0:
                raise AssertionError(f"Non-empty IEND in {path}")
            saw_iend = True
            pos = crc_end
            break
        pos = crc_end
        idx += 1
    if ihdr is None or not saw_iend or pos != len(data) or not idat_parts:
        raise AssertionError(f"Incomplete PNG structure in {path}")
    w, h, bit_depth, color_type, comp, flt, inter = ihdr
    if bit_depth != 8 or color_type not in (2, 6) or (comp, flt, inter) != (0, 0, 0):
        raise AssertionError(f"Unexpected PNG IHDR values in {path}: {ihdr}")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) != h * (1 + w * channels):
        raise AssertionError(f"Decompressed IDAT mismatch in {path}")
    return w, h, color_type


class _ArtifactAndProvenanceAssertionsMixin:
    """Shared strict assertions for PNG SHA-256 manifests, honesty, and secret hygiene."""

    def assertCompletePngArtifactManifest(self, out_dir: Path, manifest: dict[str, Any]) -> None:
        artifacts = manifest["artifacts"]
        disk_pngs = sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*.png"))
        self.assertGreater(len(disk_pngs), 0, "Expected at least one PNG on disk")

        listed_paths = [entry["path"] for entry in artifacts["png_files"]]
        self.assertEqual(len(listed_paths), len(set(listed_paths)), "Duplicate PNG entries in png_files")
        self.assertEqual(sorted(listed_paths), disk_pngs, "png_files must match every PNG on disk 1:1")
        self.assertEqual(sorted(artifacts["by_path"].keys()), disk_pngs)
        self.assertEqual(sorted(artifacts["sha256"].keys()), disk_pngs)
        self.assertEqual(artifacts["png_count"], len(disk_pngs))

        for entry in artifacts["png_files"]:
            rel = entry["path"]
            png_path = out_dir / rel
            w, h, _ct = _validate_png_strict(png_path)
            actual_sha = _sha256_file(png_path)
            self.assertRegex(entry["sha256"], SHA256_RE)
            self.assertEqual(entry["sha256"], actual_sha)
            self.assertEqual(artifacts["by_path"][rel]["sha256"], actual_sha)
            self.assertEqual(artifacts["sha256"][rel], actual_sha)
            self.assertEqual((entry["width"], entry["height"]), (w, h))
            self.assertEqual(entry["bytes"], png_path.stat().st_size)

        for rec in manifest["records"]:
            rel = rec["output_png"]
            self.assertIn(rel, artifacts["sha256"])
            self.assertEqual(rec["output_sha256"], artifacts["sha256"][rel])

    def assertStrictDryRunRevisionsAreNone(self, manifest: dict[str, Any]) -> None:
        self.assertIs(manifest["real_gpu_verified"], False)
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertEqual(manifest["backend"], "stub")
        self.assertEqual(manifest["device"], "cpu")
        self.assertIn("cpu", manifest["gpu_device_name"].lower())
        self.assertIsNone(manifest["gpu_policy_matched"])
        self.assertIsNone(manifest["model_revision"])
        self.assertIsNone(manifest["peak_vram_allocated_mb"])
        self.assertIsNone(manifest["peak_vram_reserved_mb"])

        aux = manifest["auxiliary_model_revisions"]
        self.assertEqual(set(aux.keys()), {"lcm_lora_sdxl", "taesdxl", "ip_adapter"})
        for comp_name, info in aux.items():
            self.assertIsNone(info["revision"], f"{comp_name} revision must be None on dry-run")
            self.assertIs(info["loaded"], False, f"{comp_name} loaded must be False on dry-run")

    def assertNoSecretsLeaked(self, out_dir: Path, proc: subprocess.CompletedProcess[str]) -> None:
        sources = [("stdout", proc.stdout), ("stderr", proc.stderr)]
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".md", ".txt"):
                sources.append((p.name, p.read_text(encoding="utf-8")))
        for name, text in sources:
            for k, val in SECRET_ENV_SENTINELS.items():
                self.assertNotIn(val, text, f"Leaked {k} in {name}")


class TestCliHelpValidationAndCpuSafety(unittest.TestCase):
    """Verify --help, argument validation, and honest CUDA refusal on CPU hosts."""

    def test_all_three_clis_help_exit_zero_with_empty_stderr(self) -> None:
        for label, script in NEW_CLIS.items():
            with self.subTest(cli=label):
                self.assertTrue(script.is_file(), f"Missing CLI script: {script}")
                proc = _run_cli(script, ["--help"])
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("usage:", proc.stdout.lower())
                self.assertIn("--dry-run", proc.stdout)
                self.assertIn("--output-dir", proc.stdout)
                self.assertEqual(proc.stderr.strip(), "")

    def test_validation_errors_return_nonzero(self) -> None:
        bad_cases = (
            (NEW_CLIS["issue74_compare_material_fidelity"], ["--dry-run", "--size", "50"]),
            (NEW_CLIS["issue74_compare_material_fidelity"], ["--dry-run", "--strengths", "1.5"]),
            (NEW_CLIS["issue77_compare_interior_alpha"], ["--dry-run", "--interior-alpha-modes", "bogus"]),
            (NEW_CLIS["issue79_compare_material_reference"], ["--dry-run", "--conditions", "invalid_cond"]),
        )
        for script, args in bad_cases:
            with self.subTest(script=script.name, args=args):
                proc = _run_cli(script, args)
                self.assertEqual(proc.returncode, 2)
                self.assertIn("VALIDATION ERROR", proc.stderr)

    @unittest.skipIf(_has_cuda(), "Only runs on CPU-only hosts without CUDA")
    def test_diffusers_cuda_refused_honestly_on_cpu_host(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_74_77_79_nogpu_") as td:
            root = Path(td)
            for label, script in NEW_CLIS.items():
                with self.subTest(cli=label):
                    out_dir = root / label
                    proc = _run_cli(
                        script,
                        [
                            "--backend",
                            "diffusers",
                            "--device",
                            "cuda",
                            "--size",
                            "64",
                            "--modes",
                            "preview",
                            "--output-dir",
                            str(out_dir),
                        ],
                    )
                    self.assertNotEqual(proc.returncode, 0)
                    for k, val in SECRET_ENV_SENTINELS.items():
                        self.assertNotIn(val, proc.stdout)
                        self.assertNotIn(val, proc.stderr)
                    for mpath in out_dir.rglob("manifest.json"):
                        data = json.loads(mpath.read_text(encoding="utf-8"))
                        self.assertIsNot(data.get("real_gpu_verified"), True)
        self.assertEqual(_snapshot_experiments_runs(), runs_before)


class TestDryRunContractsAllThreeClis(_ArtifactAndProvenanceAssertionsMixin, unittest.TestCase):
    """End-to-end CPU `--dry-run` contract tests for CLIs #74, #77, and #79."""

    def test_issue74_dry_run_manifest_artifacts_parity_and_determinism(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i74_dryrun_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_a = root / "run_a"
            out_b = root / "run_b"

            args = [
                "--dry-run",
                "--device",
                "cuda",  # --dry-run must override to cpu!
                "--size",
                "64",
                "--seed",
                "42",
                "--modes",
                "preview,finish",
                "--strengths",
                "0.35,0.55,0.75",
            ]
            proc_a = _run_cli(
                NEW_CLIS["issue74_compare_material_fidelity"],
                [*args, "--output-dir", str(out_a)],
                extra_env={"HF_HUB_CACHE": str(hub)},
            )
            self.assertEqual(proc_a.returncode, 0, proc_a.stderr)
            proc_b = _run_cli(
                NEW_CLIS["issue74_compare_material_fidelity"],
                [*args, "--output-dir", str(out_b)],
                extra_env={"HF_HUB_CACHE": str(hub)},
            )
            self.assertEqual(proc_b.returncode, 0, proc_b.stderr)

            manifest = json.loads((out_a / "manifest.json").read_text(encoding="utf-8"))
            summary = (out_a / "summary.md").read_text(encoding="utf-8")

            self.assertStrictDryRunRevisionsAreNone(manifest)
            self.assertCompletePngArtifactManifest(out_a, manifest)
            self.assertNoSecretsLeaked(out_a, proc_a)
            self.assertRegex(manifest["git_sha"], GIT_SHA_RE)
            self.assertEqual(len(manifest["records"]), 6)
            self.assertIs(manifest["invariants"]["all_parity_exact"], True)
            self.assertEqual(manifest["invariants"]["transparent_bg_changed_pixels_total"], 0)
            self.assertEqual(manifest["invariants"]["alpha_mismatched_pixels_total"], 0)
            self.assertTrue(manifest["invariants"]["monotonic_l1_by_mode"]["preview"])
            self.assertTrue(manifest["invariants"]["monotonic_l1_by_mode"]["finish"])
            self.assertIn("PNG Artifacts (SHA-256)", summary)
            self.assertIn("real_gpu_verified=False", summary)

            # Deterministic PNG bytes across repeated dry-runs
            self.assertEqual(
                (out_a / "sweep_preview_str_0.55.png").read_bytes(),
                (out_b / "sweep_preview_str_0.55.png").read_bytes(),
            )
        self.assertEqual(_snapshot_experiments_runs(), runs_before)

    def test_issue77_dry_run_manifest_artifacts_and_alpha_invariants(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i77_dryrun_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run"

            proc = _run_cli(
                NEW_CLIS["issue77_compare_interior_alpha"],
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--seed",
                    "42",
                    "--modes",
                    "preview",
                    "finish",
                    "--interior-alpha-modes",
                    "preserve",
                    "auto",
                    "--output-dir",
                    str(out_dir),
                ],
                extra_env={"HF_HUB_CACHE": str(hub)},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")

            self.assertStrictDryRunRevisionsAreNone(manifest)
            self.assertCompletePngArtifactManifest(out_dir, manifest)
            self.assertNoSecretsLeaked(out_dir, proc)
            self.assertRegex(manifest["git_sha"], GIT_SHA_RE)
            self.assertEqual(len(manifest["records"]), 4)

            inv = manifest["invariants"]
            self.assertIs(inv["all_opaque_materials_zero_holes"], True)
            self.assertIs(inv["all_preserve_mode_zero_alpha_drift"], True)
            self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
            self.assertEqual(inv["non_canonical_transparent_pixels_total"], 0)

            auto_fin = next(
                r for r in manifest["records"] if r["mode"] == "finish" and r["interior_alpha_mode"] == "auto"
            )
            self.assertGreater(auto_fin["per_material_alpha_stats"]["mat_glass"]["semi_ratio"], 0.0)
            self.assertGreater(auto_fin["per_material_alpha_stats"]["mat_lace"]["transparent_pixels"], 0)
            self.assertEqual(set(auto_fin["background_previews"].keys()), {"white", "black", "green"})
            self.assertIn("Interior Alpha Results", summary)
            self.assertIn("PNG Artifacts (SHA-256)", summary)

            # Verify preview-only mode still creates valid composite contact sheet
            out_prev = root / "run_prev_only"
            proc_p = _run_cli(
                NEW_CLIS["issue77_compare_interior_alpha"],
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--modes",
                    "preview",
                    "--output-dir",
                    str(out_prev),
                ],
                extra_env={"HF_HUB_CACHE": str(hub)},
            )
            self.assertEqual(proc_p.returncode, 0, proc_p.stderr)
            m_prev = json.loads((out_prev / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m_prev["composite_preview_mode"], "preview")
            self.assertCompletePngArtifactManifest(out_prev, m_prev)
        self.assertEqual(_snapshot_experiments_runs(), runs_before)

    def test_issue79_dry_run_manifest_artifacts_isolation_and_overhead_schema(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i79_dryrun_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run"

            proc = _run_cli(
                NEW_CLIS["issue79_compare_material_reference"],
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--reference-size",
                    "32",
                    "--seed",
                    "42",
                    "--modes",
                    "preview",
                    "finish",
                    "--output-dir",
                    str(out_dir),
                ],
                extra_env={"HF_HUB_CACHE": str(hub)},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")

            self.assertStrictDryRunRevisionsAreNone(manifest)
            self.assertCompletePngArtifactManifest(out_dir, manifest)
            self.assertNoSecretsLeaked(out_dir, proc)
            self.assertRegex(manifest["git_sha"], GIT_SHA_RE)
            self.assertEqual(len(manifest["records"]), 10)  # 2 modes * (4 conditions + post_clean)

            # Check per-material priority routing & clean isolation on CPU stub
            prev_by_cond = {
                r["condition"]: r for r in manifest["records"] if r["mode"] == "preview"
            }
            self.assertEqual(prev_by_cond["per_material_only"]["per_material_l1_delta_vs_none"]["mat_metal_l1_vs_none"], 0.0)
            self.assertGreater(prev_by_cond["per_material_only"]["per_material_l1_delta_vs_none"]["mat_lace_l1_vs_none"], 0.0)
            self.assertGreater(prev_by_cond["combined"]["per_material_l1_delta_vs_none"]["mat_metal_l1_vs_none"], 0.0)
            self.assertIs(prev_by_cond["post_clean_isolation_check"]["zero_state_leak"], True)
            self.assertEqual(prev_by_cond["post_clean_isolation_check"]["l1_drift_vs_initial_none"], 0.0)
            self.assertIs(prev_by_cond["post_clean_isolation_check"]["byte_identical_to_none"], True)

            # Every record must expose gpu_ms, wall_ms, wall_minus_gpu_ms, and adapter_overhead_ms
            for rec in manifest["records"]:
                self.assertGreaterEqual(rec["gpu_ms"], 0.0)
                self.assertGreaterEqual(rec["wall_ms"], 0.0)
                self.assertGreaterEqual(rec["wall_minus_gpu_ms"], 0.0)
                self.assertEqual(rec["adapter_overhead_ms"], 0.0)
                self.assertEqual(rec["adapter_overhead_source"], "none_stub")
                self.assertEqual(rec["ip_adapter_load_calls"], 0)
                self.assertEqual(rec["ip_adapter_unload_calls"], 0)

            self.assertIs(manifest["invariants"]["all_post_clean_zero_state_leak"], True)
            self.assertIs(manifest["invariants"]["all_ip_adapter_loads_unloaded"], True)
            self.assertIn("Adapter Overhead ms", summary)
            self.assertIn("Wall-GPU ms", summary)
            self.assertIn("IP-Adapter Overhead Breakdown", summary)
        self.assertEqual(_snapshot_experiments_runs(), runs_before)


class TestMockedDiffusersProvenanceAndOverhead(_ArtifactAndProvenanceAssertionsMixin, unittest.TestCase):
    """Mocked NVIDIA A100 Diffusers tests verifying HF SHA resolution and #79 adapter overhead."""

    def _make_fake_engine_class(
        self,
        *,
        load_taesdxl: bool = True,
        load_lcm_lora: bool = True,
        simulate_ip_adapter_hooks: bool = False,
        ip_load_sleep_s: float = 0.0,
        ip_to_sleep_s: float = 0.0,
        ip_unload_sleep_s: float = 0.0,
        fake_gpu_ms: float = 12.5,
        extra_wall_sleep_s: float = 0.0,
    ) -> type:
        class _FakePipe:
            def __init__(self) -> None:
                self._commit_hash = BASE_SHA
                self.load_events: list[str] = []
                self.unload_events: list[str] = []

            def load_ip_adapter(self, *args: Any, **kwargs: Any) -> None:
                if ip_load_sleep_s > 0:
                    time.sleep(ip_load_sleep_s)
                self.load_events.append("load")

            def to(self, *args: Any, **kwargs: Any) -> "_FakePipe":
                if ip_to_sleep_s > 0:
                    time.sleep(ip_to_sleep_s)
                return self

            def set_ip_adapter_scale(self, scale: Any) -> None:
                pass

            def unload_ip_adapter(self) -> None:
                if ip_unload_sleep_s > 0:
                    time.sleep(ip_unload_sleep_s)
                self.unload_events.append("unload")

        class _FakeDiffusersEngine:
            last_instance: Any = None

            def __init__(self, cfg: InferenceEngineConfig) -> None:
                self._config = cfg
                self._stub = StubInferenceEngine(
                    InferenceEngineConfig(
                        backend="stub",
                        device="cpu",
                        silhouette_mode=cfg.silhouette_mode,
                        interior_alpha_mode=cfg.interior_alpha_mode,
                    )
                )
                self._pipe = _FakePipe()
                self._lcm_lora_loaded = load_lcm_lora
                self._tiny_vae_loaded = load_taesdxl
                self._tiny_vae_mgr = (
                    types.SimpleNamespace(tiny_vae=types.SimpleNamespace(_commit_hash=TAE_SHA))
                    if load_taesdxl
                    else None
                )
                _FakeDiffusersEngine.last_instance = self

            def load(self) -> ModelMetadata:
                self._stub.load()
                return ModelMetadata(
                    backend="diffusers",
                    model_id=self._config.model_id,
                    model_revision=None,  # Force CLI to resolve via resolve_hf_commit_hash!
                    scheduler="euler",
                    dtype=self._config.dtype,
                    pipeline_class="FakeSDXLPipeline",
                    gpu_available=True,
                    gpu_device_name="NVIDIA A100-SXM4-40GB",
                    gpu_policy_matched="A100",
                    vram_total_mb=40440.38,
                    load_wall_ms=1052.0,
                    model_load_count=1,
                    real_gpu_verified=True,
                    lcm_lora_loaded=load_lcm_lora,
                )

            def generate(self, req: Any, *, cancel_event: Any) -> InferenceOutput:
                self._stub._config = InferenceEngineConfig(
                    backend="stub",
                    device="cpu",
                    silhouette_mode=self._config.silhouette_mode,
                    interior_alpha_mode=self._config.interior_alpha_mode,
                )
                out = self._stub.generate(req, cancel_event=cancel_event)

                applied = dict(out.applied_settings)
                has_global = req.reference_image is not None
                per_mat_count = sum(1 for m in req.materials if m.reference is not None)
                adapter_passes = 0
                if has_global and per_mat_count > 0:
                    # combined: 3 passes (mat_wood, mat_metal global fallback, mat_lace)
                    adapter_passes = len(req.materials)
                elif per_mat_count > 0:
                    # per_material_only: 2 passes (mat_wood, mat_lace)
                    adapter_passes = per_mat_count
                elif has_global:
                    # global_only: 1 guard isolate covering all passes
                    adapter_passes = 1

                if adapter_passes > 0:
                    applied["reference_image_applied"] = True
                    applied["reference_image_method"] = "instantstyle"
                    if simulate_ip_adapter_hooks:
                        for _ in range(adapter_passes):
                            self._pipe.load_ip_adapter("h94/IP-Adapter")
                            self._pipe.to(device="cuda", dtype="bf16")
                            self._pipe.set_ip_adapter_scale(0.7)
                            self._pipe.unload_ip_adapter()
                    elif extra_wall_sleep_s > 0:
                        time.sleep(extra_wall_sleep_s * adapter_passes)
                else:
                    applied["reference_image_applied"] = False
                    applied["reference_image_method"] = None

                alloc_mb = 11423.26 if adapter_passes > 0 else 7222.2
                resv_mb = 13084.0 if adapter_passes > 0 else 8300.0
                applied["backend"] = "diffusers"
                applied["timing_method"] = "cuda_event"
                applied["peak_vram_allocated_mb"] = alloc_mb
                applied["peak_vram_reserved_mb"] = resv_mb
                return InferenceOutput(
                    image=out.image,
                    gpu_ms=fake_gpu_ms,
                    timing_method="cuda_event",
                    peak_vram_allocated_mb=alloc_mb,
                    peak_vram_reserved_mb=resv_mb,
                    steps_executed=out.steps_executed,
                    applied_settings=applied,
                    warnings=out.warnings,
                    switch_ms=out.switch_ms,
                    mode_switched=out.mode_switched,
                    weights_reloaded=False,
                )

        return _FakeDiffusersEngine

    def test_issue74_mocked_diffusers_resolves_hf_revisions_and_partial_aux(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i74_diffusers_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run_full"

            fake_cls = self._make_fake_engine_class(load_taesdxl=True, load_lcm_lora=True)
            with (
                mock.patch.object(mod74, "DiffusersInferenceEngine", fake_cls),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res = mod74.run_material_fidelity_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    modes=("preview",),
                    strengths=(0.35, 0.75),
                    warmup=False,
                    output_dir=out_dir,
                    cache_dir=hub,
                )

            m = res["manifest"]
            self.assertIs(m["real_gpu_verified"], True)
            self.assertEqual(m["execution_mode"], "real_gpu")
            self.assertEqual(m["model_revision"], BASE_SHA)
            self.assertEqual(m["peak_vram_allocated_mb"], 7222.2)
            self.assertEqual(m["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"], LCM_SHA)
            self.assertIs(m["auxiliary_model_revisions"]["lcm_lora_sdxl"]["loaded"], True)
            self.assertEqual(m["auxiliary_model_revisions"]["taesdxl"]["revision"], TAE_SHA)
            self.assertIs(m["auxiliary_model_revisions"]["taesdxl"]["loaded"], True)
            # IP-Adapter is NOT loaded in #74 -> strictly None / False
            self.assertIsNone(m["auxiliary_model_revisions"]["ip_adapter"]["revision"])
            self.assertIs(m["auxiliary_model_revisions"]["ip_adapter"]["loaded"], False)
            self.assertCompletePngArtifactManifest(out_dir, m)

            # Unloaded TAESDXL must report loaded=False and revision=None
            out_partial = root / "run_partial"
            fake_no_tae = self._make_fake_engine_class(load_taesdxl=False, load_lcm_lora=True)
            with (
                mock.patch.object(mod74, "DiffusersInferenceEngine", fake_no_tae),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res_p = mod74.run_material_fidelity_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    modes=("preview",),
                    strengths=(0.55,),
                    warmup=False,
                    output_dir=out_partial,
                    cache_dir=hub,
                )
            aux_p = res_p["manifest"]["auxiliary_model_revisions"]
            self.assertEqual(aux_p["lcm_lora_sdxl"]["revision"], LCM_SHA)
            self.assertIs(aux_p["taesdxl"]["loaded"], False)
            self.assertIsNone(aux_p["taesdxl"]["revision"])

    def test_issue77_mocked_diffusers_resolves_hf_revisions_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i77_diffusers_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run"

            fake_cls = self._make_fake_engine_class(load_taesdxl=True, load_lcm_lora=True)
            with (
                mock.patch.object(mod77, "DiffusersInferenceEngine", fake_cls),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res = mod77.run_interior_alpha_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    modes=("finish",),
                    interior_alpha_modes=("preserve", "auto"),
                    warmup=False,
                    output_dir=out_dir,
                    cache_dir=hub,
                )

            m = res["manifest"]
            self.assertIs(m["real_gpu_verified"], True)
            self.assertEqual(m["model_revision"], BASE_SHA)
            self.assertEqual(m["auxiliary_model_revisions"]["lcm_lora_sdxl"]["revision"], LCM_SHA)
            self.assertEqual(m["auxiliary_model_revisions"]["taesdxl"]["revision"], TAE_SHA)
            self.assertIs(m["auxiliary_model_revisions"]["ip_adapter"]["loaded"], False)
            self.assertIsNone(m["auxiliary_model_revisions"]["ip_adapter"]["revision"])
            self.assertEqual(m["peak_vram_allocated_mb"], 7222.2)
            self.assertCompletePngArtifactManifest(out_dir, m)

    def test_issue79_mocked_diffusers_instruments_ip_adapter_overhead_and_revisions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i79_diffusers_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run"

            fake_cls = self._make_fake_engine_class(
                load_taesdxl=True,
                load_lcm_lora=True,
                simulate_ip_adapter_hooks=True,
                ip_load_sleep_s=0.015,
                ip_to_sleep_s=0.005,
                ip_unload_sleep_s=0.005,
                fake_gpu_ms=10.0,
            )
            with (
                mock.patch.object(mod79, "DiffusersInferenceEngine", fake_cls),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res = mod79.run_material_reference_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    reference_size=32,
                    modes=("preview",),
                    conditions=("none", "global_only", "per_material_only", "combined"),
                    warmup=False,
                    output_dir=out_dir,
                    cache_dir=hub,
                )

            m = res["manifest"]
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIs(m["real_gpu_verified"], True)
            self.assertEqual(m["model_revision"], BASE_SHA)

            aux = m["auxiliary_model_revisions"]
            self.assertEqual(aux["lcm_lora_sdxl"]["revision"], LCM_SHA)
            self.assertIs(aux["lcm_lora_sdxl"]["loaded"], True)
            self.assertEqual(aux["taesdxl"]["revision"], TAE_SHA)
            self.assertIs(aux["taesdxl"]["loaded"], True)
            self.assertEqual(aux["ip_adapter"]["revision"], IP_SHA)
            self.assertIs(aux["ip_adapter"]["loaded"], True)
            self.assertEqual(m["peak_vram_allocated_mb"], 11423.26)
            self.assertCompletePngArtifactManifest(out_dir, m)

            by_cond = {r["condition"]: r for r in m["records"]}
            self.assertEqual(by_cond["none"]["ip_adapter_load_calls"], 0)
            self.assertEqual(by_cond["none"]["adapter_overhead_ms"], 0.0)
            self.assertEqual(by_cond["none"]["adapter_overhead_source"], "none")

            self.assertEqual(by_cond["global_only"]["ip_adapter_load_calls"], 1)
            self.assertEqual(by_cond["global_only"]["ip_adapter_unload_calls"], 1)
            self.assertEqual(by_cond["global_only"]["adapter_overhead_source"], "ip_adapter_lifecycle_hooks")
            self.assertGreaterEqual(by_cond["global_only"]["adapter_overhead_ms"], 20.0)
            self.assertGreater(by_cond["global_only"]["wall_ms"], by_cond["global_only"]["gpu_ms"])

            self.assertEqual(by_cond["per_material_only"]["ip_adapter_load_calls"], 2)
            self.assertEqual(by_cond["per_material_only"]["ip_adapter_unload_calls"], 2)
            self.assertGreater(
                by_cond["per_material_only"]["adapter_overhead_ms"],
                by_cond["global_only"]["adapter_overhead_ms"],
            )

            self.assertEqual(by_cond["combined"]["ip_adapter_load_calls"], 3)
            self.assertEqual(by_cond["combined"]["ip_adapter_unload_calls"], 3)
            self.assertGreater(
                by_cond["combined"]["adapter_overhead_ms"],
                by_cond["per_material_only"]["adapter_overhead_ms"],
            )

            self.assertEqual(by_cond["post_clean_isolation_check"]["ip_adapter_load_calls"], 0)
            self.assertEqual(by_cond["post_clean_isolation_check"]["adapter_overhead_ms"], 0.0)
            self.assertIs(by_cond["post_clean_isolation_check"]["zero_state_leak"], True)
            self.assertIs(m["invariants"]["all_ip_adapter_loads_unloaded"], True)

            # Verify pipe hook wrappers were cleanly removed after instrumentation
            pipe = fake_cls.last_instance._pipe
            self.assertNotIn("load_ip_adapter", pipe.__dict__)
            self.assertNotIn("unload_ip_adapter", pipe.__dict__)
            self.assertNotIn("set_ip_adapter_scale", pipe.__dict__)
            self.assertNotIn("to", pipe.__dict__)

            # Verify summary.md reports all SHAs and overhead columns
            self.assertIn(BASE_SHA, summary)
            self.assertIn(LCM_SHA, summary)
            self.assertIn(TAE_SHA, summary)
            self.assertIn(IP_SHA, summary)
            self.assertIn("Adapter Overhead ms", summary)
            self.assertIn("3/3", summary)

    def test_issue79_conditions_none_only_keeps_ip_adapter_unloaded_and_wall_delta_math(self) -> None:
        # 1. Direct unit check of compute_adapter_overhead_fields on real A100 #79 numbers
        a100_fields = mod79.compute_adapter_overhead_fields(
            backend="diffusers",
            gpu_ms=2025.15,
            wall_ms=20177.96,
            reference_image_applied=True,
            stats=mod79.AdapterOverheadStats(),  # no pipe hooks -> falls back to wall-gpu delta
            none_wall_minus_gpu_ms=194.70,
        )
        self.assertEqual(a100_fields["wall_minus_gpu_ms"], 18152.81)
        self.assertEqual(a100_fields["wall_minus_gpu_delta_vs_none_ms"], 17958.11)
        self.assertEqual(a100_fields["adapter_overhead_ms"], 17958.11)
        self.assertEqual(a100_fields["adapter_overhead_source"], "wall_minus_gpu_delta_vs_none")

        # 2. Diffusers run with --conditions none must NOT mark ip_adapter as loaded
        with tempfile.TemporaryDirectory(prefix="assetink_i79_noneonly_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run"

            fake_cls = self._make_fake_engine_class(load_taesdxl=True, load_lcm_lora=True)
            with (
                mock.patch.object(mod79, "DiffusersInferenceEngine", fake_cls),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res = mod79.run_material_reference_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    reference_size=32,
                    modes=("preview",),
                    conditions=("none",),
                    include_post_clean=False,
                    warmup=False,
                    output_dir=out_dir,
                    cache_dir=hub,
                )
            aux = res["manifest"]["auxiliary_model_revisions"]
            self.assertEqual(aux["lcm_lora_sdxl"]["revision"], LCM_SHA)
            self.assertEqual(aux["taesdxl"]["revision"], TAE_SHA)
            self.assertIs(aux["ip_adapter"]["loaded"], False)
            self.assertIsNone(aux["ip_adapter"]["revision"])

    def test_issue79_preview_wall_budget_alert_and_hook_exception_cleanup(self) -> None:
        # 1. Verify hook attributes are restored cleanly even when pipe raises
        class _RaisingPipe:
            def load_ip_adapter(self, *args: Any, **kwargs: Any) -> None:
                raise RuntimeError("simulated load failure")

            def unload_ip_adapter(self) -> None:
                pass

            def set_ip_adapter_scale(self, scale: Any) -> None:
                pass

            def to(self, *args: Any, **kwargs: Any) -> "_RaisingPipe":
                return self

        fake_engine = types.SimpleNamespace(_pipe=_RaisingPipe())
        with self.assertRaises(RuntimeError):
            with mod79.instrument_ip_adapter_overhead(fake_engine) as st:
                fake_engine._pipe.load_ip_adapter("h94/IP-Adapter")
        self.assertEqual(st.load_calls, 1)
        self.assertNotIn("load_ip_adapter", fake_engine._pipe.__dict__)
        self.assertNotIn("unload_ip_adapter", fake_engine._pipe.__dict__)
        self.assertNotIn("set_ip_adapter_scale", fake_engine._pipe.__dict__)
        self.assertNotIn("to", fake_engine._pipe.__dict__)

        # 2. Verify granular engine_timings (#149 compatibility) when no per-pass load/unload hooks run
        granular = mod79.compute_adapter_overhead_fields(
            backend="diffusers",
            gpu_ms=1135.0,
            wall_ms=1280.0,
            reference_image_applied=True,
            stats=mod79.AdapterOverheadStats(),
            none_wall_minus_gpu_ms=100.0,
            engine_timings={
                "ip_adapter_load_ms": 0.0,
                "ip_adapter_attach_ms": 1.25,
                "ip_adapter_encode_ms": 0.75,
                "ip_adapter_detach_ms": 0.50,
            },
        )
        self.assertEqual(granular["adapter_overhead_source"], "engine_ip_adapter_timings")
        self.assertEqual(granular["adapter_overhead_ms"], 2.5)

        # 3. Verify 5s preview wall-budget alert when preview combined hits 20.18s wall time
        with tempfile.TemporaryDirectory(prefix="assetink_i79_5s_budget_") as td:
            root = Path(td)
            hub = root / "hf_hub"
            _populate_fake_hf_cache(hub)
            out_dir = root / "run"

            # Simulated perf_counter clock advancing by realistic A100 #79 wall deltas
            clock = [1000.0]

            def _fake_perf_counter() -> float:
                return clock[0]

            fake_cls = self._make_fake_engine_class(
                load_taesdxl=True,
                load_lcm_lora=True,
                simulate_ip_adapter_hooks=False,
                fake_gpu_ms=2025.15,
            )
            orig_gen = fake_cls.generate

            def _timed_gen(self_eng: Any, req: Any, *, cancel_event: Any) -> InferenceOutput:
                res_out = orig_gen(self_eng, req, cancel_event=cancel_event)
                if req.reference_image is not None:
                    # Simulate A100 combined wall time = 20,177.96 ms (20.18s > 5s!)
                    clock[0] += 20.17796
                else:
                    # Simulate A100 none wall time = 2,058.0 ms (< 5s)
                    clock[0] += 2.05800
                return res_out

            fake_cls.generate = _timed_gen
            with (
                mock.patch.object(mod79, "DiffusersInferenceEngine", fake_cls),
                mock.patch.object(mod79.time, "perf_counter", side_effect=_fake_perf_counter),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
            ):
                res = mod79.run_material_reference_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    reference_size=32,
                    modes=("preview",),
                    conditions=("none", "combined"),
                    include_post_clean=False,
                    warmup=False,
                    output_dir=out_dir,
                    cache_dir=hub,
                )

            m = res["manifest"]
            summary = (out_dir / "summary.md").read_text(encoding="utf-8")
            by_cond = {r["condition"]: r for r in m["records"]}
            self.assertIs(by_cond["none"]["within_5s_preview_wall_target"], True)
            self.assertIs(by_cond["combined"]["within_5s_preview_wall_target"], False)
            self.assertAlmostEqual(by_cond["combined"]["wall_ms"], 20177.96, places=1)
            self.assertAlmostEqual(by_cond["combined"]["wall_minus_gpu_ms"], 18152.81, places=1)
            self.assertGreater(by_cond["combined"]["adapter_overhead_ms"], 18000.0)
            self.assertEqual(
                m["overhead_summary"]["by_mode"]["preview"]["exceeds_5s_preview_wall_budget_conditions"],
                ["combined"],
            )
            self.assertIn("Exceeds 5s preview wall budget", summary)
            self.assertIn("20177.96", summary)


if __name__ == "__main__":
    unittest.main()
