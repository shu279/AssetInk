"""CPU `--dry-run` contract & schema regression tests for ALL tracked AssetInk experiment CLIs.

Covers all 14 Issue #73–#199 benchmark/compare CLIs individually plus all 5 Phase-1
SDXL baseline/comparison CLIs (19/19 tracked benchmark/compare CLIs under `experiments/`):
  - Issue #73:  `experiments/verify_jp_materials.py`
  - Issue #74:  `experiments/compare_material_fidelity.py`
  - Issue #75:  `experiments/compare_preview_detail.py`
  - Issue #76:  `experiments/compare_crop_detail.py`
  - Issue #77:  `experiments/compare_interior_alpha.py`
  - Issue #78:  `experiments/compare_material_models.py`
  - Issue #79:  `experiments/compare_material_reference.py`
  - Issue #86:  `experiments/compare_layout_synthesis.py`
  - Issue #108: `experiments/compare_streamdiffusion_live.py`
  - Issue #149: `experiments/benchmark_reference_latency.py`
  - Issue #156: `experiments/compare_scene_lighting_cohesion.py`
  - Issue #158: `experiments/benchmark_prompt_suggestions.py`
  - Issue #159: `experiments/compare_flux3_dual_gpu.py`
  - Issue #199: `experiments/compare_liquify_regeneration.py`
  - Phase-1 baselines: `sdxl_baseline.py` (#2), `compare_preview_finish.py` (#8),
    `compare_reference_style.py` (#7/#22), `benchmark_preview_speedup.py` (#47),
    `benchmark_quality_multidiffusion.py` (#48/#49)

Contract guarantees verified with Python 3.12 stdlib only (zero GPU, zero network,
zero writes outside `tempfile.TemporaryDirectory()`):
  1. Every tracked benchmark/compare CLI under `experiments/*.py` is registered and
     its `--help` exits 0 with clean usage text and empty stderr.
  2. Fast CPU `--dry-run` exits 0 and emits valid `manifest.json`, `summary.md`,
     and documented artifacts strictly inside a temporary directory (0 writes to
     `experiments/runs/`).
  3. Honesty & reproducibility (`plan-and-run-experiments`):
     - `real_gpu_verified` is strictly `False`, CPU execution/device markers are
       recorded (`device == "cpu"` or `"cpu-dry-run"`), and HF `model_revision` /
       auxiliary revisions stay `None` (or explicit non-SHA stub tags where legacy).
     - Records git commit SHA, command/arguments, deterministic seed(s), canvas
       resolution, and comparison conditions without fabricating GPU VRAM or CUDA
       event latencies.
     - Zero leaked secrets or credential file paths across all emitted text files,
       stdout, and stderr even when sentinel secret environment variables are set.
  4. Every emitted PNG and contact sheet has a valid PNG signature, valid `IHDR`
     chunk + CRC-32 on every chunk, valid decompressed `IDAT` payload matching
     expected dimensions, clean `IEND` terminator, and matching SHA-256 checksums.
  5. Deterministic PNG output across repeated runs and non-zero failure when
     `--backend diffusers --device cuda` is requested on a CPU-only host without
     faking `real_gpu_verified=True`.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/experiments/test_experiment_cli_contracts.py -v
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
from typing import Any, Mapping, Sequence
import zlib

from experiments.png_utils import write_png_file

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
EXPERIMENTS_RUNS_DIR = EXPERIMENTS_DIR / "runs"

# Helper/library modules and synthetic asset generator (not benchmark/compare CLIs)
NON_CLI_EXPERIMENT_MODULES = frozenset(
    {
        "__init__.py",
        "generate_test_assets.py",
        "hf_revision.py",
        "png_utils.py",
    }
)

EXPERIMENT_CLIS: dict[str, Path] = {
    "issue73_verify_jp_materials": EXPERIMENTS_DIR / "verify_jp_materials.py",
    "issue74_compare_material_fidelity": EXPERIMENTS_DIR / "compare_material_fidelity.py",
    "issue75_compare_preview_detail": EXPERIMENTS_DIR / "compare_preview_detail.py",
    "issue76_compare_crop_detail": EXPERIMENTS_DIR / "compare_crop_detail.py",
    "issue77_compare_interior_alpha": EXPERIMENTS_DIR / "compare_interior_alpha.py",
    "issue78_compare_material_models": EXPERIMENTS_DIR / "compare_material_models.py",
    "issue79_compare_material_reference": EXPERIMENTS_DIR / "compare_material_reference.py",
    "issue86_compare_layout_synthesis": EXPERIMENTS_DIR / "compare_layout_synthesis.py",
    "issue108_compare_streamdiffusion_live": EXPERIMENTS_DIR / "compare_streamdiffusion_live.py",
    "issue149_benchmark_reference_latency": EXPERIMENTS_DIR / "benchmark_reference_latency.py",
    "issue156_compare_scene_lighting_cohesion": (
        EXPERIMENTS_DIR / "compare_scene_lighting_cohesion.py"
    ),
    "issue158_benchmark_prompt_suggestions": EXPERIMENTS_DIR / "benchmark_prompt_suggestions.py",
    "issue159_compare_flux3_dual_gpu": EXPERIMENTS_DIR / "compare_flux3_dual_gpu.py",
    "issue199_compare_liquify_regeneration": (
        EXPERIMENTS_DIR / "compare_liquify_regeneration.py"
    ),
}

PHASE1_EXPERIMENT_CLIS: dict[str, Path] = {
    "issue2_sdxl_baseline": EXPERIMENTS_DIR / "sdxl_baseline.py",
    "issue8_compare_preview_finish": EXPERIMENTS_DIR / "compare_preview_finish.py",
    "issue22_compare_reference_style": EXPERIMENTS_DIR / "compare_reference_style.py",
    "issue47_benchmark_preview_speedup": EXPERIMENTS_DIR / "benchmark_preview_speedup.py",
    "issue48_49_benchmark_quality_multidiffusion": (
        EXPERIMENTS_DIR / "benchmark_quality_multidiffusion.py"
    ),
}

ALL_TRACKED_EXPERIMENT_CLIS: dict[str, Path] = {
    **PHASE1_EXPERIMENT_CLIS,
    **EXPERIMENT_CLIS,
}

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Sentinel secret values injected into every CLI subprocess env to verify zero leakage
SECRET_ENV_SENTINELS: dict[str, str] = {
    "HF_TOKEN": "hf_SentinelTokenDoNotLeak7375767886",
    "HUGGING_FACE_HUB_TOKEN": "hf_HubSentinelDoNotLeak7375767886",
    "GITHUB_TOKEN": "ghp_SentinelGitHubTokenDoNotLeak987654",
    "OPENAI_API_KEY": "sk-SentinelOpenAiKeyDoNotLeak11223344",
    "AWS_SECRET_ACCESS_KEY": "AwsSentinelSecretKeyDoNotLeak556677",
    "GOOGLE_APPLICATION_CREDENTIALS": "/etc/sentinel-creds/application_default_credentials.json",
}

# Patterns that must never appear in experiment manifests, summaries, or CLI streams
FORBIDDEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{16,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{16,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{25,}\b")),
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

TEXT_ARTIFACT_SUFFIXES = frozenset({".json", ".md", ".txt", ".csv", ".log"})


@dataclass(frozen=True)
class PngMetadata:
    width: int
    height: int
    bit_depth: int
    color_type: int
    file_size: int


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


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(SECRET_ENV_SENTINELS)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    return env


def _run_cli(
    script: Path,
    args: Sequence[str],
    *,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(script), *args],
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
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


def _parse_and_validate_png(path: Path) -> PngMetadata:
    """Strictly verify PNG signature, IHDR, CRCs, zlib IDAT dimensions, and IEND."""
    if not path.is_file():
        raise AssertionError(f"Expected PNG file does not exist: {path}")
    data = path.read_bytes()
    if len(data) < 33:
        raise AssertionError(f"PNG file too short ({len(data)} bytes): {path}")
    if data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature in {path}: {data[:8]!r}")

    pos = 8
    chunk_index = 0
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False

    while pos < len(data):
        if pos + 12 > len(data):
            raise AssertionError(f"Truncated PNG chunk header at offset {pos} in {path}")
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload_start = pos + 8
        payload_end = payload_start + length
        crc_end = payload_end + 4
        if crc_end > len(data):
            raise AssertionError(f"Truncated PNG chunk {ctype!r} in {path}")
        payload = data[payload_start:payload_end]
        expected_crc = struct.unpack(">I", data[payload_end:crc_end])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(
                f"CRC mismatch on chunk {ctype!r} in {path}: "
                f"expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )

        if chunk_index == 0:
            if ctype != b"IHDR" or length != 13:
                raise AssertionError(
                    f"First PNG chunk must be 13-byte IHDR in {path}, got {ctype!r} ({length} bytes)"
                )
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            if length != 0:
                raise AssertionError(f"IEND chunk must have 0 length in {path}, got {length}")
            saw_iend = True
            pos = crc_end
            break

        pos = crc_end
        chunk_index += 1

    if ihdr is None:
        raise AssertionError(f"Missing IHDR chunk in {path}")
    if not saw_iend:
        raise AssertionError(f"Missing IEND chunk in {path}")
    if pos != len(data):
        raise AssertionError(f"Trailing bytes after IEND in {path}: {len(data) - pos} bytes")
    if not idat_parts:
        raise AssertionError(f"Missing IDAT chunks in {path}")

    width, height, bit_depth, color_type, compression, filter_method, interlace = ihdr
    if width <= 0 or height <= 0:
        raise AssertionError(f"Invalid PNG dimensions {width}x{height} in {path}")
    if bit_depth != 8:
        raise AssertionError(f"Expected 8-bit PNG in {path}, got bit_depth={bit_depth}")
    if color_type not in (2, 6):
        raise AssertionError(f"Expected RGB(2) or RGBA(6) PNG in {path}, got color_type={color_type}")
    if (compression, filter_method, interlace) != (0, 0, 0):
        raise AssertionError(
            f"Unexpected PNG IHDR flags {(compression, filter_method, interlace)} in {path}"
        )

    channels = 3 if color_type == 2 else 4
    raw_scanlines = zlib.decompress(b"".join(idat_parts))
    expected_bytes = height * (1 + width * channels)
    if len(raw_scanlines) != expected_bytes:
        raise AssertionError(
            f"Decompressed IDAT size mismatch in {path}: "
            f"expected {expected_bytes} bytes for {width}x{height}x{channels}, got {len(raw_scanlines)}"
        )

    return PngMetadata(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_type=color_type,
        file_size=len(data),
    )


class _CliContractAssertionsMixin:
    """Shared contract assertions for honesty, secret hygiene, and git/PNG validation."""

    def assertNoSecretsOrCredentialsLeaked(
        self,
        out_dir: Path,
        proc: subprocess.CompletedProcess[str],
    ) -> None:
        sources: list[tuple[str, str]] = [
            ("stdout", proc.stdout),
            ("stderr", proc.stderr),
        ]
        for path in sorted(out_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in TEXT_ARTIFACT_SUFFIXES:
                sources.append((str(path.relative_to(out_dir)), path.read_text(encoding="utf-8")))

        for source_name, content in sources:
            for env_key, sentinel_val in SECRET_ENV_SENTINELS.items():
                self.assertNotIn(
                    sentinel_val,
                    content,
                    f"Leaked sentinel secret env '{env_key}' in {source_name}",
                )
            for pattern_name, pattern in FORBIDDEN_SECRET_PATTERNS:
                match = pattern.search(content)
                self.assertIsNone(
                    match,
                    f"Matched forbidden secret/credential pattern '{pattern_name}' "
                    f"in {source_name}: {match.group(0) if match else ''!r}",
                )

    def assertNonGpuDeviceDescriptor(self, device_name: str, context: str) -> None:
        self.assertIsInstance(device_name, str, f"{context}: device_name must be str")
        lower = device_name.lower()
        self.assertIn("cpu", lower, f"{context}: expected CPU device descriptor, got {device_name!r}")
        for forbidden in ("nvidia a100", "nvidia h100", "cuda:0", "a100-sxm", "h100-sxm"):
            self.assertNotIn(
                forbidden,
                lower,
                f"{context}: dry-run device descriptor must not claim {forbidden!r}: {device_name!r}",
            )

    def assertValidGitSha(self, sha: Any, context: str) -> None:
        self.assertIsInstance(sha, str, f"{context}: git SHA must be str, got {sha!r}")
        self.assertRegex(sha, GIT_SHA_RE, f"{context}: expected 40-char git SHA, got {sha!r}")

    def assertAuxiliaryRevisionsUnloadedOrNone(
        self,
        aux: Any,
        context: str,
    ) -> None:
        if aux is None:
            return
        self.assertIsInstance(aux, dict, f"{context}: auxiliary_model_revisions must be dict or None")
        for key, entry in aux.items():
            if not isinstance(entry, dict):
                continue
            if "revision" in entry:
                self.assertIsNone(
                    entry["revision"],
                    f"{context}.{key}.revision must be None on CPU dry-run",
                )
            if "model_revision" in entry:
                self.assertIsNone(
                    entry["model_revision"],
                    f"{context}.{key}.model_revision must be None on CPU dry-run",
                )
            if "loaded" in entry:
                self.assertIs(
                    entry["loaded"],
                    False,
                    f"{context}.{key}.loaded must be False on CPU dry-run",
                )

    def assertAllDiskPngsValidAndShaMatched(
        self,
        out_dir: Path,
        expected_sha_by_rel_path: Mapping[str, str],
        *,
        expected_dims_by_rel_path: Mapping[str, tuple[int, int]] | None = None,
        require_exact_parity: bool = True,
    ) -> dict[str, PngMetadata]:
        disk_pngs = {
            p.relative_to(out_dir).as_posix(): p for p in sorted(out_dir.rglob("*.png"))
        }
        self.assertGreater(len(disk_pngs), 0, f"No PNG files emitted under {out_dir}")
        if require_exact_parity:
            self.assertEqual(
                set(disk_pngs.keys()),
                set(expected_sha_by_rel_path.keys()),
                f"Disk PNG set mismatch vs manifest in {out_dir}",
            )

        parsed: dict[str, PngMetadata] = {}
        for rel_path, png_path in disk_pngs.items():
            info = _parse_and_validate_png(png_path)
            parsed[rel_path] = info
            if rel_path in expected_sha_by_rel_path:
                self.assertEqual(
                    _sha256_file(png_path),
                    expected_sha_by_rel_path[rel_path],
                    f"SHA-256 mismatch for {rel_path}",
                )
            if expected_dims_by_rel_path and rel_path in expected_dims_by_rel_path:
                self.assertEqual(
                    (info.width, info.height),
                    expected_dims_by_rel_path[rel_path],
                    f"Dimension mismatch for {rel_path}",
                )

        for rel_path, expected_sha in expected_sha_by_rel_path.items():
            self.assertIn(rel_path, disk_pngs, f"Manifest PNG missing on disk: {rel_path}")
            self.assertEqual(
                _sha256_file(disk_pngs[rel_path]),
                expected_sha,
                f"SHA-256 mismatch for manifest entry {rel_path}",
            )
        return parsed


class TestAllExperimentClisHelpContract(unittest.TestCase):
    """Contract 1: Every tracked experiment CLI is registered and `--help` exits 0."""

    def test_all_tracked_experiment_clis_are_registered(self) -> None:
        discovered = {
            p.name
            for p in EXPERIMENTS_DIR.glob("*.py")
            if p.name not in NON_CLI_EXPERIMENT_MODULES
        }
        registered = {p.name for p in ALL_TRACKED_EXPERIMENT_CLIS.values()}
        self.assertEqual(
            discovered,
            registered,
            "Every benchmark/compare CLI under experiments/*.py must be covered by contract tests",
        )
        self.assertEqual(len(EXPERIMENT_CLIS), 14)
        self.assertEqual(len(ALL_TRACKED_EXPERIMENT_CLIS), 19)

    def test_all_tracked_clis_help_exit_zero_with_clean_usage(self) -> None:
        items = list(ALL_TRACKED_EXPERIMENT_CLIS.items())
        for label, script in items:
            self.assertTrue(script.is_file(), f"Missing CLI script for {label}: {script}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            procs = list(pool.map(lambda item: _run_cli(item[1], ["--help"]), items))

        for (label, script), proc in zip(items, procs):
            with self.subTest(cli=label):
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{script.name} --help failed (rc={proc.returncode}): {proc.stderr}",
                )
                self.assertIn("usage:", proc.stdout.lower(), f"{script.name} --help missing usage:")
                self.assertIn("--dry-run", proc.stdout, f"{script.name} --help missing --dry-run")
                self.assertIn(
                    "--output-dir", proc.stdout, f"{script.name} --help missing --output-dir"
                )
                self.assertEqual(proc.stderr.strip(), "", f"{script.name} --help wrote to stderr")

        # Regression guard for Issue #158 --no-warmup help text alignment (#327)
        i158_help = _run_cli(EXPERIMENT_CLIS["issue158_benchmark_prompt_suggestions"], ["--help"])
        self.assertNotIn("treats repeat 1 as cold", i158_help.stdout.lower())
        self.assertIn("cold trial_count=0", i158_help.stdout)

    def test_material_models_list_candidates_emits_valid_catalog_json(self) -> None:
        proc = _run_cli(EXPERIMENT_CLIS["issue78_compare_material_models"], ["--list-candidates"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        catalog = json.loads(proc.stdout)
        self.assertIsInstance(catalog, list)
        self.assertGreaterEqual(len(catalog), 8)
        ids = {entry["candidate_id"] for entry in catalog}
        self.assertIn("sdxl_baseline", ids)
        self.assertIn("sdxl_tuned", ids)


class TestIssue73VerifyJpMaterialsContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/verify_jp_materials.py` (Issue #73)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i73_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue73_verify_jp_materials"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--modes",
                "preview",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"verify_jp_materials.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        for name in (
            "manifest.json",
            "summary.md",
            "input_sketch_3mat.png",
            "input_masks_overlay.png",
            "contact_sheet_preview.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_and_non_gpu_markers(self) -> None:
        m = self.manifest
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["execution_mode"], "cpu_stub_dry_run")
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue73.gpu_device_name")
        self.assertNotRegex(str(m.get("model_revision") or ""), GIT_SHA_RE)
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue73.auxiliary_model_revisions"
        )
        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertIn("cpu_stub_dry_run", self.summary_text)

    def test_reproducibility_and_comparison_schema(self) -> None:
        m = self.manifest
        self.assertEqual(m["schema_version"], "1.0")
        self.assertIn("#73", str(m["issue"]))
        self.assertTrue(m["timestamp_utc"])
        self.assertValidGitSha(m["git_sha"], "issue73.git_sha")
        self.assertIsInstance(m["git_dirty"], bool)
        self.assertIn("verify_jp_materials.py", m["command_line"])
        self.assertIn("--dry-run", m["command_line"])
        self.assertEqual(m["seed"], 42)
        self.assertEqual(m["canvas_size"], {"width": 64, "height": 64})
        self.assertEqual(m["global_prompt"], "")
        self.assertEqual(m["negative_prompt"], "")
        self.assertIsNone(m["reference_image"])

        preview = m["modes"]["preview"]
        conditions = preview["conditions"]
        self.assertEqual(len(conditions), 7)
        by_name = {c["name"]: c for c in conditions}
        self.assertTrue(
            by_name["three_mat_jp_translated_floral_lace"]["prompt_translations"]["mat_lace"][
                "translated"
            ]
        )
        self.assertFalse(
            by_name["three_mat_jp_raw_floral_lace"]["prompt_translations"]["mat_lace"]["translated"]
        )

        for cond in conditions:
            self.assertEqual(cond["transparent_bg_changed_pixels"], 0)
            self.assertEqual(cond["alpha_mismatched_pixels"], 0)
            self.assertIn("active_material_ids", cond["applied_settings"])
            self.assertIn("regional_conditioning_strategy", cond["applied_settings"])
            self.assertGreaterEqual(cond["wall_ms"], 0.0)
            self.assertGreaterEqual(cond["gpu_ms"], 0.0)

        comparisons = preview["comparisons"]
        self.assertEqual(
            set(comparisons.keys()),
            {
                "jp_i18n_floral_vs_plain_3mat",
                "en_floral_vs_plain_3mat",
                "jp_raw_vs_jp_i18n_floral_3mat",
                "jp_i18n_vs_en_floral_3mat",
                "single_vs_3mat_floral_lace",
                "single_mat_floral_vs_plain",
            },
        )
        self.assertEqual(comparisons["jp_i18n_floral_vs_plain_3mat"]["wood_interior_drift_l1_rgb"], 0.0)
        self.assertEqual(comparisons["jp_i18n_floral_vs_plain_3mat"]["metal_interior_drift_l1_rgb"], 0.0)

    def test_png_and_contact_sheet_validity_and_dimensions(self) -> None:
        for fname in ("input_sketch_3mat.png", "input_masks_overlay.png"):
            info = _parse_and_validate_png(self.out_dir / fname)
            self.assertEqual((info.width, info.height, info.color_type), (64, 64, 6))

        for cond in self.manifest["modes"]["preview"]["conditions"]:
            info = _parse_and_validate_png(self.out_dir / cond["output_png"])
            self.assertEqual((info.width, info.height, info.color_type), (64, 64, 6))

        # 8 panels (input + 7 conditions), tile_size=96, pad=8, header=20, crop_h=64 -> 840x204
        sheet_info = _parse_and_validate_png(self.out_dir / "contact_sheet_preview.png")
        self.assertEqual((sheet_info.width, sheet_info.height, sheet_info.color_type), (840, 204, 6))

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue75ComparePreviewDetailContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_preview_detail.py` (Issue #75)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i75_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue75_compare_preview_detail"],
            [
                "--dry-run",
                "--device",
                "cpu",
                "--flat-output",
                "--base-size",
                "64",
                "--high-size",
                "64",
                "--seed",
                "42",
                "--repeats",
                "1",
                "--no-warmup",
                "--tile-size",
                "64",
                "--conditions",
                "baseline_lcm_s6_cfg1p5_512_taesdxl,vae_full_lcm_s6_cfg1p5_512",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_preview_detail.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        for rel in (
            "manifest.json",
            "summary.md",
            "contact_sheet.png",
            "outputs/input_3mat_64_step1.png",
            "outputs/input_3mat_64_step2.png",
        ):
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing expected artifact: {rel}")

    def test_honesty_non_gpu_and_no_fabricated_vram_or_cuda_timings(self) -> None:
        m = self.manifest
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertTrue(m.get("disclaimer"))
        self.assertIn("NOT real", m["disclaimer"])

        gpu = m["gpu"]
        self.assertIs(gpu["available"], False)
        self.assertEqual(gpu["device"], "cpu-stub")
        self.assertNonGpuDeviceDescriptor(gpu["device_name"], "issue75.gpu.device_name")
        self.assertIsNone(gpu["gpu_policy_matched"])
        self.assertEqual(gpu["total_memory_bytes"], 0)
        self.assertIsNone(gpu["cuda_version"])
        self.assertIsNone(gpu["driver_version"])
        self.assertIsNone(m["model_revision"])
        self.assertIsNone(m["resolved_model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue75.auxiliary_model_revisions"
        )

        # Model load and every condition must report 0 GPU VRAM and stub perf_counter timing
        self.assertEqual(m["model_load"]["cold_base_load"]["gpu_memory_allocated_bytes"], 0)
        self.assertEqual(m["model_load"]["cold_base_load"]["gpu_memory_peak_bytes"], 0)
        for cond in m["conditions"]:
            self.assertEqual(cond["timings"]["timing_method"], "perf_counter_stub")
            self.assertEqual(cond["vram"]["peak_allocated_bytes"], 0)
            self.assertEqual(cond["vram"]["peak_allocated_mib"], 0.0)
            self.assertEqual(cond["vram"]["peak_reserved_bytes"], 0)
            self.assertEqual(cond["vram"]["peak_reserved_mib"], 0.0)

        self.assertIn("Real GPU Verified**: `False`", self.summary_text)
        self.assertIn("Execution Mode**: `dry_run`", self.summary_text)

    def test_reproducibility_and_condition_schema(self) -> None:
        m = self.manifest
        self.assertEqual(m["issue"], 75)
        self.assertEqual(m["schema_version"], 1)
        self.assertTrue(m["timestamp_utc"])
        self.assertValidGitSha(m["environment"]["git"]["commit"], "issue75.environment.git.commit")
        self.assertIn("compare_preview_detail.py", m["command"])
        self.assertIn("--dry-run", m["command"])

        cfg = m["config"]
        self.assertEqual(cfg["base_size"], 64)
        self.assertEqual(cfg["high_size"], 64)
        self.assertEqual(cfg["seed"], 42)
        self.assertEqual(cfg["backend"], "dry-run")
        self.assertEqual(cfg["device"], "cpu")
        self.assertEqual(cfg["lace_base_hex"], "#FFD4D4")
        self.assertEqual(m["counts"], {"total": 2, "succeeded": 2, "failed": 0})

        cond_ids = [c["condition_id"] for c in m["conditions"]]
        self.assertEqual(
            cond_ids,
            ["baseline_lcm_s6_cfg1p5_512_taesdxl", "vae_full_lcm_s6_cfg1p5_512"],
        )
        for cond in m["conditions"]:
            self.assertEqual(cond["status"], "ok")
            self.assertEqual(cond["invariants"]["transparent_bg_changed_pixels"], 0)
            self.assertEqual(cond["invariants"]["alpha_mismatched_pixels"], 0)
            self.assertEqual(cond["invariants"]["adjacent_wood_bleed_l1"], 0.0)
            self.assertEqual(cond["invariants"]["adjacent_metal_bleed_l1"], 0.0)
            summary = cond["detail_report"]["summary"]
            for metric in (
                "lace_high_freq_energy",
                "wood_directional_anisotropy",
                "metal_rim_specular_score",
                "contrast_pair_separability",
                "untouched_stability_score",
            ):
                self.assertIn(metric, summary)

    def test_png_and_contact_sheet_validity_and_dimensions(self) -> None:
        outputs_pngs = sorted((self.out_dir / "outputs").glob("*.png"))
        self.assertEqual(len(outputs_pngs), 8)  # 2 inputs + 2 conditions * 3 passes
        for p in outputs_pngs:
            info = _parse_and_validate_png(p)
            self.assertEqual((info.width, info.height, info.color_type), (64, 64, 6))

        sheet_path = self.out_dir / "contact_sheet.png"
        sheet_info = _parse_and_validate_png(sheet_path)
        layout = self.manifest["contact_sheet_layout"]
        self.assertEqual((sheet_info.width, sheet_info.height), (layout["width"], layout["height"]))
        self.assertEqual(sheet_info.color_type, 2)
        self.assertEqual(_sha256_file(sheet_path), layout["sha256"])

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue76CompareCropDetailContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_crop_detail.py` (Issue #76)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i76_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue76_compare_crop_detail"],
            [
                "--dry-run",
                "--size",
                "64",
                "--target-crop-size",
                "64",
                "--seed",
                "42",
                "--steps",
                "4",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_crop_detail.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_stdout_json_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_summary = json.loads(self.proc.stdout)
        self.assertEqual(cli_summary["execution_mode"], "dry_run")
        self.assertIs(cli_summary["real_gpu_verified"], False)
        for name in (
            "manifest.json",
            "summary.md",
            "input_fixture.png",
            "whole_canvas.png",
            "crop_detail.png",
            "crop_detail_lasso.png",
            "contact_sheet_crop_detail.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_and_no_fabricated_vram_or_cuda_timings(self) -> None:
        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["config"]["backend"], "stub")
        self.assertEqual(m["config"]["device"], "cpu")
        self.assertIs(m["config"]["dry_run"], True)
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue76.auxiliary_model_revisions"
        )

        backend_load = m["environment"]["backend_load"]
        self.assertIs(backend_load["real_gpu_verified"], False)
        self.assertNonGpuDeviceDescriptor(backend_load["device_name"], "issue76.backend_load")

        timings = m["timings"]
        self.assertEqual(timings["whole_canvas_timing_method"], "perf_counter_stub")
        self.assertIsNone(timings["peak_vram_allocated_mb"])
        self.assertIsNone(timings["peak_vram_reserved_mb"])

        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertIn("`dry_run`", self.summary_text)

    def test_reproducibility_invariants_and_wood_metal_boundary(self) -> None:
        m = self.manifest
        self.assertEqual(m["schema_version"], "crop_detail_compare_v1")
        self.assertEqual(m["issue"], 76)
        self.assertTrue(m["timestamp_utc"])
        self.assertValidGitSha(m["git"]["commit"], "issue76.git.commit")
        self.assertIn("compare_crop_detail.py", m["command"])
        self.assertIn("--dry-run", m["command"])

        cfg = m["config"]
        self.assertEqual(cfg["size"], 64)
        self.assertEqual(cfg["target_crop_size"], 64)
        self.assertEqual(cfg["seed"], 42)
        self.assertEqual(cfg["steps"], 4)
        self.assertIs(cfg["include_wood_metal"], True)

        inv = m["invariants"]
        self.assertIs(inv["all_invariants_passed"], True)
        self.assertEqual(inv["outside_material_changed_pixels"], 0)
        self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
        self.assertEqual(inv["transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv["alpha_mismatched_pixels"], 0)
        self.assertIs(inv["base_image_mutated"], False)
        self.assertEqual(inv["unrelated_regions_changed_pixels"], 0)

        self.assertEqual(
            set(m["region_comparison"].keys()),
            {"wide_band", "narrow_band", "edge_band", "fitting_a", "fitting_b"},
        )
        self.assertIsNotNone(m["wood_metal_boundary"])
        self.assertEqual(m["wood_metal_boundary"]["wood_side_changed_pixels"], 0)

    def test_png_validity_dimensions_and_sha256_integrity(self) -> None:
        for key, fname in (
            ("input_fixture_png", "input_fixture.png"),
            ("whole_canvas_png", "whole_canvas.png"),
            ("crop_detail_png", "crop_detail.png"),
            ("crop_detail_lasso_png", "crop_detail_lasso.png"),
        ):
            path = self.out_dir / fname
            info = _parse_and_validate_png(path)
            self.assertEqual((info.width, info.height, info.color_type), (64, 64, 6))
            self.assertEqual(_sha256_file(path), self.manifest["artifacts"][key]["sha256"])

        # panel=64, pad=12, header=26, inset_h=96, cols=3 -> 240x248 RGB
        sheet_path = self.out_dir / "contact_sheet_crop_detail.png"
        sheet_info = _parse_and_validate_png(sheet_path)
        self.assertEqual((sheet_info.width, sheet_info.height, sheet_info.color_type), (240, 248, 2))
        self.assertEqual(
            _sha256_file(sheet_path),
            self.manifest["artifacts"]["contact_sheet_png"]["sha256"],
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue78CompareMaterialModelsContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_material_models.py` (Issue #78)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_root: Path
    run_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    blind_key: dict[str, Any]
    blind_rubric: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i78_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_root = Path(cls._tmp.name) / "runs"
        cls.run_dir = cls.out_root / "contract-check"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue78_compare_material_models"],
            [
                "--dry-run",
                "--run-id",
                "contract-check",
                "--size",
                "48",
                "--seeds",
                "42",
                "--candidates",
                "sdxl_baseline",
                "sdxl_tuned",
                "--tracks",
                "jp_only",
                "--modes",
                "preview",
                "--layouts",
                "single",
                "adjacent_3mat",
                "--output-dir",
                str(cls.out_root),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_material_models.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.run_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.blind_key = json.loads((cls.run_dir / "blind_key.json").read_text(encoding="utf-8"))
        cls.blind_rubric = json.loads(
            (cls.run_dir / "blinded" / "blind_rubric.json").read_text(encoding="utf-8")
        )
        cls.summary_text = (cls.run_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_stdout_json_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_summary = json.loads(self.proc.stdout)
        self.assertEqual(cli_summary["status"], "ok")
        self.assertEqual(cli_summary["execution_mode"], "dry_run")
        self.assertIs(cli_summary["real_gpu_verified"], False)
        for rel in (
            "manifest.json",
            "summary.md",
            "blind_key.json",
            "blinded/blind_rubric.json",
            "blinded/contact_sheet_jp_only_preview.png",
            "fixtures/shared_reference_image.png",
        ):
            self.assertTrue((self.run_dir / rel).is_file(), f"Missing expected artifact: {rel}")

    def test_honesty_non_gpu_and_no_fabricated_vram(self) -> None:
        m = self.manifest
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertTrue(m.get("disclaimer"))
        self.assertIn("NOT real GPU", m["disclaimer"])

        gpu = m["gpu"]
        self.assertIs(gpu["available"], False)
        self.assertNonGpuDeviceDescriptor(gpu["device_name"], "issue78.gpu.device_name")
        self.assertIsNone(gpu["policy_matched"])
        self.assertIsNone(gpu["driver_version"])
        self.assertEqual(m["config"]["device"], "cpu")
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue78.auxiliary_model_revisions"
        )

        for cid, rec in m["candidates"].items():
            self.assertEqual(rec["status"], "ok", f"Candidate {cid} failed")
            self.assertIsNone(rec["model_revision"])
            self.assertIsNone(rec["peak_vram_allocated_mib"])
            self.assertIsNone(rec["peak_vram_reserved_mib"])
            mode_rec = rec["tracks"]["jp_only"]["modes"]["preview"]
            self.assertIsNone(mode_rec["peak_vram_allocated_mib"])
            self.assertIsNone(mode_rec["peak_vram_reserved_mib"])

        self.assertIn("Execution mode: `dry_run`", self.summary_text)
        self.assertIn("Real GPU verified: `False`", self.summary_text)

    def test_reproducibility_blinding_and_invariants(self) -> None:
        m = self.manifest
        self.assertEqual(m["schema_version"], "1.0")
        self.assertEqual(m["issue"], "#78")
        self.assertTrue(m["timestamp_utc"])
        self.assertValidGitSha(m["environment"]["git"]["commit"], "issue78.environment.git.commit")

        cfg = m["config"]
        self.assertEqual(cfg["size"], 48)
        self.assertEqual(cfg["seeds"], [42])
        self.assertEqual(cfg["candidates"], ["sdxl_baseline", "sdxl_tuned"])
        self.assertEqual(cfg["tracks"], ["jp_only"])
        self.assertEqual(cfg["modes"], ["preview"])
        self.assertEqual(cfg["layouts"], ["single", "adjacent_3mat"])
        self.assertIn("compare_material_models.py", cfg["reproduce_command"])
        self.assertIn("--dry-run", cfg["reproduce_command"])

        # Strict blinding separation: rubric under blinded/ must never reveal real candidate/model names
        self.assertEqual(set(self.blind_key["blind_ids"]), {"candidate_A", "candidate_B"})
        blind_to_cand = self.blind_key["blind_to_candidate"]
        cand_to_blind = self.blind_key["candidate_to_blind"]
        self.assertEqual(
            {entry["candidate_id"] for entry in blind_to_cand.values()},
            {"sdxl_baseline", "sdxl_tuned"},
        )
        self.assertEqual(set(cand_to_blind.keys()), {"sdxl_baseline", "sdxl_tuned"})
        self.assertEqual(set(cand_to_blind.values()), {"candidate_A", "candidate_B"})
        for bid, entry in blind_to_cand.items():
            self.assertEqual(cand_to_blind[entry["candidate_id"]], bid)
        self.assertIs(self.blind_rubric["blinded"], True)
        rubric_raw = (self.run_dir / "blinded" / "blind_rubric.json").read_text(encoding="utf-8")
        for leaked_model_name in ("sdxl_baseline", "sdxl_tuned", "stabilityai/"):
            self.assertNotIn(leaked_model_name, rubric_raw)

        # Tuning delta and strict RGBA/lasso invariants
        self.assertIn("jp_only:preview", m["comparison_deltas"]["tuned_sdxl_vs_baseline"])
        for rec in m["candidates"].values():
            inv = rec["tracks"]["jp_only"]["modes"]["preview"]["invariants"]
            self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
            self.assertEqual(inv["alpha_mismatch_pixels_total"], 0)
            self.assertEqual(inv["outside_lasso_changed_pixels_total"], 0)

    def test_png_validity_dimensions_and_sha256_integrity(self) -> None:
        fixture_pngs = sorted((self.run_dir / "fixtures").glob("*.png"))
        self.assertEqual(len(fixture_pngs), 12)  # 6 single + 5 adjacent_3mat + shared_reference_image
        for p in fixture_pngs:
            info = _parse_and_validate_png(p)
            self.assertEqual((info.width, info.height, info.color_type), (48, 48, 6))

        for rec in self.manifest["candidates"].values():
            for case_rec in rec["tracks"]["jp_only"]["modes"]["preview"]["cases"]:
                out_png = self.run_dir / case_rec["blinded_output_path"]
                info = _parse_and_validate_png(out_png)
                self.assertEqual((info.width, info.height, info.color_type), (48, 48, 6))
                self.assertEqual(_sha256_file(out_png), case_rec["output_sha256"])

        # row_label_w=96, pad=8, header_h=20, thumb=48, 10 cols x 3 rows -> 664x236 RGB
        sheet_info = _parse_and_validate_png(
            self.run_dir / "blinded" / "contact_sheet_jp_only_preview.png"
        )
        self.assertEqual((sheet_info.width, sheet_info.height, sheet_info.color_type), (664, 236, 2))

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.run_dir, self.proc)


class TestIssue86CompareLayoutSynthesisContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_layout_synthesis.py` (Issue #86)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i86_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue86_compare_layout_synthesis"],
            [
                "--dry-run",
                "--size",
                "128",
                "--seeds",
                "42",
                "--modes",
                "preview",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_layout_synthesis.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        for name in (
            "manifest.json",
            "summary.md",
            "contact_sheet_preview_seed42.png",
            "out_preview_seed42_bottle.png",
            "out_preview_seed42_crystal.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_and_no_fabricated_vram(self) -> None:
        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue86.gpu_device_name")
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue86.auxiliary_model_revisions"
        )
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])

        seed_rec = m["results_by_mode"]["preview"]["seeds"][0]
        self.assertIsNone(seed_rec["peak_vram_allocated_mb"])
        self.assertIsNone(seed_rec["peak_vram_reserved_mb"])

        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertIn("`dry_run`", self.summary_text)
        self.assertIn("[!NOTE]", self.summary_text)

    def test_reproducibility_suites_and_safety_invariants(self) -> None:
        m = self.manifest
        self.assertEqual(m["schema_version"], "1.0")
        self.assertIn("#86", str(m["issue"]))
        self.assertTrue(m["timestamp_utc"])
        self.assertValidGitSha(m["git_sha"], "issue86.git_sha")
        self.assertIsInstance(m["git_dirty"], bool)
        self.assertIn("compare_layout_synthesis.py", m["command_line"])
        self.assertIn("--dry-run", m["command_line"])
        self.assertEqual(m["canvas_size"], {"width": 128, "height": 128})
        self.assertEqual(m["seeds"], [42])
        self.assertEqual(m["modes"], ["preview"])
        self.assertIn("guidance_config", m)
        self.assertIn("conflict_policy", m)

        inv = m["invariants"]
        self.assertEqual(inv["outside_lasso_max_changed_pixels"], 0)
        self.assertEqual(inv["neighbor_crystal_max_changed_pixels"], 0)
        self.assertEqual(inv["protected_sibling_max_changed_pixels"], 0)
        self.assertEqual(inv["invalid_transparent_max_pixels"], 0)
        self.assertIs(inv["all_painted_color_beat_red_ref"], True)
        self.assertGreater(inv["min_bottle_protruding_pixels"], 0)
        self.assertGreater(inv["min_mug_carved_hole_pixels"], 0)

        seeds = m["results_by_mode"]["preview"]["seeds"]
        self.assertEqual(len(seeds), 1)
        seed_rec = seeds[0]
        self.assertEqual(seed_rec["seed"], 42)
        for suite_key in (
            "suite_1_text_contrast",
            "suite_2_reference_contrast",
            "suite_3_hand_drawn_perturbations",
            "suite_4_isolation_and_holes",
        ):
            self.assertIn(suite_key, seed_rec)
        self.assertEqual(
            seed_rec["suite_4_isolation_and_holes"]["selective_regen_dirty_ids"],
            ["mat_potion"],
        )

    def test_png_and_contact_sheet_validity_and_dimensions(self) -> None:
        for fname in ("out_preview_seed42_bottle.png", "out_preview_seed42_crystal.png"):
            info = _parse_and_validate_png(self.out_dir / fname)
            self.assertEqual((info.width, info.height, info.color_type), (128, 128, 6))

        # 9 panels, tile_size=min(160, max(96, 128//2))=96, pad=8, header_h=18 -> 944x130 RGBA
        sheet_info = _parse_and_validate_png(self.out_dir / "contact_sheet_preview_seed42.png")
        self.assertEqual((sheet_info.width, sheet_info.height, sheet_info.color_type), (944, 130, 6))

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue74CompareMaterialFidelityContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_material_fidelity.py` (Issue #74)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i74_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue74_compare_material_fidelity"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--modes",
                "preview",
                "--strengths",
                "0.55",
                "--no-warmup",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_material_fidelity.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        for name in (
            "manifest.json",
            "summary.md",
            "input_3mat.png",
            "sweep_preview_str_0.55.png",
            "contact_sheet_issue74.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_and_provenance(self) -> None:
        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue74.auxiliary_model_revisions"
        )
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue74.gpu_device_name")
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertValidGitSha(m["git_sha"], "issue74.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_parity_exact"], True)
        self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
        self.assertEqual(inv["alpha_mismatched_pixels_total"], 0)

        png_entries = self.manifest["artifacts"]["png_files"]
        expected_sha = {e["path"]: e["sha256"] for e in png_entries}
        expected_dims = {e["path"]: (e["width"], e["height"]) for e in png_entries}
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue77CompareInteriorAlphaContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_interior_alpha.py` (Issue #77)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i77_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue77_compare_interior_alpha"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--modes",
                "preview",
                "--no-warmup",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_interior_alpha.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        for name in (
            "manifest.json",
            "summary.md",
            "input_4mat.png",
            "alpha_preview_preserve.png",
            "alpha_preview_auto.png",
            "contact_sheet_issue77_backgrounds.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_and_provenance(self) -> None:
        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue77.auxiliary_model_revisions"
        )
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue77.gpu_device_name")
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertValidGitSha(m["git_sha"], "issue77.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_opaque_materials_zero_holes"], True)
        self.assertIs(inv["all_preserve_mode_zero_alpha_drift"], True)
        self.assertIs(inv["all_overall_fringe_passed"], True)
        self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
        self.assertEqual(inv["non_canonical_transparent_pixels_total"], 0)

        png_entries = self.manifest["artifacts"]["png_files"]
        expected_sha = {e["path"]: e["sha256"] for e in png_entries}
        expected_dims = {e["path"]: (e["width"], e["height"]) for e in png_entries}
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue79CompareMaterialReferenceContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_material_reference.py` (Issue #79)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i79_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue79_compare_material_reference"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--modes",
                "preview",
                "--conditions",
                "none",
                "global_only",
                "--no-warmup",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_material_reference.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        for name in (
            "manifest.json",
            "summary.md",
            "input_3mat.png",
            "ref_preview_none.png",
            "ref_preview_global_only.png",
            "ref_preview_post_clean.png",
            "contact_sheet_issue79.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_and_provenance(self) -> None:
        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue79.auxiliary_model_revisions"
        )
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue79.gpu_device_name")
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertValidGitSha(m["git_sha"], "issue79.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_post_clean_zero_state_leak"], True)
        self.assertIs(inv["all_ip_adapter_loads_unloaded"], True)
        self.assertEqual(inv["transparent_bg_changed_pixels_total"], 0)
        self.assertEqual(inv["alpha_mismatched_pixels_total"], 0)

        png_entries = self.manifest["artifacts"]["png_files"]
        expected_sha = {e["path"]: e["sha256"] for e in png_entries}
        expected_dims = {e["path"]: (e["width"], e["height"]) for e in png_entries}
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue108CompareStreamDiffusionLiveContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_streamdiffusion_live.py` (Issue #108)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i108_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue108_compare_streamdiffusion_live"],
            [
                "--dry-run",
                "--size",
                "64",
                "--histories",
                "wood_metal",
                "--repeats",
                "1",
                "--no-warmup",
                "--skip-external-probe",
                "--json-summary",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_streamdiffusion_live.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["status"], "completed")
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        for rel in (
            "manifest.json",
            "summary.md",
            "contact_sheet.png",
            "contact_sheet_64.png",
            "outputs/res_64/wood_metal_input_final.png",
            "outputs/res_64/wood_metal_C_stream_batch_final.png",
        ):
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing expected artifact: {rel}")

    def test_honesty_non_gpu_and_provenance(self) -> None:
        m = self.manifest
        self.assertEqual(m["issue"], 108)
        self.assertEqual(m["status"], "completed")
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["parameters"]["backend"], "stub")
        self.assertEqual(m["parameters"]["device"], "cpu")
        self.assertIs(m["gpu"]["available"], False)
        self.assertNonGpuDeviceDescriptor(m["gpu"]["device_name"], "issue108.gpu.device_name")
        self.assertIsNone(m["gpu"]["gpu_policy_matched"])
        self.assertEqual(m["gpu"]["total_memory_bytes"], 0)
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue108.auxiliary_model_revisions"
        )
        self.assertValidGitSha(m["environment"]["git"]["commit"], "issue108.environment.git.commit")
        self.assertIn("real_gpu_verified=false", self.summary_text.lower())

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_invariants_passed"], True)
        self.assertEqual(inv["final_frame_missing_count"], 0)
        self.assertEqual(inv["cross_layer_leak_count"], 0)
        self.assertEqual(inv["stale_rollback_count"], 0)
        self.assertEqual(inv["thin_or_eraser_frames_skipped"], 0)

        png_entries = self.manifest["artifacts"]["png_files"]
        expected_sha = {e["relative_path"]: e["sha256"] for e in png_entries}
        self.assertAllDiskPngsValidAndShaMatched(self.out_dir, expected_sha)
        self.assertEqual(
            _sha256_file(self.out_dir / "contact_sheet.png"),
            self.manifest["artifacts"]["contact_sheet_sha256"],
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue149BenchmarkReferenceLatencyContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/benchmark_reference_latency.py` (Issue #149)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i149_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue149_benchmark_reference_latency"],
            [
                "--dry-run",
                "--size",
                "64",
                "--repeats",
                "1",
                "--seed",
                "42",
                "--mode",
                "preview",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"benchmark_reference_latency.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        for rel in (
            "manifest.json",
            "summary.md",
            "contact_sheet.png",
            "inputs/sketch_single_stroke00.png",
            "outputs/no_ref_first.png",
            "outputs/cycle_global_clear_ref.png",
        ):
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing expected artifact: {rel}")

    def test_honesty_non_gpu_and_provenance(self) -> None:
        m = self.manifest
        self.assertEqual(m["issue"], "#149")
        self.assertEqual(m["execution_mode"], "cpu_stub_dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIs(m["gpu"]["available"], False)
        self.assertEqual(m["gpu"]["device"], "cpu")
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue149.gpu_device_name")
        self.assertIsNone(m["model_revision"])
        self.assertIsNone(m["auxiliary_model_revisions"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertValidGitSha(m["git_sha"], "issue149.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["fixed_conditions_verified"], True)
        self.assertEqual(inv["multi_material_control_bleed_changed_pixels"], 0)
        self.assertEqual(inv["replace_clear_material_residual_changed_pixels"], 0)
        self.assertEqual(inv["replace_clear_global_residual_changed_pixels"], 0)

        png_entries = self.manifest["artifacts"]["png_files"]
        expected_sha = {e["path"]: e["sha256"] for e in png_entries}
        expected_dims = {e["path"]: (e["width"], e["height"]) for e in png_entries}
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue156CompareSceneLightingCohesionContract(
    _CliContractAssertionsMixin, unittest.TestCase
):
    """Contract suite for `experiments/compare_scene_lighting_cohesion.py` (Issue #156)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i156_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue156_compare_scene_lighting_cohesion"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--steps",
                "4",
                "--mode",
                "preview",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_scene_lighting_cohesion.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["status"], "ok")
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        self.assertEqual(cli_json["device"], "cpu")
        self.assertIsNone(cli_json["model_revision"])
        for name in (
            "manifest.json",
            "summary.md",
            "input_apothecary_sketch.png",
            "out_warm_left_no_ref.png",
            "out_cool_right_no_ref.png",
            "out_global_ref_cleared.png",
            "contact_sheet_scene_cohesion.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_and_provenance(self) -> None:
        m = self.manifest
        self.assertIn("#156", str(m["issue"]))
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertIsNone(m["auxiliary_model_revisions"])
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue156.gpu_device_name")
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertIsNone(m["peak_vram_allocated_mb"])
        self.assertIsNone(m["peak_vram_reserved_mb"])
        self.assertValidGitSha(m["git_sha"], "issue156.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_prompts_within_clip_77_tokens"], True)
        self.assertEqual(inv["max_transparent_bg_changed_pixels"], 0)
        self.assertEqual(inv["max_alpha_mismatched_pixels"], 0)
        self.assertEqual(inv["lasso_outside_changed_pixels"], 0)
        self.assertIs(inv["zero_residual_ref_leak_after_clear"], True)
        self.assertIs(inv["ip_adapter_cleanup_verified"], True)
        self.assertIs(inv["all_objects_direction_reversed_warm_to_cool"], True)
        self.assertIs(inv["all_objects_temperature_shifted_cooler"], True)
        self.assertIs(inv["all_objects_base_hue_preserved"], True)

        expected_sha: dict[str, str] = {}
        expected_dims: dict[str, tuple[int, int]] = {}
        for entry in self.manifest["artifacts"].values():
            if isinstance(entry, dict) and str(entry.get("path", "")).endswith(".png"):
                expected_sha[entry["path"]] = entry["sha256"]
                expected_dims[entry["path"]] = (entry["width"], entry["height"])
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue158BenchmarkPromptSuggestionsContract(
    _CliContractAssertionsMixin, unittest.TestCase
):
    """Contract suite for `experiments/benchmark_prompt_suggestions.py` (Issue #158)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i158_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue158_benchmark_prompt_suggestions"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--repeats",
                "1",
                "--no-warmup",
                "--conditions",
                "no_suggestions,input_priority",
                "--json-summary",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"benchmark_prompt_suggestions.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["status"], "ok")
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        for name in (
            "manifest.json",
            "summary.md",
            "input_sketch.png",
            "preview_no_suggestions.png",
            "finish_no_suggestions.png",
            "preview_input_priority.png",
            "finish_input_priority.png",
            "contact_sheet_gpu_sharing.png",
        ):
            self.assertTrue((self.out_dir / name).is_file(), f"Missing expected artifact: {name}")

    def test_honesty_non_gpu_provenance_and_no_warmup_semantics(self) -> None:
        m = self.manifest
        self.assertEqual(m["issue"], 158)
        self.assertEqual(m["status"], "ok")
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["config"]["backend"], "stub")
        self.assertEqual(m["config"]["device"], "cpu")
        self.assertIs(m["config"]["warmup"], False)
        self.assertIs(m["gpu"]["available"], False)
        self.assertNonGpuDeviceDescriptor(m["gpu"]["device_name"], "issue158.gpu.device_name")
        self.assertIsNone(m["gpu"]["policy_matched"])
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue158.auxiliary_model_revisions"
        )
        self.assertValidGitSha(m["git_sha"], "issue158.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

        # Verify --no-warmup exact semantics: dedicated cold trial 0 skipped, all repeats under warm
        for cond in ("no_suggestions", "input_priority"):
            c = m["conditions"][cond]
            self.assertEqual(c["cold"]["trial_count"], 0)
            self.assertEqual(c["warm"]["trial_count"], 1)
            self.assertIsNone(c["peak_vram_allocated_mb"])
            self.assertIsNone(c["peak_vram_reserved_mb"])

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_invariants_passed"], True)
        self.assertEqual(inv["total_failure_count"], 0)
        self.assertEqual(inv["manual_finish_cancelled_count"], 0)
        self.assertIs(inv["all_disabled_auto_preview_respected"], True)
        self.assertIs(inv["quality_checks_passed"], True)

        expected_sha: dict[str, str] = {}
        expected_dims: dict[str, tuple[int, int]] = {}
        for entry in self.manifest["artifacts"].values():
            if isinstance(entry, dict) and str(entry.get("path", "")).endswith(".png"):
                expected_sha[entry["path"]] = entry["sha256"]
                if "width" in entry and "height" in entry:
                    expected_dims[entry["path"]] = (entry["width"], entry["height"])
                else:
                    expected_dims[entry["path"]] = (64, 64)
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue159CompareFlux3DualGpuContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_flux3_dual_gpu.py` (Issue #159)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i159_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue159_compare_flux3_dual_gpu"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seeds",
                "42",
                "--fixtures",
                "wood_metal_prop",
                "--ref-conditions",
                "no_ref",
                "--tracks",
                "sdxl_1gpu_baseline,flux3_2gpu_concurrent",
                "--concurrent-finish-delay-ms",
                "1",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_flux3_dual_gpu.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["status"], "ok")
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        self.assertIs(cli_json["all_invariants_passed"], True)
        for rel in (
            "manifest.json",
            "summary.md",
            "blind_key.json",
            "blinded/blind_rubric.json",
            "blinded/contact_sheet_blind.png",
        ):
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing expected artifact: {rel}")

    def test_honesty_non_gpu_provenance_and_blinding(self) -> None:
        m = self.manifest
        self.assertIn("#159", str(m["issue"]))
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue159.auxiliary_model_revisions"
        )
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue159.gpu_device_name")
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertValidGitSha(m["git_sha"], "issue159.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)

        rubric_raw = (self.out_dir / "blinded" / "blind_rubric.json").read_text(encoding="utf-8")
        for leaked in ("sdxl_1gpu_baseline", "flux3_2gpu_concurrent", "black-forest-labs/"):
            self.assertNotIn(leaked, rubric_raw)

    def test_invariants_png_crc_and_sha256(self) -> None:
        inv = self.manifest["invariants"]
        self.assertIs(inv["all_invariants_passed"], True)
        self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
        self.assertEqual(inv["other_layer_changed_pixels"], 0)
        self.assertEqual(inv["uncommitted_base_changed_pixels"], 0)
        self.assertEqual(inv["lace_transparent_hole_mismatches"], 0)
        self.assertEqual(inv["stale_response_overwrites"], 0)
        self.assertEqual(inv["project_switch_leaks"], 0)
        self.assertIs(inv["cancellation_passed"], True)
        self.assertIs(inv["single_gpu_failover_passed"], True)

        by_path = self.manifest["artifacts"]["by_path"]
        expected_sha = {rel: entry["sha256"] for rel, entry in by_path.items()}
        expected_dims = {rel: (entry["width"], entry["height"]) for rel, entry in by_path.items()}
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestIssue199CompareLiquifyRegenerationContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for `experiments/compare_liquify_regeneration.py` (Issue #199)."""

    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i199_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            EXPERIMENT_CLIS["issue199_compare_liquify_regeneration"],
            [
                "--dry-run",
                "--size",
                "64",
                "--seed",
                "42",
                "--mode",
                "preview",
                "--output-dir",
                str(cls.out_dir),
            ],
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_liquify_regeneration.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")

    def test_exit_code_and_required_files(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr)
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        cli_json = json.loads(self.proc.stdout)
        self.assertEqual(cli_json["issue"], "#199")
        self.assertEqual(cli_json["execution_mode"], "dry_run")
        self.assertIs(cli_json["real_gpu_verified"], False)
        for rel in (
            "manifest.json",
            "summary.md",
            "initial_sketch.png",
            "before_mask_overlay.png",
            "reference_style.png",
            "before_warp_gen.png",
            "after_warp_input.png",
            "after_warp_mask_overlay.png",
            "after_warp_regen.png",
            "contact_sheet_liquify_regen.png",
        ):
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing expected artifact: {rel}")

    def test_honesty_and_non_gpu_markers(self) -> None:
        m = self.manifest
        self.assertEqual(m["issue"], "#199")
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["backend"], "stub")
        self.assertEqual(m["device"], "cpu")
        self.assertIsNone(m["model_revision"])
        self.assertAuxiliaryRevisionsUnloadedOrNone(
            m.get("auxiliary_model_revisions"), "issue199.auxiliary_model_revisions"
        )
        self.assertNonGpuDeviceDescriptor(m["gpu_device_name"], "issue199.gpu_device_name")
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertValidGitSha(m["git_sha"], "issue199.git_sha")
        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertIn("Execution Mode**: `dry_run`", self.summary_text)

    def test_reproducibility_and_metrics_schema(self) -> None:
        m = self.manifest
        self.assertEqual(m["schema_version"], "1.0")
        self.assertTrue(m["timestamp_utc"])
        self.assertIn("compare_liquify_regeneration.py", m["command_line"])
        self.assertIn("--dry-run", m["command_line"])
        self.assertEqual(m["canvas_size"], {"width": 64, "height": 64})

        gen_params = m["generation_params"]
        self.assertEqual(gen_params["seed"], 42)
        self.assertEqual(gen_params["mode"], "preview")
        self.assertTrue(gen_params["identical_params_before_and_after"])
        self.assertTrue(gen_params["with_reference"])

        metrics = m["metrics"]
        self.assertGreater(metrics["neck_elongation_input_px"], 0)
        self.assertGreater(metrics["neck_elongation_regen_px"], 0)
        self.assertGreater(metrics["waist_narrowing_input_px"], 0)
        self.assertGreater(metrics["waist_narrowing_regen_px"], 0)
        self.assertGreater(metrics["mask_neck_elongation_px"], 0)
        self.assertGreater(metrics["mask_waist_narrowing_px"], 0)
        self.assertTrue(metrics["semantic_mask_valid_ids_only"])
        self.assertTrue(set(metrics["warped_mask_unique_ids"]) <= {0, 1, 2, 3})
        self.assertEqual(metrics["warped_alpha_zero_mask_nonzero"], 0)
        self.assertEqual(metrics["non_canonical_transparent_pixels"], 0)

    def test_png_crc_and_sha256(self) -> None:
        by_path = self.manifest["artifacts"]["by_path"]
        expected_sha = {rel: entry["sha256"] for rel, entry in by_path.items()}
        expected_dims = {rel: (entry["width"], entry["height"]) for rel, entry in by_path.items()}
        self.assertAllDiskPngsValidAndShaMatched(
            self.out_dir, expected_sha, expected_dims_by_rel_path=expected_dims
        )

    def test_zero_leaked_secrets(self) -> None:
        self.assertNoSecretsOrCredentialsLeaked(self.out_dir, self.proc)


class TestPhase1BaselineExperimentClisContract(_CliContractAssertionsMixin, unittest.TestCase):
    """Contract suite for the 5 Phase-1 baseline/comparison CLIs (#2, #8, #7/#22, #47, #48/#49)."""

    _tmp: tempfile.TemporaryDirectory[str]
    _results: dict[str, tuple[Path, subprocess.CompletedProcess[str], dict[str, Any]]]

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_phase1_contract_")
        cls.addClassCleanup(cls._tmp.cleanup)
        root = Path(cls._tmp.name)

        sketch = root / "sketch64.png"
        ref = root / "ref64.png"
        write_png_file(sketch, 64, 64, bytes([180, 120, 80, 255] * (64 * 64)), color_type=6)
        write_png_file(ref, 64, 64, bytes([60, 120, 200, 255] * (64 * 64)), color_type=6)

        specs: tuple[tuple[str, Path, list[str]], ...] = (
            (
                "issue2_sdxl_baseline",
                PHASE1_EXPERIMENT_CLIS["issue2_sdxl_baseline"],
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--flat-output",
                    "--input",
                    str(sketch),
                    "--strengths",
                    "0.55",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--json-summary",
                ],
            ),
            (
                "issue8_compare_preview_finish",
                PHASE1_EXPERIMENT_CLIS["issue8_compare_preview_finish"],
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--flat-output",
                    "--size",
                    "64",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--json-summary",
                ],
            ),
            (
                "issue22_compare_reference_style",
                PHASE1_EXPERIMENT_CLIS["issue22_compare_reference_style"],
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--flat-output",
                    "--input",
                    str(sketch),
                    "--reference-image",
                    str(ref),
                    "--conditions",
                    "text_only",
                    "ip_adapter",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--json-summary",
                ],
            ),
            (
                "issue47_benchmark_preview_speedup",
                PHASE1_EXPERIMENT_CLIS["issue47_benchmark_preview_speedup"],
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--flat-output",
                    "--size",
                    "64",
                    "--preview-res",
                    "64",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--no-include-lightning",
                    "--conditions",
                    "baseline_lcm_6step_cfg1p5",
                    "--json-summary",
                ],
            ),
            (
                "issue48_49_benchmark_quality_multidiffusion",
                PHASE1_EXPERIMENT_CLIS["issue48_49_benchmark_quality_multidiffusion"],
                [
                    "--dry-run",
                    "--device",
                    "cpu",
                    "--flat-output",
                    "--track",
                    "multidiffusion",
                    "--multidiffusion-size",
                    "64",
                    "--repeats",
                    "1",
                    "--no-warmup",
                    "--json-summary",
                ],
            ),
        )

        def _exec(spec: tuple[str, Path, list[str]]) -> tuple[str, Path, subprocess.CompletedProcess[str]]:
            tag, script, args = spec
            out_dir = root / tag
            proc = _run_cli(script, [*args, "--output-dir", str(out_dir)])
            return tag, out_dir, proc

        with ThreadPoolExecutor(max_workers=5) as pool:
            completed = list(pool.map(_exec, specs))

        cls._results = {}
        for tag, out_dir, proc in completed:
            if proc.returncode != 0:
                raise AssertionError(
                    f"{tag} --dry-run failed (rc={proc.returncode})\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            cls._results[tag] = (out_dir, proc, manifest)

    def test_all_five_phase1_clis_honesty_reproducibility_png_and_secret_hygiene(self) -> None:
        self.assertEqual(_snapshot_experiments_runs(), self._runs_before)
        for tag, (out_dir, proc, m) in self._results.items():
            with self.subTest(cli=tag):
                self.assertTrue((out_dir / "manifest.json").is_file())
                self.assertTrue((out_dir / "summary.md").is_file())
                self.assertIs(m["real_gpu_verified"], False)
                self.assertIs(m["gpu"]["available"], False)
                self.assertIn("cpu", str(m["gpu"]["device"]).lower())
                self.assertNonGpuDeviceDescriptor(m["gpu"]["device_name"], f"{tag}.gpu.device_name")
                self.assertIsNone(m["gpu"]["gpu_policy_matched"])
                self.assertEqual(m["gpu"]["total_memory_bytes"], 0)
                self.assertValidGitSha(m["environment"]["git"]["commit"], f"{tag}.git.commit")

                # Phase-1 dry-runs must never fabricate a 40-char HF commit SHA
                model_meta = m["model"]
                self.assertIsNone(model_meta.get("requested_revision"))
                self.assertNotRegex(str(model_meta.get("resolved_revision") or ""), GIT_SHA_RE)

                # Validate every emitted PNG on disk (CRC-32 + decompressed IDAT)
                expected_sha: dict[str, str] = {}
                if tag == "issue2_sdxl_baseline":
                    for rec in m["results"]:
                        rel = Path(rec["output_path"]).relative_to(out_dir).as_posix()
                        expected_sha[rel] = rec["output_sha256"]
                elif tag == "issue8_compare_preview_finish":
                    for rec in m["static_comparison"]:
                        rel = Path(rec["output_path"]).relative_to(out_dir).as_posix()
                        expected_sha[rel] = rec["output_sha256"]
                    for track in m["stroke_history_replay"]["tracks"]:
                        for rec in track.get("frames", []):
                            if rec.get("output_path") and rec.get("output_sha256"):
                                rel = Path(rec["output_path"]).relative_to(out_dir).as_posix()
                                expected_sha[rel] = rec["output_sha256"]
                elif tag == "issue22_compare_reference_style":
                    for rec in m["results"]:
                        rel = Path(rec["output_path"]).relative_to(out_dir).as_posix()
                        expected_sha[rel] = rec["output_sha256"]
                elif tag == "issue47_benchmark_preview_speedup":
                    for rec in m["conditions"]:
                        rel = Path(rec["output_path"]).relative_to(out_dir).as_posix()
                        expected_sha[rel] = rec["output_sha256"]
                    for rec in m["stroke_history_replay"]["frames"]:
                        rel = Path(rec["output_path"]).relative_to(out_dir).as_posix()
                        expected_sha[rel] = rec["output_sha256"]
                elif tag == "issue48_49_benchmark_quality_multidiffusion":
                    methods = m["tracks"]["multidiffusion"]["methods"]
                    for method_rec in methods.values():
                        for case_key, path_str in method_rec["outputs"].items():
                            rel = Path(path_str).relative_to(out_dir).as_posix()
                            expected_sha[rel] = method_rec["output_sha256"][case_key]

                self.assertGreater(len(expected_sha), 0, f"{tag}: expected SHA-256 PNG records")
                self.assertAllDiskPngsValidAndShaMatched(
                    out_dir, expected_sha, require_exact_parity=False
                )
                self.assertNoSecretsOrCredentialsLeaked(out_dir, proc)


class TestCrossCliDeterminismAndNonGpuSafety(unittest.TestCase):
    """Cross-CLI checks for deterministic output and honest CUDA rejection on CPU."""

    def test_repeated_dry_run_produces_identical_output_png_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_det_contract_") as td:
            root = Path(td)
            runs_before = _snapshot_experiments_runs()
            for tag, script, base_args, rel_png in (
                (
                    "issue73",
                    EXPERIMENT_CLIS["issue73_verify_jp_materials"],
                    ["--dry-run", "--size", "64", "--seed", "42", "--modes", "preview"],
                    "out_preview_three_mat_jp_translated_floral_lace.png",
                ),
                (
                    "issue78",
                    EXPERIMENT_CLIS["issue78_compare_material_models"],
                    [
                        "--dry-run",
                        "--run-id",
                        "det",
                        "--size",
                        "48",
                        "--seeds",
                        "42",
                        "--candidates",
                        "sdxl_baseline",
                        "--tracks",
                        "jp_only",
                        "--modes",
                        "preview",
                        "--layouts",
                        "single",
                    ],
                    "det/blinded/candidate_A/jp_only/preview/single_lace_detailed_seed42.png",
                ),
            ):
                with self.subTest(cli=tag):
                    out_a = root / f"{tag}_a"
                    out_b = root / f"{tag}_b"
                    pa = _run_cli(script, [*base_args, "--output-dir", str(out_a)])
                    pb = _run_cli(script, [*base_args, "--output-dir", str(out_b)])
                    self.assertEqual(pa.returncode, 0, pa.stderr)
                    self.assertEqual(pb.returncode, 0, pb.stderr)
                    self.assertEqual(
                        (out_a / rel_png).read_bytes(),
                        (out_b / rel_png).read_bytes(),
                        f"Non-deterministic dry-run PNG output for {tag}",
                    )
            self.assertEqual(_snapshot_experiments_runs(), runs_before)

    @unittest.skipIf(_has_cuda(), "Only runs on CPU-only hosts without CUDA")
    def test_diffusers_cuda_flag_rejected_honestly_on_cpu_host(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_nogpu_contract_") as td:
            root = Path(td)
            sketch = root / "sketch64.png"
            ref = root / "ref64.png"
            write_png_file(sketch, 64, 64, bytes([180, 120, 80, 255] * (64 * 64)), color_type=6)
            write_png_file(ref, 64, 64, bytes([60, 120, 200, 255] * (64 * 64)), color_type=6)

            cases: tuple[tuple[str, Path, list[str]], ...] = (
                (
                    "issue2_sdxl_baseline",
                    PHASE1_EXPERIMENT_CLIS["issue2_sdxl_baseline"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--flat-output",
                        "--input",
                        str(sketch),
                        "--strengths",
                        "0.55",
                        "--repeats",
                        "1",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue8_compare_preview_finish",
                    PHASE1_EXPERIMENT_CLIS["issue8_compare_preview_finish"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--flat-output",
                        "--size",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue22_compare_reference_style",
                    PHASE1_EXPERIMENT_CLIS["issue22_compare_reference_style"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--flat-output",
                        "--input",
                        str(sketch),
                        "--reference-image",
                        str(ref),
                        "--conditions",
                        "text_only",
                        "--repeats",
                        "1",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue47_benchmark_preview_speedup",
                    PHASE1_EXPERIMENT_CLIS["issue47_benchmark_preview_speedup"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--flat-output",
                        "--size",
                        "64",
                        "--preview-res",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                        "--no-include-lightning",
                        "--conditions",
                        "baseline_lcm_6step_cfg1p5",
                    ],
                ),
                (
                    "issue48_49_benchmark_quality_multidiffusion",
                    PHASE1_EXPERIMENT_CLIS["issue48_49_benchmark_quality_multidiffusion"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--flat-output",
                        "--track",
                        "multidiffusion",
                        "--multidiffusion-size",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue73_verify_jp_materials",
                    EXPERIMENT_CLIS["issue73_verify_jp_materials"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--modes",
                        "preview",
                    ],
                ),
                (
                    "issue74_compare_material_fidelity",
                    EXPERIMENT_CLIS["issue74_compare_material_fidelity"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--modes",
                        "preview",
                        "--strengths",
                        "0.55",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue75_compare_preview_detail",
                    EXPERIMENT_CLIS["issue75_compare_preview_detail"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--flat-output",
                        "--base-size",
                        "64",
                        "--high-size",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                        "--conditions",
                        "baseline_lcm_s6_cfg1p5_512_taesdxl",
                    ],
                ),
                (
                    "issue76_compare_crop_detail",
                    EXPERIMENT_CLIS["issue76_compare_crop_detail"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--target-crop-size",
                        "64",
                        "--steps",
                        "4",
                        "--no-wood-metal",
                    ],
                ),
                (
                    "issue77_compare_interior_alpha",
                    EXPERIMENT_CLIS["issue77_compare_interior_alpha"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--modes",
                        "preview",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue78_compare_material_models",
                    EXPERIMENT_CLIS["issue78_compare_material_models"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--run-id",
                        "neg",
                        "--size",
                        "48",
                        "--seeds",
                        "42",
                        "--candidates",
                        "sdxl_baseline",
                        "--tracks",
                        "jp_only",
                        "--modes",
                        "preview",
                        "--layouts",
                        "single",
                    ],
                ),
                (
                    "issue79_compare_material_reference",
                    EXPERIMENT_CLIS["issue79_compare_material_reference"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--modes",
                        "preview",
                        "--conditions",
                        "none",
                        "--no-warmup",
                    ],
                ),
                (
                    "issue86_compare_layout_synthesis",
                    EXPERIMENT_CLIS["issue86_compare_layout_synthesis"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--seeds",
                        "42",
                        "--modes",
                        "preview",
                    ],
                ),
                (
                    "issue108_compare_streamdiffusion_live",
                    EXPERIMENT_CLIS["issue108_compare_streamdiffusion_live"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--histories",
                        "wood_metal",
                        "--repeats",
                        "1",
                        "--no-warmup",
                        "--skip-external-probe",
                    ],
                ),
                (
                    "issue149_benchmark_reference_latency",
                    EXPERIMENT_CLIS["issue149_benchmark_reference_latency"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--repeats",
                        "1",
                        "--mode",
                        "preview",
                    ],
                ),
                (
                    "issue156_compare_scene_lighting_cohesion",
                    EXPERIMENT_CLIS["issue156_compare_scene_lighting_cohesion"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--steps",
                        "4",
                        "--mode",
                        "preview",
                    ],
                ),
                (
                    "issue158_benchmark_prompt_suggestions",
                    EXPERIMENT_CLIS["issue158_benchmark_prompt_suggestions"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--repeats",
                        "1",
                        "--no-warmup",
                        "--conditions",
                        "input_priority",
                    ],
                ),
                (
                    "issue159_compare_flux3_dual_gpu",
                    EXPERIMENT_CLIS["issue159_compare_flux3_dual_gpu"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                        "--seeds",
                        "42",
                        "--fixtures",
                        "wood_metal_prop",
                        "--ref-conditions",
                        "no_ref",
                        "--tracks",
                        "sdxl_1gpu_baseline",
                    ],
                ),
                (
                    "issue199_compare_liquify_regeneration",
                    EXPERIMENT_CLIS["issue199_compare_liquify_regeneration"],
                    [
                        "--backend",
                        "diffusers",
                        "--device",
                        "cuda",
                        "--size",
                        "64",
                    ],
                ),
            )

            self.assertEqual(
                {tag for tag, _, _ in cases},
                set(ALL_TRACKED_EXPERIMENT_CLIS.keys()),
                "CUDA rejection test must cover every tracked experiment CLI",
            )

            def _run_case(
                case: tuple[str, Path, list[str]]
            ) -> tuple[str, Path, Path, subprocess.CompletedProcess[str]]:
                tag, script, args = case
                out_dir = root / tag
                proc = _run_cli(script, [*args, "--output-dir", str(out_dir)])
                return tag, script, out_dir, proc

            with ThreadPoolExecutor(max_workers=6) as pool:
                results = list(pool.map(_run_case, cases))

            for tag, script, out_dir, proc in results:
                with self.subTest(cli=tag):
                    self.assertNotEqual(
                        proc.returncode,
                        0,
                        f"{script.name} should fail on CPU when --backend diffusers --device cuda is requested",
                    )
                    for env_key, sentinel_val in SECRET_ENV_SENTINELS.items():
                        self.assertNotIn(sentinel_val, proc.stdout, f"Leaked {env_key} on stdout")
                        self.assertNotIn(sentinel_val, proc.stderr, f"Leaked {env_key} on stderr")
                    for mpath in out_dir.rglob("manifest.json"):
                        raw = mpath.read_text(encoding="utf-8")
                        for env_key, sentinel_val in SECRET_ENV_SENTINELS.items():
                            self.assertNotIn(sentinel_val, raw, f"Leaked {env_key} in {mpath}")
                        data = json.loads(raw)
                        self.assertIsNot(
                            data.get("real_gpu_verified"),
                            True,
                            f"{script.name} falsely claimed real_gpu_verified=True on CPU",
                        )
        self.assertEqual(_snapshot_experiments_runs(), runs_before)


if __name__ == "__main__":
    unittest.main()
