"""CPU `--dry-run` contract & schema tests for `experiments/compare_flux3_dual_gpu.py` (Issue #159).

Verifies with Python 3.12 stdlib only (zero GPU, zero network, zero writes under
`experiments/runs/`):
1. `--help` exits 0 with clean usage text and empty stderr.
2. Controlled CPU `--dry-run` across all 3 Issue #159 fixtures (`apothecary_bottles_shelf`,
   `floral_lace_parasol`, `wood_metal_prop`), all 3 global Style Reference conditions
   (`no_ref`, `with_global_ref`, `replaced_global_ref`), 3 seeds (`42,101,202`), and
   all 4 H100 tracks (`sdxl_1gpu_baseline`, `flux3_1gpu`, `flux3_2gpu_concurrent`,
   `flux3_2gpu_object_shard`).
3. Strict CPU honesty & provenance:
   - `real_gpu_verified=False`, `execution_mode="dry_run"`, CPU device name.
   - `model_revision is None` and every `auxiliary_model_revisions[*]["model_revision"] is None`
     on CPU dry-run; resolved commit SHA when CUDA `diffusers` provenance is supplied.
   - Per-GPU VRAM fields are strictly `None` on CPU dry-run (never fabricated).
   - Zero secret leakage under sentinel environment variables.
4. Per-GPU concurrency overlap proof (`overlap_detected=True` on both 2-GPU tracks;
   `overlap_detected=False` on both 1-GPU tracks), cold vs warm median & p95 latencies,
   `request_id` correlation, strictly separate external API placeholder, and all
   reliability/pixel safety invariants passing.
5. Strictly blinded qualitative export (`blinded/blind_rubric.json` has zero real
   track/model names; `blind_key.json` maps bijectively) + valid PNG IHDR/CRC/IDAT/IEND
   and exact SHA-256 verification for every emitted PNG in `manifest["artifacts"]`.
6. Deterministic blinded PNG bytes across repeated runs and honest non-zero failure
   when `--backend diffusers --device cuda` is requested on a CPU-only host.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/experiments/test_flux3_dual_gpu_cli.py -v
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
from typing import Any, Sequence
import unittest
import zlib

from experiments.compare_flux3_dual_gpu import resolve_provenance_revisions

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "compare_flux3_dual_gpu.py"
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

SECRET_ENV_SENTINELS: dict[str, str] = {
    "HF_TOKEN": "hf_Flux3SentinelSecretDoNotLeak15900",
    "HUGGING_FACE_HUB_TOKEN": "hf_Flux3HubSentinelDoNotLeak15900",
    "GITHUB_TOKEN": "ghp_Flux3GitHubSentinelDoNotLeak15900",
    "BFL_API_KEY": "bfl_SentinelExternalApiKeyDoNotLeak159",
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


def _run_cli(args: Sequence[str], *, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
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
    """Verify PNG signature, IHDR, chunk CRCs, zlib IDAT payload size, and IEND."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature: {path}")
    pos = 8
    ihdr: tuple[int, int, int, int, int, int, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False
    idx = 0
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise AssertionError(f"CRC mismatch on chunk {ctype!r} in {path}")
        if idx == 0:
            if ctype != b"IHDR" or length != 13:
                raise AssertionError(f"First chunk not IHDR in {path}")
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos += 12 + length
            break
        pos += 12 + length
        idx += 1
    if ihdr is None or not saw_iend or pos != len(data) or not idat_parts:
        raise AssertionError(f"Incomplete PNG structure in {path}")
    w, h, bit_depth, color_type, comp, filt, interlace = ihdr
    if bit_depth != 8 or color_type not in (2, 6) or (comp, filt, interlace) != (0, 0, 0):
        raise AssertionError(f"Unexpected PNG IHDR flags in {path}: {ihdr}")
    channels = 3 if color_type == 2 else 4
    raw = zlib.decompress(b"".join(idat_parts))
    if len(raw) != h * (1 + w * channels):
        raise AssertionError(f"IDAT size mismatch in {path}")
    return w, h, color_type


class TestFlux3DualGpuCliContract(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str]
    out_dir: Path
    proc: subprocess.CompletedProcess[str]
    manifest: dict[str, Any]
    summary_text: str
    blind_key: dict[str, Any]
    blind_rubric: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls._runs_before = _snapshot_experiments_runs()
        cls._tmp = tempfile.TemporaryDirectory(prefix="assetink_i159_cli_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.out_dir = Path(cls._tmp.name) / "run"
        cls.proc = _run_cli(
            [
                "--dry-run",
                "--size",
                "48",
                "--seeds",
                "42,101,202",
                "--concurrent-finish-delay-ms",
                "4",
                "--output-dir",
                str(cls.out_dir),
            ]
        )
        if cls.proc.returncode != 0:
            raise AssertionError(
                f"compare_flux3_dual_gpu.py --dry-run failed (rc={cls.proc.returncode})\n"
                f"STDOUT:\n{cls.proc.stdout}\nSTDERR:\n{cls.proc.stderr}"
            )
        cls.manifest = json.loads((cls.out_dir / "manifest.json").read_text(encoding="utf-8"))
        cls.summary_text = (cls.out_dir / "summary.md").read_text(encoding="utf-8")
        cls.blind_key = json.loads((cls.out_dir / "blind_key.json").read_text(encoding="utf-8"))
        cls.blind_rubric = json.loads(
            (cls.out_dir / "blinded" / "blind_rubric.json").read_text(encoding="utf-8")
        )

    def test_help_exits_zero_cleanly(self) -> None:
        proc = _run_cli(["--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("usage:", proc.stdout.lower())
        for flag in ("--dry-run", "--output-dir", "--tracks", "--fixtures", "--ref-conditions", "--seeds"):
            self.assertIn(flag, proc.stdout)
        self.assertEqual(proc.stderr.strip(), "")

    def test_exit_code_files_and_no_experiments_runs_pollution(self) -> None:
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
            self.assertTrue((self.out_dir / rel).is_file(), f"Missing artifact: {rel}")

    def test_honesty_hf_provenance_none_on_cpu_and_no_fabricated_vram(self) -> None:
        m = self.manifest
        self.assertEqual(m["execution_mode"], "dry_run")
        self.assertIs(m["real_gpu_verified"], False)
        self.assertEqual(m["device"], "cpu")
        self.assertIn("cpu", m["gpu_device_name"].lower())
        self.assertIsNone(m["gpu_policy_matched"])
        self.assertRegex(m["git_sha"], GIT_SHA_RE)

        # HF revisions MUST be None on CPU dry-run
        self.assertIsNone(m["model_revision"])
        for role, rec in m["auxiliary_model_revisions"].items():
            self.assertIsNone(rec["model_revision"], f"{role} revision must be None on CPU dry-run")

        # Per-GPU VRAM MUST be None on CPU dry-run
        for tid, tr in m["h100_tracks"].items():
            for gid, vram in tr["per_gpu_vram_mb"].items():
                self.assertIsNone(vram["peak_allocated_mb"], f"{tid}.{gid} alloc must be None on CPU")
                self.assertIsNone(vram["peak_reserved_mb"], f"{tid}.{gid} resv must be None on CPU")

        self.assertIn("real_gpu_verified=False", self.summary_text)
        self.assertIn("[!NOTE]", self.summary_text)

    def test_all_tracks_fixtures_ref_conditions_concurrency_proof_and_latencies(self) -> None:
        m = self.manifest
        cfg = m["config"]
        self.assertEqual(
            cfg["fixtures"],
            ["apothecary_bottles_shelf", "floral_lace_parasol", "wood_metal_prop"],
        )
        self.assertEqual(
            cfg["ref_conditions"],
            ["no_ref", "with_global_ref", "replaced_global_ref"],
        )
        self.assertEqual(cfg["seeds"], [42, 101, 202])
        self.assertIs(cfg["per_material_reference_supported"], False)
        self.assertIs(cfg["high_detail_preview_auto_commit"], False)

        tracks = m["h100_tracks"]
        self.assertEqual(
            set(tracks.keys()),
            {
                "sdxl_1gpu_baseline",
                "flux3_1gpu",
                "flux3_2gpu_concurrent",
                "flux3_2gpu_object_shard",
            },
        )

        # 1-GPU tracks have no cross-GPU overlap; 2-GPU tracks PROVE real overlap!
        self.assertFalse(tracks["sdxl_1gpu_baseline"]["concurrency"]["overlap_detected"])
        self.assertFalse(tracks["flux3_1gpu"]["concurrency"]["overlap_detected"])
        self.assertTrue(tracks["flux3_2gpu_concurrent"]["concurrency"]["overlap_detected"])
        self.assertGreaterEqual(tracks["flux3_2gpu_concurrent"]["concurrency"]["overlap_pair_count"], 1)
        self.assertTrue(tracks["flux3_2gpu_object_shard"]["concurrency"]["overlap_detected"])
        self.assertGreaterEqual(tracks["flux3_2gpu_object_shard"]["concurrency"]["overlap_pair_count"], 1)

        # Cold vs warm median & p95 buckets + zero failures
        for tid, tr in tracks.items():
            self.assertEqual(tr["counts"]["cases"], 27)  # 3 fixtures * 3 ref conds * 3 seeds
            self.assertEqual(tr["counts"]["failure_count"], 0)
            lat = tr["latencies"]
            for bucket in (
                "pen_up_to_first_preview_cold",
                "pen_up_to_first_preview_warm_normal",
                "pen_up_to_first_preview_warm_during_finish",
                "pen_up_to_high_detail_preview_cold",
                "pen_up_to_high_detail_preview_warm",
                "finish_cold",
                "finish_warm",
            ):
                self.assertGreater(lat[bucket]["count"], 0, f"{tid}.{bucket} empty")
                self.assertIsNotNone(lat[bucket]["median_ms"], f"{tid}.{bucket} median missing")
                self.assertIsNotNone(lat[bucket]["p95_ms"], f"{tid}.{bucket} p95 missing")

            # Verify request_id correlation for every case
            for case in tr["cases"]:
                self.assertFalse(case["high_detail_auto_commit"])
                self.assertFalse(case["finish_auto_commit"])
                for key in (
                    "live_preview_request_id",
                    "high_detail_request_id",
                    "finish_request_id",
                    "live_during_finish_request_id",
                ):
                    rid = case[key]
                    self.assertIn(rid, m["request_id_correlation"])
                    self.assertGreaterEqual(len(m["request_id_correlation"][rid]["trace"]), 1)

        # External API comparison strictly separate from H100 tracks
        ext = m["external_api_comparison"]
        self.assertTrue(ext["strictly_separate_from_h100_measurements"])
        self.assertTrue(ext["external_transmission_blocked_by_default"])
        self.assertEqual(ext["candidates"][0]["candidate_id"], "flux_3_1_image_api")
        self.assertFalse(ext["candidates"][0]["h100_measured"])
        self.assertNotIn("flux_3_1_image_api", tracks)

    def test_reliability_invariants_and_strict_blinding(self) -> None:
        inv = self.manifest["invariants"]
        self.assertTrue(inv["all_invariants_passed"])
        self.assertEqual(inv["outside_lasso_changed_pixels"], 0)
        self.assertEqual(inv["other_layer_changed_pixels"], 0)
        self.assertEqual(inv["uncommitted_base_changed_pixels"], 0)
        self.assertEqual(inv["lace_transparent_hole_mismatches"], 0)
        self.assertEqual(inv["stale_response_overwrites"], 0)
        self.assertEqual(inv["project_switch_leaks"], 0)
        self.assertTrue(inv["cancellation_passed"])
        self.assertTrue(inv["single_gpu_failover_passed"])
        self.assertFalse(inv["high_detail_preview_auto_commit"])

        # Strict blinding: zero real track/model names under blinded/
        rubric_raw = (self.out_dir / "blinded" / "blind_rubric.json").read_text(encoding="utf-8")
        for leaked in (
            "sdxl_1gpu_baseline",
            "flux3_1gpu",
            "flux3_2gpu_concurrent",
            "flux3_2gpu_object_shard",
            "black-forest-labs",
            "stabilityai/",
        ):
            self.assertNotIn(leaked, rubric_raw)

        self.assertEqual(
            set(self.blind_key["blind_ids"]),
            {"track_A", "track_B", "track_C", "track_D"},
        )
        self.assertEqual(
            set(self.blind_key["track_to_blind"].keys()),
            {
                "sdxl_1gpu_baseline",
                "flux3_1gpu",
                "flux3_2gpu_concurrent",
                "flux3_2gpu_object_shard",
            },
        )

    def test_all_emitted_pngs_valid_and_match_manifest_sha256(self) -> None:
        by_path = self.manifest["artifacts"]["by_path"]
        self.assertGreater(len(by_path), 20)
        disk_pngs = sorted(
            str(p.relative_to(self.out_dir)) for p in self.out_dir.rglob("*.png")
        )
        self.assertEqual(disk_pngs, sorted(by_path.keys()))
        for rel, meta in by_path.items():
            full = self.out_dir / rel
            w, h, ctype = _validate_png_strict(full)
            self.assertEqual((w, h, ctype), (meta["width"], meta["height"], meta["color_type"]))
            self.assertEqual(_sha256_file(full), meta["sha256"])

    def test_zero_secrets_leaked(self) -> None:
        sources = [("stdout", self.proc.stdout), ("stderr", self.proc.stderr)]
        for p in sorted(self.out_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".json", ".md"}:
                sources.append((str(p.relative_to(self.out_dir)), p.read_text(encoding="utf-8")))
        for name, text in sources:
            for env_key, val in SECRET_ENV_SENTINELS.items():
                self.assertNotIn(val, text, f"Leaked {env_key} in {name}")

    def test_determinism_and_cuda_provenance_resolution_helper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i159_det_") as td:
            root = Path(td)
            args = [
                "--dry-run",
                "--size",
                "32",
                "--seeds",
                "42",
                "--fixtures",
                "apothecary_bottles_shelf",
                "--ref-conditions",
                "no_ref,with_global_ref",
                "--tracks",
                "flux3_2gpu_concurrent",
                "--concurrent-finish-delay-ms",
                "3",
            ]
            pa = _run_cli([*args, "--output-dir", str(root / "a")])
            pb = _run_cli([*args, "--output-dir", str(root / "b")])
            self.assertEqual(pa.returncode, 0, pa.stderr)
            self.assertEqual(pb.returncode, 0, pb.stderr)
            rel = "blinded/track_A/apothecary_bottles_shelf_with_global_ref_seed42_finish.png"
            self.assertEqual((root / "a" / rel).read_bytes(), (root / "b" / rel).read_bytes())

        # Provenance helper returns strictly None on dry-run EVEN WITH populated HF_HUB_CACHE,
        # and resolves exact 40-char commit SHAs offline under `diffusers`.
        fake_sha_f3 = "1" * 40
        fake_sha_sdxl = "2" * 40
        with tempfile.TemporaryDirectory(prefix="assetink_i159_hfcache_") as hf_td:
            hub_dir = Path(hf_td)
            f3_snap = hub_dir / "models--black-forest-labs--flux-3-image-klein" / "snapshots" / fake_sha_f3
            f3_snap.mkdir(parents=True, exist_ok=True)
            (f3_snap / "model_index.json").write_text("{}", encoding="utf-8")
            prev_cache = os.environ.get("HF_HUB_CACHE")
            os.environ["HF_HUB_CACHE"] = str(hub_dir)
            try:
                rev_dry, aux_dry = resolve_provenance_revisions(
                    backend="dry-run",
                    flux3_model_id="black-forest-labs/flux-3-image-klein",
                    sdxl_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                )
                self.assertIsNone(rev_dry)
                self.assertTrue(all(v["model_revision"] is None for v in aux_dry.values()))

                rev_gpu, aux_gpu = resolve_provenance_revisions(
                    backend="diffusers",
                    flux3_model_id="black-forest-labs/flux-3-image-klein",
                    sdxl_model_id="stabilityai/stable-diffusion-xl-base-1.0",
                    loaded_revisions={"sdxl_base": fake_sha_sdxl},
                )
                self.assertEqual(rev_gpu, fake_sha_f3)
                self.assertEqual(aux_gpu["flux3_klein"]["model_revision"], fake_sha_f3)
                self.assertEqual(aux_gpu["sdxl_base"]["model_revision"], fake_sha_sdxl)
            finally:
                if prev_cache is None:
                    os.environ.pop("HF_HUB_CACHE", None)
                else:
                    os.environ["HF_HUB_CACHE"] = prev_cache

    @unittest.skipIf(_has_cuda(), "Only runs on CPU-only hosts without CUDA")
    def test_diffusers_cuda_rejected_honestly_on_cpu_host(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i159_nogpu_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--size",
                    "32",
                    "--seeds",
                    "42",
                    "--fixtures",
                    "apothecary_bottles_shelf",
                    "--ref-conditions",
                    "no_ref",
                    "--tracks",
                    "flux3_1gpu",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse((out_dir / "manifest.json").exists())
            for env_key, val in SECRET_ENV_SENTINELS.items():
                self.assertNotIn(val, proc.stdout)
                self.assertNotIn(val, proc.stderr)


if __name__ == "__main__":
    unittest.main()
