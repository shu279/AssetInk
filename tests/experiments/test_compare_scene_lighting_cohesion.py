"""Tests for `--lasso-context-sweep` in `experiments/compare_scene_lighting_cohesion.py`."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from typing import Any, Sequence
import zlib

from experiments.compare_scene_lighting_cohesion import (
    DEFAULT_LASSO_SWEEP_MARGINS_PX,
    DEFAULT_LASSO_SWEEP_STRENGTHS,
    StubSceneCohesionBackend,
    measure_bottle_banding_metrics,
    run_scene_lighting_cohesion_comparison,
)
from server.inference.scene_cohesion import SDXL_ROI_MIN_SIDE, SDXL_ROI_MULTIPLE
from server.png_codec import RgbaImage

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "compare_scene_lighting_cohesion.py"
EXPERIMENTS_RUNS_DIR = REPO_ROOT / "experiments" / "runs"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _snapshot_experiments_runs() -> frozenset[str]:
    if not EXPERIMENTS_RUNS_DIR.exists():
        return frozenset()
    return frozenset(
        str(p.relative_to(EXPERIMENTS_RUNS_DIR))
        for p in EXPERIMENTS_RUNS_DIR.rglob("*")
    )


def _run_cli(args: Sequence[str], *, timeout: float = 45.0) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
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


def _validate_png_header_and_crc(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature in {path}")
    pos = 8
    ihdr = None
    saw_iend = False
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        expected_crc = struct.unpack(">I", data[pos + 8 + length : pos + 12 + length])[0]
        if (zlib.crc32(ctype + payload) & 0xFFFFFFFF) != expected_crc:
            raise AssertionError(f"CRC mismatch on {ctype!r} in {path}")
        if ctype == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos = pos + 12 + length
            break
        pos = pos + 12 + length
    if ihdr is None or not saw_iend or pos != len(data):
        raise AssertionError(f"Incomplete PNG structure in {path}")
    return int(ihdr[0]), int(ihdr[1])


class TestBottleBandingMetrics(unittest.TestCase):
    def test_dark_vertical_cleft_increases_min_luma_drop_and_adj_grad(self) -> None:
        w, h = 24, 24
        mask = bytearray(w * h)
        smooth_px = bytearray(w * h * 4)
        striped_px = bytearray(w * h * 4)

        for y in range(4, 20):
            for x in range(6, 18):
                idx = y * w + x
                mask[idx] = 255
                off = idx * 4
                base = 130 + (x - 6) * 2
                smooth_px[off : off + 4] = bytes((base, base - 10, base + 20, 255))
                if x in (11, 12):
                    striped_px[off : off + 4] = bytes((12, 8, 22, 255))
                else:
                    striped_px[off : off + 4] = bytes((base, base - 10, base + 20, 255))

        bbox = (6, 4, 18, 20)
        m_smooth = measure_bottle_banding_metrics(
            RgbaImage(width=w, height=h, pixels=bytes(smooth_px)),
            bytes(mask),
            bbox,
        )
        m_striped = measure_bottle_banding_metrics(
            RgbaImage(width=w, height=h, pixels=bytes(striped_px)),
            bytes(mask),
            bbox,
        )

        self.assertEqual(m_smooth["scanline_count"], 16)
        self.assertEqual(m_striped["scanline_count"], 16)
        self.assertGreater(m_striped["mean_min_luma_drop"], m_smooth["mean_min_luma_drop"] + 50.0)
        self.assertGreater(m_striped["max_min_luma_drop"], m_smooth["max_min_luma_drop"] + 50.0)
        self.assertGreater(m_striped["max_adjacent_luma_grad"], m_smooth["max_adjacent_luma_grad"] + 50.0)


class TestLassoContextSweepCli(unittest.TestCase):
    def test_dry_run_lasso_context_sweep_matrix_and_zero_outside_diff(self) -> None:
        runs_before = _snapshot_experiments_runs()
        with tempfile.TemporaryDirectory(prefix="assetink_i156_sweep_dry_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--dry-run",
                    "--lasso-context-sweep",
                    "--size",
                    "64",
                    "--seed",
                    "42",
                    "--steps",
                    "4",
                    "--mode",
                    "preview",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(_snapshot_experiments_runs(), runs_before)

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            summary_text = (out_dir / "summary.md").read_text(encoding="utf-8")

            self.assertIn("lasso_context_sweep", manifest)
            sweep = manifest["lasso_context_sweep"]
            self.assertTrue(sweep["enabled"])
            self.assertEqual(sweep["context_margins_px"], list(DEFAULT_LASSO_SWEEP_MARGINS_PX))
            self.assertEqual(sweep["strengths"], list(DEFAULT_LASSO_SWEEP_STRENGTHS))
            self.assertTrue(sweep["all_cropped_outside_lasso_zero"])
            self.assertEqual(sweep["max_outside_lasso_changed_pixels"], 0)
            self.assertTrue(sweep["all_cropped_sdxl_friendly"])
            self.assertEqual(manifest["invariants"]["lasso_context_sweep_max_outside_changed_pixels"], 0)
            self.assertTrue(manifest["invariants"]["lasso_context_sweep_all_zero_outside"])
            self.assertTrue(manifest["invariants"]["lasso_context_sweep_all_sdxl_friendly"])

            # Verify full-bottle + OFAT cropped conditions
            self.assertEqual(len(sweep["full_bottle_conditions"]), len(DEFAULT_LASSO_SWEEP_STRENGTHS))
            self.assertEqual(len(sweep["cropped_lasso_conditions"]), 6)

            for cond in sweep["cropped_lasso_conditions"]:
                self.assertEqual(
                    cond["outside_lasso_changed_pixels"],
                    0,
                    f"Non-zero outside-lasso change in {cond['condition_id']}",
                )
                self.assertEqual(cond["transparent_bg_changed_pixels"], 0)
                self.assertEqual(cond["alpha_mismatched_pixels"], 0)
                sdxl_w, sdxl_h = cond["sdxl_input_size"]
                self.assertGreaterEqual(sdxl_w, SDXL_ROI_MIN_SIDE)
                self.assertGreaterEqual(sdxl_h, SDXL_ROI_MIN_SIDE)
                self.assertEqual(sdxl_w % SDXL_ROI_MULTIPLE, 0)
                self.assertEqual(sdxl_h % SDXL_ROI_MULTIPLE, 0)
                cw, ch = cond["crop_size"]
                up_w, up_h = cond["upscaled_content_size"]
                self.assertGreaterEqual(up_w, cw)
                self.assertGreaterEqual(up_h, ch)
                self.assertLess(abs((up_w / float(up_h)) - (cw / float(ch))) / (cw / float(ch)), 0.05)
                self.assertGreaterEqual(cond["roi_upscale_factor"], 1.0)
                self.assertIn("roi_upscale_plan", cond)
                bm = cond["banding_metrics"]
                self.assertGreater(bm["scanline_count"], 0)
                self.assertIn("mean_min_luma_drop", bm)
                self.assertIn("max_adjacent_luma_grad", bm)
                self.assertGreater(bm["min_interior_luma"], 50.0)

            # Verify contact sheet PNG & SHA-256
            sheet_art = manifest["artifacts"]["lasso_context_sweep_sheet_png"]
            self.assertEqual(sheet_art["path"], "lasso_context_sweep_sheet.png")
            sheet_path = out_dir / sheet_art["path"]
            self.assertTrue(sheet_path.is_file())
            w, h = _validate_png_header_and_crc(sheet_path)
            self.assertEqual((w, h), (sheet_art["width"], sheet_art["height"]))
            self.assertEqual(_sha256_file(sheet_path), sheet_art["sha256"])

            self.assertIn("Lasso Context & Strength Sweep", summary_text)
            self.assertIn("lasso_context_sweep_sheet.png", summary_text)

    def test_backend_stub_lasso_context_sweep(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i156_sweep_stub_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
                [
                    "--backend",
                    "stub",
                    "--device",
                    "cpu",
                    "--lasso-context-sweep",
                    "--size",
                    "64",
                    "--seed",
                    "42",
                    "--steps",
                    "4",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["backend"], "stub")
            self.assertEqual(manifest["device"], "cpu")
            self.assertTrue(manifest["lasso_context_sweep"]["all_cropped_outside_lasso_zero"])
            self.assertEqual(manifest["lasso_context_sweep"]["max_outside_lasso_changed_pixels"], 0)

    def test_default_cli_without_flag_keeps_existing_contract_unchanged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="assetink_i156_default_") as td:
            out_dir = Path(td) / "run"
            proc = _run_cli(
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
                    str(out_dir),
                ]
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("lasso_context_sweep", manifest)
            self.assertNotIn("lasso_context_sweep_sheet_png", manifest["artifacts"])
            self.assertFalse((out_dir / "lasso_context_sweep_sheet.png").exists())

    def test_lasso_context_sweep_passes_sdxl_friendly_upscaled_rois_and_roundtrips_cleanly(
        self,
    ) -> None:
        """Directly verify the backend receives SDXL-friendly >=512 (x64) upscaled cropped ROIs."""

        class _SpyBackend(StubSceneCohesionBackend):
            def __init__(self) -> None:
                super().__init__()
                self.seen_cropped_calls: list[dict[str, Any]] = []

            def render_scene(
                self,
                base_image: RgbaImage,
                masks: dict[str, bytes],
                bboxes: dict[str, tuple[int, int, int, int]],
                plan: Any,
                **kwargs: Any,
            ) -> Any:
                rm = kwargs.get("region_mask_weights")
                if rm is not None and (base_image.width != 128 or base_image.height != 128):
                    self.seen_cropped_calls.append(
                        {
                            "size": (base_image.width, base_image.height),
                            "region_mask_len": len(rm),
                            "mask_keys": sorted(masks.keys()),
                        }
                    )
                return super().render_scene(base_image, masks, bboxes, plan, **kwargs)

        spy = _SpyBackend()
        with tempfile.TemporaryDirectory(prefix="assetink_i156_sweep_spy_") as td:
            out_dir = Path(td) / "run"
            manifest = run_scene_lighting_cohesion_comparison(
                backend="stub",
                device="cpu",
                size=128,
                seed=42,
                steps=4,
                mode="finish",
                lasso_context_sweep=True,
                output_dir=out_dir,
                backend_instance=spy,
            )

        # All 6 OFAT cropped lasso conditions were upscaled to SDXL-friendly >=512 & %64 == 0
        self.assertEqual(len(spy.seen_cropped_calls), 6)
        for call in spy.seen_cropped_calls:
            w, h = call["size"]
            self.assertGreaterEqual(w, SDXL_ROI_MIN_SIDE)
            self.assertGreaterEqual(h, SDXL_ROI_MIN_SIDE)
            self.assertEqual(w % SDXL_ROI_MULTIPLE, 0)
            self.assertEqual(h % SDXL_ROI_MULTIPLE, 0)
            self.assertEqual(call["region_mask_len"], w * h)

        sweep = manifest["lasso_context_sweep"]
        self.assertTrue(sweep["all_cropped_sdxl_friendly"])
        self.assertTrue(sweep["all_cropped_outside_lasso_zero"])
        self.assertEqual(sweep["max_outside_lasso_changed_pixels"], 0)
        for cond in sweep["cropped_lasso_conditions"]:
            self.assertEqual(cond["outside_lasso_changed_pixels"], 0)
            self.assertEqual(cond["alpha_mismatched_pixels"], 0)
            self.assertEqual(cond["transparent_bg_changed_pixels"], 0)
            self.assertGreater(cond["banding_metrics"]["min_interior_luma"], 50.0)


if __name__ == "__main__":
    unittest.main()
