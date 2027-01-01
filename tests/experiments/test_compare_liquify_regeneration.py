"""Fast CPU unit tests for Issue #199 Liquify warp & regeneration comparison CLI.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest \
        tests/experiments/test_compare_liquify_regeneration.py -v
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from experiments import compare_liquify_regeneration as mod199

REPO_ROOT = Path(__file__).resolve().parents[2]
CLI_SCRIPT = REPO_ROOT / "experiments" / "compare_liquify_regeneration.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _validate_png_strict(path: Path) -> tuple[int, int, int]:
    """Validate PNG signature, IHDR, chunk CRCs, decompressed IDAT, and IEND."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIGNATURE:
        raise AssertionError(f"Invalid PNG signature in {path}")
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
            saw_iend = True
            break
        pos = crc_end
        idx += 1
    if ihdr is None or not saw_iend or not idat_parts:
        raise AssertionError(f"Incomplete PNG structure in {path}")
    zlib.decompress(b"".join(idat_parts))
    return ihdr[0], ihdr[1], ihdr[3]


class TestLiquifyRegenerationComparison(unittest.TestCase):
    def test_c1_falloff_invariants(self) -> None:
        self.assertAlmostEqual(mod199.compute_liquify_falloff(0.0, 32.0), 1.0, places=6)
        self.assertAlmostEqual(mod199.compute_liquify_falloff(16.0, 32.0), 0.5625, places=6)
        self.assertEqual(mod199.compute_liquify_falloff(32.0, 32.0), 0.0)
        self.assertEqual(mod199.compute_liquify_falloff(40.0, 32.0), 0.0)

    def test_liquify_warp_preserves_exact_integer_semantic_mask(self) -> None:
        size = 96
        rgba, mask, _ = mod199.build_potion_bottle_fixture(size=size)
        buf = bytearray(rgba.pixels)
        warped_mask = list(mask)
        for st in mod199.build_liquify_strokes(size):
            res = mod199.apply_liquify_stroke_segment(
                buf,
                warped_mask,
                size,
                size,
                x0=float(st["x0"]),
                y0=float(st["y0"]),
                x1=float(st["x1"]),
                y1=float(st["y1"]),
                radius=float(st["radius"]),
                strength=float(st["strength"]),
            )
            self.assertTrue(res["changed"])
            self.assertGreater(res["pixels_modified"], 0)

        self.assertTrue(set(warped_mask) <= mod199.VALID_MATERIAL_IDS)
        for i in range(size * size):
            if buf[i * 4 + 3] == 0:
                self.assertEqual(warped_mask[i], 0)
                self.assertEqual(buf[i * 4 : i * 4 + 4], bytearray(4))

    def test_dry_run_end_to_end_cli_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_dry"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(CLI_SCRIPT),
                    "--dry-run",
                    "--size",
                    "96",
                    "--seed",
                    "77",
                    "--mode",
                    "preview",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")

            manifest_path = out_dir / "manifest.json"
            summary_path = out_dir / "summary.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(summary_path.is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["issue"], "#199")
            self.assertEqual(manifest["execution_mode"], "dry_run")
            self.assertFalse(manifest["real_gpu_verified"])
            self.assertEqual(manifest["backend"], "stub")
            self.assertEqual(manifest["device"], "cpu")
            self.assertIsNone(manifest["model_revision"])
            self.assertTrue(manifest["generation_params"]["identical_params_before_and_after"])
            self.assertTrue(manifest["generation_params"]["with_reference"])
            self.assertEqual(manifest["generation_params"]["seed"], 77)

            metrics = manifest["metrics"]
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

            # Verify contact sheet and all artifact PNGs strictly
            sheet_path = out_dir / manifest["contact_sheet"]
            self.assertTrue(sheet_path.is_file())
            sw, sh, ctype = _validate_png_strict(sheet_path)
            self.assertEqual(ctype, 2)
            # 3 panels wide, 2 rows tall (tile_size=96, gap=10, header_h=28)
            self.assertEqual(sw, 3 * 96 + 4 * 10)
            self.assertEqual(sh, 2 * (96 + 28) + 3 * 10)

            for art in manifest["artifacts"]["png_files"]:
                p = out_dir / art["path"]
                self.assertTrue(p.is_file(), msg=f"Missing artifact {p}")
                w, h, _ = _validate_png_strict(p)
                self.assertEqual(w, art["width"])
                self.assertEqual(h, art["height"])
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), art["sha256"])

    def test_no_reference_and_validation_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run_noref"
            res = mod199.run_liquify_regeneration_experiment(
                backend="stub",
                size=64,
                seed=42,
                mode="finish",
                with_reference=False,
                output_dir=out_dir,
            )
            m = res["manifest"]
            self.assertFalse(m["generation_params"]["with_reference"])
            self.assertGreater(m["metrics"]["neck_elongation_regen_px"], 0)
            self.assertGreater(m["metrics"]["waist_narrowing_regen_px"], 0)

            bad = subprocess.run(
                [sys.executable, "-B", str(CLI_SCRIPT), "--dry-run", "--size", "50", "--output-dir", str(out_dir)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad.returncode, mod199.EXIT_VALIDATION_ERROR)


if __name__ == "__main__":
    unittest.main()
