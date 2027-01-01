"""Unit tests for Issue #75 preview material-detail metrics & benchmark CLI.

Verifies:
  1. `server.inference.detail_metrics`:
     - `compute_high_freq_texture_energy`: floral lace > shaded cloth > flat #FFD4D4 cloth,
       zero outer-boundary bleed on flat masked regions, thin-mask fallback, empty mask.
     - `compute_directional_anisotropy`: horizontal & vertical wood grain > flat brown
       and > isotropic checkerboard; diagonal grain structure coherence.
     - `compute_highlight_contrast`: specular metal with beveled rim highlights >
       softly shaded matte gray > flat matte gray.
     - `compute_contrast_pair_separability`: floral lace vs plain cloth on identical
       #FFD4D4 pink base yields strong positive high-freq delta & separability, while
       identical pairs score 0.0.
     - `compute_untouched_region_stability`: zero drift scores 1.0; localized/global
       drift and alpha corruption are quantified accurately.
     - `evaluate_material_detail_report`: full JSON-serializable report across all 3
       materials + contrast pair + stroke stability.
     - Optional NumPy/stdlib parity verification when NumPy is installed.
  2. `experiments.compare_preview_detail`:
     - Deterministic #72/#75 3-material canvas fixture (`#FFD4D4` pink lace, wood,
       metal, 2-step incremental stroke, non-overlapping masks, straight alpha).
     - End-to-end `--dry-run` and `--backend stub` CLI execution writing valid
       `manifest.json`, `summary.md`, individual PNGs, and multi-row 1x + zoomed
       crops `contact_sheet.png` with 0px transparent-bg / alpha violations.
     - Validation error handling and non-GPU rejection of `--backend diffusers --device cuda`.
     - Mocked-CUDA `DiffusersPreviewDetailBackend` verifying A100/H100 policy check,
       explicit `bf16` casting, zero-reload TAESDXL swap, LCM-LoRA toggle, CUDA Event
       timing, peak VRAM stats, and cold vs warm timing split.

Runnable with Python 3.12 stdlib only:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/experiments/test_preview_detail.py -v
"""

from __future__ import annotations

from contextlib import nullcontext
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any

from experiments.compare_layout_synthesis import main as layout_synthesis_cli_main
from experiments.compare_preview_detail import (
    BASELINE_CONDITION_ID,
    DiffusersPreviewDetailBackend,
    LACE_PINK_BASE_RGB,
    METAL_BASE_RGB,
    PreviewDetailConfig,
    WOOD_BASE_RGB,
    build_detail_sweep_conditions,
    main as preview_detail_cli_main,
    render_three_material_canvas,
    run_preview_detail_benchmark,
)
from experiments.png_utils import read_png_file
from experiments.sdxl_baseline import (
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_VALIDATION_ERROR,
)
from server.inference.detail_metrics import (
    compute_contrast_pair_separability,
    compute_directional_anisotropy,
    compute_high_freq_texture_energy,
    compute_highlight_contrast,
    compute_untouched_region_stability,
    detail_metrics_backend,
    evaluate_material_detail_report,
)
from server.png_codec import RgbaImage


def _make_rect_canvas(
    size: int,
    rect: tuple[int, int, int, int],
    pixel_fn: Any,
    *,
    bg_rgba: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> tuple[RgbaImage, bytes]:
    """Create a synthetic RGBA image and binary mask over `rect = (x0, y0, x1, y1)`."""
    x0, y0, x1, y1 = rect
    buf = bytearray(size * size * 4)
    mask = bytearray(size * size)
    if bg_rgba != (0, 0, 0, 0):
        buf[:] = bytes(bg_rgba) * (size * size)
    for y in range(y0, y1):
        row_off = y * size
        for x in range(x0, x1):
            r, g, b, a = pixel_fn(x, y, x0, y0, x1, y1)
            idx = row_off + x
            off = idx * 4
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b
            buf[off + 3] = a
            mask[idx] = 255
    return RgbaImage(width=size, height=size, pixels=bytes(buf)), bytes(mask)


def _clamp(v: float) -> int:
    iv = int(round(v))
    return 0 if iv < 0 else (255 if iv > 255 else iv)


class TestDetailMetrics(unittest.TestCase):
    def test_high_freq_texture_energy_distinguishes_floral_lace_vs_plain_fabric(self) -> None:
        size = 64
        rect = (8, 8, 56, 56)
        pr, pg, pb = LACE_PINK_BASE_RGB  # exact #FFD4D4

        # 1. Completely flat #FFD4D4 pink cloth on transparent background
        flat_img, mask = _make_rect_canvas(size, rect, lambda x, y, *_: (pr, pg, pb, 255))
        # Also test flat cloth on high-contrast black opaque background -> must STILL be 0.0 (no outer edge bleed!)
        flat_on_black, _ = _make_rect_canvas(
            size, rect, lambda x, y, *_: (pr, pg, pb, 255), bg_rgba=(0, 0, 0, 255)
        )

        # 2. Softly shaded plain pink cloth (low-frequency linear gradient)
        def _shaded_plain(x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
            nx = (x - x0) / float(x1 - x0)
            delta = (nx - 0.5) * 18.0
            return (_clamp(pr + delta * 0.4), _clamp(pg + delta), _clamp(pb + delta), 255)

        shaded_img, _ = _make_rect_canvas(size, rect, _shaded_plain)

        # 3. Floral lace with fine petals and openwork weave on #FFD4D4 base
        def _floral_lace(x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
            u = ((x - x0) % 10) / 10.0 - 0.5
            v = ((y - y0) % 10) / 10.0 - 0.5
            rad = math.hypot(u, v)
            ang = math.atan2(v, u)
            petal = math.cos(5.0 * ang) * math.exp(-((rad - 0.28) ** 2) / 0.02)
            mesh = math.sin(x * math.pi * 0.5) * math.sin(y * math.pi * 0.5)
            delta = 34.0 * petal + 18.0 * mesh
            return (_clamp(pr + delta * 0.5), _clamp(pg + delta), _clamp(pb + delta * 0.9), 255)

        lace_img, _ = _make_rect_canvas(size, rect, _floral_lace)

        m_flat = compute_high_freq_texture_energy(flat_img, mask)
        m_flat_blk = compute_high_freq_texture_energy(flat_on_black, mask)
        m_shaded = compute_high_freq_texture_energy(shaded_img, mask)
        m_lace = compute_high_freq_texture_energy(lace_img, mask)

        self.assertEqual(m_flat["high_freq_energy"], 0.0)
        self.assertEqual(m_flat["laplacian_mean"], 0.0)
        self.assertEqual(m_flat["sobel_mean"], 0.0)
        self.assertEqual(m_flat_blk["high_freq_energy"], 0.0)
        self.assertGreater(m_flat["interior_pixel_count"], 1800)

        # Floral lace must clearly dominate both softly shaded and flat plain cloth
        self.assertGreater(m_lace["high_freq_energy"], m_shaded["high_freq_energy"] * 5.0)
        self.assertGreater(m_lace["laplacian_mean"], 0.02)
        self.assertLess(m_shaded["laplacian_mean"], 0.003)

    def test_directional_anisotropy_distinguishes_wood_grain_vs_flat_and_isotropic(self) -> None:
        size = 64
        rect = (8, 8, 56, 56)
        wr, wg, wb = WOOD_BASE_RGB

        flat_wood, mask = _make_rect_canvas(size, rect, lambda *_: (wr, wg, wb, 255))

        # Horizontal wood grain (bands run along x -> strong Gy, near-zero Gx)
        def _horiz_grain(x: int, y: int, *_: Any) -> tuple[int, int, int, int]:
            g = 28.0 * math.sin(y * 1.1) + 10.0 * math.sin(y * 2.3)
            return (_clamp(wr + g), _clamp(wg + g * 0.8), _clamp(wb + g * 0.5), 255)

        horiz_wood, _ = _make_rect_canvas(size, rect, _horiz_grain)

        # Vertical wood grain (bands run along y -> strong Gx, near-zero Gy)
        def _vert_grain(x: int, y: int, *_: Any) -> tuple[int, int, int, int]:
            g = 28.0 * math.sin(x * 1.1) + 10.0 * math.sin(x * 2.3)
            return (_clamp(wr + g), _clamp(wg + g * 0.8), _clamp(wb + g * 0.5), 255)

        vert_wood, _ = _make_rect_canvas(size, rect, _vert_grain)

        # Isotropic checkerboard texture (equal horizontal & vertical energy)
        def _isotropic(x: int, y: int, *_: Any) -> tuple[int, int, int, int]:
            g = 26.0 * (math.sin(x * 1.2) * math.sin(y * 1.2))
            return (_clamp(wr + g), _clamp(wg + g * 0.8), _clamp(wb + g * 0.5), 255)

        iso_wood, _ = _make_rect_canvas(size, rect, _isotropic)

        # Diagonal 45-degree grain (axis-aligned H/V nearly balanced, but structure coherence high!)
        def _diag_grain(x: int, y: int, *_: Any) -> tuple[int, int, int, int]:
            g = 28.0 * math.sin((x + y) * 0.8)
            return (_clamp(wr + g), _clamp(wg + g * 0.8), _clamp(wb + g * 0.5), 255)

        diag_wood, _ = _make_rect_canvas(size, rect, _diag_grain)

        a_flat = compute_directional_anisotropy(flat_wood, mask)
        a_horiz = compute_directional_anisotropy(horiz_wood, mask)
        a_vert = compute_directional_anisotropy(vert_wood, mask)
        a_iso = compute_directional_anisotropy(iso_wood, mask)
        a_diag = compute_directional_anisotropy(diag_wood, mask)

        self.assertEqual(a_flat["anisotropy"], 0.0)
        self.assertEqual(a_flat["directional_grain_score"], 0.0)
        self.assertEqual(a_flat["dominant_grain_orientation"], "flat")

        self.assertGreater(a_horiz["anisotropy"], 0.85)
        self.assertGreater(a_horiz["directional_grain_score"], 0.85)
        self.assertEqual(a_horiz["dominant_grain_orientation"], "horizontal")
        self.assertGreater(a_horiz["mean_abs_gy"], a_horiz["mean_abs_gx"] * 10.0)

        self.assertGreater(a_vert["anisotropy"], 0.85)
        self.assertEqual(a_vert["dominant_grain_orientation"], "vertical")
        self.assertGreater(a_vert["mean_abs_gx"], a_vert["mean_abs_gy"] * 10.0)

        self.assertLess(a_iso["anisotropy"], 0.10)
        self.assertLess(a_iso["structure_coherence"], 0.15)
        self.assertEqual(a_iso["dominant_grain_orientation"], "isotropic")

        self.assertGreater(a_diag["structure_coherence"], 0.85)
        self.assertEqual(a_diag["dominant_grain_orientation"], "diagonal")

    def test_highlight_contrast_distinguishes_specular_metal_vs_matte_gray(self) -> None:
        size = 64
        rect = (8, 8, 56, 56)
        mr, mg, mb = METAL_BASE_RGB

        matte_flat, mask = _make_rect_canvas(size, rect, lambda *_: (mr, mg, mb, 255))

        def _matte_soft(x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
            nx = (x - x0) / float(x1 - x0)
            d = (nx - 0.5) * 16.0
            return (_clamp(mr + d), _clamp(mg + d), _clamp(mb + d), 255)

        matte_soft, _ = _make_rect_canvas(size, rect, _matte_soft)

        def _specular_metal(x: int, y: int, x0: int, y0: int, x1: int, y1: int) -> tuple[int, int, int, int]:
            edge = min(x - x0, x1 - 1 - x, y - y0, y1 - 1 - y)
            if edge <= 3:
                return (248, 251, 255, 255)  # crisp beveled rim specular highlight
            nx = (x - x0) / float(x1 - x0)
            if 0.35 <= nx <= 0.65:
                return (88, 96, 108, 255)  # dark metallic reflection band
            return (132, 140, 150, 255)

        spec_metal, _ = _make_rect_canvas(size, rect, _specular_metal)

        h_flat = compute_highlight_contrast(matte_flat, mask)
        h_soft = compute_highlight_contrast(matte_soft, mask)
        h_spec = compute_highlight_contrast(spec_metal, mask)

        self.assertEqual(h_flat["highlight_contrast_score"], 0.0)
        self.assertEqual(h_flat["upper_95_vs_median"], 0.0)
        self.assertEqual(h_flat["rim_specular_score"], 0.0)

        self.assertGreater(h_spec["upper_95_vs_median"], 0.35)
        self.assertGreater(h_spec["rim_highlight_contrast"], 0.40)
        self.assertGreater(h_spec["rim_specular_score"], h_soft["rim_specular_score"] * 6.0)
        self.assertGreater(h_spec["highlight_contrast_score"], h_soft["highlight_contrast_score"] * 6.0)
        self.assertGreater(h_spec["rim_pixel_count"], 0)
        self.assertGreater(h_spec["core_pixel_count"], 0)

    def test_contrast_pair_separability_and_untouched_region_stability(self) -> None:
        size = 64
        rect = (8, 8, 56, 56)
        pr, pg, pb = LACE_PINK_BASE_RGB

        plain_img, mask = _make_rect_canvas(size, rect, lambda *_: (pr, pg, pb, 255))

        def _floral(x: int, y: int, x0: int, y0: int, *_: Any) -> tuple[int, int, int, int]:
            d = 42.0 * math.sin((x - x0) * 0.9) * math.cos((y - y0) * 0.9)
            return (_clamp(pr + d * 0.4), _clamp(pg + d), _clamp(pb + d * 0.9), 255)

        floral_img, _ = _make_rect_canvas(size, rect, _floral)

        sep_same = compute_contrast_pair_separability(plain_img, plain_img, mask)
        self.assertEqual(sep_same["separability_score"], 0.0)
        self.assertEqual(sep_same["mean_l1_rgb"], 0.0)
        self.assertEqual(sep_same["high_freq_delta"], 0.0)

        sep_diff = compute_contrast_pair_separability(floral_img, plain_img, mask)
        self.assertGreater(sep_diff["separability_score"], 0.03)
        self.assertGreater(sep_diff["mean_l1_rgb"], 0.03)
        self.assertGreater(sep_diff["high_freq_delta"], 0.02)
        # Base pink tone stays close to #FFD4D4
        self.assertLess(sep_diff["base_color_drift_l1"], 0.05)

        # Untouched region stability: identical -> 1.0; drifted -> significantly lower
        stab_ok = compute_untouched_region_stability(floral_img, floral_img, mask)
        self.assertEqual(stab_ok["stability_score"], 1.0)
        self.assertEqual(stab_ok["mean_l1_rgb_drift"], 0.0)
        self.assertEqual(stab_ok["changed_pixel_count"], 0)
        self.assertEqual(stab_ok["alpha_changed_pixels"], 0)

        drifted_buf = bytearray(floral_img.pixels)
        # Perturb half the masked pixels strongly and change alpha on 1 pixel
        changed = 0
        for y in range(8, 32):
            for x in range(8, 56):
                off = (y * size + x) * 4
                drifted_buf[off] = max(0, drifted_buf[off] - 80)
                drifted_buf[off + 1] = max(0, drifted_buf[off + 1] - 70)
                drifted_buf[off + 2] = max(0, drifted_buf[off + 2] - 60)
                changed += 1
        drifted_buf[(10 * size + 10) * 4 + 3] = 180
        drifted_img = RgbaImage(width=size, height=size, pixels=bytes(drifted_buf))

        stab_bad = compute_untouched_region_stability(floral_img, drifted_img, mask)
        self.assertLess(stab_bad["stability_score"], 0.90)
        self.assertGreater(stab_bad["mean_l1_rgb_drift"], 0.10)
        self.assertEqual(stab_bad["changed_pixel_count"], changed)
        self.assertEqual(stab_bad["alpha_changed_pixels"], 1)

    def test_evaluate_material_detail_report_and_edge_cases(self) -> None:
        fx = render_three_material_canvas(size=64)
        report = evaluate_material_detail_report(
            fx.image,
            {
                "mat_wood": fx.mat_wood_mask,
                "mat_metal": fx.mat_metal_mask,
                "mat_lace": fx.mat_lace_mask,
            },
            contrast_control_image=fx.image,
            contrast_mask_key="mat_lace",
            next_stroke_image=fx.step2_image,
            untouched_mask_weights=fx.untouched_mask,
            metadata={"tag": "unit-test"},
        )
        # Must be strictly JSON-serializable with zero NaN/Inf
        encoded = json.dumps(report, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["schema_version"], 1)
        self.assertEqual(decoded["metadata"]["tag"], "unit-test")
        self.assertEqual(set(decoded["materials"].keys()), {"mat_wood", "mat_metal", "mat_lace"})
        self.assertEqual(decoded["stroke_stability"]["stability_score"], 1.0)
        self.assertEqual(decoded["stroke_stability"]["mean_l1_rgb_drift"], 0.0)
        self.assertIn("composite_detail_score", decoded["summary"])

        # Empty mask returns clean zeros without raising
        empty_mask = bytes(64 * 64)
        self.assertEqual(compute_high_freq_texture_energy(fx.image, empty_mask)["mask_pixel_count"], 0)
        self.assertEqual(compute_directional_anisotropy(fx.image, empty_mask)["dominant_grain_orientation"], "flat")
        self.assertEqual(compute_highlight_contrast(fx.image, empty_mask)["mask_pixel_count"], 0)
        self.assertEqual(
            compute_untouched_region_stability(fx.image, fx.step2_image, empty_mask)["stability_score"],
            1.0,
        )

        # Thin 1px-wide stroke triggers thin-mask fallback cleanly with zero outer-edge bleed
        thin_img, thin_mask = _make_rect_canvas(
            16,
            (4, 2, 5, 14),
            lambda x, y, *_: (255 if y % 2 == 0 else 100, 180, 180, 255),
        )
        thin_hf = compute_high_freq_texture_energy(thin_img, thin_mask)
        self.assertTrue(thin_hf["used_thin_mask_fallback"])
        self.assertGreater(thin_hf["high_freq_energy"], 0.1)

        # Anti-aliased semi-transparent stroke fringe blended over white must NOT fake texture/rim highlights
        aa_img, aa_mask = _make_rect_canvas(
            48,
            (8, 8, 40, 40),
            lambda x, y, x0, y0, x1, y1: (
                (240, 240, 240, 96)
                if min(x - x0, x1 - 1 - x, y - y0, y1 - 1 - y) == 0
                else (120, 120, 120, 255)
            ),
        )
        self.assertEqual(compute_high_freq_texture_energy(aa_img, aa_mask)["high_freq_energy"], 0.0)
        self.assertEqual(compute_directional_anisotropy(aa_img, aa_mask)["anisotropy"], 0.0)
        self.assertEqual(compute_highlight_contrast(aa_img, aa_mask)["rim_specular_score"], 0.0)

        # Fully translucent region (no alpha==255 pixels) still evaluates cleanly via alpha>0 fallback
        translucent_img, translucent_mask = _make_rect_canvas(
            32,
            (4, 4, 28, 28),
            lambda x, y, *_: (_clamp(220 + 30 * math.sin(y * 1.1)), 180, 180, 140),
        )
        self.assertGreater(
            compute_high_freq_texture_energy(translucent_img, translucent_mask)["high_freq_energy"],
            0.01,
        )

        # Dimension mismatch raises ValueError
        small_img = RgbaImage.blank(8, 8, (255, 255, 255, 255))
        with self.assertRaises(ValueError):
            compute_contrast_pair_separability(fx.image, small_img, fx.mat_lace_mask)
        with self.assertRaises(ValueError):
            compute_untouched_region_stability(fx.image, small_img, fx.untouched_mask)
        with self.assertRaises(ValueError):
            compute_high_freq_texture_energy(small_img, bytes(10))

    def test_numpy_stdlib_parity_when_numpy_available(self) -> None:
        if detail_metrics_backend() != "numpy":
            self.skipTest("NumPy not installed in this environment; stdlib path covered above.")
        size = 48
        rect = (6, 6, 42, 42)
        img_a, mask = _make_rect_canvas(
            size,
            rect,
            lambda x, y, *_: (_clamp(140 + 40 * math.sin(y * 0.8) + 20 * math.cos(x * 0.5)), 120, 160, 255),
        )
        img_b, _ = _make_rect_canvas(size, rect, lambda *_: (140, 120, 160, 255))
        for fn, args in (
            (compute_high_freq_texture_energy, (img_a, mask)),
            (compute_directional_anisotropy, (img_a, mask)),
            (compute_highlight_contrast, (img_a, mask)),
            (compute_contrast_pair_separability, (img_a, img_b, mask)),
            (compute_untouched_region_stability, (img_a, img_b, mask)),
        ):
            r_np = fn(*args, use_numpy=True)
            r_py = fn(*args, use_numpy=False)
            self.assertEqual(r_np, r_py, f"NumPy/stdlib mismatch in {fn.__name__}")


class TestPreviewDetailFixtureAndDryRunCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_three_material_canvas_fixture_masks_colors_and_stroke_step2(self) -> None:
        fx = render_three_material_canvas(size=128)
        self.assertEqual((fx.width, fx.height), (128, 128))
        self.assertEqual(fx.lace_base_hex, "#FFD4D4")

        # Masks must be strictly disjoint and cover foreground pixels
        total = fx.width * fx.height
        overlap = sum(
            1
            for i in range(total)
            if (fx.mat_wood_mask[i] > 0) + (fx.mat_metal_mask[i] > 0) + (fx.mat_lace_mask[i] > 0) > 1
        )
        self.assertEqual(overlap, 0)
        self.assertGreater(fx.mat_wood_mask.count(255), 500)
        self.assertGreater(fx.mat_metal_mask.count(255), 500)
        self.assertGreater(fx.mat_lace_mask.count(255), 500)

        # Lace interior pixel has exact #FFD4D4 pink color
        lx = (fx.lace_bbox[0] + fx.lace_bbox[2]) // 2
        ly = (fx.lace_bbox[1] + fx.lace_bbox[3]) // 2
        self.assertEqual(fx.image.get_pixel(lx, ly), (*LACE_PINK_BASE_RGB, 255))
        # Background corner is canonical transparent (0, 0, 0, 0)
        self.assertEqual(fx.image.get_pixel(0, 0), (0, 0, 0, 0))

        # Step 2 touches ONLY touched_mask (disjoint from untouched_mask)
        touch_overlap = sum(
            1 for i in range(total) if fx.touched_mask[i] > 0 and fx.untouched_mask[i] > 0
        )
        self.assertEqual(touch_overlap, 0)
        self.assertGreater(fx.touched_mask.count(255), 10)
        stab_in = compute_untouched_region_stability(fx.image, fx.step2_image, fx.untouched_mask)
        self.assertEqual(stab_in["stability_score"], 1.0)
        self.assertEqual(stab_in["changed_pixel_count"], 0)

    def test_compare_preview_detail_dry_run_end_to_end(self) -> None:
        out_root = self.tmp_dir / "runs"
        stdout_buf = io.StringIO()
        old_stdout = sys.stdout
        try:
            sys.stdout = stdout_buf
            code = preview_detail_cli_main(
                [
                    "--dry-run",
                    "--base-size",
                    "64",
                    "--high-size",
                    "128",
                    "--repeats",
                    "2",
                    "--tile-size",
                    "64",
                    "--output-dir",
                    str(out_root),
                    "--run-id",
                    "dry-e2e",
                    "--json-summary",
                ]
            )
        finally:
            sys.stdout = old_stdout

        self.assertEqual(code, EXIT_OK)
        manifest = json.loads(stdout_buf.getvalue())
        self.assertEqual(manifest["issue"], 75)
        self.assertEqual(manifest["parent_issue"], 72)
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertEqual(manifest["config"]["device"], "cpu")
        self.assertFalse(manifest["gpu"]["available"])

        # All 4 single-factor sweeps must be populated
        all_conds = build_detail_sweep_conditions(full_steps_cfg_grid=False)
        full_grid_conds = build_detail_sweep_conditions(full_steps_cfg_grid=True)
        self.assertEqual(len(all_conds), 11)
        self.assertEqual(len(full_grid_conds), 17)
        self.assertEqual(len(manifest["conditions"]), len(all_conds))
        for sweep_key in ("steps_cfg", "vae", "resolution", "preview_vs_finish"):
            self.assertGreaterEqual(len(manifest["sweeps"][sweep_key]), 2)

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        self.assertIn(BASELINE_CONDITION_ID, by_id)

        for rec in manifest["conditions"]:
            self.assertEqual(rec["status"], "ok")
            self.assertEqual(rec["invariants"]["transparent_bg_changed_pixels"], 0)
            self.assertEqual(rec["invariants"]["alpha_mismatched_pixels"], 0)
            self.assertEqual(rec["invariants"]["adjacent_wood_bleed_l1"], 0.0)
            self.assertEqual(rec["invariants"]["adjacent_metal_bleed_l1"], 0.0)
            self.assertGreater(rec["invariants"]["touched_stroke_zone_l1"], 0.0)
            self.assertIsNotNone(rec["timings"]["cold_gpu_ms"])
            self.assertEqual(len(rec["timings"]["warm_gpu_ms"]), 2)

            sm = rec["detail_report"]["summary"]
            self.assertGreater(sm["lace_high_freq_energy"], 0.01)
            self.assertGreater(sm["wood_directional_anisotropy"], 0.50)
            self.assertGreater(sm["metal_rim_specular_score"], 0.05)
            self.assertGreater(sm["contrast_pair_separability"], 0.015)
            self.assertGreater(sm["contrast_pair_high_freq_delta"], 0.01)
            self.assertEqual(sm["untouched_stability_score"], 1.0)

            for pkey in ("floral_png", "plain_control_png", "stroke_step2_png"):
                png_path = Path(rec["output_paths"][pkey])
                self.assertTrue(png_path.is_file())
                dec = read_png_file(png_path)
                self.assertEqual((dec.width, dec.height), (rec["width"], rec["height"]))

        # Verify monotonic sweep sanity in stub: Finish 1024 > Baseline 512 TAESDXL on lace detail
        base_hf = by_id[BASELINE_CONDITION_ID]["detail_report"]["summary"]["lace_high_freq_energy"]
        full_vae_hf = by_id["vae_full_lcm_s6_cfg1p5_512"]["detail_report"]["summary"]["lace_high_freq_energy"]
        fin_512_hf = by_id["finish_euler_30step_cfg7p5_512"]["detail_report"]["summary"]["lace_high_freq_energy"]
        self.assertGreater(full_vae_hf, base_hf)
        self.assertGreater(fin_512_hf, base_hf)

        # Verify manifest.json, summary.md, and contact_sheet.png on disk
        manifest_path = Path(manifest["artifacts"]["manifest_json"])
        summary_path = Path(manifest["artifacts"]["summary_md"])
        sheet_path = Path(manifest["artifacts"]["contact_sheet_png"])
        self.assertTrue(manifest_path.is_file())
        self.assertTrue(summary_path.is_file())
        self.assertTrue(sheet_path.is_file())

        reloaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(reloaded["run_id"], "dry-e2e")

        summary_text = summary_path.read_text(encoding="utf-8")
        self.assertIn("Sweep 1: LCM Steps & CFG (64x64, strength=0.55 fixed)", summary_text)
        self.assertIn("Sweep 2: TAESDXL vs Full SDXL VAE", summary_text)
        self.assertIn("Sweep 3: 64x64 vs 128x128 Resolution", summary_text)
        self.assertIn("Sweep 4: Preview vs Manual Finish Side-by-Side", summary_text)
        self.assertIn(BASELINE_CONDITION_ID, summary_text)

        sheet_img = read_png_file(sheet_path)
        layout = manifest["contact_sheet_layout"]
        self.assertEqual((sheet_img.width, sheet_img.height), (layout["width"], layout["height"]))
        self.assertEqual(len(layout["rows"]), 5)  # 1x + 4 zoomed material crop rows
        self.assertEqual(len(layout["columns"]), 1 + len(all_conds))
        # Contact sheet must have rich non-uniform pixel content across tiles
        self.assertGreater(len(set(sheet_img.pixels[::97])), 20)

    def test_stub_backend_validation_and_gpu_policy_cli_subprocess(self) -> None:
        # --backend stub works cleanly with subset of conditions
        code, manifest, mpath = run_preview_detail_benchmark(
            PreviewDetailConfig(
                output_dir=self.tmp_dir / "stub_run",
                run_id="stub-subset",
                base_size=64,
                high_size=64,
                repeats=1,
                tile_size=64,
                backend="stub",
                conditions=(BASELINE_CONDITION_ID, "finish_euler_30step_cfg7p5_512"),
            )
        )
        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()
        self.assertEqual(manifest["execution_mode"], "cpu_stub")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertEqual(manifest["config"]["device"], "cpu")
        self.assertEqual(manifest["counts"]["succeeded"], 2)

        # Validation error: strength too low -> effective steps == 0 for 4-step condition
        bad_code, bad_manifest, _ = run_preview_detail_benchmark(
            PreviewDetailConfig(
                output_dir=self.tmp_dir / "bad_val",
                base_size=64,
                high_size=64,
                strength=0.1,
                backend="dry-run",
            )
        )
        self.assertEqual(bad_code, EXIT_VALIDATION_ERROR)
        self.assertEqual(bad_manifest["error"]["error_code"], "VALIDATION_ERROR")

        # Subprocess refuses --backend diffusers --device cuda when no GPU/packages exist
        proc = subprocess.run(
            [
                sys.executable,
                "experiments/compare_preview_detail.py",
                "--backend",
                "diffusers",
                "--device",
                "cuda",
                "--base-size",
                "64",
                "--high-size",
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

    def test_dry_run_and_stub_never_claim_cuda_in_manifest_config(self) -> None:
        cases = (
            ("dry_run_default_device", ["--dry-run"]),
            ("dry_run_explicit_cuda_overridden", ["--dry-run", "--device", "cuda"]),
            ("stub_default_device", ["--backend", "stub"]),
            ("stub_explicit_cuda_overridden", ["--backend", "stub", "--device", "cuda"]),
        )
        for run_id, extra_args in cases:
            with self.subTest(case=run_id):
                stdout_buf = io.StringIO()
                old_stdout = sys.stdout
                try:
                    sys.stdout = stdout_buf
                    code = preview_detail_cli_main(
                        [
                            *extra_args,
                            "--base-size",
                            "64",
                            "--high-size",
                            "64",
                            "--repeats",
                            "1",
                            "--no-warmup",
                            "--tile-size",
                            "64",
                            "--conditions",
                            BASELINE_CONDITION_ID,
                            "--output-dir",
                            str(self.tmp_dir / "device_hygiene"),
                            "--run-id",
                            run_id,
                            "--json-summary",
                        ]
                    )
                finally:
                    sys.stdout = old_stdout

                self.assertEqual(code, EXIT_OK)
                manifest = json.loads(stdout_buf.getvalue())
                self.assertEqual(manifest["config"]["device"], "cpu")
                self.assertFalse(manifest["gpu"]["available"])
                self.assertFalse(manifest["real_gpu_verified"])
                reloaded = json.loads(
                    Path(manifest["artifacts"]["manifest_json"]).read_text(encoding="utf-8")
                )
                self.assertEqual(reloaded["config"]["device"], "cpu")
                self.assertFalse(reloaded["real_gpu_verified"])

    def test_compare_layout_synthesis_dry_run_size_64_zero_protected_sibling_drift(self) -> None:
        out_dir = self.tmp_dir / "layout_64"
        rc = layout_synthesis_cli_main(
            [
                "--dry-run",
                "--size",
                "64",
                "--seeds",
                "42",
                "--modes",
                "preview",
                "finish",
                "--no-images",
                "--output-dir",
                str(out_dir),
            ]
        )
        self.assertEqual(rc, 0)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertEqual(manifest["device"], "cpu")
        self.assertEqual(manifest["canvas_size"], {"width": 64, "height": 64})
        inv = manifest["invariants"]
        self.assertEqual(inv["protected_sibling_max_changed_pixels"], 0)
        self.assertEqual(inv["outside_lasso_max_changed_pixels"], 0)
        self.assertEqual(inv["neighbor_crystal_max_changed_pixels"], 0)
        self.assertEqual(inv["invalid_transparent_max_pixels"], 0)
        self.assertTrue(inv["all_painted_color_beat_red_ref"])
        self.assertGreater(inv["min_bottle_protruding_pixels"], 0)
        self.assertGreater(inv["min_mug_carved_hole_pixels"], 0)


class TestMockedCudaDiffusersPreviewDetailBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _build_fake_cuda_modules(
        self,
        *,
        device_name: str = "NVIDIA A100-SXM4-40GB",
    ) -> tuple[types.SimpleNamespace, types.SimpleNamespace, Any, dict[str, Any]]:
        trace: dict[str, Any] = {
            "pipe_to_calls": [],
            "lora_loads": 0,
            "lora_enabled_history": [],
            "taesdxl_loads": 0,
            "taesdxl_to_calls": [],
            "vae_encode_kinds": [],
            "vae_decode_kinds": [],
            "scheduler_used": [],
            "unet_dtypes": [],
        }

        def _zeros(shape: tuple[int, ...], val: float = 0.0) -> Any:
            if len(shape) == 1:
                return [val for _ in range(shape[0])]
            return [_zeros(shape[1:], val) for _ in range(shape[0])]

        def _shape(d: Any) -> tuple[int, ...]:
            if isinstance(d, list) and d:
                return (len(d),) + _shape(d[0])
            return ()

        def _binop(a: Any, b: Any, fn: Any) -> Any:
            if isinstance(a, list) and isinstance(b, list):
                if len(a) == len(b):
                    return [_binop(x, y, fn) for x, y in zip(a, b)]
                if len(b) == 1:
                    return [_binop(x, b[0], fn) for x in a]
                if len(a) == 1:
                    return [_binop(a[0], y, fn) for y in b]
            if isinstance(a, list):
                return [_binop(x, b, fn) for x in a]
            if isinstance(b, list):
                return [_binop(a, y, fn) for y in b]
            return fn(a, b)

        class FakeTensor:
            def __init__(self, data: Any, *, device: str = "cuda", dtype: str = "bf16") -> None:
                self.data = data
                self.device = device
                self.dtype = dtype
                self.shape = _shape(data)

            def to(self, device: Any = None, dtype: Any = None) -> "FakeTensor":
                return FakeTensor(
                    self.data,
                    device=str(device) if device is not None else self.device,
                    dtype=str(dtype) if dtype is not None else self.dtype,
                )

            def detach(self) -> "FakeTensor":
                return self

            def float(self) -> "FakeTensor":
                return FakeTensor(self.data, device=self.device, dtype="fp32")

            def chunk(self, n: int, dim: int = 0) -> tuple["FakeTensor", "FakeTensor"]:
                half = len(self.data) // 2
                return (
                    FakeTensor(self.data[:half], device=self.device, dtype=self.dtype),
                    FakeTensor(self.data[half:], device=self.device, dtype=self.dtype),
                )

            def __add__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x + y), device=self.device, dtype=self.dtype)

            def __sub__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x - y), device=self.device, dtype=self.dtype)

            def __mul__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x * y), device=self.device, dtype=self.dtype)

            def __rmul__(self, o: Any) -> "FakeTensor":
                return self.__mul__(o)

            def __truediv__(self, o: Any) -> "FakeTensor":
                od = o.data if isinstance(o, FakeTensor) else o
                return FakeTensor(_binop(self.data, od, lambda x, y: x / y), device=self.device, dtype=self.dtype)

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
                self.seed = 0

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

        class FakePilMod:
            @staticmethod
            def frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakePilImage:
                return FakePilImage(size, data)

        class FakeImageProcessor:
            def preprocess(self, img: FakePilImage) -> FakeTensor:
                w, h = img.size
                raw = img.tobytes()
                c0 = [[(raw[(y * w + x) * 3] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
                c1 = [[(raw[(y * w + x) * 3 + 1] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
                c2 = [[(raw[(y * w + x) * 3 + 2] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
                return FakeTensor([[c0, c1, c2]], device="cpu", dtype="fp32")

            def postprocess(self, tensor: FakeTensor, output_type: str = "pil") -> list[FakePilImage]:
                _, _, h, w = tensor.shape
                c0, c1, c2 = tensor.data[0][0], tensor.data[0][1], tensor.data[0][2]
                out = bytearray(w * h * 3)
                for y in range(h):
                    ro = y * w * 3
                    for x in range(w):
                        for ci, ch in enumerate((c0, c1, c2)):
                            iv = int(round((ch[y][x] * 0.5 + 0.5) * 255.0))
                            out[ro + x * 3 + ci] = 0 if iv < 0 else (255 if iv > 255 else iv)
                return [FakePilImage((w, h), bytes(out))]

        class FakeVae:
            def __init__(self, kind: str, scaling_factor: float) -> None:
                self.kind = kind
                self.dtype = "bf16"
                self.config = types.SimpleNamespace(scaling_factor=scaling_factor)

            def to(self, device: Any = None, dtype: Any = None) -> "FakeVae":
                if dtype is not None:
                    self.dtype = str(dtype)
                if self.kind == "tiny":
                    trace["taesdxl_to_calls"].append((device, dtype))
                return self

            def eval(self) -> "FakeVae":
                return self

            def encode(self, image_tensor: FakeTensor) -> Any:
                trace["vae_encode_kinds"].append(self.kind)
                _, _, h, w = image_tensor.shape
                lh, lw = h // 8, w // 8
                lat = [
                    [
                        [image_tensor.data[0][min(ch, 2)][ly * 8][lx * 8] for lx in range(lw)]
                        for ly in range(lh)
                    ]
                    for ch in range(4)
                ]
                t = FakeTensor([lat], device=image_tensor.device, dtype=image_tensor.dtype)
                if self.kind == "tiny":
                    return types.SimpleNamespace(latents=t)
                return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda generator=None: t))

            def decode(self, latents: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
                trace["vae_decode_kinds"].append(self.kind)
                _, _, lh, lw = latents.shape
                h, w = lh * 8, lw * 8
                rgb = [
                    [[latents.data[0][ch][y // 8][x // 8] for x in range(w)] for y in range(h)]
                    for ch in range(3)
                ]
                return (FakeTensor([rgb], device=latents.device, dtype=latents.dtype),)

        class FakeAutoencoderTiny:
            @classmethod
            def from_pretrained(cls, repo: str, **kwargs: Any) -> FakeVae:
                trace["taesdxl_loads"] += 1
                return FakeVae("tiny", scaling_factor=1.0)

        class FakeUNet:
            def __init__(self) -> None:
                self.dtype = "bf16"

            def __call__(
                self,
                sample: FakeTensor,
                timestep: Any,
                *,
                encoder_hidden_states: FakeTensor,
                added_cond_kwargs: dict[str, Any],
                return_dict: bool = False,
            ) -> tuple[FakeTensor]:
                trace["unet_dtypes"].append((sample.dtype, encoder_hidden_states.dtype))
                sig = encoder_hidden_states.data[-1][0][0]
                lh, lw = sample.shape[2], sample.shape[3]
                cond = [_zeros((lh, lw), sig if ch < 3 else 0.0) for ch in range(4)]
                if sample.shape[0] == 2:
                    uncond = _zeros((4, lh, lw), 0.0)
                    return (FakeTensor([uncond, cond], device=sample.device, dtype=sample.dtype),)
                return (FakeTensor([cond], device=sample.device, dtype=sample.dtype),)

        class FakeScheduler:
            order = 1
            init_noise_sigma = 1.0

            def __init__(self, name: str) -> None:
                self.name = name
                self.config = {"num_train_timesteps": 1000}
                self.timesteps: list[int] = []

            @classmethod
            def from_config(cls, cfg: dict[str, Any], **kwargs: Any) -> "FakeScheduler":
                return cls(cls.__name__)

            def set_timesteps(self, n: int, device: str = "cuda") -> None:
                trace["scheduler_used"].append((self.name, n))
                step = max(1, 1000 // n)
                self.timesteps = [1000 - i * step for i in range(n)]

            def set_begin_index(self, idx: int) -> None:
                return None

            def scale_model_input(self, sample: FakeTensor, t: Any) -> FakeTensor:
                return sample

            def add_noise(self, orig: FakeTensor, noise: FakeTensor, t: Any) -> FakeTensor:
                return orig + noise * 0.01

            def step(
                self,
                model_output: FakeTensor,
                t: Any,
                sample: FakeTensor,
                return_dict: bool = False,
                generator: Any = None,
            ) -> tuple[FakeTensor]:
                return (sample - model_output * 0.01,)

        class EulerDiscreteScheduler(FakeScheduler):
            pass

        class LCMScheduler(FakeScheduler):
            pass

        class FakePipe:
            _commit_hash = "sdxl-rev-75"
            vae_scale_factor = 8

            def __init__(self) -> None:
                self.scheduler: FakeScheduler = EulerDiscreteScheduler("EulerDiscreteScheduler")
                self.vae = FakeVae("full", scaling_factor=0.13025)
                self.unet = FakeUNet()
                self.image_processor = FakeImageProcessor()
                self.config = types.SimpleNamespace(requires_aesthetics_score=False)
                self.dtype = "fp16"

            @classmethod
            def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakePipe":
                return cls()

            def to(self, device: Any = None, dtype: Any = None) -> "FakePipe":
                if dtype is not None:
                    self.dtype = str(dtype)
                    self.vae.dtype = str(dtype)
                    self.unet.dtype = str(dtype)
                trace["pipe_to_calls"].append((device, dtype))
                return self

            def set_progress_bar_config(self, disable: bool = True) -> None:
                return None

            def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
                trace["lora_loads"] += 1

            def enable_lora(self) -> None:
                trace["lora_enabled_history"].append(True)

            def disable_lora(self) -> None:
                trace["lora_enabled_history"].append(False)

            def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
                return None

            def encode_prompt(
                self,
                *,
                prompt: str,
                prompt_2: Any = None,
                device: str = "cuda",
                num_images_per_prompt: int = 1,
                do_classifier_free_guidance: bool = True,
                negative_prompt: str | None = None,
                negative_prompt_2: Any = None,
            ) -> tuple[FakeTensor, FakeTensor | None, FakeTensor, FakeTensor | None]:
                pl = prompt.lower()
                sig = 0.18 if "lace" in pl else (0.04 if "plain" in pl else 0.10)
                pos = FakeTensor([[[sig] * 4]], device=device, dtype=self.unet.dtype)
                pool = FakeTensor([[sig] * 4], device=device, dtype=self.unet.dtype)
                if do_classifier_free_guidance:
                    neg = FakeTensor([[[0.0] * 4]], device=device, dtype=self.unet.dtype)
                    npool = FakeTensor([[0.0] * 4], device=device, dtype=self.unet.dtype)
                    return pos, neg, pool, npool
                return pos, None, pool, None

        cuda_ns = types.SimpleNamespace(
            OutOfMemoryError=RuntimeError,
            Event=FakeEvent,
            is_available=lambda: True,
            get_device_name=lambda idx: device_name,
            get_device_properties=lambda idx: types.SimpleNamespace(total_memory=40 * 1024**3),
            synchronize=lambda idx=0: None,
            reset_peak_memory_stats=lambda idx=0: None,
            empty_cache=lambda: None,
            memory_allocated=lambda idx=0: 12 * 1024**3,
            max_memory_allocated=lambda idx=0: 16 * 1024**3,
            max_memory_reserved=lambda idx=0: 18 * 1024**3,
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
            tensor=lambda data, device="cuda", dtype="bf16": FakeTensor(data, device=device, dtype=dtype),
            cat=lambda ts, dim=0: FakeTensor(
                [row for t in ts for row in t.data], device=ts[0].device, dtype=ts[0].dtype
            ),
            randn=lambda shape, generator=None, device="cuda", dtype="bf16": FakeTensor(
                _zeros(shape, 0.01), device=device, dtype=dtype
            ),
        )
        diffusers_ns = types.SimpleNamespace(
            StableDiffusionXLImg2ImgPipeline=FakePipe,
            AutoencoderKL=FakePipe,
            AutoencoderTiny=FakeAutoencoderTiny,
            EulerDiscreteScheduler=EulerDiscreteScheduler,
            LCMScheduler=LCMScheduler,
        )
        return torch_ns, diffusers_ns, FakePilMod, trace

    def test_mocked_a100_taesdxl_vs_full_vae_and_preview_vs_finish(self) -> None:
        torch_ns, diffusers_ns, pil_mod, trace = self._build_fake_cuda_modules(
            device_name="NVIDIA A100-SXM4-40GB"
        )
        backend = DiffusersPreviewDetailBackend(
            torch_module=torch_ns,
            diffusers_module=diffusers_ns,
            pil_image_module=pil_mod,
        )
        cfg = PreviewDetailConfig(
            output_dir=self.tmp_dir / "a100_mock",
            run_id="a100-mock",
            base_size=32,
            high_size=64,
            repeats=1,
            warmup=True,
            tile_size=64,
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            conditions=(
                BASELINE_CONDITION_ID,
                "vae_full_lcm_s6_cfg1p5_512",
                "finish_euler_30step_cfg7p5_512",
            ),
        )
        code, manifest, mpath = run_preview_detail_benchmark(cfg, backend=backend)
        self.assertEqual(code, EXIT_OK)
        assert mpath is not None and mpath.is_file()
        self.assertEqual(manifest["execution_mode"], "gpu_diffusers")
        self.assertTrue(manifest["real_gpu_verified"])
        self.assertEqual(manifest["config"]["device"], "cuda")
        self.assertEqual(manifest["gpu"]["gpu_policy_matched"], "A100")

        # Zero weight reloads for TAESDXL & LCM-LoRA across preview/full-VAE/finish transitions
        self.assertEqual(trace["taesdxl_loads"], 1)
        self.assertEqual(trace["lora_loads"], 1)
        self.assertFalse(manifest["vae_manager_stats"]["weights_reloaded"])
        self.assertIn("tiny", trace["vae_encode_kinds"])
        self.assertIn("full", trace["vae_encode_kinds"])
        self.assertTrue(all(dt == ("bf16", "bf16") for dt in trace["unet_dtypes"]))

        by_id = {c["condition_id"]: c for c in manifest["conditions"]}
        self.assertEqual(by_id[BASELINE_CONDITION_ID]["timings"]["timing_method"], "cuda_event")
        self.assertEqual(by_id[BASELINE_CONDITION_ID]["timings"]["cold_gpu_ms"], 88.5)
        self.assertEqual(by_id[BASELINE_CONDITION_ID]["timings"]["median_warm_gpu_ms"], 88.5)
        self.assertGreater(by_id[BASELINE_CONDITION_ID]["vram"]["peak_allocated_mib"], 10000.0)
        self.assertEqual(by_id[BASELINE_CONDITION_ID]["vae_active"], "tiny")
        self.assertEqual(by_id["vae_full_lcm_s6_cfg1p5_512"]["vae_active"], "full")
        self.assertFalse(by_id["finish_euler_30step_cfg7p5_512"]["lora_active"])

    def test_mocked_cuda_rejects_non_a100_h100_gpu(self) -> None:
        torch_ns, diffusers_ns, pil_mod, _ = self._build_fake_cuda_modules(
            device_name="NVIDIA Tesla T4"
        )
        backend = DiffusersPreviewDetailBackend(
            torch_module=torch_ns,
            diffusers_module=diffusers_ns,
            pil_image_module=pil_mod,
        )
        cfg = PreviewDetailConfig(
            output_dir=self.tmp_dir / "t4_reject",
            base_size=32,
            high_size=64,
            backend="diffusers",
            device="cuda",
        )
        code, manifest, mpath = run_preview_detail_benchmark(cfg, backend=backend)
        self.assertEqual(code, EXIT_ENV_POLICY_ERROR)
        self.assertIsNone(mpath)
        self.assertEqual(manifest["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")


if __name__ == "__main__":
    unittest.main()
