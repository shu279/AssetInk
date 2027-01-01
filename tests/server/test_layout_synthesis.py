"""Comprehensive unit, invariant, parity, and CLI tests for Issue #86 layout-guided object synthesis.

Verifies all 4 steps and safety invariants:
- Step 1: Same-color distinct `material.id` separation, jagged-contour smoothing invariance,
  multi-color coarse distribution preservation, padded `generation_box` clamping & region-mask
  intersection, and automatic dark-slate backdrop selection for bright white subjects.
- Step 2: Two-phase coarse color guidance schedule (early steps active & tapered, late steps
  strictly 0 mutation), painted base color priority over conflicting-color reference photo
  (with 3D highlight/shadow preservation), prompt-blank fallback to `name`, and Japanese
  translation via `server.inference.prompt_i18n.translate_material_prompt` + shape enrichment.
- Step 3: Protruding cork/neck outside rough blob preserved in straight-alpha extraction
  (contrasted with legacy `preserve` stencil clipping), interior handle-hole carving without
  Swiss-cheese holes on interior white specular highlights, adjacent same-color object
  isolation (0 pixel bleed between potion bottle & crystal), selective regeneration protection
  of confirmed siblings (including protruding parts), strict 0-pixel outside-lasso invariance,
  and NumPy/stdlib parity.
- Step 4: Deterministic sibling-independent fingerprints (`compute_object_layout_fingerprints`,
  `diff_dirty_object_ids`), preview/finish layout metadata identity, and A100/H100 GPU guard.
- CLI: End-to-end `--dry-run` execution of `experiments/compare_layout_synthesis.py` across
  3 seeds `[42, 101, 202]` and both `preview` and `finish` modes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import types
import unittest
from typing import Any
from unittest import mock

from experiments import compare_layout_synthesis as cli_mod
from experiments.compare_layout_synthesis import (
    JP_CRYSTAL_PROMPT,
    JP_MUG_PROMPT,
    JP_POTION_PROMPT,
    LIGHT_BLUE_HEX,
    LIGHT_BLUE_RGB,
    PINK_HEX,
    PINK_RGB,
    build_floral_reference_image,
    build_protected_sibling_eval_mask,
    build_rect_region_mask,
    build_red_conflict_reference_image,
    build_vertical_stripes_reference_image,
    compute_mean_l1_rgb_bytes,
    compute_mean_l1_rgba,
    count_changed_outside_mask,
    count_invalid_transparent_pixels,
    make_material_spec,
    measure_foreground_stats,
    merge_rgba_layers,
    render_rough_circle_blob,
)
from server.inference import layout_synthesis as ls_mod
from server.inference.base import GpuPolicyError, JobCancelledError, compose_output_rgba, composite_rgba_over_rgb
from server.inference.layout_synthesis import (
    DEFAULT_LAYOUT_IP_ADAPTER_SCALE,
    DEFAULT_SDXL_MIN_SYNTHESIS_SIZE,
    DEFAULT_SDXL_SIZE_MULTIPLE,
    CoarseColorGuidanceConfig,
    ConflictResolutionPolicy,
    DiffusersLayoutObjectSynthesizer,
    ObjectSynthesisResult,
    StubLayoutObjectSynthesizer,
    apply_hue_preserving_chroma_guard,
    blend_coarse_color_guidance,
    blend_latent_coarse_guidance,
    build_object_synthesis_plan,
    build_object_synthesis_plan_from_request,
    compose_object_synthesis_results,
    compute_coarse_guidance_weight,
    compute_effective_layout_reference_weight,
    compute_object_layout_fingerprints,
    compute_sdxl_synthesis_size,
    diff_dirty_object_ids,
    diff_object_layout_changes,
    extract_object_foreground_rgba,
    extract_object_layouts,
    object_allows_interior_holes,
    resolve_object_prompt,
    run_layout_guided_synthesis,
)
from server.inference.material_reference import MaterialReferenceSpec
from server.inference.silhouette import DEFAULT_DARK_BACKDROP_RGB, DEFAULT_LIGHT_BACKDROP_RGB
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec, ReferenceImageSpec


def _make_two_tone_blob(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    top_rgb: tuple[int, int, int],
    bot_rgb: tuple[int, int, int],
) -> tuple[RgbaImage, bytes]:
    px = bytearray(width * height * 4)
    mask = bytearray(width * height)
    for y in range(height):
        dy = (y + 0.5) - cy
        row = y * width
        for x in range(width):
            dx = (x + 0.5) - cx
            if math.hypot(dx, dy) <= radius:
                idx = row + x
                o = idx * 4
                rgb = top_rgb if dy < 0 else bot_rgb
                px[o], px[o + 1], px[o + 2], px[o + 3] = rgb[0], rgb[1], rgb[2], 255
                mask[idx] = 255
    return RgbaImage(width, height, bytes(px)), bytes(mask)


class TestStep1CoarseLayoutExtraction(unittest.TestCase):
    def test_same_color_distinct_material_ids_strictly_separated(self) -> None:
        w, h = 160, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 46.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 114.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        mat_a = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_b = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)

        layouts = extract_object_layouts(canvas, (mat_a, mat_b))
        self.assertEqual(len(layouts), 2)
        self.assertEqual([l.material_id for l in layouts], ["mat_potion", "mat_crystal"])

        la, lb = layouts
        self.assertAlmostEqual(la.centroid[0], 46.0, delta=1.0)
        self.assertAlmostEqual(lb.centroid[0], 114.0, delta=1.0)
        self.assertAlmostEqual(la.centroid[1], 96.0, delta=1.0)
        self.assertAlmostEqual(lb.centroid[1], 96.0, delta=1.0)
        # Same exact painted RGB color on both, yet isolated masks & seeds!
        self.assertEqual(la.dominant_rgb, LIGHT_BLUE_RGB)
        self.assertEqual(lb.dominant_rgb, LIGHT_BLUE_RGB)
        self.assertAlmostEqual(la.spread[0], 20.0, delta=2.0)
        self.assertAlmostEqual(lb.spread[0], 20.0, delta=2.0)
        # Generation boxes are expanded beyond tight bboxes for protruding parts
        self.assertLess(la.generation_box[1], la.bbox[1])
        self.assertGreater(la.generation_box[2], la.bbox[2])
        # Each crop_seed_rgba strictly contains only its own material pixels
        la_stats = measure_foreground_stats(la.crop_seed_rgba)
        lb_stats = measure_foreground_stats(lb.crop_seed_rgba)
        self.assertEqual(la_stats["pixel_count"], la.pixel_count)
        self.assertEqual(lb_stats["pixel_count"], lb.pixel_count)

    def test_jagged_contour_smoothing_destroys_high_frequency_brush_bumps(self) -> None:
        w, h = 160, 160
        img_clean, mask_clean = render_rough_circle_blob(w, h, 72.0, 96.0, 24.0, LIGHT_BLUE_RGB)
        img_jagged, mask_jagged = render_rough_circle_blob(
            w, h, 72.0, 96.0, 24.0, LIGHT_BLUE_RGB, jagged_amp=0.14, jagged_freq=11
        )
        mat_c = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_clean, w, h)
        mat_j = make_material_spec("mat_obj", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_jagged, w, h)

        lc = extract_object_layouts(img_clean, (mat_c,))[0]
        lj = extract_object_layouts(img_jagged, (mat_j,))[0]

        # Moment-based centroid, spread, and dominant color stay nearly invariant
        self.assertLess(math.hypot(lc.centroid[0] - lj.centroid[0], lc.centroid[1] - lj.centroid[1]), 1.5)
        self.assertLess(abs(lc.spread[0] - lj.spread[0]) / lc.spread[0], 0.08)
        self.assertLess(abs(lc.spread[1] - lj.spread[1]) / lc.spread[1], 0.08)
        self.assertEqual(lc.dominant_rgb, lj.dominant_rgb)

        # Measure raw sketch RGB L1 vs smoothed coarse guide RGB L1 on their shared intersection box
        ix0 = max(lc.generation_box[0], lj.generation_box[0])
        iy0 = max(lc.generation_box[1], lj.generation_box[1])
        ix1 = min(lc.generation_box[2], lj.generation_box[2])
        iy1 = min(lc.generation_box[3], lj.generation_box[3])

        raw_clean_rgb = composite_rgba_over_rgb(img_clean, lc.backdrop_rgb)
        raw_jag_rgb = composite_rgba_over_rgb(img_jagged, lj.backdrop_rgb)

        raw_diff = 0
        guide_diff = 0
        cnt = 0
        for y in range(iy0, iy1):
            for x in range(ix0, ix1):
                ro = (y * w + x) * 3
                raw_diff += (
                    abs(raw_clean_rgb[ro] - raw_jag_rgb[ro])
                    + abs(raw_clean_rgb[ro + 1] - raw_jag_rgb[ro + 1])
                    + abs(raw_clean_rgb[ro + 2] - raw_jag_rgb[ro + 2])
                )
                oc = ((y - lc.generation_box[1]) * lc.generation_width + (x - lc.generation_box[0])) * 3
                oj = ((y - lj.generation_box[1]) * lj.generation_width + (x - lj.generation_box[0])) * 3
                guide_diff += (
                    abs(lc.coarse_guide_rgb[oc] - lj.coarse_guide_rgb[oj])
                    + abs(lc.coarse_guide_rgb[oc + 1] - lj.coarse_guide_rgb[oj + 1])
                    + abs(lc.coarse_guide_rgb[oc + 2] - lj.coarse_guide_rgb[oj + 2])
                )
                cnt += 1

        raw_l1 = raw_diff / float(cnt)
        guide_l1 = guide_diff / float(cnt)
        self.assertGreater(raw_l1, 5.0)
        self.assertLess(guide_l1, 4.0)
        self.assertLess(guide_l1, raw_l1 * 0.35)

    def test_multi_color_coarse_distribution_preserved_in_guide(self) -> None:
        w, h = 128, 128
        gold = (240, 195, 60)
        blue = (70, 165, 240)
        img, mask = _make_two_tone_blob(w, h, 64.0, 64.0, 24.0, top_rgb=gold, bot_rgb=blue)
        mat = make_material_spec("mat_two", "二色瓶", JP_POTION_PROMPT, "#46A5F0", mask, w, h)

        lay = extract_object_layouts(img, (mat,))[0]
        self.assertEqual(len(lay.coarse_color_grid), lay.coarse_grid_size * lay.coarse_grid_size)
        self.assertGreaterEqual(len(lay.color_swatches), 2)

        # Sample top interior vs bottom interior of smoothed coarse guide
        gx0, gy0, _, _ = lay.generation_box
        cx_l = int(round(lay.centroid[0] - gx0))
        top_y = max(0, int(round((lay.centroid[1] - 12.0) - gy0)))
        bot_y = min(lay.generation_height - 1, int(round((lay.centroid[1] + 12.0) - gy0)))
        ot = (top_y * lay.generation_width + cx_l) * 3
        ob = (bot_y * lay.generation_width + cx_l) * 3
        top_px = (lay.coarse_guide_rgb[ot], lay.coarse_guide_rgb[ot + 1], lay.coarse_guide_rgb[ot + 2])
        bot_px = (lay.coarse_guide_rgb[ob], lay.coarse_guide_rgb[ob + 1], lay.coarse_guide_rgb[ob + 2])
        # Top is warmer gold (R > B); bottom is cooler blue (B > R)
        self.assertGreater(top_px[0], top_px[2] + 35)
        self.assertGreater(bot_px[2], bot_px[0] + 35)

    def test_generation_box_clamps_to_canvas_and_intersects_region_mask_and_white_backdrop(self) -> None:
        w, h = 128, 128
        # Blob near top-left corner + second white cloud blob near right
        img_c, mask_c = render_rough_circle_blob(w, h, 14.0, 14.0, 12.0, LIGHT_BLUE_RGB)
        img_w, mask_w = render_rough_circle_blob(w, h, 96.0, 64.0, 16.0, (252, 250, 248))
        canvas = merge_rgba_layers(w, h, (img_c, img_w))
        mat_c = make_material_spec("mat_corner", "角", "bottle", LIGHT_BLUE_HEX, mask_c, w, h)
        mat_w = make_material_spec("mat_cloud", "雲", "fluffy white cloud", "#FCFAF8", mask_w, w, h)

        all_layouts = extract_object_layouts(canvas, (mat_c, mat_w))
        self.assertEqual(len(all_layouts), 2)
        lc, lw = all_layouts
        self.assertEqual(lc.generation_box[0], 0)
        self.assertEqual(lc.generation_box[1], 0)
        self.assertLessEqual(lc.generation_box[2], w)
        self.assertLessEqual(lc.generation_box[3], h)
        self.assertEqual(lc.backdrop_rgb, DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual(lw.backdrop_rgb, DEFAULT_DARK_BACKDROP_RGB)

        # Region mask restricts generation_box strictly and skips mat_cloud outside lasso
        lasso = build_rect_region_mask(w, h, 0, 0, 40, 40)
        rm_layouts = extract_object_layouts(canvas, (mat_c, mat_w), region_mask_weights=lasso)
        self.assertEqual([l.material_id for l in rm_layouts], ["mat_corner"])
        self.assertLessEqual(rm_layouts[0].generation_box[2], 40)
        self.assertLessEqual(rm_layouts[0].generation_box[3], 40)
        self.assertIsNotNone(rm_layouts[0].allowed_crop_mask)


class TestStep2GuidanceScheduleAndPlanner(unittest.TestCase):
    def test_two_phase_schedule_early_active_and_late_zero_mutation(self) -> None:
        cfg = CoarseColorGuidanceConfig(guidance_end_ratio=0.40, early_blend_strength=0.36)
        w0 = compute_coarse_guidance_weight(0.0, cfg)
        w2 = compute_coarse_guidance_weight(0.20, cfg)
        w4 = compute_coarse_guidance_weight(0.40, cfg)
        w41 = compute_coarse_guidance_weight(0.41, cfg)
        w9 = compute_coarse_guidance_weight(0.90, cfg)

        self.assertAlmostEqual(w0, 0.36, places=4)
        self.assertGreater(w0, w2)
        self.assertGreater(w2, w4)
        self.assertGreater(w4, 0.0)
        self.assertEqual(w41, 0.0)
        self.assertEqual(w9, 0.0)

        # Verify pixel-space blend_coarse_color_guidance
        w, h = 16, 16
        cur_rgb = bytes((220, 40, 40)) * (w * h)
        guide_rgb = bytes((110, 205, 245)) * (w * h)
        # Mask covers only left half; right half (protruding cork zone) has mask == 0
        env = bytearray(w * h)
        for y in range(h):
            for x in range(w // 2):
                env[y * w + x] = 255
        env_b = bytes(env)

        # Late step -> byte-for-byte identical
        late_out = blend_coarse_color_guidance(
            cur_rgb, guide_rgb, w, h, step_ratio=0.45, config=cfg, layout_envelope_mask=env_b
        )
        self.assertEqual(late_out, cur_rgb)

        # Early step -> left half pulled toward light-blue, right half untouched!
        early_out = blend_coarse_color_guidance(
            cur_rgb,
            guide_rgb,
            w,
            h,
            step_ratio=0.10,
            config=cfg,
            layout_envelope_mask=env_b,
            painted_base_rgb=LIGHT_BLUE_RGB,
        )
        self.assertNotEqual(early_out, cur_rgb)
        for y in range(h):
            for x in range(w // 2, w):
                o = (y * w + x) * 3
                self.assertEqual(early_out[o : o + 3], cur_rgb[o : o + 3])

        # Verify latent-space generic mixer
        lat_cur = [1.0, 2.0, 3.0]
        lat_gde = [5.0, 6.0, 7.0]
        lat_early, lw_e = blend_latent_coarse_guidance(lat_cur, lat_gde, step_ratio=0.0, config=cfg)
        self.assertGreater(lw_e, 0.0)
        self.assertGreater(lat_early[0], 1.0)
        lat_late, lw_l = blend_latent_coarse_guidance(lat_cur, lat_gde, step_ratio=0.55, config=cfg)
        self.assertEqual(lw_l, 0.0)
        self.assertIs(lat_late, lat_cur)

    def test_painted_base_color_overrides_conflicting_red_reference_keeping_shading(self) -> None:
        w, h = 12, 12
        # Build red-tinted bottle candidate with 3 luminance bands: dark shadow, midtone, bright highlight
        cur = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                o = (y * w + x) * 3
                if y < 4:
                    cur[o : o + 3] = bytes((250, 175, 175))  # bright red-tinted highlight
                elif y < 8:
                    cur[o : o + 3] = bytes((215, 55, 55))  # red midtone
                else:
                    cur[o : o + 3] = bytes((115, 25, 25))  # dark red shadow
        guide = bytes(LIGHT_BLUE_RGB) * (w * h)
        env = b"\xff" * (w * h)
        policy = ConflictResolutionPolicy()
        cfg = CoarseColorGuidanceConfig(guidance_end_ratio=0.40, early_blend_strength=0.38)

        # Apply 3 early denoising guidance steps
        state = bytes(cur)
        for sr in (0.0, 0.15, 0.30):
            state = blend_coarse_color_guidance(
                state,
                guide,
                w,
                h,
                step_ratio=sr,
                config=cfg,
                layout_envelope_mask=env,
                painted_base_rgb=LIGHT_BLUE_RGB,
                reference_dominant_rgb=(225, 42, 42),
                policy=policy,
            )

        def _px(x: int, y: int) -> tuple[int, int, int]:
            o = (y * w + x) * 3
            return (state[o], state[o + 1], state[o + 2])

        def _luma(c: tuple[int, int, int]) -> int:
            return (77 * c[0] + 150 * c[1] + 29 * c[2]) >> 8

        hi = _px(6, 2)
        mid = _px(6, 6)
        sh = _px(6, 10)
        # Painted light-blue base color beats conflicting red reference (B > R on midtone!)
        self.assertGreater(mid[2], mid[0] + 40)
        # 3D shading luminance hierarchy (highlight > midtone > shadow) strictly preserved!
        self.assertGreater(_luma(hi), _luma(mid) + 25)
        self.assertGreater(_luma(mid), _luma(sh) + 25)

    def test_prompt_blank_falls_back_to_name_and_translates_japanese(self) -> None:
        w, h = 128, 128
        img_l, mask_l = render_rough_circle_blob(w, h, 40.0, 72.0, 18.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 90.0, 72.0, 18.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        # mat_1 has Japanese prompt; mat_2 has BLANK prompt and Japanese name!
        mat_1 = make_material_spec("mat_1", "アイテム1", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_2 = make_material_spec("mat_2", JP_CRYSTAL_PROMPT, "", LIGHT_BLUE_HEX, mask_r, w, h)

        red_ref = build_red_conflict_reference_image(64)
        plan = build_object_synthesis_plan(
            canvas,
            (mat_1, mat_2),
            per_material_references={"mat_1": red_ref},
        )
        self.assertEqual(len(plan.items), 2)
        i1, i2 = plan.items

        self.assertEqual(i1.prompt_source, "prompt")
        self.assertTrue(i1.translated_prompt.translated)
        self.assertIn("bottle", i1.positive_prompt.lower())
        self.assertIn("cork", i1.positive_prompt.lower())
        self.assertIn("glass", i1.positive_prompt.lower())
        self.assertTrue(i1.has_reference_color_conflict)
        self.assertEqual(plan.conflict_policy.base_color_priority, "painted_over_reference")
        self.assertEqual(plan.conflict_policy.object_identity_priority, "text_over_reference")

        # mat_2 fell back to name cleanly and did NOT inherit mat_1's reference image!
        self.assertEqual(i2.prompt_source, "name")
        self.assertEqual(i2.raw_prompt, JP_CRYSTAL_PROMPT)
        self.assertTrue(i2.translated_prompt.translated)
        self.assertIn("hexagonal", i2.positive_prompt.lower())
        self.assertIn("crystal", i2.positive_prompt.lower())
        self.assertIsNone(i2.reference_image)
        self.assertFalse(i2.has_reference_color_conflict)

        # Single-word Japanese name fallback (unmatched in base prompt_i18n) also translates!
        mat_short = make_material_spec("mat_s", "薬瓶", "   ", LIGHT_BLUE_HEX, mask_l, w, h)
        plan_s = build_object_synthesis_plan(img_l, (mat_short,))
        self.assertEqual(plan_s.items[0].prompt_source, "name")
        self.assertIn("bottle", plan_s.items[0].positive_prompt.lower())

    def test_japanese_shape_and_negation_preserves_and_merges_negative_hints(self) -> None:
        w, h = 128, 128
        img_l, mask_l = render_rough_circle_blob(w, h, 40.0, 72.0, 18.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 90.0, 72.0, 18.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        # 1. Japanese shape + pattern negation ("模様のない丸いガラスの薬瓶")
        mat_plain_bottle = make_material_spec(
            "mat_plain_bottle", "薬瓶", "模様のない丸いガラスの薬瓶", LIGHT_BLUE_HEX, mask_l, w, h
        )
        src_b, raw_b, tr_b, shape_b, pos_b, neg_b = resolve_object_prompt(mat_plain_bottle)
        self.assertEqual(src_b, "prompt")
        self.assertEqual(raw_b, "模様のない丸いガラスの薬瓶")
        self.assertIn("薬瓶", shape_b)
        self.assertIn("bottle", pos_b.lower())
        self.assertIn("plain unpatterned", pos_b.lower())
        for expected_hint in ("patterned", "floral pattern", "printed pattern", "embroidery", "lace"):
            self.assertIn(expected_hint, tr_b.negative_hints)
            self.assertIn(expected_hint, neg_b.lower())

        # 2. Japanese shape + gloss negation ("光沢のない六角柱の水晶")
        mat_matte_crystal = make_material_spec(
            "mat_matte_crystal", "水晶", "光沢のない六角柱の水晶", LIGHT_BLUE_HEX, mask_r, w, h
        )
        src_c, _, tr_c, shape_c, pos_c, neg_c = resolve_object_prompt(mat_matte_crystal)
        self.assertEqual(src_c, "prompt")
        self.assertIn("六角柱の水晶", shape_c)
        self.assertIn("hexagonal", pos_c.lower())
        self.assertIn("matte", pos_c.lower())
        for expected_hint in ("glossy", "specular highlights"):
            self.assertIn(expected_hint, tr_c.negative_hints)
            self.assertIn(expected_hint, neg_c.lower())
        # Mixed-prompt conflict filter from prompt_i18n ("sparkling" vs "shiny") stays respected
        self.assertNotIn("shiny", tr_c.negative_hints)

        # 3. Blank prompt falling back to negated Japanese name ("無地の薬瓶")
        mat_name_fallback = make_material_spec(
            "mat_name_neg", "無地の薬瓶", "   ", LIGHT_BLUE_HEX, mask_l, w, h
        )
        src_n, raw_n, tr_n, shape_n, pos_n, neg_n = resolve_object_prompt(mat_name_fallback)
        self.assertEqual(src_n, "name")
        self.assertEqual(raw_n, "無地の薬瓶")
        self.assertIn("薬瓶", shape_n)
        self.assertIn("bottle", pos_n.lower())
        self.assertIn("patterned", tr_n.negative_hints)
        self.assertIn("floral pattern", tr_n.negative_hints)
        self.assertIn("patterned", neg_n.lower())
        self.assertIn("floral pattern", neg_n.lower())

        # 4. Deduplication against caller negative_prompt + global Japanese negation + JP negative_prompt
        _, _, tr_dedup, _, _, neg_dedup = resolve_object_prompt(
            mat_plain_bottle,
            global_prompt="光沢のないアニメ風",
            negative_prompt="blurry, LACE",
        )
        self.assertIn("glossy", tr_dedup.negative_hints)
        self.assertIn("patterned", tr_dedup.negative_hints)
        neg_clauses = [c.strip().lower() for c in neg_dedup.split(",") if c.strip()]
        self.assertEqual(neg_clauses.count("lace"), 1)
        self.assertIn("blurry", neg_clauses)
        self.assertIn("patterned", neg_clauses)
        self.assertIn("glossy", neg_clauses)

        # Japanese negative_prompt translates cleanly and still merges negative_hints without dupes
        _, _, _, _, _, neg_jp = resolve_object_prompt(
            mat_plain_bottle,
            negative_prompt="花柄, レース",
        )
        self.assertIn("intricate floral pattern", neg_jp.lower())
        self.assertIn("patterned", neg_jp.lower())

        # 5. End-to-end plan + telemetry surfaces negative_hints and merged negative_prompt
        plan = build_object_synthesis_plan(canvas, (mat_plain_bottle, mat_matte_crystal))
        item_b = plan.get_item("mat_plain_bottle")
        item_c = plan.get_item("mat_matte_crystal")
        assert item_b is not None and item_c is not None
        self.assertIn("patterned", item_b.translated_prompt.negative_hints)
        self.assertIn("patterned", item_b.negative_prompt.lower())
        self.assertIn("patterned", item_b.to_dict()["translated_prompt"]["negative_hints"])
        self.assertIn("glossy", item_c.translated_prompt.negative_hints)
        self.assertIn("glossy", item_c.negative_prompt.lower())

    def test_per_material_reference_none_entry_falls_back_to_global_reference(self) -> None:
        w, h = 160, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 46.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 114.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        mat_p = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_c = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)

        global_ref = build_floral_reference_image(64)
        potion_ref = build_vertical_stripes_reference_image(64)

        # Passing {m.id: m.reference} where mat_crystal has None MUST fall back to global_ref
        plan_with_none = build_object_synthesis_plan(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": potion_ref, "mat_crystal": None},
            global_reference=global_ref,
        )
        plan_omitted = build_object_synthesis_plan(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": potion_ref},
            global_reference=global_ref,
        )

        ip_none = plan_with_none.get_item("mat_potion")
        ic_none = plan_with_none.get_item("mat_crystal")
        ic_omit = plan_omitted.get_item("mat_crystal")
        assert ip_none is not None and ic_none is not None and ic_omit is not None

        # mat_potion uses its own per-material reference; mat_crystal falls back to global_ref
        self.assertIs(ip_none.reference_image, potion_ref)
        self.assertIs(ic_none.reference_image, global_ref)
        self.assertGreater(ic_none.effective_reference_weight, 0.0)
        self.assertIn("complex background", ic_none.negative_prompt.lower())

        # Exact parity between explicit None entry and omitted key
        self.assertEqual(ic_none.reference_image, ic_omit.reference_image)
        self.assertEqual(ic_none.effective_reference_weight, ic_omit.effective_reference_weight)
        self.assertEqual(ic_none.fingerprint, ic_omit.fingerprint)

        # All-None per-material dict falls back to global_ref for both, and None when no global_ref
        plan_all_none_glob = build_object_synthesis_plan(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": None, "mat_crystal": None},
            global_reference=global_ref,
        )
        self.assertIs(plan_all_none_glob.items[0].reference_image, global_ref)
        self.assertIs(plan_all_none_glob.items[1].reference_image, global_ref)

        plan_all_none_no_glob = build_object_synthesis_plan(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": None, "mat_crystal": None},
            global_reference=None,
        )
        self.assertIsNone(plan_all_none_no_glob.items[0].reference_image)
        self.assertIsNone(plan_all_none_no_glob.items[1].reference_image)

        # End-to-end synthesis parity: None entry renders crystal identically to omitted key
        out_none, _, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": potion_ref, "mat_crystal": None},
            global_reference=global_ref,
            mode="finish",
            seed=42,
            steps=6,
        )
        out_omit, _, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": potion_ref},
            global_reference=global_ref,
            mode="finish",
            seed=42,
            steps=6,
        )
        self.assertEqual(out_none.image.pixels, out_omit.image.pixels)

    def test_build_object_synthesis_plan_from_request_auto_extracts_material_references(self) -> None:
        w, h = 160, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 46.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 114.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        ref_stripes_img = build_vertical_stripes_reference_image(64).image
        ref_floral_img = build_floral_reference_image(64).image
        mat_ref_stripes = MaterialReferenceSpec(image=ref_stripes_img, mode="pattern", weight=0.75)
        mat_ref_floral = MaterialReferenceSpec(image=ref_floral_img, mode="texture", weight=0.65)
        global_ref = ReferenceImageSpec(image=ref_floral_img, mode="style", weight=0.55)

        mat_p = MaterialSpec(
            id="mat_potion",
            name="薬瓶",
            prompt=JP_POTION_PROMPT,
            color=LIGHT_BLUE_HEX,
            palette_colors=(LIGHT_BLUE_HEX,),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, mask_l),
            mask_weights=mask_l,
            reference=mat_ref_stripes,
        )
        mat_c = MaterialSpec(
            id="mat_crystal",
            name="水晶",
            prompt=JP_CRYSTAL_PROMPT,
            color=LIGHT_BLUE_HEX,
            palette_colors=(LIGHT_BLUE_HEX,),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, mask_r),
            mask_weights=mask_r,
            reference=None,
        )
        settings = GenerationSettings(steps=8, strength=0.65, guidance_scale=7.0, seed=42)

        # 1. No global reference: mat_potion auto-extracts its reference; mat_crystal stays None (0 leak)
        req_no_global = GenerateRequest(
            request_id="req-86-auto-1",
            layer_id="layer-1",
            edit_revision=1,
            mode="finish",
            image=canvas,
            global_prompt="",
            negative_prompt="",
            materials=(mat_p, mat_c),
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=settings,
        )
        plan_no_global = build_object_synthesis_plan_from_request(req_no_global)
        ip1 = plan_no_global.get_item("mat_potion")
        ic1 = plan_no_global.get_item("mat_crystal")
        assert ip1 is not None and ic1 is not None
        self.assertIs(ip1.reference_image, mat_ref_stripes)
        self.assertGreater(ip1.effective_reference_weight, 0.0)
        self.assertIsNone(ic1.reference_image)
        self.assertEqual(ic1.effective_reference_weight, 0.0)

        # Swapping ONLY mat_potion.reference marks ONLY mat_potion dirty in fingerprints
        mat_p_swapped = MaterialSpec(
            id="mat_potion",
            name="薬瓶",
            prompt=JP_POTION_PROMPT,
            color=LIGHT_BLUE_HEX,
            palette_colors=(LIGHT_BLUE_HEX,),
            opacity=1.0,
            mask_image=mat_p.mask_image,
            mask_weights=mask_l,
            reference=mat_ref_floral,
        )
        req_swapped = GenerateRequest(
            request_id="req-86-auto-2",
            layer_id="layer-1",
            edit_revision=2,
            mode="finish",
            image=canvas,
            global_prompt="",
            negative_prompt="",
            materials=(mat_p_swapped, mat_c),
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=settings,
        )
        plan_swapped = build_object_synthesis_plan_from_request(
            req_swapped,
            previous_fingerprints=plan_no_global.fingerprints,
        )
        self.assertEqual(plan_swapped.dirty_material_ids, ("mat_potion",))
        self.assertEqual(plan_swapped.protected_material_ids, ("mat_crystal",))
        self.assertEqual(
            plan_no_global.fingerprints["mat_crystal"],
            plan_swapped.fingerprints["mat_crystal"],
        )

        # 2. With global reference: mat_potion keeps its own reference; mat_crystal falls back to global_ref
        req_with_global = GenerateRequest(
            request_id="req-86-auto-3",
            layer_id="layer-1",
            edit_revision=3,
            mode="finish",
            image=canvas,
            global_prompt="",
            negative_prompt="",
            materials=(mat_p, mat_c),
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=global_ref,
            settings=settings,
        )
        plan_with_global = build_object_synthesis_plan_from_request(req_with_global)
        ip2 = plan_with_global.get_item("mat_potion")
        ic2 = plan_with_global.get_item("mat_crystal")
        assert ip2 is not None and ic2 is not None
        self.assertIs(ip2.reference_image, mat_ref_stripes)
        self.assertIs(ic2.reference_image, global_ref)

        # 3. Explicit per_material_references override with None still falls back cleanly to req.reference_image
        plan_override = build_object_synthesis_plan_from_request(
            req_with_global,
            per_material_references={"mat_potion": None, "mat_crystal": None},
        )
        self.assertIs(plan_override.items[0].reference_image, global_ref)
        self.assertIs(plan_override.items[1].reference_image, global_ref)


class TestStep3IsolatedCompositionAndInvariants(unittest.TestCase):
    def test_protruding_cork_and_neck_preserved_unlike_legacy_preserve_stencil(self) -> None:
        w, h = 160, 160
        img, mask = render_rough_circle_blob(w, h, 72.0, 102.0, 22.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_bottle", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)

        composed, plan, _ = run_layout_guided_synthesis(img, (mat,), mode="finish", seed=42, steps=10)
        prot = composed.protruding_pixel_counts["mat_bottle"]
        self.assertGreater(prot, 40, "Protruding bottle neck + cork outside rough circle must be preserved")

        # Check directly above rough circle top (y ~ cy - 1.45*r = 70) -> cork stopper is opaque!
        cork_px = composed.image.get_pixel(72, 70)
        self.assertEqual(cork_px[3], 255)
        self.assertEqual(img.get_pixel(72, 70)[3], 0)  # Strictly outside original rough circle!

        # Legacy `preserve` mode stencil-clips that exact protruding cork pixel to (0,0,0,0)
        legacy = compose_output_rgba(img, composite_rgba_over_rgb(composed.image, (255, 255, 255)))
        self.assertEqual(legacy.get_pixel(72, 70), (0, 0, 0, 0))

        # Interior specular highlight inside bottle body must NOT become a Swiss-cheese hole!
        hl_x = int(round(72.0 - 0.34 * 20.5))
        hl_y = int(round(102.0 - 0.32 * 20.5))
        self.assertEqual(composed.image.get_pixel(hl_x, hl_y)[3], 255)
        self.assertEqual(count_invalid_transparent_pixels(composed.image), 0)

    def test_interior_handle_hole_carved_cleanly_while_body_stays_opaque(self) -> None:
        w, h = 160, 160
        img, mask = render_rough_circle_blob(w, h, 64.0, 88.0, 22.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_mug", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask, w, h)

        composed, _, _ = run_layout_guided_synthesis(img, (mat,), mode="finish", seed=42, steps=10)
        self.assertGreater(
            composed.carved_hole_pixel_counts["mat_mug"],
            15,
            "Enclosed interior handle loop hole must be carved to transparent",
        )
        # Center of mug body stays opaque
        self.assertEqual(composed.image.get_pixel(64, 88)[3], 255)
        # Center of protruding right handle loop (outside rough circle) is carved transparent!
        self.assertEqual(composed.image.get_pixel(90, 88), (0, 0, 0, 0))
        # Outer arch of handle further right is opaque!
        self.assertGreater(composed.image.get_pixel(99, 88)[3], 200)
        self.assertEqual(count_invalid_transparent_pixels(composed.image), 0)

    def test_adjacent_same_color_objects_zero_bleed_across_reference_swap(self) -> None:
        w, h = 180, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 56.0, 96.0, 22.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 124.0, 96.0, 22.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        mat_p = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_c = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)
        ref_floral = build_floral_reference_image(64)
        ref_stripes = build_vertical_stripes_reference_image(64)

        out_f, plan_f, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": ref_floral},
            mode="finish",
            seed=42,
            steps=8,
        )
        out_s, _, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": ref_stripes},
            mode="finish",
            seed=42,
            steps=8,
        )

        potion_l1, potion_changed = compute_mean_l1_rgba(
            out_f.image, out_s.image, region_box=plan_f.items[0].layout.generation_box
        )
        crystal_l1, crystal_changed = compute_mean_l1_rgba(
            out_f.image, out_s.image, mask=mask_r
        )
        self.assertGreater(potion_l1, 1.0)
        self.assertGreater(potion_changed, 100)
        self.assertEqual(crystal_l1, 0.0)
        self.assertEqual(crystal_changed, 0)

    def test_selective_regeneration_protects_confirmed_sibling_and_its_protruding_parts(self) -> None:
        w, h = 180, 160
        # Place objects close enough that padded generation boxes overlap!
        img_l, mask_l = render_rough_circle_blob(w, h, 64.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 114.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        mat_p = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_c = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)
        ref_floral = build_floral_reference_image(64)
        ref_stripes = build_vertical_stripes_reference_image(64)

        # Pass 1: confirm both objects (mat_crystal grows protruding apex above its rough circle!)
        confirmed, plan1, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": ref_floral},
            mode="finish",
            seed=42,
            steps=8,
        )
        # Confirm generation boxes genuinely overlap
        gb_p = plan1.items[0].layout.generation_box
        gb_c = plan1.items[1].layout.generation_box
        self.assertGreater(gb_p[2], gb_c[0], "Test setup should exercise overlapping generation boxes")
        self.assertGreater(confirmed.protruding_pixel_counts["mat_crystal"], 0)

        # Pass 2: change ONLY mat_potion's reference to vertical stripes; keep confirmed_image
        updated, plan2, res2 = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": ref_stripes},
            confirmed_image=confirmed.image,
            previous_fingerprints=plan1.fingerprints,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual(plan2.dirty_material_ids, ("mat_potion",))
        self.assertEqual(plan2.protected_material_ids, ("mat_crystal",))
        self.assertEqual(list(res2.keys()), ["mat_potion"])

        # ZERO changed pixels across the entire confirmed crystal body AND its protruding spire!
        crystal_box = plan1.items[1].layout.generation_box
        # Check every pixel in confirmed.image inside crystal_box that wasn't part of mat_potion's mask
        for y in range(crystal_box[1], crystal_box[3]):
            for x in range(crystal_box[0], crystal_box[2]):
                idx = y * w + x
                if mask_l[idx] == 0 and confirmed.image.get_pixel(x, y)[3] > 0:
                    self.assertEqual(
                        updated.image.get_pixel(x, y),
                        confirmed.image.get_pixel(x, y),
                        f"Protected confirmed crystal pixel ({x}, {y}) must not change",
                    )

    def test_strict_zero_pixel_outside_lasso_and_feathered_transition(self) -> None:
        w, h = 160, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 48.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 114.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        mat_p = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_c = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)

        # Lasso covering x in [0..82) with a semi-transparent feathered transition at x=80..81
        lasso_buf = bytearray(build_rect_region_mask(w, h, 0, 0, 80, h))
        for y in range(h):
            lasso_buf[y * w + 80] = 128
            lasso_buf[y * w + 81] = 64
        lasso = bytes(lasso_buf)

        out, plan, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            region_mask_weights=lasso,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual([i.material_id for i in plan.items], ["mat_potion"])
        self.assertEqual(count_changed_outside_mask(canvas, out.image, lasso), 0)
        self.assertEqual(count_invalid_transparent_pixels(out.image), 0)

    def test_numpy_and_stdlib_parity(self) -> None:
        w, h = 96, 96
        img, mask = _make_two_tone_blob(w, h, 48.0, 56.0, 16.0, (240, 185, 70), LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_p", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)
        red_ref = build_red_conflict_reference_image(32)
        lasso = bytearray(build_rect_region_mask(w, h, 0, 0, 68, h))
        for y in range(h):
            lasso[y * w + 68] = 128
        lasso_b = bytes(lasso)

        if ls_mod._NP is None:
            # Pure-stdlib environment: verify complete pipeline executes deterministically
            out1, plan1, _ = run_layout_guided_synthesis(
                img,
                (mat,),
                per_material_references={"mat_p": red_ref},
                region_mask_weights=lasso_b,
                mode="finish",
                seed=42,
                steps=6,
            )
            out2, plan2, _ = run_layout_guided_synthesis(
                img,
                (mat,),
                per_material_references={"mat_p": red_ref},
                region_mask_weights=lasso_b,
                mode="finish",
                seed=42,
                steps=6,
            )
            self.assertEqual(out1.image.pixels, out2.image.pixels)
            self.assertEqual(plan1.fingerprints, plan2.fingerprints)
            self.assertEqual(count_changed_outside_mask(img, out1.image, lasso_b), 0)
            return

        # When NumPy is installed, verify exact bit-for-bit NumPy <-> stdlib parity
        np_out, np_plan, _ = run_layout_guided_synthesis(
            img,
            (mat,),
            per_material_references={"mat_p": red_ref},
            region_mask_weights=lasso_b,
            mode="finish",
            seed=42,
            steps=6,
        )
        saved_np = ls_mod._NP
        try:
            ls_mod._NP = None
            std_out, std_plan, _ = run_layout_guided_synthesis(
                img,
                (mat,),
                per_material_references={"mat_p": red_ref},
                region_mask_weights=lasso_b,
                mode="finish",
                seed=42,
                steps=6,
            )
        finally:
            ls_mod._NP = saved_np

        self.assertEqual(np_plan.fingerprints, std_plan.fingerprints)
        self.assertEqual(np_plan.items[0].layout.coarse_guide_rgb, std_plan.items[0].layout.coarse_guide_rgb)
        self.assertEqual(np_plan.items[0].layout.coarse_alpha_mask, std_plan.items[0].layout.coarse_alpha_mask)
        self.assertEqual(np_out.image.pixels, std_out.image.pixels)


class TestStep4SelectiveFingerprintsAndGpuPolicy(unittest.TestCase):
    def test_fingerprints_detect_only_changed_objects_across_all_edit_types(self) -> None:
        w, h = 160, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 46.0, 96.0, 18.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 114.0, 96.0, 18.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))

        mat_p = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_c = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)
        ref_f = build_floral_reference_image(32)
        ref_s = build_vertical_stripes_reference_image(32)

        fp_base = compute_object_layout_fingerprints(
            canvas, (mat_p, mat_c), per_material_references={"mat_potion": ref_f}
        )
        # 1. No change -> empty dirty tuple
        self.assertEqual(diff_dirty_object_ids(fp_base, fp_base), ())

        # 2. Change ONLY mat_potion prompt
        mat_p_prompt = make_material_spec("mat_potion", "薬瓶", "丸い魔法の瓶", LIGHT_BLUE_HEX, mask_l, w, h)
        fp_p = compute_object_layout_fingerprints(
            canvas, (mat_p_prompt, mat_c), per_material_references={"mat_potion": ref_f}
        )
        self.assertEqual(diff_dirty_object_ids(fp_base, fp_p), ("mat_potion",))
        self.assertEqual(fp_base["mat_crystal"], fp_p["mat_crystal"])

        # 3. Change ONLY mat_potion reference image
        fp_ref = compute_object_layout_fingerprints(
            canvas, (mat_p, mat_c), per_material_references={"mat_potion": ref_s}
        )
        self.assertEqual(diff_dirty_object_ids(fp_base, fp_ref), ("mat_potion",))
        self.assertEqual(fp_base["mat_crystal"], fp_ref["mat_crystal"])

        # 4. Move & recolor ONLY mat_potion
        img_l_moved, mask_l_moved = render_rough_circle_blob(w, h, 46.0, 44.0, 18.0, PINK_RGB)
        canvas_moved = merge_rgba_layers(w, h, (img_l_moved, img_r))
        mat_p_moved = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_l_moved, w, h)
        fp_mv = compute_object_layout_fingerprints(
            canvas_moved, (mat_p_moved, mat_c), per_material_references={"mat_potion": ref_f}
        )
        self.assertEqual(diff_dirty_object_ids(fp_base, fp_mv), ("mat_potion",))
        self.assertEqual(fp_base["mat_crystal"], fp_mv["mat_crystal"])

        # 5. Global prompt change marks BOTH objects dirty
        fp_glob = compute_object_layout_fingerprints(
            canvas,
            (mat_p, mat_c),
            global_prompt="watercolor fairytale style",
            per_material_references={"mat_potion": ref_f},
        )
        self.assertEqual(diff_dirty_object_ids(fp_base, fp_glob), ("mat_potion", "mat_crystal"))

        # 6. Adding a 3rd object marks only the new object added/dirty
        img_n, mask_n = render_rough_circle_blob(w, h, 80.0, 36.0, 14.0, PINK_RGB)
        canvas_3 = merge_rgba_layers(w, h, (img_l, img_r, img_n))
        mat_n = make_material_spec("mat_new", "鍵", "鍵", PINK_HEX, mask_n, w, h)
        fp_3 = compute_object_layout_fingerprints(
            canvas_3, (mat_p, mat_c, mat_n), per_material_references={"mat_potion": ref_f}
        )
        diff3 = diff_object_layout_changes(fp_base, fp_3)
        self.assertEqual(diff3.added_ids, ("mat_new",))
        self.assertEqual(diff3.modified_ids, ())
        self.assertEqual(diff3.unchanged_ids, ("mat_potion", "mat_crystal"))
        self.assertEqual(diff3.dirty_ids, ("mat_new",))

    def test_preview_and_finish_share_identical_layout_metadata_and_fingerprints(self) -> None:
        w, h = 128, 128
        img, mask = render_rough_circle_blob(w, h, 44.0, 82.0, 18.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_p", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)

        p_prev = build_object_synthesis_plan(img, (mat,), mode="preview")
        p_fin = build_object_synthesis_plan(img, (mat,), mode="finish")

        self.assertEqual(p_prev.fingerprints, p_fin.fingerprints)
        lp = p_prev.items[0].layout
        lf = p_fin.items[0].layout
        self.assertEqual(lp.bbox, lf.bbox)
        self.assertEqual(lp.centroid, lf.centroid)
        self.assertEqual(lp.spread, lf.spread)
        self.assertEqual(lp.dominant_rgb, lf.dominant_rgb)
        self.assertEqual(lp.generation_box, lf.generation_box)
        self.assertEqual(lp.coarse_guide_rgb, lf.coarse_guide_rgb)
        self.assertEqual(lp.coarse_alpha_mask, lf.coarse_alpha_mask)

    def test_diffusers_synthesizer_enforces_a100_h100_gpu_policy(self) -> None:
        with self.assertRaises(GpuPolicyError):
            DiffusersLayoutObjectSynthesizer(device="cpu")

        fake_cuda_bad = types.SimpleNamespace(
            is_available=lambda: True,
            get_device_name=lambda idx: "NVIDIA Tesla T4",
        )
        fake_torch_bad = types.SimpleNamespace(cuda=fake_cuda_bad)
        synth_bad = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            torch_module=fake_torch_bad,
            diffusers_module=types.SimpleNamespace(),
            pil_image_module=types.SimpleNamespace(),
        )
        with self.assertRaises(GpuPolicyError):
            synth_bad.load()

        # Verify A100 passes policy check and loads pipeline cleanly with device+dtype cast
        load_to_calls: list[tuple[Any, Any]] = []
        fake_pipe = types.SimpleNamespace(
            to=lambda device=None, dtype=None: (load_to_calls.append((device, dtype)), fake_pipe)[1]
        )
        fake_torch_ok = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda idx: "NVIDIA A100-SXM4-80GB",
            ),
        )
        fake_diffusers_ok = types.SimpleNamespace(
            StableDiffusionXLPipeline=types.SimpleNamespace(
                from_pretrained=lambda *a, **kw: fake_pipe
            )
        )
        synth_ok = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            torch_module=fake_torch_ok,
            diffusers_module=fake_diffusers_ok,
            pil_image_module=types.SimpleNamespace(),
        )
        info = synth_ok.load()
        self.assertEqual(info["gpu_policy_matched"], "A100")
        self.assertTrue(info["real_gpu_verified"])
        self.assertEqual(load_to_calls, [("cuda", "bf16")])

    def test_diffusers_synthesizer_callback_guidance_and_ip_adapter_cleanup(self) -> None:
        # Exercise full mocked-CUDA synthesize_object: early-vs-late step guidance,
        # next_timestep alignment, IP-Adapter try/finally unload, and peak VRAM telemetry.
        class _FakeTensor:
            def __init__(self, val: float, shape: tuple[int, ...] = (1,), dtype: str = "bf16") -> None:
                self.val = float(val)
                self.shape = shape
                self.dtype = dtype
                self.device = "cuda"
                self.ndim = len(shape)

            def reshape(self, *s: int) -> "_FakeTensor":
                return _FakeTensor(self.val, s, self.dtype)

            def permute(self, *dims: int) -> "_FakeTensor":
                return self

            def to(self, *, device: str = "cuda", dtype: str = "bf16") -> "_FakeTensor":
                return _FakeTensor(self.val, self.shape, dtype)

            def __mul__(self, other: Any) -> "_FakeTensor":
                ov = other.val if isinstance(other, _FakeTensor) else float(other)
                return _FakeTensor(self.val * ov, self.shape, self.dtype)

            def __rmul__(self, other: Any) -> "_FakeTensor":
                return self.__mul__(other)

            def __add__(self, other: Any) -> "_FakeTensor":
                ov = other.val if isinstance(other, _FakeTensor) else float(other)
                return _FakeTensor(self.val + ov, self.shape, self.dtype)

            def __rsub__(self, other: Any) -> "_FakeTensor":
                ov = other.val if isinstance(other, _FakeTensor) else float(other)
                return _FakeTensor(ov - self.val, self.shape, self.dtype)

        class _FakePilImg:
            def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
                self.mode = mode
                self.size = size
                self._data = data

            def resize(self, new_size: tuple[int, int], resample: Any = None) -> "_FakePilImg":
                ch = 3 if self.mode == "RGB" else 1
                return _FakePilImg(self.mode, new_size, bytes([128]) * (new_size[0] * new_size[1] * ch))

            def convert(self, mode: str) -> "_FakePilImg":
                return self

            def tobytes(self) -> bytes:
                return self._data

        trace: dict[str, Any] = {"add_noise_ts": [], "ip_events": [], "to_calls": [], "ip_scales": []}

        class _FakePipe:
            def __init__(self, timesteps: list[int], *, return_empty_on_interrupt: bool = False) -> None:
                self._interrupt = False
                self._return_empty_on_interrupt = return_empty_on_interrupt
                self.vae = types.SimpleNamespace(
                    dtype="fp32",
                    config=types.SimpleNamespace(scaling_factor=0.13025),
                    encode=lambda t: types.SimpleNamespace(
                        latent_dist=types.SimpleNamespace(mean=_FakeTensor(10.0, (1, 4, 8, 8), "fp32"))
                    ),
                )
                self.unet = types.SimpleNamespace(dtype="bf16")
                self.scheduler = types.SimpleNamespace(
                    timesteps=timesteps,
                    add_noise=lambda lat, eps, ts: (
                        trace["add_noise_ts"].append(ts),
                        _FakeTensor(lat.val + 1.0, lat.shape, lat.dtype),
                    )[1],
                )

            def to(self, device: Any = None, dtype: Any = None) -> "_FakePipe":
                trace["to_calls"].append((device, dtype))
                trace["ip_events"].append(f"to:{device}:{dtype}")
                return self

            def load_ip_adapter(self, *a: Any, **kw: Any) -> None:
                trace["ip_events"].append("load")

            def set_ip_adapter_scale(self, scale: Any) -> None:
                trace["ip_scales"].append(scale)
                trace["ip_events"].append("scale")

            def unload_ip_adapter(self) -> None:
                trace["ip_events"].append("unload")

            def __call__(self, **kw: Any) -> Any:
                cb = kw["callback_on_step_end"]
                lat = _FakeTensor(0.0, (1, 4, 8, 8), "bf16")
                for idx, ts in enumerate(self.scheduler.timesteps):
                    out_kw = cb(self, idx, ts, {"latents": lat})
                    lat = out_kw["latents"]
                    if self._interrupt and self._return_empty_on_interrupt:
                        return types.SimpleNamespace(images=[])
                trace["final_latent_val"] = lat.val
                w_p, h_p = kw["width"], kw["height"]
                return types.SimpleNamespace(
                    images=[_FakePilImg("RGB", (w_p, h_p), bytes([200]) * (w_p * h_p * 3))]
                )

        class _NoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *a: Any) -> None:
                return None

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            no_grad=lambda: _NoGrad(),
            tensor=lambda data, device="cuda", dtype="bf16": _FakeTensor(1.0, (len(data),), dtype),
            randn=lambda shape, generator=None, device="cuda", dtype="bf16": _FakeTensor(0.5, shape, dtype),
            Generator=lambda device="cuda": types.SimpleNamespace(manual_seed=lambda s: s),
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda idx: "NVIDIA H100 80GB HBM3",
                reset_peak_memory_stats=lambda idx: None,
                Event=lambda enable_timing=True: types.SimpleNamespace(
                    record=lambda: None,
                    elapsed_time=lambda other: 42.5,
                ),
                synchronize=lambda idx: None,
                max_memory_allocated=lambda idx: 12 * 1024 * 1024 * 1024,
                max_memory_reserved=lambda idx: 14 * 1024 * 1024 * 1024,
            ),
        )
        fake_pipe = _FakePipe([900, 700, 500, 300, 100])
        fake_diffusers = types.SimpleNamespace(
            StableDiffusionXLPipeline=types.SimpleNamespace(from_pretrained=lambda *a, **kw: fake_pipe)
        )
        fake_pil = types.SimpleNamespace(
            BILINEAR=2,
            LANCZOS=1,
            frombytes=lambda mode, size, data: _FakePilImg(mode, size, data),
        )

        w, h = 96, 96
        img, mask = render_rough_circle_blob(w, h, 48.0, 56.0, 14.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_p", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)
        ref_f = build_floral_reference_image(32)
        plan = build_object_synthesis_plan(img, (mat,), per_material_references={"mat_p": ref_f}, mode="preview")

        synth = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        synth.load()
        res = synth.synthesize_object(plan.items[0], plan=plan, seed=42, steps=5)

        # With steps=5 and guidance_end_ratio=0.40: step_idx 0 (0.0), 1 (0.2), 2 (0.4) are early,
        # step_idx 3 (0.6) and 4 (0.8) are late -> add_noise receives next timesteps [700, 500, 300]!
        self.assertEqual(trace["add_noise_ts"], [700, 500, 300])
        self.assertGreater(trace["final_latent_val"], 0.0)
        # Verify post-load_ip_adapter .to(device="cuda", dtype="bf16") cast + InstantStyle block scale + unload
        self.assertEqual(
            trace["ip_events"],
            ["to:cuda:bf16", "load", "to:cuda:bf16", "scale", "unload"],
        )
        self.assertEqual(
            trace["ip_scales"][0],
            {"up": {"block_0": [0.0, plan.items[0].effective_reference_weight, 0.0]}},
        )
        self.assertEqual(res.gpu_ms, 42.5)
        self.assertEqual(res.metadata["peak_vram_allocated_mb"], 12288.0)
        self.assertTrue(res.metadata["real_gpu_verified"])

        # Terminal-step guard: 1-step schedule (even with guidance_end_ratio=1.0) MUST NOT inject noise into clean x_0!
        trace["add_noise_ts"].clear()
        trace["ip_events"].clear()
        trace["ip_scales"].clear()
        fake_pipe_1 = _FakePipe([900])
        synth_1 = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            torch_module=fake_torch,
            diffusers_module=types.SimpleNamespace(
                StableDiffusionXLPipeline=types.SimpleNamespace(from_pretrained=lambda *a, **kw: fake_pipe_1)
            ),
            pil_image_module=fake_pil,
        )
        synth_1.load()
        ref_bal = ReferenceImageSpec(image=ref_f.image, mode="balanced", weight=0.6)
        plan_1 = build_object_synthesis_plan(
            img,
            (mat,),
            per_material_references={"mat_p": ref_bal},
            guidance_config=CoarseColorGuidanceConfig(guidance_end_ratio=1.0, early_blend_strength=0.4),
            mode="preview",
        )
        synth_1.synthesize_object(plan_1.items[0], plan=plan_1, seed=42, steps=1)
        self.assertEqual(trace["add_noise_ts"], [], "Terminal step must not call add_noise on clean x_0")
        self.assertEqual(trace["final_latent_val"], 0.0, "Clean x_0 must remain uncorrupted on 1-step schedule")
        self.assertIsInstance(trace["ip_scales"][0], float)

        # Mid-run cancel returning empty images[] raises JobCancelledError (never IndexError) & still unloads IP-Adapter
        trace["ip_events"].clear()
        fake_pipe_c = _FakePipe([900, 500], return_empty_on_interrupt=True)
        synth_c = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            torch_module=fake_torch,
            diffusers_module=types.SimpleNamespace(
                StableDiffusionXLPipeline=types.SimpleNamespace(from_pretrained=lambda *a, **kw: fake_pipe_c)
            ),
            pil_image_module=fake_pil,
        )
        synth_c.load()
        cancel_ev = threading.Event()
        cancel_ev.set()
        with self.assertRaises(JobCancelledError):
            synth_c.synthesize_object(plan.items[0], plan=plan, seed=42, steps=2, cancel_event=cancel_ev)
        self.assertEqual(trace["ip_events"][-1], "unload")

    def test_edge_cases_nan_step_ratio_and_empty_or_tiny_inputs(self) -> None:
        self.assertEqual(compute_coarse_guidance_weight(float("nan")), 0.0)
        self.assertEqual(compute_coarse_guidance_weight(float("inf")), 0.0)
        self.assertEqual(extract_object_layouts(RgbaImage.blank(32, 32, (0, 0, 0, 0)), ()), ())
        tiny = RgbaImage(1, 1, bytes((110, 205, 245, 255)))
        mat_t = make_material_spec("m1", "瓶", "", LIGHT_BLUE_HEX, b"\xff", 1, 1)
        lays = extract_object_layouts(tiny, (mat_t,))
        self.assertEqual(len(lays), 1)
        self.assertEqual(lays[0].generation_box, (0, 0, 1, 1))


class TestCompareLayoutSynthesisCli(unittest.TestCase):
    def test_cli_dry_run_end_to_end_3_seeds_preview_and_finish(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = cli_mod.main(
                [
                    "--dry-run",
                    "--size",
                    "128",
                    "--seeds",
                    "42",
                    "101",
                    "202",
                    "--modes",
                    "preview",
                    "finish",
                    "--output-dir",
                    tmpdir,
                ]
            )
            self.assertEqual(rc, 0)

            out_path = Path(tmpdir)
            manifest_path = out_path / "manifest.json"
            summary_path = out_path / "summary.md"
            self.assertTrue(manifest_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue((out_path / "contact_sheet_preview_seed42.png").is_file())
            self.assertTrue((out_path / "contact_sheet_finish_seed42.png").is_file())

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["execution_mode"], "dry_run")
            self.assertFalse(manifest["real_gpu_verified"])
            self.assertIn("model_revision", manifest)
            self.assertIsNone(manifest["model_revision"])
            self.assertIn("auxiliary_model_revisions", manifest)
            self.assertIsNone(manifest["auxiliary_model_revisions"]["ip_adapter"]["revision"])
            self.assertEqual(manifest["seeds"], [42, 101, 202])
            self.assertEqual(set(manifest["results_by_mode"].keys()), {"preview", "finish"})
            self.assertIsNone(manifest["peak_vram_allocated_mb"])

            expected_pngs = [
                "contact_sheet_preview_seed42.png",
                "out_preview_seed42_bottle.png",
                "out_preview_seed42_crystal.png",
                "contact_sheet_finish_seed42.png",
                "out_finish_seed42_bottle.png",
                "out_finish_seed42_crystal.png",
            ]
            artifacts = manifest["artifacts"]
            self.assertEqual(artifacts["png_files"], expected_pngs)
            self.assertEqual({p.name for p in out_path.glob("*.png")}, set(expected_pngs))
            for fname in expected_pngs:
                actual_sha = hashlib.sha256((out_path / fname).read_bytes()).hexdigest()
                self.assertEqual(artifacts["sha256"][fname], actual_sha)
            for mode in ("preview", "finish"):
                self.assertEqual(
                    artifacts["by_mode"][mode],
                    {
                        "seed": 42,
                        "contact_sheet_png": f"contact_sheet_{mode}_seed42.png",
                        "bottle_png": f"out_{mode}_seed42_bottle.png",
                        "crystal_png": f"out_{mode}_seed42_crystal.png",
                    },
                )
                self.assertEqual(manifest["results_by_mode"][mode]["artifacts"], artifacts["by_mode"][mode])
                self.assertEqual(
                    manifest["results_by_mode"][mode]["seeds"][0]["artifacts"],
                    {
                        "contact_sheet_png": f"contact_sheet_{mode}_seed42.png",
                        "bottle_png": f"out_{mode}_seed42_bottle.png",
                        "crystal_png": f"out_{mode}_seed42_crystal.png",
                    },
                )
                self.assertNotIn("artifacts", manifest["results_by_mode"][mode]["seeds"][1])

            inv = manifest["invariants"]
            self.assertEqual(inv["outside_lasso_max_changed_pixels"], 0)
            self.assertEqual(inv["neighbor_crystal_max_changed_pixels"], 0)
            self.assertEqual(inv["protected_sibling_max_changed_pixels"], 0)
            self.assertEqual(inv["invalid_transparent_max_pixels"], 0)
            self.assertTrue(inv["all_painted_color_beat_red_ref"])
            self.assertGreater(inv["min_bottle_protruding_pixels"], 0)
            self.assertGreater(inv["min_mug_carved_hole_pixels"], 0)

            # Spot-check detailed 4-suite results in finish mode
            finish_s0 = manifest["results_by_mode"]["finish"]["seeds"][0]
            self.assertGreater(finish_s0["suite_1_text_contrast"]["bottle_vs_crystal_l1_rgba"], 1.0)
            self.assertGreater(finish_s0["suite_1_text_contrast"]["legacy_preserve_clipped_pixels"], 0)
            self.assertGreater(finish_s0["suite_2_reference_contrast"]["potion_floral_vs_stripes_l1_rgba"], 0.5)
            self.assertEqual(finish_s0["suite_2_reference_contrast"]["neighbor_crystal_changed_pixels"], 0)
            self.assertGreater(finish_s0["suite_3_hand_drawn_perturbations"]["move_centroid_shift_px"], 30.0)
            self.assertGreater(finish_s0["suite_3_hand_drawn_perturbations"]["scale_up_output_area_ratio"], 1.3)
            self.assertLess(
                finish_s0["suite_3_hand_drawn_perturbations"]["recolor_pink_delta_to_pink"],
                finish_s0["suite_3_hand_drawn_perturbations"]["recolor_pink_shift_from_blue"],
            )
            self.assertLess(
                finish_s0["suite_3_hand_drawn_perturbations"]["jagged_coarse_guide_l1"],
                finish_s0["suite_3_hand_drawn_perturbations"]["jagged_raw_sketch_l1"],
            )
            self.assertEqual(
                finish_s0["suite_4_isolation_and_holes"]["selective_regen_dirty_ids"],
                ["mat_potion"],
            )

            summary_md = summary_path.read_text(encoding="utf-8")
            self.assertIn("Issue #86", summary_md)
            self.assertIn("real_gpu_verified=False", summary_md)

    def test_protected_sibling_eval_mask_clips_dirty_overlap_and_catches_real_drift(self) -> None:
        w, h = 64, 64
        img_l, mask_l = render_rough_circle_blob(w, h, w * 0.30, h * 0.62, 12.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, w * 0.70, h * 0.62, 12.0, LIGHT_BLUE_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))
        mat_p = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_c = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_r, w, h)
        ref_f = build_floral_reference_image(64)

        confirmed, plan, _ = run_layout_guided_synthesis(
            canvas,
            (mat_p, mat_c),
            per_material_references={"mat_potion": ref_f},
            mode="preview",
            seed=42,
            steps=8,
        )
        crystal_box = plan.items[1].layout.generation_box
        # At size=64, crystal_box overlaps mat_potion's rough footprint
        self.assertLess(crystal_box[0], plan.items[0].layout.bbox[2])

        eval_mask = build_protected_sibling_eval_mask(
            confirmed.image, mask_r, crystal_box, dirty_masks=(mask_l,)
        )
        # Covers 100% of mat_crystal's rough mask + protruding spire pixels, while excluding mat_potion's mask
        for idx in range(w * h):
            if mask_r[idx] > 0:
                self.assertEqual(eval_mask[idx], 255)
            elif mask_l[idx] > 0:
                self.assertEqual(eval_mask[idx], 0)
        self.assertGreater(eval_mask.count(255), mask_r.count(255))

        # Mutating a single confirmed crystal pixel (including a protruding pixel) is caught immediately
        protruding_idx = next(
            idx for idx in range(w * h) if eval_mask[idx] > 0 and mask_r[idx] == 0
        )
        corrupted = bytearray(confirmed.image.pixels)
        corrupted[protruding_idx * 4] ^= 0x3F
        corrupted_img = RgbaImage(width=w, height=h, pixels=bytes(corrupted))
        _, changed = compute_mean_l1_rgba(
            confirmed.image, corrupted_img, region_box=crystal_box, mask=eval_mask
        )
        self.assertEqual(changed, 1)

    def test_cli_dry_run_size_64_zero_protected_sibling_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = cli_mod.main(
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--seeds",
                    "42",
                    "101",
                    "--modes",
                    "preview",
                    "finish",
                    "--no-images",
                    "--output-dir",
                    tmpdir,
                ]
            )
            self.assertEqual(rc, 0)
            manifest = json.loads((Path(tmpdir) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["device"], "cpu")
            self.assertFalse(manifest["real_gpu_verified"])
            self.assertIsNone(manifest["model_revision"])
            self.assertEqual(manifest["artifacts"], {"png_files": [], "by_mode": {}, "sha256": {}})
            self.assertEqual(list(Path(tmpdir).glob("*.png")), [])
            inv = manifest["invariants"]
            self.assertEqual(inv["protected_sibling_max_changed_pixels"], 0)
            self.assertEqual(inv["outside_lasso_max_changed_pixels"], 0)
            self.assertEqual(inv["neighbor_crystal_max_changed_pixels"], 0)
            self.assertEqual(inv["invalid_transparent_max_pixels"], 0)
            self.assertGreater(inv["min_bottle_protruding_pixels"], 0)
            self.assertGreater(inv["min_mug_carved_hole_pixels"], 0)

    def test_cli_diffusers_cuda_records_model_revision_aux_revision_and_artifacts(self) -> None:
        base_sha = "462165984030d82259a11f4367a4eed129e94a7b"
        ip_sha = "c" * 40

        class _FakeDiffusersLayoutSynth:
            def __init__(self, **kwargs: Any) -> None:
                self._model_id = kwargs["model_id"]
                self._dtype = kwargs["dtype"]
                self._pipe: Any = None
                self._stub = StubLayoutObjectSynthesizer()

            def load(self) -> dict[str, Any]:
                self._pipe = types.SimpleNamespace(_commit_hash=base_sha)
                return {
                    "gpu_device_name": "NVIDIA A100-SXM4-40GB",
                    "gpu_policy_matched": "A100",
                    "model_id": self._model_id,
                    "dtype": self._dtype,
                    "real_gpu_verified": True,
                }

            def synthesize_object(
                self,
                item: Any,
                *,
                plan: Any,
                seed: int = 42,
                steps: int = 8,
                cancel_event: threading.Event | None = None,
            ) -> ObjectSynthesisResult:
                stub_res = self._stub.synthesize_object(
                    item, plan=plan, seed=seed, steps=steps, cancel_event=cancel_event
                )
                return ObjectSynthesisResult(
                    material_id=stub_res.material_id,
                    generated_rgb=stub_res.generated_rgb,
                    backdrop_rgb=stub_res.backdrop_rgb,
                    steps_executed=stub_res.steps_executed,
                    gpu_ms=stub_res.gpu_ms,
                    metadata={
                        **stub_res.metadata,
                        "backend": "diffusers",
                        "real_gpu_verified": True,
                        "peak_vram_allocated_mb": 11520.75,
                        "peak_vram_reserved_mb": 12444.0,
                    },
                )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hub_dir = root / "hf_hub"
            ip_ref = hub_dir / "models--h94--IP-Adapter" / "refs" / "main"
            ip_ref.parent.mkdir(parents=True, exist_ok=True)
            ip_ref.write_text(ip_sha + "\n", encoding="utf-8")

            # Stub helper must stay strictly None even when cache has SHAs
            with mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None):
                self.assertIsNone(
                    cli_mod.resolve_layout_model_revision(
                        backend="stub",
                        model_id="stabilityai/stable-diffusion-xl-base-1.0",
                        cache_dir=hub_dir,
                    )
                )
                self.assertIsNone(
                    cli_mod.resolve_layout_auxiliary_revisions(
                        backend="stub",
                        cache_dir=hub_dir,
                    )["ip_adapter"]["revision"]
                )

            out_dir = root / "cuda_run"
            with (
                mock.patch.object(cli_mod, "DiffusersLayoutObjectSynthesizer", _FakeDiffusersLayoutSynth),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)}, clear=False),
            ):
                result = cli_mod.run_layout_synthesis_comparison(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    seeds=(42,),
                    modes=("preview",),
                    output_dir=out_dir,
                )

            manifest = result["manifest"]
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["model_revision"], base_sha)
            self.assertEqual(
                manifest["auxiliary_model_revisions"]["ip_adapter"],
                {
                    "repo_id": "h94/IP-Adapter",
                    "subfolder": "sdxl_models",
                    "weight_name": "ip-adapter_sdxl.bin",
                    "revision": ip_sha,
                },
            )
            self.assertEqual(manifest["peak_vram_allocated_mb"], 11520.75)
            self.assertEqual(manifest["peak_vram_reserved_mb"], 12444.0)
            expected = [
                "contact_sheet_preview_seed42.png",
                "out_preview_seed42_bottle.png",
                "out_preview_seed42_crystal.png",
            ]
            self.assertEqual(manifest["artifacts"]["png_files"], expected)
            for fname in expected:
                self.assertTrue((out_dir / fname).is_file())
                self.assertEqual(
                    manifest["artifacts"]["sha256"][fname],
                    hashlib.sha256((out_dir / fname).read_bytes()).hexdigest(),
                )


class TestIssue86A100VisualFailureFixes(unittest.TestCase):
    """Targeted regression tests for the 3 real A100 visual failure modes in Issue #86."""

    def test_matting_removes_shaded_offwhite_and_tinted_backdrops_without_square_cutout_or_dark_halo(self) -> None:
        w, h = 160, 160
        # 1) MOVE PINK: smooth top-to-bottom shaded studio gradient (238 -> 182) + subtle noise + pink bottle & cork
        img_pk, mask_pk = render_rough_circle_blob(w, h, 96.0, 68.0, 20.0, PINK_RGB)
        mat_pk = make_material_spec("mat_pink", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_pk, w, h)
        layout_pk = extract_object_layouts(img_pk, (mat_pk,))[0]
        gw, gh = layout_pk.generation_width, layout_pk.generation_height
        gx0, gy0, _, _ = layout_pk.generation_box
        cx = layout_pk.centroid[0] - gx0
        cy = layout_pk.centroid[1] - gy0

        shaded_buf = bytearray(gw * gh * 3)
        for y in range(gh):
            t_y = y / float(max(1, gh - 1))
            for x in range(gw):
                t_x = x / float(max(1, gw - 1))
                # Shaded studio backdrop gradient + faint vignette + 2-level studio grain
                grain = ((x * 7 + y * 13) % 5) - 2
                bg_r = int(round(238 - 54 * t_y - 10 * t_x)) + grain
                bg_g = int(round(232 - 52 * t_y - 10 * t_x)) + grain
                bg_b = int(round(236 - 50 * t_y - 8 * t_x)) + grain
                dx = (x + 0.5) - cx
                dy = (y + 0.5) - cy
                o3 = (y * gw + x) * 3
                # Protruding cork stopper outside rough circle
                if cy - 30.0 <= y + 0.5 <= cy - 20.0 and abs(dx) <= 5.5:
                    shaded_buf[o3 : o3 + 3] = bytes((176, 128, 84))
                else:
                    d = math.hypot(dx, dy)
                    sdf = d - 19.0
                    if sdf <= -0.5:
                        # Bright pink glass body + pure white interior specular highlight
                        if math.hypot(dx + 6.0, dy + 6.0) <= 3.0:
                            shaded_buf[o3 : o3 + 3] = bytes((254, 253, 255))
                        else:
                            shaded_buf[o3 : o3 + 3] = bytes(PINK_RGB)
                    elif sdf < 1.5:
                        af = max(0.0, min(1.0, (1.5 - sdf) / 2.0))
                        shaded_buf[o3] = int(round(PINK_RGB[0] * af + bg_r * (1.0 - af)))
                        shaded_buf[o3 + 1] = int(round(PINK_RGB[1] * af + bg_g * (1.0 - af)))
                        shaded_buf[o3 + 2] = int(round(PINK_RGB[2] * af + bg_b * (1.0 - af)))
                    else:
                        shaded_buf[o3] = max(0, min(255, bg_r))
                        shaded_buf[o3 + 1] = max(0, min(255, bg_g))
                        shaded_buf[o3 + 2] = max(0, min(255, bg_b))

        ext_pk, prot_pk, holes_pk = extract_object_foreground_rgba(layout_pk, bytes(shaded_buf))
        self.assertEqual(count_invalid_transparent_pixels(ext_pk), 0)
        # All 4 outer corners MUST be cleanly transparent (zero rectangular square cutout!)
        for cx_c, cy_c in ((0, 0), (gw - 1, 0), (0, gh - 1), (gw - 1, gh - 1)):
            self.assertEqual(ext_pk.get_pixel(cx_c, cy_c), (0, 0, 0, 0))
        # Foreground occupies the bottle (~15-30% of padded crop), NOT a >70% square block
        fg_cnt = sum(1 for a in ext_pk.pixels[3::4] if a > 0)
        self.assertLess(fg_cnt / float(gw * gh), 0.45)
        self.assertGreater(prot_pk, 30, "Protruding cork on shaded backdrop must be preserved")
        self.assertEqual(holes_pk, 0, "Interior specular highlight must not cause Swiss-cheese holes")
        # Bottle center & specular highlight stay opaque 255
        self.assertEqual(ext_pk.get_pixel(int(cx), int(cy))[3], 255)
        self.assertEqual(ext_pk.get_pixel(int(cx - 6), int(cy - 6))[3], 255)
        # Semi-transparent rim pixels must NOT exhibit dark halo (straight RGB luminance stays well above dark gray)
        semi_lums: list[int] = []
        px_pk = ext_pk.pixels
        for o4 in range(0, len(px_pk), 4):
            av = px_pk[o4 + 3]
            if 10 <= av <= 245:
                semi_lums.append((77 * px_pk[o4] + 150 * px_pk[o4 + 1] + 29 * px_pk[o4 + 2]) >> 8)
        self.assertGreater(len(semi_lums), 10)
        self.assertGreater(min(semi_lums), 90, f"Dark halo detected on semi-alpha rim: min lum={min(semi_lums)}")

        # 2) REDREF BLUE: warm rose-gray studio backdrop > 135 Euclidean RGB from pure white (previously solid square!)
        img_bl, mask_bl = render_rough_circle_blob(w, h, 56.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        mat_bl = make_material_spec("mat_blue", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_bl, w, h)
        layout_bl = extract_object_layouts(img_bl, (mat_bl,))[0]
        bw, bh = layout_bl.generation_width, layout_bl.generation_height
        bgx0, bgy0, _, _ = layout_bl.generation_box
        bcx, bcy = layout_bl.centroid[0] - bgx0, layout_bl.centroid[1] - bgy0
        drifted_bg = (198, 168, 172)  # distance ~138 from (255, 255, 255)!
        drifted_buf = bytearray(bytes(drifted_bg) * (bw * bh))
        for y in range(bh):
            for x in range(bw):
                if math.hypot((x + 0.5) - bcx, (y + 0.5) - bcy) <= 19.0:
                    o3 = (y * bw + x) * 3
                    drifted_buf[o3 : o3 + 3] = bytes(LIGHT_BLUE_RGB)
        ext_bl, _, _ = extract_object_foreground_rgba(layout_bl, bytes(drifted_buf))
        self.assertEqual(ext_bl.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(ext_bl.get_pixel(bw - 1, bh - 1), (0, 0, 0, 0))
        self.assertEqual(ext_bl.get_pixel(int(bcx), int(bcy))[3], 255)
        self.assertLess(sum(1 for a in ext_bl.pixels[3::4] if a > 0) / float(bw * bh), 0.40)

        # 3) MUG HOLE: shaded studio backdrop + hollow handle opening (straddling rough circle edge!)
        img_mg, mask_mg = render_rough_circle_blob(w, h, 64.0, 88.0, 20.0, LIGHT_BLUE_RGB)
        mat_mg = make_material_spec("mat_mug", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_mg, w, h)
        layout_mg = extract_object_layouts(img_mg, (mat_mg,))[0]
        mw, mh = layout_mg.generation_width, layout_mg.generation_height
        mgx0, mgy0, _, _ = layout_mg.generation_box
        mcx, mcy = layout_mg.centroid[0] - mgx0, layout_mg.centroid[1] - mgy0
        mug_buf = bytearray(mw * mh * 3)
        for y in range(mh):
            ty = y / float(max(1, mh - 1))
            bg_v = int(round(224 - 22 * ty))
            for x in range(mw):
                o3 = (y * mw + x) * 3
                dx = (x + 0.5) - mcx
                dy = (y + 0.5) - mcy
                # Mug cylinder body + protruding right handle enclosing a shaded studio opening
                in_body = abs(dx) <= 15.0 and abs(dy) <= 18.0
                h_d = math.hypot((x + 0.5) - (mcx + 19.0), dy)
                in_handle = (x + 0.5) >= (mcx + 13.0) and (6.5 <= h_d <= 12.0)
                if in_body or in_handle:
                    mug_buf[o3 : o3 + 3] = bytes(LIGHT_BLUE_RGB)
                else:
                    mug_buf[o3 : o3 + 3] = bytes((bg_v, bg_v, min(255, bg_v + 4)))

        ext_mg, _, holes_mg = extract_object_foreground_rgba(layout_mg, bytes(mug_buf))
        self.assertEqual(ext_mg.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(ext_mg.get_pixel(mw - 1, mh - 1), (0, 0, 0, 0))
        self.assertGreaterEqual(holes_mg, 25, "Enclosed handle opening on shaded studio backdrop must be carved")
        self.assertEqual(ext_mg.get_pixel(int(round(mcx + 20.0)), int(round(mcy))), (0, 0, 0, 0))
        self.assertEqual(ext_mg.get_pixel(int(round(mcx)), int(round(mcy)))[3], 255)
        self.assertEqual(ext_mg.get_pixel(int(round(mcx + 28.0)), int(round(mcy)))[3], 255)
        self.assertEqual(count_invalid_transparent_pixels(ext_mg), 0)

        # 4) NumPy <-> pure-stdlib 0-LSB parity check on shaded backdrop + mug hole
        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_pk_std, prot_pk_std, holes_pk_std = extract_object_foreground_rgba(layout_pk, bytes(shaded_buf))
                ext_mg_std, _, holes_mg_std = extract_object_foreground_rgba(layout_mg, bytes(mug_buf))
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_pk.pixels, ext_pk_std.pixels)
            self.assertEqual((prot_pk, holes_pk), (prot_pk_std, holes_pk_std))
            self.assertEqual(ext_mg.pixels, ext_mg_std.pixels)
            self.assertEqual(holes_mg, holes_mg_std)

    def test_single_object_framing_and_anti_tiling_negative_prompts(self) -> None:
        w, h = 128, 128
        img, mask = render_rough_circle_blob(w, h, 64.0, 64.0, 20.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_mug", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask, w, h)
        red_ref = build_red_conflict_reference_image(64)

        _, _, _, _, pos_light, neg_light = resolve_object_prompt(
            mat,
            backdrop_rgb=DEFAULT_LIGHT_BACKDROP_RGB,
            dominant_rgb=LIGHT_BLUE_RGB,
            has_reference_image=True,
            has_reference_color_conflict=True,
            reference_dominant_rgb=(225, 42, 42),
        )
        self.assertIn(
            "single isolated centered object on a clean uniform studio background",
            pos_light.lower(),
        )
        self.assertIn("transfer surface texture and pattern only", pos_light.lower())
        for anti_tiling_term in (
            "grid",
            "collage",
            "multiple objects",
            "sprite sheet",
            "repeated pattern",
            "tiled",
            "split panel",
            "contact sheet",
            "multiple views",
        ):
            self.assertIn(anti_tiling_term, neg_light.lower())
        self.assertIn("red color cast", neg_light.lower())
        # Verify positive prompt stays comfortably within CLIP's 77-token budget
        approx_tokens = len([tok for tok in pos_light.replace(",", " , ").split() if tok])
        self.assertLessEqual(approx_tokens, 75, f"Positive prompt too long for CLIP 77-token limit: {approx_tokens}")

        # Dark slate backdrop for bright white subjects preserves framing cue + dark backdrop anchor
        _, _, _, _, pos_dark, _ = resolve_object_prompt(
            mat,
            backdrop_rgb=DEFAULT_DARK_BACKDROP_RGB,
            dominant_rgb=(250, 250, 250),
        )
        self.assertIn(
            "single isolated centered object on a clean uniform studio background",
            pos_dark.lower(),
        )
        self.assertIn("dark slate", pos_dark.lower())

        # Verify plan items propagate the calibrated reference weight & framing prompts
        plan = build_object_synthesis_plan(img, (mat,), per_material_references={"mat_mug": red_ref})
        item = plan.items[0]
        self.assertIn("single isolated centered object on a clean uniform studio background", item.positive_prompt.lower())
        self.assertIn("contact sheet", item.negative_prompt.lower())
        self.assertIn("red color cast", item.negative_prompt.lower())

    def test_compute_sdxl_synthesis_size_and_diffusers_preview_accel_lcm_lora_taesdxl(self) -> None:
        # 1) Default SDXL synthesis size floor (>= 768, multiple of 64) prevents 512x512 tiling collapse
        self.assertEqual(DEFAULT_SDXL_MIN_SYNTHESIS_SIZE, 768)
        self.assertEqual(DEFAULT_SDXL_SIZE_MULTIPLE, 64)
        for cw, ch in ((64, 64), (110, 120), (256, 256), (512, 512), (200, 150), (100, 160), (1500, 1000)):
            ww, wh = compute_sdxl_synthesis_size(cw, ch)
            self.assertEqual(ww % 64, 0, f"width {ww} not multiple of 64 for {cw}x{ch}")
            self.assertEqual(wh % 64, 0, f"height {wh} not multiple of 64 for {cw}x{ch}")
            self.assertGreaterEqual(max(ww, wh), 768)
            self.assertLessEqual(max(ww, wh), 1024)
        # Near-square crops stay >= 768 on BOTH axes
        self.assertEqual(compute_sdxl_synthesis_size(512, 512), (768, 768))
        self.assertEqual(compute_sdxl_synthesis_size(110, 120), (768, 832))
        # Configurable for small unit-test stubs
        self.assertEqual(compute_sdxl_synthesis_size(60, 60, min_size=128, max_size=256, multiple=64), (128, 128))
        with self.assertRaises(ValueError):
            compute_sdxl_synthesis_size(0, 64)
        with self.assertRaises(ValueError):
            compute_sdxl_synthesis_size(64, 64, multiple=10)

        # 2) Full mocked Diffusers pipeline verifying >= 768x768, LCM-LoRA + LCMScheduler + TAESDXL preview accel,
        #    and zero-reload switch back to finish mode (full AutoencoderKL + disabled LoRA + finish scheduler)
        class _FakeTensor:
            def __init__(self, val: float, shape: tuple[int, ...] = (1,), dtype: str = "bf16") -> None:
                self.val = float(val)
                self.shape = shape
                self.dtype = dtype
                self.device = "cuda"
                self.ndim = len(shape)

            def reshape(self, *s: int) -> "_FakeTensor":
                return _FakeTensor(self.val, s, self.dtype)

            def permute(self, *dims: int) -> "_FakeTensor":
                return self

            def to(self, *, device: str = "cuda", dtype: str = "bf16") -> "_FakeTensor":
                return _FakeTensor(self.val, self.shape, dtype)

            def __mul__(self, other: Any) -> "_FakeTensor":
                ov = other.val if isinstance(other, _FakeTensor) else float(other)
                return _FakeTensor(self.val * ov, self.shape, self.dtype)

            def __rmul__(self, other: Any) -> "_FakeTensor":
                return self.__mul__(other)

            def __add__(self, other: Any) -> "_FakeTensor":
                ov = other.val if isinstance(other, _FakeTensor) else float(other)
                return _FakeTensor(self.val + ov, self.shape, self.dtype)

            def __rsub__(self, other: Any) -> "_FakeTensor":
                ov = other.val if isinstance(other, _FakeTensor) else float(other)
                return _FakeTensor(ov - self.val, self.shape, self.dtype)

        class _FakePilImg:
            def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
                self.mode = mode
                self.size = size
                self._data = data

            def resize(self, new_size: tuple[int, int], resample: Any = None) -> "_FakePilImg":
                ch = 3 if self.mode == "RGB" else 1
                return _FakePilImg(self.mode, new_size, bytes([180]) * (new_size[0] * new_size[1] * ch))

            def convert(self, mode: str) -> "_FakePilImg":
                return self

            def tobytes(self) -> bytes:
                return self._data

        accel_trace: dict[str, Any] = {
            "lora_loads": 0,
            "tiny_vae_loads": 0,
            "lora_enabled": False,
            "calls": [],
            "ip_scales": [],
        }

        class _FullVae:
            dtype = "bf16"
            config = types.SimpleNamespace(scaling_factor=0.13025)

            def encode(self, t: Any) -> Any:
                return types.SimpleNamespace(
                    latent_dist=types.SimpleNamespace(mean=_FakeTensor(4.0, (1, 4, 16, 16), "bf16"))
                )

        class _TinyVae:
            dtype = "bf16"
            config = types.SimpleNamespace(scaling_factor=1.0)

            def to(self, device: Any = None, dtype: Any = None) -> "_TinyVae":
                return self

            def eval(self) -> "_TinyVae":
                return self

            def encode(self, t: Any) -> Any:
                # AutoencoderTiny returns `.latents` (NOT `.latent_dist`!)
                return types.SimpleNamespace(latents=_FakeTensor(2.0, (1, 4, 16, 16), "bf16"))

        class _Sched:
            def __init__(self, name: str) -> None:
                self.name = name
                self.config = {"base": name}
                self.timesteps = [900, 600, 300]

            def add_noise(self, lat: Any, eps: Any, ts: Any) -> Any:
                return lat + eps

        class _FullFakePipe:
            def __init__(self) -> None:
                self._interrupt = False
                self.vae: Any = _FullVae()
                self.unet = types.SimpleNamespace(dtype="bf16")
                self.scheduler: Any = _Sched("euler")

            def to(self, device: Any = None, dtype: Any = None) -> "_FullFakePipe":
                return self

            def load_lora_weights(self, repo: str, **kw: Any) -> None:
                accel_trace["lora_loads"] += 1
                accel_trace["lora_repo"] = repo

            def enable_lora(self) -> None:
                accel_trace["lora_enabled"] = True

            def disable_lora(self) -> None:
                accel_trace["lora_enabled"] = False

            def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
                accel_trace["active_adapters"] = (names, adapter_weights)

            def load_ip_adapter(self, *a: Any, **kw: Any) -> None:
                pass

            def set_ip_adapter_scale(self, scale: Any) -> None:
                accel_trace["ip_scales"].append(scale)

            def unload_ip_adapter(self) -> None:
                pass

            def __call__(self, **kw: Any) -> Any:
                accel_trace["calls"].append(
                    {
                        "width": kw["width"],
                        "height": kw["height"],
                        "steps": kw["num_inference_steps"],
                        "cfg": kw["guidance_scale"],
                        "scheduler": self.scheduler.name,
                        "vae_type": type(self.vae).__name__,
                        "lora_enabled": accel_trace["lora_enabled"],
                    }
                )
                w_p, h_p = kw["width"], kw["height"]
                return types.SimpleNamespace(
                    images=[_FakePilImg("RGB", (w_p, h_p), bytes([200]) * (w_p * h_p * 3))]
                )

        class _NoGrad:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *a: Any) -> None:
                return None

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            no_grad=lambda: _NoGrad(),
            tensor=lambda data, device="cuda", dtype="bf16": _FakeTensor(1.0, (len(data),), dtype),
            randn=lambda shape, generator=None, device="cuda", dtype="bf16": _FakeTensor(0.5, shape, dtype),
            Generator=lambda device="cuda": types.SimpleNamespace(manual_seed=lambda s: s),
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                get_device_name=lambda idx: "NVIDIA A100-SXM4-40GB",
                reset_peak_memory_stats=lambda idx: None,
                Event=lambda enable_timing=True: types.SimpleNamespace(
                    record=lambda: None,
                    elapsed_time=lambda other: 18.5,
                ),
                synchronize=lambda idx: None,
                max_memory_allocated=lambda idx: 10 * 1024 * 1024 * 1024,
                max_memory_reserved=lambda idx: 11 * 1024 * 1024 * 1024,
            ),
        )
        fake_pipe = _FullFakePipe()

        def _load_tiny(repo: str, **kw: Any) -> _TinyVae:
            accel_trace["tiny_vae_loads"] += 1
            accel_trace["tiny_vae_repo"] = repo
            return _TinyVae()

        fake_diffusers = types.SimpleNamespace(
            StableDiffusionXLPipeline=types.SimpleNamespace(from_pretrained=lambda *a, **kw: fake_pipe),
            LCMScheduler=types.SimpleNamespace(from_config=lambda cfg: _Sched("lcm")),
            AutoencoderTiny=types.SimpleNamespace(from_pretrained=_load_tiny),
        )
        fake_pil = types.SimpleNamespace(
            BILINEAR=2,
            LANCZOS=1,
            frombytes=lambda mode, size, data: _FakePilImg(mode, size, data),
        )

        w, h = 96, 96
        img, mask = render_rough_circle_blob(w, h, 48.0, 56.0, 14.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_p", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)
        # Non-conflicting light-blue textured reference (tests exact calibrated 0.38 scale)
        same_hue_tex = RgbaImage(
            32,
            32,
            bytes(
                c
                for y in range(32)
                for x in range(32)
                for c in (
                    (118, 210, 248, 255) if (x // 4) % 2 == 0 else (98, 196, 236, 255)
                )
            ),
        )
        ref_tex = ReferenceImageSpec(image=same_hue_tex, mode="texture", weight=0.70)

        synth = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        load_info = synth.load()
        self.assertTrue(load_info["lcm_lora_loaded"])
        self.assertTrue(load_info["tiny_vae_loaded"])
        self.assertEqual(load_info["min_synthesis_size"], 768)
        self.assertEqual(accel_trace["lora_loads"], 1)
        self.assertEqual(accel_trace["tiny_vae_loads"], 1)

        # Preview pass -> LCM-LoRA + LCMScheduler + TAESDXL + >= 768 multiple-of-64 synthesis size!
        plan_prev = build_object_synthesis_plan(img, (mat,), per_material_references={"mat_p": ref_tex}, mode="preview")
        res_prev = synth.synthesize_object(plan_prev.items[0], plan=plan_prev, seed=42)
        c_prev = accel_trace["calls"][-1]
        self.assertGreaterEqual(c_prev["width"], 768)
        self.assertGreaterEqual(c_prev["height"], 768)
        self.assertEqual(c_prev["width"] % 64, 0)
        self.assertEqual(c_prev["height"] % 64, 0)
        self.assertEqual(c_prev["scheduler"], "lcm")
        self.assertEqual(c_prev["vae_type"], "_TinyVae")
        self.assertTrue(c_prev["lora_enabled"])
        self.assertEqual(c_prev["cfg"], 1.5)
        self.assertEqual(c_prev["steps"], 6)
        self.assertTrue(res_prev.metadata["lcm_lora_active"])
        self.assertTrue(res_prev.metadata["tiny_vae_active"])
        self.assertEqual(res_prev.metadata["active_vae"], "tiny")
        # Texture mode uses InstantStyle block-targeted scale dict calibrated to ~0.38
        self.assertEqual(
            accel_trace["ip_scales"][-1],
            {"up": {"block_0": [0.0, DEFAULT_LAYOUT_IP_ADAPTER_SCALE, 0.0]}},
        )

        # Finish pass on SAME synthesizer -> restores full VAE + Euler + disabled LoRA with ZERO reload!
        plan_fin = build_object_synthesis_plan(img, (mat,), mode="finish")
        res_fin = synth.synthesize_object(plan_fin.items[0], plan=plan_fin, seed=42)
        c_fin = accel_trace["calls"][-1]
        self.assertEqual(c_fin["scheduler"], "euler")
        self.assertEqual(c_fin["vae_type"], "_FullVae")
        self.assertFalse(c_fin["lora_enabled"])
        self.assertEqual(c_fin["cfg"], 7.0)
        self.assertEqual(c_fin["steps"], 28)
        self.assertFalse(res_fin.metadata["lcm_lora_active"])
        self.assertFalse(res_fin.metadata["tiny_vae_active"])
        self.assertEqual(res_fin.metadata["active_vae"], "full")
        self.assertEqual(accel_trace["lora_loads"], 1)
        self.assertEqual(accel_trace["tiny_vae_loads"], 1)

        # Configurable small stub synthesis size works cleanly
        synth_small = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            min_synthesis_size=128,
            max_synthesis_size=256,
            size_multiple=64,
            use_preview_lcm_lora=False,
            use_preview_tiny_vae=False,
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        synth_small.load()
        res_small = synth_small.synthesize_object(plan_prev.items[0], plan=plan_prev, seed=42, steps=3)
        self.assertEqual(res_small.metadata["work_resolution"], [128, 128])
        self.assertFalse(res_small.metadata["lcm_lora_active"])
        self.assertFalse(res_small.metadata["tiny_vae_active"])

        # Graceful fallback when offline cache lacks LCM-LoRA or TAESDXL weights
        class _OfflinePipe(_FullFakePipe):
            def load_lora_weights(self, repo: str, **kw: Any) -> None:
                raise OSError("LCM-LoRA not cached offline")

        def _fail_tiny(repo: str, **kw: Any) -> Any:
            raise OSError("TAESDXL not cached offline")

        offline_diffusers = types.SimpleNamespace(
            StableDiffusionXLPipeline=types.SimpleNamespace(from_pretrained=lambda *a, **kw: _OfflinePipe()),
            LCMScheduler=fake_diffusers.LCMScheduler,
            AutoencoderTiny=types.SimpleNamespace(from_pretrained=_fail_tiny),
        )
        synth_offline = DiffusersLayoutObjectSynthesizer(
            device="cuda",
            min_synthesis_size=128,
            max_synthesis_size=256,
            size_multiple=64,
            local_files_only=True,
            torch_module=fake_torch,
            diffusers_module=offline_diffusers,
            pil_image_module=fake_pil,
        )
        off_info = synth_offline.load()
        self.assertFalse(off_info["lcm_lora_loaded"])
        self.assertFalse(off_info["tiny_vae_loaded"])
        res_off = synth_offline.synthesize_object(plan_prev.items[0], plan=plan_prev, seed=42)
        self.assertFalse(res_off.metadata["lcm_lora_active"])
        self.assertFalse(res_off.metadata["tiny_vae_active"])
        self.assertEqual(res_off.metadata["active_vae"], "full")

    def test_reference_scale_calibration_and_hue_preserving_chroma_guard(self) -> None:
        # 1) Lowered layout IP-Adapter scale (~0.38 for texture/pattern transfer vs old ~0.60)
        pol_default = ConflictResolutionPolicy()
        w_normal = compute_effective_layout_reference_weight(0.70, has_color_conflict=False, policy=pol_default)
        w_conflict = compute_effective_layout_reference_weight(0.75, has_color_conflict=True, policy=pol_default)
        self.assertAlmostEqual(w_normal, DEFAULT_LAYOUT_IP_ADAPTER_SCALE, places=4)
        self.assertLessEqual(w_conflict, DEFAULT_LAYOUT_IP_ADAPTER_SCALE)
        self.assertGreaterEqual(w_conflict, 0.25)
        self.assertEqual(compute_effective_layout_reference_weight(0.0, has_color_conflict=True, policy=pol_default), 0.0)
        pol_ref_over = ConflictResolutionPolicy(base_color_priority="reference_over_painted")
        self.assertAlmostEqual(
            compute_effective_layout_reference_weight(0.75, has_color_conflict=True, policy=pol_ref_over),
            0.75,
            places=4,
        )

        # 2) Seed-101 crimson hijack rescue via gentle hue-preserving post-transfer chroma guard
        w, h = 160, 160
        img_l, mask_l = render_rough_circle_blob(w, h, 48.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        img_r, mask_r = render_rough_circle_blob(w, h, 118.0, 96.0, 18.0, PINK_RGB)
        canvas = merge_rgba_layers(w, h, (img_l, img_r))
        mat_bottle = make_material_spec("mat_potion", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_l, w, h)
        mat_sib = make_material_spec("mat_sib", "水晶", JP_CRYSTAL_PROMPT, PINK_HEX, mask_r, w, h)
        red_ref = build_red_conflict_reference_image(64)

        plan = build_object_synthesis_plan(
            canvas,
            (mat_bottle, mat_sib),
            per_material_references={"mat_potion": red_ref},
            dirty_material_ids=("mat_potion",),
            mode="finish",
        )
        item_b = plan.get_item("mat_potion")
        assert item_b is not None
        self.assertTrue(item_b.has_reference_color_conflict)
        self.assertLessEqual(item_b.effective_reference_weight, DEFAULT_LAYOUT_IP_ADAPTER_SCALE)

        # Build a realistic crimson-hijacked glass bottle with textured stripes + white glint + brown wooden cork
        lay = item_b.layout
        gw, gh = lay.generation_width, lay.generation_height
        gx0, gy0, _, _ = lay.generation_box
        cx, cy = lay.centroid[0] - gx0, lay.centroid[1] - gy0
        hijacked_rgb = bytearray(bytes(lay.backdrop_rgb) * (gw * gh))
        for y in range(gh):
            for x in range(gw):
                dx = (x + 0.5) - cx
                dy = (y + 0.5) - cy
                o3 = (y * gw + x) * 3
                # Protruding warm brown wooden cork well outside painted blob
                if cy - 31.0 <= y + 0.5 <= cy - 22.0 and abs(dx) <= 5.0:
                    hijacked_rgb[o3 : o3 + 3] = bytes((178, 132, 88))
                elif math.hypot(dx, dy) <= 19.0:
                    if math.hypot(dx + 6.0, dy + 6.0) <= 2.5:
                        # Pure white specular highlight
                        hijacked_rgb[o3 : o3 + 3] = bytes((254, 253, 255))
                    elif (x // 3) % 2 == 0:
                        # Bright crimson vertical texture stripe (higher luminance)
                        hijacked_rgb[o3 : o3 + 3] = bytes((235, 118, 130))
                    else:
                        # Dark crimson vertical texture stripe (lower luminance)
                        hijacked_rgb[o3 : o3 + 3] = bytes((155, 36, 48))

        lasso = build_rect_region_mask(w, h, 0, 0, 92, h)
        res_hijack = ObjectSynthesisResult(
            material_id="mat_potion",
            generated_rgb=bytes(hijacked_rgb),
            backdrop_rgb=lay.backdrop_rgb,
        )
        composed_guarded = compose_object_synthesis_results(
            canvas,
            plan,
            {"mat_potion": res_hijack},
            confirmed_image=canvas,
            region_mask_weights=lasso,
        )

        # Bottle body shifted from crimson back to light-blue (B > R, closer to painted blue than red ref!)
        stats_guarded = measure_foreground_stats(composed_guarded.image, region_box=lay.bbox)
        dom_g = stats_guarded["dominant_rgb"]
        self.assertGreater(dom_g[2], dom_g[0] + 25, f"Expected blue dominant RGB after guard, got {dom_g}")
        d_to_blue = math.sqrt(sum((a - b) ** 2 for a, b in zip(dom_g, LIGHT_BLUE_RGB)))
        d_to_red = math.sqrt(sum((a - b) ** 2 for a, b in zip(dom_g, (225, 42, 42))))
        self.assertLess(d_to_blue, d_to_red)

        # Texture luminance contrast across bright/dark stripes preserved cleanly!
        ext_raw, _, _ = extract_object_foreground_rgba(lay, bytes(hijacked_rgb))
        ext_g = composed_guarded.extracted_objects["mat_potion"]

        def _stripe_luma_gap(rgba: RgbaImage) -> float:
            hi_l, lo_l = [], []
            for y in range(int(cy - 6), int(cy + 6)):
                for x in range(int(cx - 6), int(cx + 6)):
                    r, g, b, a = rgba.get_pixel(x, y)
                    if a == 255:
                        lum = (77 * r + 150 * g + 29 * b) >> 8
                        if (x // 3) % 2 == 0:
                            hi_l.append(lum)
                        else:
                            lo_l.append(lum)
            return (sum(hi_l) / len(hi_l)) - (sum(lo_l) / len(lo_l))

        gap_before = _stripe_luma_gap(ext_raw)
        gap_after = _stripe_luma_gap(ext_g)
        self.assertGreater(gap_before, 55.0)
        self.assertAlmostEqual(gap_after, gap_before, delta=4.0)

        # Pure white specular highlight & protruding wooden brown cork preserved!
        hl_px = ext_g.get_pixel(int(round(cx - 6)), int(round(cy - 6)))
        self.assertGreaterEqual(min(hl_px[:3]), 245)
        cork_px = ext_g.get_pixel(int(round(cx)), int(round(cy - 27)))
        self.assertEqual(cork_px[3], 255)
        self.assertGreater(cork_px[0], cork_px[2] + 40, f"Wooden cork must remain warm brown, got {cork_px}")

        # Strict 0px outside-lasso & protected-sibling invariance + canonical transparent RGB
        self.assertEqual(count_changed_outside_mask(canvas, composed_guarded.image, lasso), 0)
        self.assertEqual(count_invalid_transparent_pixels(composed_guarded.image), 0)
        _, sib_changed = compute_mean_l1_rgba(canvas, composed_guarded.image, mask=mask_r)
        self.assertEqual(sib_changed, 0)

        # Opt-out toggle disables guard cleanly
        pol_off = ConflictResolutionPolicy(enable_post_transfer_chroma_guard=False)
        ext_off = apply_hue_preserving_chroma_guard(
            ext_raw,
            LIGHT_BLUE_RGB,
            (225, 42, 42),
            seed_alpha=lay.crop_seed_rgba.pixels[3::4],
            coarse_alpha_mask=lay.coarse_alpha_mask,
            policy=pol_off,
        )
        self.assertEqual(ext_off.pixels, ext_raw.pixels)

        # No-op when synthesized object is ALREADY light-blue!
        blue_crop_px = bytearray(gw * gh * 4)
        for y in range(gh):
            for x in range(gw):
                if math.hypot((x + 0.5) - cx, (y + 0.5) - cy) <= 18.0:
                    o4 = (y * gw + x) * 4
                    blue_crop_px[o4 : o4 + 4] = bytes((*LIGHT_BLUE_RGB, 255))
        already_blue = RgbaImage(gw, gh, bytes(blue_crop_px))
        already_out = apply_hue_preserving_chroma_guard(
            already_blue,
            LIGHT_BLUE_RGB,
            (225, 42, 42),
            seed_alpha=lay.crop_seed_rgba.pixels[3::4],
            coarse_alpha_mask=lay.coarse_alpha_mask,
            policy=pol_default,
        )
        self.assertEqual(already_out.pixels, already_blue.pixels)

        # NumPy <-> stdlib 0-LSB parity for chroma guard
        assert item_b.reference_dominant_rgb is not None
        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_g_std = apply_hue_preserving_chroma_guard(
                    ext_raw,
                    item_b.layout.dominant_rgb,
                    item_b.reference_dominant_rgb,
                    seed_alpha=lay.crop_seed_rgba.pixels[3::4],
                    coarse_alpha_mask=lay.coarse_alpha_mask,
                    policy=pol_default,
                )
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_g.pixels, ext_g_std.pixels)

    def test_object_allows_interior_holes_gating_and_false_positive_guards(self) -> None:
        # Loop/ring/handle/arch/frame/openwork objects explicitly enable interior hole carving
        positive_cases = [
            ("マグカップ", "", ""),
            ("ティーカップ", "", ""),
            ("アイテム1", "取っ手付きの陶器マグカップ", ""),
            ("obj", "ceramic mug", ""),
            ("obj", "porcelain teacup", ""),
            ("obj", "", "curved side handle with open interior loop"),
            ("obj", "ornate golden ring", ""),
            ("obj", "holiday wreath", ""),
            ("obj", "stone arch", ""),
            ("obj", "glazed donut", ""),
            ("obj", "wooden picture frame", ""),
            ("obj", "floral lace openwork", ""),
            ("ホイール", "", ""),
            ("金属の輪", "", ""),
            ("指輪", "", ""),
            ("車輪", "", ""),
            ("額縁", "", ""),
            ("レース", "", ""),
        ]
        for mat_name, raw_p, pos_p in positive_cases:
            self.assertTrue(
                object_allows_interior_holes(
                    material_name=mat_name,
                    raw_prompt=raw_p,
                    positive_prompt=pos_p,
                ),
                f"Expected interior holes enabled for ({mat_name!r}, {raw_p!r}, {pos_p!r})",
            )

        # Solid/glass vessels & substring/compound false positives MUST stay strictly False
        negative_cases = [
            ("薬瓶", JP_POTION_PROMPT, "round glass potion bottle with narrow bottle neck and wooden cork stopper"),
            ("水晶", JP_CRYSTAL_PROMPT, "hexagonal prism crystal pillar with sharp flat facets and crisp ridges"),
            ("potion bottle", "pink glass potion bottle", "glass potion bottle"),
            ("crystal", "blue crystal orb", "shimmering glittering crystal sphere"),
            ("巻物", "巻物", "rolled parchment scroll"),
            ("木", "年輪のある丸太", "concentric wood growth rings"),
            ("花瓶", "一輪挿しのガラス花瓶", "glass flower vase"),
            ("輪郭", "くっきりした輪郭の宝石", "gemstone"),
            ("輪切り", "輪切りのオレンジ", "orange slice"),
            ("ケーキ", "カップケーキ", "frosted cupcake"),
            ("瓶", "取っ手のないガラス瓶", "handleless glass bottle"),
            ("", "", ""),
        ]
        for mat_name, raw_p, pos_p in negative_cases:
            self.assertFalse(
                object_allows_interior_holes(
                    material_name=mat_name,
                    raw_prompt=raw_p,
                    positive_prompt=pos_p,
                ),
                f"Expected interior holes disabled for ({mat_name!r}, {raw_p!r}, {pos_p!r})",
            )

    def test_solid_glass_bottle_and_crystal_never_over_carved_even_with_backdrop_center(self) -> None:
        # Reproduces Wave 3 real-A100 `finish MOVE PINK`: bright translucent pink bottle center
        # matching the shaded studio backdrop MUST NOT be carved transparent.
        w, h = 160, 160
        img_pk, mask_pk = render_rough_circle_blob(w, h, 96.0, 68.0, 22.0, PINK_RGB)
        mat_pk = make_material_spec("mat_pink", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_pk, w, h)
        img_cr, mask_cr = render_rough_circle_blob(w, h, 48.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        mat_cr = make_material_spec("mat_crystal", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_cr, w, h)
        canvas = merge_rgba_layers(w, h, (img_pk, img_cr))

        plan = build_object_synthesis_plan(canvas, (mat_pk, mat_cr), mode="finish")
        item_pk = plan.get_item("mat_pink")
        item_cr = plan.get_item("mat_crystal")
        assert item_pk is not None and item_cr is not None

        def _render_hollow_looking_vessel(layout: Any, fg_rgb: tuple[int, int, int]) -> bytes:
            gw, gh = layout.generation_width, layout.generation_height
            gx0, gy0, _, _ = layout.generation_box
            cx, cy = layout.centroid[0] - gx0, layout.centroid[1] - gy0
            bg = (238, 232, 236)
            buf = bytearray(bytes(bg) * (gw * gh))
            for y in range(gh):
                for x in range(gw):
                    d = math.hypot((x + 0.5) - cx, (y + 0.5) - cy)
                    o3 = (y * gw + x) * 3
                    if d <= 9.0:
                        # Bright backlit glass core identical to studio backdrop (~254 px area!)
                        buf[o3 : o3 + 3] = bytes(bg)
                    elif d <= 20.0:
                        buf[o3 : o3 + 3] = bytes(fg_rgb)
            return bytes(buf)

        pk_rgb = _render_hollow_looking_vessel(item_pk.layout, PINK_RGB)
        cr_rgb = _render_hollow_looking_vessel(item_cr.layout, LIGHT_BLUE_RGB)

        # 1. Direct low-level extractor default (`allow_interior_holes=None`) gates by `material_name`
        ext_pk, _, holes_pk = extract_object_foreground_rgba(item_pk.layout, pk_rgb)
        ext_cr, _, holes_cr = extract_object_foreground_rgba(item_cr.layout, cr_rgb)
        self.assertEqual(holes_pk, 0, "Pink glass potion bottle center must NEVER be carved")
        self.assertEqual(holes_cr, 0, "Crystal center must NEVER be carved")
        pk_cx = int(round(item_pk.layout.centroid[0] - item_pk.layout.generation_box[0]))
        pk_cy = int(round(item_pk.layout.centroid[1] - item_pk.layout.generation_box[1]))
        cr_cx = int(round(item_cr.layout.centroid[0] - item_cr.layout.generation_box[0]))
        cr_cy = int(round(item_cr.layout.centroid[1] - item_cr.layout.generation_box[1]))
        self.assertEqual(ext_pk.get_pixel(pk_cx, pk_cy)[3], 255)
        self.assertEqual(ext_cr.get_pixel(cr_cx, cr_cy)[3], 255)

        # 2. Full `compose_object_synthesis_results` keeps both centers 100% opaque
        composed = compose_object_synthesis_results(
            canvas,
            plan,
            {
                "mat_pink": ObjectSynthesisResult("mat_pink", generated_rgb=pk_rgb, backdrop_rgb=(238, 232, 236)),
                "mat_crystal": ObjectSynthesisResult("mat_crystal", generated_rgb=cr_rgb, backdrop_rgb=(238, 232, 236)),
            },
        )
        self.assertEqual(composed.carved_hole_pixel_counts["mat_pink"], 0)
        self.assertEqual(composed.carved_hole_pixel_counts["mat_crystal"], 0)
        self.assertEqual(composed.image.get_pixel(96, 68)[3], 255)
        self.assertEqual(composed.image.get_pixel(48, 96)[3], 255)

        # 3. Explicit `allow_interior_holes=True` overrides gate when caller requests low-level carving
        ext_opt_in, _, holes_opt_in = extract_object_foreground_rgba(
            item_pk.layout, pk_rgb, allow_interior_holes=True
        )
        self.assertGreater(holes_opt_in, 100)
        self.assertEqual(ext_opt_in.get_pixel(pk_cx, pk_cy), (0, 0, 0, 0))

        # 4. Generic material_name ("アイテム1") with handle/mug raw_prompt still enables holes in compose!
        mat_generic_mug = make_material_spec("mat_gen", "アイテム1", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_cr, w, h)
        plan_gm = build_object_synthesis_plan(img_cr, (mat_generic_mug,), mode="finish")
        item_gm = plan_gm.items[0]
        gm_rgb = _render_hollow_looking_vessel(item_gm.layout, LIGHT_BLUE_RGB)
        comp_gm = compose_object_synthesis_results(
            img_cr,
            plan_gm,
            {"mat_gen": ObjectSynthesisResult("mat_gen", generated_rgb=gm_rgb, backdrop_rgb=(238, 232, 236))},
        )
        self.assertGreater(comp_gm.carved_hole_pixel_counts["mat_gen"], 100)

    def test_studio_glow_decontamination_and_low_alpha_halo_suppression(self) -> None:
        # Reproduces Wave 3 studio-glow halo around bottle shoulders (`BOTTLE`, `MOVE PINK`, `REDREF BLUE`).
        w, h = 160, 160
        for label, fg_rgb, fg_hex, bg_rgb, pink_cast in (
            ("blue_redref_glow", LIGHT_BLUE_RGB, LIGHT_BLUE_HEX, (244, 236, 240), True),
            ("pink_bottle_glow", PINK_RGB, PINK_HEX, (238, 230, 234), False),
        ):
            img, mask = render_rough_circle_blob(w, h, 80.0, 88.0, 22.0, fg_rgb)
            mat = make_material_spec(f"mat_{label}", "薬瓶", JP_POTION_PROMPT, fg_hex, mask, w, h)
            lay = extract_object_layouts(img, (mat,))[0]
            gw, gh = lay.generation_width, lay.generation_height
            gx0, gy0, _, _ = lay.generation_box
            cx, cy = lay.centroid[0] - gx0, lay.centroid[1] - gy0

            buf = bytearray(bytes(bg_rgb) * (gw * gh))
            for y in range(gh):
                for x in range(gw):
                    d = math.hypot((x + 0.5) - cx, (y + 0.5) - cy)
                    o3 = (y * gw + x) * 3
                    if d <= 19.0:
                        buf[o3 : o3 + 3] = bytes(fg_rgb)
                    elif d <= 23.0:
                        # Soft 4-px studio glow including very low-alpha outer fringe (< 0.07)
                        t = max(0.0, min(1.0, (23.0 - d) / 4.0))
                        r_v = fg_rgb[0] * t + bg_rgb[0] * (1.0 - t)
                        g_v = fg_rgb[1] * t + bg_rgb[1] * (1.0 - t)
                        b_v = fg_rgb[2] * t + bg_rgb[2] * (1.0 - t)
                        if pink_cast:
                            r_v += 10.0 * t * (1.0 - t)
                            g_v -= 8.0 * t * (1.0 - t)
                        buf[o3] = max(0, min(255, int(round(r_v))))
                        buf[o3 + 1] = max(0, min(255, int(round(g_v))))
                        buf[o3 + 2] = max(0, min(255, int(round(b_v))))

            ext, _, holes = extract_object_foreground_rgba(lay, bytes(buf))
            self.assertEqual(holes, 0, label)
            self.assertEqual(count_invalid_transparent_pixels(ext), 0, label)

            px = ext.pixels
            nz_alphas = [px[o + 3] for o in range(0, len(px), 4) if px[o + 3] > 0]
            self.assertGreater(len(nz_alphas), 200, label)
            # Low-alpha halo suppression (`a < 18 -> 0`) guarantees zero faint glow wisps
            self.assertGreaterEqual(min(nz_alphas), 18, f"{label}: faint alpha < 18 survived")

            semi_px = [
                (px[o], px[o + 1], px[o + 2], px[o + 3])
                for o in range(0, len(px), 4)
                if 0 < px[o + 3] < 255
            ]
            self.assertGreater(len(semi_px), 30, label)
            mean_r = sum(p[0] for p in semi_px) / float(len(semi_px))
            mean_g = sum(p[1] for p in semi_px) / float(len(semi_px))
            mean_b = sum(p[2] for p in semi_px) / float(len(semi_px))
            if fg_rgb == LIGHT_BLUE_RGB:
                # Decontaminated semi-alpha rim strips pale/pinkish BG glow and stays distinctly blue
                self.assertGreater(mean_b - mean_r, 95.0, f"{label}: studio glow lingered (R={mean_r:.1f}, B={mean_b:.1f})")
            else:
                # Decontaminated pink rim strips pale BG glow (green stays close to 114, not pale ~185)
                self.assertGreater(mean_r - mean_g, 95.0, f"{label}: studio glow lingered (R={mean_r:.1f}, G={mean_g:.1f})")

            # Zero dark halo on semi-alpha boundary pixels
            semi_lums = [(77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8 for p in semi_px]
            self.assertGreater(min(semi_lums), 90, f"{label}: dark halo min lum={min(semi_lums)}")

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_std, _, holes_std = extract_object_foreground_rgba(lay, bytes(buf))
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext.pixels, ext_std.pixels, f"{label}: NumPy/stdlib parity mismatch")
                self.assertEqual(holes, holes_std, label)

    def test_mug_handle_hole_seed202_interior_ao_cavity_and_specular_wall_protection(self) -> None:
        # Reproduces Wave 3 `seed=202` mug handle hole (entirely inside `seed_alpha > 0` +
        # ambient-occluded backdrop) while protecting glossy specular highlights and mug walls.
        w, h = 160, 160
        img_m, mask_m = render_rough_circle_blob(w, h, 80.0, 88.0, 28.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_mug", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mgx0, mgy0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mgx0, lay_m.centroid[1] - mgy0

        def _render_interior_mug(
            bg_rgb: tuple[int, int, int],
            cavity_rgb: tuple[int, int, int],
            body_rgb: tuple[int, int, int] = LIGHT_BLUE_RGB,
            handle_rgb: tuple[int, int, int] = (95, 185, 225),
            add_hard_dot: bool = False,
        ) -> bytes:
            buf = bytearray(bytes(bg_rgb) * (mw * mh))
            for y in range(mh):
                for x in range(mw):
                    dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                    o3 = (y * mw + x) * 3
                    # Both mug body AND handle cavity sit strictly inside radius-28 `seed_alpha > 0`!
                    in_body = (-20.0 <= dx <= 8.0) and (abs(dy) <= 18.0)
                    h_d = math.hypot(dx - 13.0, dy)
                    in_handle = (dx >= 7.0) and (6.0 <= h_d <= 12.0)
                    in_cavity = (dx > 8.0) and (h_d < 6.0)
                    if in_body:
                        hl_d = math.hypot(dx + 10.0, dy + 6.0)
                        dot_d = math.hypot(dx + 10.0, dy - 8.0)
                        if hl_d <= 2.5:
                            buf[o3 : o3 + 3] = bytes((253, 254, 255))
                        elif hl_d <= 5.5:
                            t = (5.5 - hl_d) / 3.0
                            buf[o3] = int(round(253 * t + body_rgb[0] * (1.0 - t)))
                            buf[o3 + 1] = int(round(254 * t + body_rgb[1] * (1.0 - t)))
                            buf[o3 + 2] = int(round(255 * t + body_rgb[2] * (1.0 - t)))
                        elif add_hard_dot and dot_d <= 2.2:
                            buf[o3 : o3 + 3] = bytes((254, 254, 255))
                        else:
                            buf[o3 : o3 + 3] = bytes(body_rgb)
                    elif in_handle:
                        buf[o3 : o3 + 3] = bytes(handle_rgb)
                    elif in_cavity:
                        buf[o3 : o3 + 3] = bytes(cavity_rgb)
            return bytes(buf)

        # 1) Off-white studio backdrop with ambient-occluded neutral gray handle cavity (-28 levels)
        # 2) Pure-white studio backdrop with interior handle cavity + glossy skirt + hard white glint
        # 3) Ambient-occluded + mild blue bounce-light inside handle cavity
        # 4) Dark slate backdrop with white ceramic mug
        mug_cases = [
            ("ao_offwhite", (244, 243, 245), (216, 215, 219), LIGHT_BLUE_RGB, (95, 185, 225), False),
            ("pure_white_with_specular", (255, 255, 255), (254, 254, 255), LIGHT_BLUE_RGB, (95, 185, 225), True),
            ("ao_blue_bounce", (250, 249, 252), (222, 232, 240), LIGHT_BLUE_RGB, (95, 185, 225), False),
            ("dark_slate_white_mug", (38, 44, 56), (44, 50, 62), (245, 244, 242), (228, 226, 224), False),
        ]
        for label, bg_c, cav_c, b_c, h_c, hard_dot in mug_cases:
            rgb = _render_interior_mug(bg_c, cav_c, b_c, h_c, add_hard_dot=hard_dot)
            ext, _, holes = extract_object_foreground_rgba(lay_m, rgb, backdrop_rgb=bg_c)
            self.assertGreaterEqual(holes, 75, f"{label}: handle cavity failed to carve (holes={holes})")
            self.assertEqual(ext.get_pixel(int(round(mcx + 13.0)), int(round(mcy))), (0, 0, 0, 0), label)
            # Glossy specular highlight, optional hard glint, and mug body stay strictly opaque 255!
            self.assertEqual(ext.get_pixel(int(round(mcx - 10.0)), int(round(mcy - 6.0)))[3], 255, label)
            if hard_dot:
                self.assertEqual(ext.get_pixel(int(round(mcx - 10.0)), int(round(mcy + 8.0)))[3], 255, label)
            self.assertEqual(ext.get_pixel(int(round(mcx - 4.0)), int(round(mcy)))[3], 255, label)
            self.assertEqual(count_invalid_transparent_pixels(ext), 0, label)

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_std, _, holes_std = extract_object_foreground_rgba(lay_m, rgb, backdrop_rgb=bg_c)
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext.pixels, ext_std.pixels, f"{label}: NumPy/stdlib parity mismatch")
                self.assertEqual(holes, holes_std, label)

        # 5) Low-contrast pale-gray ceramic wall patch must NOT be eaten into a hole
        wall_buf = bytearray(bytes((248, 248, 250)) * (mw * mh))
        for y in range(mh):
            for x in range(mw):
                dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                if (-18.0 <= dx <= 16.0) and (abs(dy) <= 18.0):
                    o3 = (y * mw + x) * 3
                    if math.hypot(dx, dy) <= 5.0:
                        wall_buf[o3 : o3 + 3] = bytes((232, 232, 234))
                    else:
                        wall_buf[o3 : o3 + 3] = bytes((216, 216, 220))
        ext_wall, _, holes_wall = extract_object_foreground_rgba(lay_m, bytes(wall_buf))
        self.assertEqual(holes_wall, 0, "Low-contrast ceramic mug wall must not be eaten")
        self.assertEqual(ext_wall.get_pixel(int(round(mcx)), int(round(mcy)))[3], 255)

        # 6) Explicit `allow_interior_holes=False` disables carving even on a mug
        ao_rgb = _render_interior_mug((244, 243, 245), (216, 215, 219))
        ext_no_holes, _, holes_off = extract_object_foreground_rgba(
            lay_m, ao_rgb, allow_interior_holes=False
        )
        self.assertEqual(holes_off, 0)
        self.assertEqual(ext_no_holes.get_pixel(int(round(mcx + 13.0)), int(round(mcy)))[3], 255)

    def test_outer_pale_mist_aura_peeled_while_crisp_bottle_rim_stays_intact(self) -> None:
        # Wave 4 v3 visual fix: pale tinted mist aura (rgb ~= (215, 232, 246)) outside a crisp
        # dark-rimmed bottle contour must be peeled to alpha == 0 while the glass rim stays intact.
        w, h = 160, 160
        img, mask = render_rough_circle_blob(w, h, 80.0, 88.0, 20.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_bottle_mist", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)
        lay = extract_object_layouts(img, (mat,))[0]
        gw, gh = lay.generation_width, lay.generation_height
        gx0, gy0, _, _ = lay.generation_box
        cx, cy = lay.centroid[0] - gx0, lay.centroid[1] - gy0

        bg_rgb = (248, 248, 250)
        rim_rgb = (30, 55, 80)
        mist_rgb = (215, 232, 246)
        buf = bytearray(bytes(bg_rgb) * (gw * gh))
        for y in range(gh):
            for x in range(gw):
                d = math.hypot((x + 0.5) - cx, (y + 0.5) - cy)
                o3 = (y * gw + x) * 3
                if d <= 16.0:
                    buf[o3 : o3 + 3] = bytes(LIGHT_BLUE_RGB)
                elif d <= 18.0:
                    buf[o3 : o3 + 3] = bytes(rim_rgb)
                elif d <= 21.0:
                    buf[o3 : o3 + 3] = bytes(mist_rgb)

        ext, _, holes = extract_object_foreground_rgba(lay, bytes(buf))
        self.assertEqual(holes, 0)
        self.assertEqual(count_invalid_transparent_pixels(ext), 0)

        # Pale mist ring outside the crisp dark-rimmed glass contour is cleanly removed to alpha == 0
        for sx, sy in (
            (int(round(cx + 19.5)), int(round(cy))),
            (int(round(cx - 19.5)), int(round(cy))),
            (int(round(cx)), int(round(cy + 19.5))),
            (int(round(cx)), int(round(cy - 19.5))),
        ):
            self.assertEqual(ext.get_pixel(sx, sy), (0, 0, 0, 0), f"Pale mist survived at ({sx}, {sy})")

        # Crisp dark-rimmed glass contour and bottle interior stay intact
        self.assertGreaterEqual(ext.get_pixel(int(round(cx + 17.0)), int(round(cy)))[3], 240)
        self.assertEqual(ext.get_pixel(int(round(cx)), int(round(cy)))[3], 255)

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_std, _, holes_std = extract_object_foreground_rgba(lay, bytes(buf))
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext.pixels, ext_std.pixels)
            self.assertEqual(holes, holes_std)

    def test_mug_bright_specular_left_rim_not_chipped_on_preview_backdrop(self) -> None:
        # Wave 4 v3 visual fix: bright specular left rim (rgb ~= (235, 244, 250)) on a light-blue
        # mug bounded by the mug silhouette must NOT be chipped by outer flood-fill or hole carving.
        w, h = 160, 160
        img_m, mask_m = render_rough_circle_blob(w, h, 80.0, 88.0, 24.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_mug_spec", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mgx0, mgy0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mgx0, lay_m.centroid[1] - mgy0

        for label, use_grain in (("uniform_bg", False), ("noisy_preview_bg", True)):
            buf_m = bytearray(mw * mh * 3)
            for y in range(mh):
                for x in range(mw):
                    dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                    o3 = (y * mw + x) * 3
                    if -18.0 <= dx <= 10.0 and abs(dy) <= 18.0:
                        if dx <= -14.0 and abs(dy) <= 10.0:
                            buf_m[o3 : o3 + 3] = bytes((235, 244, 250))
                        else:
                            buf_m[o3 : o3 + 3] = bytes(LIGHT_BLUE_RGB)
                    else:
                        g = (((x * 5 + y * 11) % 5) - 2) if use_grain else 0
                        buf_m[o3] = 248 + g
                        buf_m[o3 + 1] = 248 + g
                        buf_m[o3 + 2] = min(255, 250 + g)

            ext_m, _, holes_m = extract_object_foreground_rgba(lay_m, bytes(buf_m))
            self.assertEqual(holes_m, 0, label)
            self.assertEqual(count_invalid_transparent_pixels(ext_m), 0, label)
            # Specular left rim pixels stay opaque and unchipped!
            for dy_chk in (-6.0, 0.0, 6.0):
                self.assertEqual(
                    ext_m.get_pixel(int(round(mcx - 16.0)), int(round(mcy + dy_chk)))[3],
                    255,
                    f"{label}: specular left rim chipped at dy={dy_chk}",
                )
            self.assertEqual(ext_m.get_pixel(int(round(mcx)), int(round(mcy)))[3], 255, label)

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_m_std, _, holes_m_std = extract_object_foreground_rgba(lay_m, bytes(buf_m))
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext_m.pixels, ext_m_std.pixels, label)
                self.assertEqual(holes_m, holes_m_std, label)

    def test_edge_touching_bbox_bounds_and_specular_recovery_zero_index_error(self) -> None:
        # Issue #86 regression: when foreground / seed alpha touch all 4 borders (x=0, x=width-1, y=0, y=height-1),
        # _bbox_from_mask_bytes returns x1=width, y1=height (exclusive). Iteration must NOT index past width * height.
        w, h = 64, 64
        # Full-canvas mask touching x=0, x=w-1, y=0, y=h-1
        mask_touching = bytearray(w * h)
        # Border pixels set to 255
        for x in range(w):
            mask_touching[0 * w + x] = 255
            mask_touching[(h - 1) * w + x] = 255
        for y in range(h):
            mask_touching[y * w + 0] = 255
            mask_touching[y * w + (w - 1)] = 255
        # Add central blob
        for y in range(16, 48):
            for x in range(16, 48):
                mask_touching[y * w + x] = 255

        raw_mask = bytes(mask_touching)
        # Verify bbox returns exclusive coordinates (0, 0, w, h)
        bbox = ls_mod._bbox_from_mask_bytes(raw_mask, w, h)
        self.assertEqual(bbox, (0, 0, w, h))

        # Build RGBA image from mask
        rgba_bytes = bytearray(w * h * 4)
        for i in range(w * h):
            if mask_touching[i]:
                o = i * 4
                rgba_bytes[o] = LIGHT_BLUE_RGB[0]
                rgba_bytes[o + 1] = LIGHT_BLUE_RGB[1]
                rgba_bytes[o + 2] = LIGHT_BLUE_RGB[2]
                rgba_bytes[o + 3] = 255
        img = RgbaImage(w, h, bytes(rgba_bytes))
        mat = make_material_spec("mat_edge", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, raw_mask, w, h)

        layouts = extract_object_layouts(img, (mat,))
        self.assertEqual(len(layouts), 1)
        lay = layouts[0]
        gw, gh = lay.generation_width, lay.generation_height
        self.assertEqual((gw, gh), (w, h))

        # Test extract_object_foreground_rgba with bright specular pixels at canvas corners and edges
        gen_rgb = bytearray(gw * gh * 3)
        for y in range(gh):
            for x in range(gw):
                o3 = (y * gw + x) * 3
                if x in (0, gw - 1) or y in (0, gh - 1):
                    # Bright specular white at extreme borders
                    gen_rgb[o3 : o3 + 3] = b"\xfe\xfe\xfe"
                elif 16 <= x < 48 and 16 <= y < 48:
                    gen_rgb[o3 : o3 + 3] = bytes(LIGHT_BLUE_RGB)
                else:
                    gen_rgb[o3 : o3 + 3] = b"\xf8\xf8\xfa"

        ext, prot, holes = extract_object_foreground_rgba(lay, bytes(gen_rgb))
        self.assertEqual(count_invalid_transparent_pixels(ext), 0)
        self.assertEqual(ext.width, gw)
        self.assertEqual(ext.height, gh)

        # Test direct call to _recover_concave_specular_highlights_01 with x1=w, y1=h
        fg_kept = bytearray(w * h)
        fg_kept[0] = 1
        fg_kept[w - 1] = 1
        fg_kept[(h - 1) * w] = 1
        fg_kept[(h - 1) * w + (w - 1)] = 1
        seed_alpha = bytes([255] * (w * h))
        strict_01 = bytes([0] * (w * h))
        bg_field = bytes([248] * (w * h * 3))

        recovered = ls_mod._recover_concave_specular_highlights_01(
            bytes(fg_kept),
            strict_01,
            bytes(gen_rgb),
            bg_field,
            seed_alpha,
            w,
            h,
        )
        self.assertEqual(len(recovered), w * h)

        # Verify NumPy <-> stdlib parity
        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_std, prot_std, holes_std = extract_object_foreground_rgba(lay, bytes(gen_rgb))
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext.pixels, ext_std.pixels)
            self.assertEqual((prot, holes), (prot_std, holes_std))

    def test_wide_pale_outer_aura_14px_peeled_while_glass_rim_and_cork_stay_intact(self) -> None:
        # Reproduces Wave 4 A100 `out_finish_seed42_bottle.png` ~12-16 px pale outer aura
        # (`lum=189..231`, `chroma=31..51`) outside a crisp dark-rimmed glass bottle + brown cork.
        w, h = 160, 160
        img, mask = render_rough_circle_blob(w, h, 80.0, 90.0, 18.0, LIGHT_BLUE_RGB)
        mat = make_material_spec("mat_wide_aura", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask, w, h)
        lay = extract_object_layouts(img, (mat,))[0]
        gw, gh = lay.generation_width, lay.generation_height
        gx0, gy0, _, _ = lay.generation_box
        cx, cy = lay.centroid[0] - gx0, lay.centroid[1] - gy0

        bg_rgb = (248, 248, 250)
        rim_rgb = (118, 166, 197)
        cork_rgb = (101, 81, 71)
        glass_rgb = (150, 215, 253)
        buf = bytearray(bytes(bg_rgb) * (gw * gh))
        for y in range(gh):
            for x in range(gw):
                dx, dy = (x + 0.5) - cx, (y + 0.5) - cy
                d = math.hypot(dx, dy)
                o3 = (y * gw + x) * 3
                if abs(dx) <= 4.5 and -26.0 <= dy <= -19.0:
                    buf[o3 : o3 + 3] = bytes(cork_rgb)
                elif d <= 15.0:
                    buf[o3 : o3 + 3] = bytes(glass_rgb)
                elif d <= 17.5:
                    buf[o3 : o3 + 3] = bytes(rim_rgb)
                elif d <= 32.5:
                    # 15-px wide pale outer aura matching Wave 4 `finish` profile
                    t = (d - 17.5) / 15.0
                    buf[o3] = int(round(205 - 35 * t))
                    buf[o3 + 1] = int(round(223 - 26 * t))
                    buf[o3 + 2] = int(round(244 - 24 * t))

        ext, _, holes = extract_object_foreground_rgba(lay, bytes(buf), backdrop_rgb=bg_rgb)
        self.assertEqual(holes, 0)
        self.assertEqual(count_invalid_transparent_pixels(ext), 0)

        # Wide 15-px aura is completely peeled at inner, mid, and outer rings
        for r_aura in (19.5, 25.0, 30.5):
            for sx, sy in (
                (int(round(cx + r_aura)), int(round(cy))),
                (int(round(cx - r_aura)), int(round(cy))),
                (int(round(cx)), int(round(cy + r_aura))),
            ):
                self.assertEqual(ext.get_pixel(sx, sy), (0, 0, 0, 0), f"Aura survived at r={r_aura}")

        # Bottle rim, cork, and glass interior remain intact
        self.assertGreaterEqual(ext.get_pixel(int(round(cx + 15.8)), int(round(cy)))[3], 240)
        self.assertEqual(ext.get_pixel(int(round(cx)), int(round(cy - 22.0)))[3], 255)
        self.assertEqual(ext.get_pixel(int(round(cx)), int(round(cy)))[3], 255)

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_std, _, holes_std = extract_object_foreground_rgba(lay, bytes(buf), backdrop_rgb=bg_rgb)
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext.pixels, ext_std.pixels)
            self.assertEqual(holes, holes_std)

    def test_mug_handle_deep_ao_pocket_and_move_pink_specular_zero_false_holes(self) -> None:
        # 1) Wave 4 `seed=202 finish` mug handle pocket: deep AO shadow (-68 lum vs backdrop) +
        #    1-px bright noise glint inside cavity, entirely inside `seed_alpha > 0` (`outside_seed == 0`).
        w, h = 160, 160
        img_m, mask_m = render_rough_circle_blob(w, h, 80.0, 88.0, 28.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_mug_202", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mgx0, mgy0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mgx0, lay_m.centroid[1] - mgy0

        bg_rgb = (248, 248, 250)
        cavity_rgb = (192, 195, 200)  # lum=194 vs lum_bg=248 -> lum_diff=-54 (deep AO shadow)
        handle_rgb = (118, 178, 218)
        buf_m = bytearray(bytes(bg_rgb) * (mw * mh))
        for y in range(mh):
            for x in range(mw):
                dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                o3 = (y * mw + x) * 3
                in_body = (-20.0 <= dx <= 8.0) and (abs(dy) <= 18.0)
                h_d = math.hypot(dx - 13.0, dy)
                in_handle = (dx >= 7.0) and (6.0 <= h_d <= 12.0)
                in_cavity = (dx > 8.0) and (h_d < 6.0)
                if in_body:
                    if math.hypot(dx + 10.0, dy + 6.0) <= 3.0:
                        buf_m[o3 : o3 + 3] = bytes((253, 254, 255))
                    else:
                        buf_m[o3 : o3 + 3] = bytes(LIGHT_BLUE_RGB)
                elif in_handle:
                    buf_m[o3 : o3 + 3] = bytes(handle_rgb)
                elif in_cavity:
                    if abs(dx - 13.0) < 0.6 and abs(dy) < 0.6:
                        buf_m[o3 : o3 + 3] = bytes((254, 254, 255))  # 1-px bright outlier
                    else:
                        buf_m[o3 : o3 + 3] = bytes(cavity_rgb)

        ext_m, _, holes_m = extract_object_foreground_rgba(lay_m, bytes(buf_m), backdrop_rgb=bg_rgb)
        self.assertGreaterEqual(holes_m, 70, f"Deep AO seed=202 mug handle pocket failed to carve (holes={holes_m})")
        self.assertEqual(ext_m.get_pixel(int(round(mcx + 13.0)), int(round(mcy + 2.0))), (0, 0, 0, 0))
        self.assertEqual(ext_m.get_pixel(int(round(mcx - 10.0)), int(round(mcy - 6.0)))[3], 255)
        self.assertEqual(ext_m.get_pixel(int(round(mcx - 4.0)), int(round(mcy)))[3], 255)
        self.assertEqual(count_invalid_transparent_pixels(ext_m), 0)

        # 2) `MOVE PINK` bottle with bright specular highlight + wide pale pink aura -> zero false holes!
        img_p, mask_p = render_rough_circle_blob(w, h, 112.0, 64.0, 18.0, PINK_RGB)
        mat_p = make_material_spec("mat_move_pink", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_p, w, h)
        lay_p = extract_object_layouts(img_p, (mat_p,))[0]
        pw, ph = lay_p.generation_width, lay_p.generation_height
        pgx0, pgy0, _, _ = lay_p.generation_box
        pcx, pcy = lay_p.centroid[0] - pgx0, lay_p.centroid[1] - pgy0

        buf_p = bytearray(bytes(bg_rgb) * (pw * ph))
        for y in range(ph):
            for x in range(pw):
                dx, dy = (x + 0.5) - pcx, (y + 0.5) - pcy
                d = math.hypot(dx, dy)
                o3 = (y * pw + x) * 3
                if d <= 15.0:
                    if math.hypot(dx + 4.0, dy + 4.0) <= 4.0:
                        buf_p[o3 : o3 + 3] = bytes((253, 248, 252))  # bright specular highlight
                    else:
                        buf_p[o3 : o3 + 3] = bytes(PINK_RGB)
                elif d <= 17.0:
                    buf_p[o3 : o3 + 3] = bytes((120, 35, 90))  # crisp dark pink glass rim
                elif d <= 30.0:
                    buf_p[o3 : o3 + 3] = bytes((240, 206, 228))  # 13-px pale pink aura

        ext_p, _, holes_p = extract_object_foreground_rgba(lay_p, bytes(buf_p), backdrop_rgb=bg_rgb)
        self.assertEqual(holes_p, 0, "MOVE PINK bottle must NEVER get false interior holes")
        self.assertEqual(ext_p.get_pixel(int(round(pcx - 4.0)), int(round(pcy - 4.0)))[3], 255)
        self.assertEqual(ext_p.get_pixel(int(round(pcx + 24.0)), int(round(pcy))), (0, 0, 0, 0))
        self.assertEqual(count_invalid_transparent_pixels(ext_p), 0)

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_m_std, _, holes_m_std = extract_object_foreground_rgba(lay_m, bytes(buf_m), backdrop_rgb=bg_rgb)
                ext_p_std, _, holes_p_std = extract_object_foreground_rgba(lay_p, bytes(buf_p), backdrop_rgb=bg_rgb)
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_m.pixels, ext_m_std.pixels)
            self.assertEqual(holes_m, holes_m_std)
            self.assertEqual(ext_p.pixels, ext_p_std.pixels)
            self.assertEqual(holes_p, holes_p_std)

    def test_saturated_cyan_and_pink_outer_aura_stripped_while_stoppers_and_rims_stay_intact(self) -> None:
        # Wave 6 regression (Issue #86): saturated blue/cyan and pink/magenta outer glow halos
        # plus trapped inner white backlight rings outside crisp bottle silhouettes MUST peel to
        # alpha == 0 while strictly protecting wooden corks (including bright tan highlights),
        # thin decorative rims, and same-hue protruding glass stoppers.
        w, h = 160, 160
        bg_rgb = (248, 248, 250)

        # 1) Wave 5 blue bottle: saturated cyan outer aura (C=80..96) + trapped near-white
        #    inner backlight (d <= 30) + crisp dark glass rim + warm wooden cork with bright highlight
        img_b, mask_b = render_rough_circle_blob(w, h, 80.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        mat_b = make_material_spec("mat_sat_cyan", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_b, w, h)
        lay_b = extract_object_layouts(img_b, (mat_b,))[0]
        bw, bh = lay_b.generation_width, lay_b.generation_height
        bgx0, bgy0, _, _ = lay_b.generation_box
        bcx, bcy = lay_b.centroid[0] - bgx0, lay_b.centroid[1] - bgy0

        buf_b = bytearray(bytes(bg_rgb) * (bw * bh))
        for y in range(bh):
            for x in range(bw):
                dx, dy = (x + 0.5) - bcx, (y + 0.5) - bcy
                d = math.hypot(dx, dy)
                o3 = (y * bw + x) * 3
                if abs(dx) <= 5.5 and -34.0 <= dy <= -24.0:
                    # Wooden cork stopper with bright tan top highlight (R > B, opposite blue hue)
                    buf_b[o3 : o3 + 3] = bytes((251, 239, 201) if dy <= -31.0 else (126, 86, 62))
                elif abs(dx) <= 6.5 and -24.0 < dy <= -22.0:
                    # Thin 2-px decorative collar rim around bottle lip
                    buf_b[o3 : o3 + 3] = bytes((188, 162, 112))
                elif abs(dx) <= 4.5 and -22.0 < dy <= -16.0:
                    buf_b[o3 : o3 + 3] = bytes((26, 58, 92) if abs(dx) >= 3.2 else (105, 218, 254))
                elif d <= 16.0:
                    buf_b[o3 : o3 + 3] = bytes((104, 219, 255))  # saturated blue bottle interior (C=151)
                elif d <= 18.0:
                    buf_b[o3 : o3 + 3] = bytes((20, 56, 92))  # crisp dark glass silhouette wall
                elif d <= 34.0 and dy > -32.0:
                    # Inner trapped white backlight (d=18..23) -> outer saturated cyan aura (d=23..34, C=85..95)
                    t = (d - 18.0) / 16.0
                    buf_b[o3] = int(round(248 - 94 * t))
                    buf_b[o3 + 1] = int(round(253 - 22 * t))
                    buf_b[o3 + 2] = int(round(255 - 8 * t))

        ext_b, prot_b, holes_b = extract_object_foreground_rgba(lay_b, bytes(buf_b), backdrop_rgb=bg_rgb)
        self.assertEqual(holes_b, 0)
        self.assertGreater(prot_b, 40)
        self.assertEqual(count_invalid_transparent_pixels(ext_b), 0)
        # Outer saturated cyan aura AND trapped inner white backlight are cleanly stripped
        for sx, sy in (
            (int(round(bcx + 29.0)), int(round(bcy))),
            (int(round(bcx - 29.0)), int(round(bcy))),
            (int(round(bcx + 20.0)), int(round(bcy))),
            (int(round(bcx - 16.0)), int(round(bcy - 20.0))),
            (int(round(bcx + 16.0)), int(round(bcy - 20.0))),
        ):
            self.assertEqual(ext_b.get_pixel(sx, sy), (0, 0, 0, 0), f"Cyan aura/backlight survived at ({sx},{sy})")
        # Wooden cork (including bright top highlight), thin decorative collar, dark glass rim, and interior stay intact
        self.assertEqual(ext_b.get_pixel(int(round(bcx)), int(round(bcy - 32.0)))[3], 255)
        self.assertEqual(ext_b.get_pixel(int(round(bcx)), int(round(bcy - 28.0)))[3], 255)
        self.assertEqual(ext_b.get_pixel(int(round(bcx)), int(round(bcy - 23.0)))[3], 255)
        self.assertGreaterEqual(ext_b.get_pixel(int(round(bcx + 5.0)), int(round(bcy - 23.0)))[3], 150)
        self.assertGreaterEqual(ext_b.get_pixel(int(round(bcx + 17.0)), int(round(bcy)))[3], 240)
        self.assertEqual(ext_b.get_pixel(int(round(bcx)), int(round(bcy)))[3], 255)

        # 2) Wave 5 `MOVE PINK` bottle: saturated pink/magenta outer aura (C=76..118, L=148..200)
        #    plus a detached outer halo crumb that MUST be pruned after aura peeling
        img_p, mask_p = render_rough_circle_blob(w, h, 108.0, 66.0, 18.0, PINK_RGB)
        mat_p = make_material_spec("mat_sat_pink", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_p, w, h)
        lay_p = extract_object_layouts(img_p, (mat_p,))[0]
        pw, ph = lay_p.generation_width, lay_p.generation_height
        pgx0, pgy0, _, _ = lay_p.generation_box
        pcx, pcy = lay_p.centroid[0] - pgx0, lay_p.centroid[1] - pgy0

        buf_p = bytearray(bytes(bg_rgb) * (pw * ph))
        for y in range(ph):
            for x in range(pw):
                dx, dy = (x + 0.5) - pcx, (y + 0.5) - pcy
                d = math.hypot(dx, dy)
                o3 = (y * pw + x) * 3
                if abs(dx) <= 4.5 and -29.0 <= dy <= -21.0:
                    buf_p[o3 : o3 + 3] = bytes((132, 84, 58))  # wooden cork
                elif abs(dx) <= 4.0 and -21.0 < dy <= -15.0:
                    buf_p[o3 : o3 + 3] = bytes((76, 18, 58) if abs(dx) >= 2.8 else (235, 60, 206))
                elif d <= 14.5:
                    buf_p[o3 : o3 + 3] = bytes((235, 58, 206))  # saturated pink bottle body (C=177)
                elif d <= 16.5:
                    buf_p[o3 : o3 + 3] = bytes((72, 16, 54))  # crisp dark magenta rim
                elif d <= 30.5 and dy > -26.0:
                    t = (d - 16.5) / 14.0
                    buf_p[o3] = int(round(247 - 26 * t))
                    buf_p[o3 + 1] = int(round(172 - 68 * t))
                    buf_p[o3 + 2] = int(round(234 - 52 * t))
                elif 30.5 < d <= 31.6 and abs(dy) <= 4.0 and dx > 0.0:
                    # Detached saturated outer halo speck that becomes orphaned once inner aura peels
                    buf_p[o3 : o3 + 3] = bytes((228, 70, 198))

        ext_p, _, holes_p = extract_object_foreground_rgba(lay_p, bytes(buf_p), backdrop_rgb=bg_rgb)
        self.assertEqual(holes_p, 0)
        self.assertEqual(count_invalid_transparent_pixels(ext_p), 0)
        for sx, sy in (
            (int(round(pcx + 24.0)), int(round(pcy))),
            (int(round(pcx - 24.0)), int(round(pcy))),
            (int(round(pcx + 31.0)), int(round(pcy))),
            (int(round(pcx + 14.0)), int(round(pcy - 18.0))),
        ):
            self.assertEqual(ext_p.get_pixel(sx, sy), (0, 0, 0, 0), f"Pink aura/crumb survived at ({sx},{sy})")
        self.assertEqual(ext_p.get_pixel(int(round(pcx)), int(round(pcy - 25.0)))[3], 255)
        self.assertEqual(ext_p.get_pixel(int(round(pcx)), int(round(pcy)))[3], 255)

        # 3) Same-hue protruding pale glass stopper (10x10) on top of dark bottle neck MUST stay intact
        #    even while a wide clinging saturated cyan aura around the bottle body is peeled!
        buf_s = bytearray(bytes(bg_rgb) * (bw * bh))
        for y in range(bh):
            for x in range(bw):
                dx, dy = (x + 0.5) - bcx, (y + 0.5) - bcy
                d = math.hypot(dx, dy)
                o3 = (y * bw + x) * 3
                if abs(dx) <= 5.0 and -36.0 <= dy <= -26.0:
                    buf_s[o3 : o3 + 3] = bytes((180, 224, 246))  # same-hue pale blue glass stopper!
                elif abs(dx) <= 5.0 and -26.0 < dy <= -18.0:
                    buf_s[o3 : o3 + 3] = bytes((25, 65, 105))  # crisp dark neck
                elif d <= 16.0:
                    buf_s[o3 : o3 + 3] = bytes((95, 212, 252))
                elif d <= 18.0:
                    buf_s[o3 : o3 + 3] = bytes((22, 58, 96))
                elif d <= 34.0 and dy > -22.0:
                    t = (d - 18.0) / 16.0
                    buf_s[o3] = int(round(245 - 88 * t))
                    buf_s[o3 + 1] = int(round(252 - 20 * t))
                    buf_s[o3 + 2] = int(round(255 - 5 * t))

        ext_s, _, holes_s = extract_object_foreground_rgba(lay_b, bytes(buf_s), backdrop_rgb=bg_rgb)
        self.assertEqual(holes_s, 0)
        self.assertEqual(ext_s.get_pixel(int(round(bcx)), int(round(bcy - 31.0)))[3], 255)
        self.assertEqual(ext_s.get_pixel(int(round(bcx + 26.0)), int(round(bcy))), (0, 0, 0, 0))
        self.assertEqual(ext_s.get_pixel(int(round(bcx + 19.5)), int(round(bcy))), (0, 0, 0, 0))

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_b_std, prot_b_std, holes_b_std = extract_object_foreground_rgba(lay_b, bytes(buf_b), backdrop_rgb=bg_rgb)
                ext_p_std, _, holes_p_std = extract_object_foreground_rgba(lay_p, bytes(buf_p), backdrop_rgb=bg_rgb)
                ext_s_std, _, holes_s_std = extract_object_foreground_rgba(lay_b, bytes(buf_s), backdrop_rgb=bg_rgb)
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_b.pixels, ext_b_std.pixels)
            self.assertEqual((prot_b, holes_b), (prot_b_std, holes_b_std))
            self.assertEqual(ext_p.pixels, ext_p_std.pixels)
            self.assertEqual(holes_p, holes_p_std)
            self.assertEqual(ext_s.pixels, ext_s_std.pixels)
            self.assertEqual(holes_s, holes_s_std)

    def test_outline_free_crystal_facets_and_painted_layout_core_zero_nibble(self) -> None:
        # Wave 6 regression (Issue #86): outline-free hexagonal crystal facets (including protruding
        # top apex & lower shaded base extending outside `seed_alpha`) and smooth outline-free pastel
        # objects MUST suffer ZERO nibble from chroma-aware outer aura peeling.
        w, h = 160, 160
        bg_rgb = (248, 248, 250)

        # 1) Outline-free sky-blue hexagonal prism crystal matching Wave 5 `out_finish_seed42_crystal.png`
        img_c, mask_c = render_rough_circle_blob(w, h, 80.0, 92.0, 20.0, LIGHT_BLUE_RGB)
        mat_c = make_material_spec("mat_crys_prot", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_c, w, h)
        lay_c = extract_object_layouts(img_c, (mat_c,))[0]
        cw, ch = lay_c.generation_width, lay_c.generation_height
        cgx0, cgy0, _, _ = lay_c.generation_box
        ccx, ccy = lay_c.centroid[0] - cgx0, lay_c.centroid[1] - cgy0

        buf_c = bytearray(bytes(bg_rgb) * (cw * ch))
        for y in range(ch):
            for x in range(cw):
                dx, dy = (x + 0.5) - ccx, (y + 0.5) - ccy
                o3 = (y * cw + x) * 3
                in_shaft = abs(dx) <= 13.0 and -18.0 <= dy <= 28.0
                in_apex = (-34.0 <= dy < -18.0) and abs(dx) <= (13.0 * (dy + 34.0) / 16.0)
                if in_shaft or in_apex:
                    # Smooth vertical luminance/chroma gradient with NO dark outline!
                    t_y = max(0.0, min(1.0, (dy + 34.0) / 62.0))
                    # Left/right crystal facet bevel shading
                    facet = 10 if dx > 4.0 else (-6 if dx < -4.0 else 0)
                    rv = max(0, min(255, int(round(92 + 64 * t_y + facet))))
                    gv = max(0, min(255, int(round(176 + 44 * t_y + facet // 2))))
                    bv = 254
                    buf_c[o3 : o3 + 3] = bytes((rv, gv, bv))

        ext_c, prot_c, holes_c = extract_object_foreground_rgba(lay_c, bytes(buf_c), backdrop_rgb=bg_rgb)
        self.assertEqual(holes_c, 0)
        self.assertGreater(prot_c, 150)
        self.assertEqual(count_invalid_transparent_pixels(ext_c), 0)
        # Protruding crystal apex, left/right flat facets, core, and protruding lower base ALL stay opaque!
        for sx, sy in (
            (int(round(ccx)), int(round(ccy - 28.0))),  # protruding apex
            (int(round(ccx - 10.0)), int(round(ccy - 6.0))),  # left facet
            (int(round(ccx + 10.0)), int(round(ccy - 6.0))),  # right facet
            (int(round(ccx)), int(round(ccy))),  # center
            (int(round(ccx)), int(round(ccy + 24.0))),  # protruding lower base (C ~= 98)
            (int(round(ccx + 10.0)), int(round(ccy + 24.0))),
        ):
            self.assertEqual(ext_c.get_pixel(sx, sy)[3], 255, f"Crystal pixel nibbled at ({sx},{sy})")

        # 2) Outline-free smooth pastel sphere right over painted layout core (`seed_alpha > 0`)
        pastel_rgb = (156, 212, 246)
        img_s, mask_s = render_rough_circle_blob(w, h, 80.0, 88.0, 22.0, pastel_rgb)
        mat_s = make_material_spec("mat_pastel", "ガラス玉", "pastel glass sphere", "#9CD4F6", mask_s, w, h)
        lay_s = extract_object_layouts(img_s, (mat_s,))[0]
        sw, sh = lay_s.generation_width, lay_s.generation_height
        sgx0, sgy0, _, _ = lay_s.generation_box
        scx, scy = lay_s.centroid[0] - sgx0, lay_s.centroid[1] - sgy0

        buf_s = bytearray(bytes(bg_rgb) * (sw * sh))
        for y in range(sh):
            for x in range(sw):
                dx, dy = (x + 0.5) - scx, (y + 0.5) - scy
                d = math.hypot(dx, dy)
                if d <= 22.0:
                    t = d / 22.0
                    o3 = (y * sw + x) * 3
                    buf_s[o3] = int(round(135 + 48 * t))
                    buf_s[o3 + 1] = int(round(205 + 24 * t))
                    buf_s[o3 + 2] = 248

        ext_s, _, holes_s = extract_object_foreground_rgba(lay_s, bytes(buf_s), backdrop_rgb=bg_rgb)
        self.assertEqual(holes_s, 0)
        for rad in (0.0, 12.0, 19.0):
            self.assertEqual(ext_s.get_pixel(int(round(scx + rad)), int(round(scy)))[3], 255)
            self.assertEqual(ext_s.get_pixel(int(round(scx - rad)), int(round(scy)))[3], 255)

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_c_std, prot_c_std, holes_c_std = extract_object_foreground_rgba(lay_c, bytes(buf_c), backdrop_rgb=bg_rgb)
                ext_s_std, _, holes_s_std = extract_object_foreground_rgba(lay_s, bytes(buf_s), backdrop_rgb=bg_rgb)
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_c.pixels, ext_c_std.pixels)
            self.assertEqual((prot_c, holes_c), (prot_c_std, holes_c_std))
            self.assertEqual(ext_s.pixels, ext_s_std.pixels)
            self.assertEqual(holes_s, holes_s_std)

    def test_hard_tinted_deep_ao_and_low_contrast_mug_handles_carve_with_zero_false_holes(self) -> None:
        # Wave 6 regression (Issue #86): strengthens mug handle cavity extraction across real Wave 5
        # failure modes (`preview seed=42` blue-tinted bounce light, `preview/finish seed=202` deep AO
        # / tinted pockets inside `seed_alpha > 0`, lower-contrast pockets, and dark-slate AO pockets)
        # while NEVER carving false holes into solid shaded mug bodies, wood knots, metal, or crystals.
        w, h = 160, 160
        bg_light = (248, 248, 250)
        bg_dark = (38, 44, 56)

        img_m, mask_m = render_rough_circle_blob(w, h, 80.0, 88.0, 28.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_mug_w6", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mx0, my0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mx0, lay_m.centroid[1] - my0

        positive_handle_cases = [
            ("preview42_blue_bounce_protruding", bg_light, 26.0, (148, 186, 212), (76, 150, 180), (50, 118, 156)),
            ("seed202_blue_bounce_inside_seed", bg_light, 14.0, (168, 198, 220), (76, 150, 180), (50, 118, 156)),
            ("seed202_deep_neutral_ao_inside_seed", bg_light, 14.0, (158, 162, 168), (85, 165, 205), (55, 115, 155)),
            ("lower_contrast_pale_handle", bg_light, 26.0, (186, 210, 226), (112, 182, 218), (92, 156, 195)),
            ("dark_slate_ao_lifted_pocket", bg_dark, 14.0, (68, 76, 92), (242, 240, 236), (222, 218, 214)),
        ]
        for label, cur_bg, h_cx, cav_rgb, body_rgb, handle_rgb in positive_handle_cases:
            buf_m = bytearray(bytes(cur_bg) * (mw * mh))
            for y in range(mh):
                for x in range(mw):
                    dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                    o3 = (y * mw + x) * 3
                    in_body = (-20.0 <= dx <= (h_cx - 6.0)) and (abs(dy) <= 18.0)
                    hd = math.hypot(dx - h_cx, dy)
                    in_handle = (dx >= h_cx - 7.0) and (6.0 <= hd <= 12.0)
                    in_cav = (dx > h_cx - 6.0) and (hd < 6.0)
                    if in_body:
                        buf_m[o3 : o3 + 3] = bytes(body_rgb)
                    elif in_handle:
                        buf_m[o3 : o3 + 3] = bytes(handle_rgb)
                    elif in_cav:
                        buf_m[o3 : o3 + 3] = bytes(cav_rgb)

            ext_m, _, holes_m = extract_object_foreground_rgba(lay_m, bytes(buf_m), backdrop_rgb=cur_bg)
            self.assertGreaterEqual(holes_m, 80, f"{label}: handle pocket failed to carve (holes={holes_m})")
            self.assertEqual(ext_m.get_pixel(int(round(mcx + h_cx)), int(round(mcy))), (0, 0, 0, 0), label)
            self.assertEqual(ext_m.get_pixel(int(round(mcx - 4.0)), int(round(mcy)))[3], 255, label)
            self.assertEqual(ext_m.get_pixel(int(round(mcx + h_cx + 9.0)), int(round(mcy)))[3], 255, label)
            self.assertEqual(count_invalid_transparent_pixels(ext_m), 0, label)

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_std, _, holes_std = extract_object_foreground_rgba(lay_m, bytes(buf_m), backdrop_rgb=cur_bg)
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext_m.pixels, ext_std.pixels, label)
                self.assertEqual(holes_m, holes_std, label)

        # Negative false-hole guards (MUST stay strictly 0 carved holes even with allow_interior_holes=True!)
        # 1) Curved-shading solid blue ceramic mug body (reproduces Wave 5 `finish seed=42` left bright wall)
        buf_shade = bytearray(bytes(bg_light) * (mw * mh))
        for y in range(mh):
            for x in range(mw):
                dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                if -18.0 <= dx <= 16.0 and abs(dy) <= 18.0:
                    t = (dx + 18.0) / 34.0
                    o3 = (y * mw + x) * 3
                    buf_shade[o3] = int(round(186 - 68 * t))
                    buf_shade[o3 + 1] = int(round(220 - 54 * t))
                    buf_shade[o3 + 2] = int(round(252 - 44 * t))
        ext_shade, _, holes_shade = extract_object_foreground_rgba(
            lay_m, bytes(buf_shade), backdrop_rgb=bg_light, allow_interior_holes=True
        )
        self.assertEqual(holes_shade, 0, "Curved-shading solid mug body must NEVER carve false holes")
        self.assertEqual(ext_shade.get_pixel(int(round(mcx - 14.0)), int(round(mcy)))[3], 255)

        # 2) Solid wood with smooth pale beige wood knot
        wood_rgb = (145, 95, 55)
        img_w, mask_w = render_rough_circle_blob(w, h, 80.0, 88.0, 26.0, wood_rgb)
        mat_w = make_material_spec("mat_wood_w6", "木製カップ", "wooden mug", "#915F37", mask_w, w, h)
        lay_w = extract_object_layouts(img_w, (mat_w,))[0]
        ww, wh = lay_w.generation_width, lay_w.generation_height
        wx0, wy0, _, _ = lay_w.generation_box
        wcx, wcy = lay_w.centroid[0] - wx0, lay_w.centroid[1] - wy0
        buf_w = bytearray(bytes(bg_light) * (ww * wh))
        for y in range(wh):
            for x in range(ww):
                dx, dy = (x + 0.5) - wcx, (y + 0.5) - wcy
                if abs(dx) <= 22.0 and abs(dy) <= 22.0:
                    o3 = (y * ww + x) * 3
                    if math.hypot(dx - 2.0, dy) <= 5.5:
                        buf_w[o3 : o3 + 3] = bytes((205, 175, 138))
                    else:
                        buf_w[o3 : o3 + 3] = bytes(wood_rgb)
        ext_w, _, holes_w = extract_object_foreground_rgba(
            lay_w, bytes(buf_w), backdrop_rgb=bg_light, allow_interior_holes=True
        )
        self.assertEqual(holes_w, 0, "Wood knot must NEVER carve into a false hole")
        self.assertEqual(ext_w.get_pixel(int(round(wcx + 2.0)), int(round(wcy)))[3], 255)

        # 3) Brushed metal cup with glossy vertical specular band
        metal_rgb = (118, 124, 134)
        img_mt, mask_mt = render_rough_circle_blob(w, h, 80.0, 88.0, 24.0, metal_rgb)
        mat_mt = make_material_spec("mat_metal_w6", "金属カップ", "brushed metal cup", "#767C86", mask_mt, w, h)
        lay_mt = extract_object_layouts(img_mt, (mat_mt,))[0]
        mtw, mth = lay_mt.generation_width, lay_mt.generation_height
        mtx0, mty0, _, _ = lay_mt.generation_box
        mtcx, mtcy = lay_mt.centroid[0] - mtx0, lay_mt.centroid[1] - mty0
        buf_mt = bytearray(bytes(bg_light) * (mtw * mth))
        for y in range(mth):
            for x in range(mtw):
                dx, dy = (x + 0.5) - mtcx, (y + 0.5) - mtcy
                if abs(dx) <= 20.0 and abs(dy) <= 20.0:
                    spec = max(0.0, 1.0 - abs(dx + 5.0) / 7.0)
                    v = max(0, min(255, int(round(115 + 120 * (spec ** 2) + ((y * 7) % 11) - 5))))
                    o3 = (y * mtw + x) * 3
                    buf_mt[o3 : o3 + 3] = bytes((v, min(255, v + 2), min(255, v + 6)))
        ext_mt, _, holes_mt = extract_object_foreground_rgba(
            lay_mt, bytes(buf_mt), backdrop_rgb=bg_light, allow_interior_holes=True
        )
        self.assertEqual(holes_mt, 0, "Brushed metal specular reflection must NEVER carve into a false hole")

        # 4) Faceted crystal with bright center facet (both default gate and explicit allow_interior_holes=True)
        img_cr, mask_cr = render_rough_circle_blob(w, h, 80.0, 88.0, 24.0, LIGHT_BLUE_RGB)
        mat_cr = make_material_spec("mat_crys_w6", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_cr, w, h)
        lay_cr = extract_object_layouts(img_cr, (mat_cr,))[0]
        crw, crh = lay_cr.generation_width, lay_cr.generation_height
        crx0, cry0, _, _ = lay_cr.generation_box
        crcx, crcy = lay_cr.centroid[0] - crx0, lay_cr.centroid[1] - cry0
        buf_cr = bytearray(bytes(bg_light) * (crw * crh))
        for y in range(crh):
            for x in range(crw):
                dx, dy = (x + 0.5) - crcx, (y + 0.5) - crcy
                if abs(dx) <= 18.0 and abs(dy) <= 22.0:
                    o3 = (y * crw + x) * 3
                    if abs(dx) <= 5.0 and abs(dy) <= 6.0:
                        buf_cr[o3 : o3 + 3] = bytes((145, 224, 255))  # bright saturated crystal facet (C=110)
                    else:
                        buf_cr[o3 : o3 + 3] = bytes((80, 178, 248))
        for opt in (None, True):
            ext_cr, _, holes_cr = extract_object_foreground_rgba(
                lay_cr, bytes(buf_cr), backdrop_rgb=bg_light, allow_interior_holes=opt
            )
            self.assertEqual(holes_cr, 0, f"Crystal center facet must NEVER carve (allow_interior_holes={opt})")
            self.assertEqual(ext_cr.get_pixel(int(round(crcx)), int(round(crcy)))[3], 255)

    def test_wave6_aura_peeling_and_tinted_handle_numpy_stdlib_zero_lsb_parity_odd_dims(self) -> None:
        # Verifies odd-dimension crops with Coons-patch shaded studio backdrops exercise both
        # chroma-aura peeling and Tier-3 tinted handle carving with strict 0-LSB NumPy/stdlib parity.
        w, h = 97, 89
        img_b, mask_b = render_rough_circle_blob(w, h, 48.0, 50.0, 13.0, PINK_RGB)
        mat_b = make_material_spec("mat_odd_pink", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_b, w, h)
        lay_b = extract_object_layouts(img_b, (mat_b,))[0]
        gw, gh = lay_b.generation_width, lay_b.generation_height
        gx0, gy0, _, _ = lay_b.generation_box
        cx, cy = lay_b.centroid[0] - gx0, lay_b.centroid[1] - gy0

        buf_b = bytearray(gw * gh * 3)
        for y in range(gh):
            for x in range(gw):
                dx, dy = (x + 0.5) - cx, (y + 0.5) - cy
                d = math.hypot(dx, dy)
                o3 = (y * gw + x) * 3
                br = 247 - (y * 5) // max(1, gh)
                bg_c = 246 - (x * 4) // max(1, gw)
                bb = 250 - (y * 3) // max(1, gh)
                if abs(dx) <= 4.0 and -21.0 <= dy <= -14.0:
                    buf_b[o3 : o3 + 3] = bytes((248, 230, 190) if dy <= -18.0 else (112, 74, 52))
                elif abs(dx) <= 3.5 and -14.0 < dy <= -11.5:
                    buf_b[o3 : o3 + 3] = bytes((72, 18, 56))
                elif d <= 10.0:
                    buf_b[o3 : o3 + 3] = bytes((236, 62, 206))
                elif d <= 12.0:
                    buf_b[o3 : o3 + 3] = bytes((72, 18, 56))
                elif d <= 22.0 and dy > -19.0:
                    t = (d - 12.0) / 10.0
                    buf_b[o3] = int(round(248 - 26 * t))
                    buf_b[o3 + 1] = int(round(176 - 68 * t))
                    buf_b[o3 + 2] = int(round(236 - 48 * t))
                else:
                    buf_b[o3 : o3 + 3] = bytes((br, bg_c, bb))

        ext_b, prot_b, holes_b = extract_object_foreground_rgba(lay_b, bytes(buf_b))
        self.assertEqual(holes_b, 0)
        self.assertEqual(count_invalid_transparent_pixels(ext_b), 0)
        self.assertEqual(ext_b.get_pixel(int(round(cx + 18.0)), int(round(cy))), (0, 0, 0, 0))
        self.assertEqual(ext_b.get_pixel(int(round(cx)), int(round(cy - 19.0)))[3], 255)

        img_m, mask_m = render_rough_circle_blob(w, h, 42.0, 46.0, 15.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_odd_mug", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mx0, my0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mx0, lay_m.centroid[1] - my0
        buf_m = bytearray(mw * mh * 3)
        for y in range(mh):
            for x in range(mw):
                dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                o3 = (y * mw + x) * 3
                br = 248 - (y * 4) // max(1, mh)
                bg_c = 247 - (x * 4) // max(1, mw)
                bb = 250
                in_body = (-13.0 <= dx <= 6.0) and (abs(dy) <= 13.0)
                hd = math.hypot(dx - 12.0, dy)
                in_handle = (dx >= 5.0) and (5.0 <= hd <= 10.0)
                in_cav = (dx > 6.0) and (hd < 5.0)
                if in_body:
                    buf_m[o3 : o3 + 3] = bytes((78, 152, 184))
                elif in_handle:
                    buf_m[o3 : o3 + 3] = bytes((48, 114, 152))
                elif in_cav:
                    buf_m[o3 : o3 + 3] = bytes((154, 188, 214))
                else:
                    buf_m[o3 : o3 + 3] = bytes((br, bg_c, bb))

        ext_m, prot_m, holes_m = extract_object_foreground_rgba(lay_m, bytes(buf_m))
        self.assertGreaterEqual(holes_m, 60)
        self.assertEqual(ext_m.get_pixel(int(round(mcx + 12.0)), int(round(mcy))), (0, 0, 0, 0))
        self.assertEqual(count_invalid_transparent_pixels(ext_m), 0)

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_b_std, prot_b_std, holes_b_std = extract_object_foreground_rgba(lay_b, bytes(buf_b))
                ext_m_std, prot_m_std, holes_m_std = extract_object_foreground_rgba(lay_m, bytes(buf_m))
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_b.pixels, ext_b_std.pixels)
            self.assertEqual((prot_b, holes_b), (prot_b_std, holes_b_std))
            self.assertEqual(ext_m.pixels, ext_m_std.pixels)
            self.assertEqual((prot_m, holes_m), (prot_m_std, holes_m_std))

    def test_wave7_mug_specular_canyon_and_bright_left_face_fully_protected_while_handle_carves(self) -> None:
        # Wave 7 Defect 1 + Defect 3 (Issue #86): reproduces Wave 6 real-A100 `preview seed=42`
        # `MUG HOLE` where a bright pale-cyan lit left face + pure-white vertical specular band
        # reaching the top rim were bitten vertically while the handle cavity failed to carve.
        w, h = 160, 160
        img_m, mask_m = render_rough_circle_blob(w, h, 72.0, 96.0, 26.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_mug_w7", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mx0, my0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mx0, lay_m.centroid[1] - my0

        for label, bg_rgb in (("bright_bg_248", (248, 248, 250)), ("shaded_bg_225", (225, 225, 227))):
            buf = bytearray(bytes(bg_rgb) * (mw * mh))
            for y in range(mh):
                for x in range(mw):
                    dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                    o3 = (y * mw + x) * 3
                    in_body = (-20.0 <= dx <= 16.0) and (-18.0 <= dy <= 18.0)
                    hd = math.hypot(dx - 23.0, dy + 1.0)
                    in_handle = (dx >= 15.0) and (6.5 <= hd <= 12.0)
                    in_cav = (dx > 16.0) and (hd < 6.5)
                    if in_body:
                        if -20.0 <= dx < -10.0:
                            # Bright lit pale-cyan left front face (inside seed_alpha > 0)
                            buf[o3 : o3 + 3] = bytes((205, 240, 250))
                        elif -10.0 <= dx < -2.0 and dy < 14.0:
                            # Pure-white vertical specular reflection reaching the top rim!
                            buf[o3 : o3 + 3] = bytes((252, 253, 255))
                        else:
                            # Shaded ceramic blue right body face & lower base
                            buf[o3 : o3 + 3] = bytes((82, 168, 206))
                    elif in_handle:
                        buf[o3 : o3 + 3] = bytes((58, 134, 174))
                    elif in_cav:
                        # 2-px soft AA transition along inner handle rim + tinted bounce cavity
                        if hd >= 5.2:
                            buf[o3 : o3 + 3] = bytes((116, 172, 204))
                        else:
                            buf[o3 : o3 + 3] = bytes((156, 198, 224))

            ext, _, holes = extract_object_foreground_rgba(lay_m, bytes(buf), backdrop_rgb=bg_rgb)
            self.assertEqual(count_invalid_transparent_pixels(ext), 0, label)

            # ZERO pixels eaten on the bright lit left face!
            for dy_s in (-12.0, -4.0, 4.0, 12.0):
                for dx_s in (-18.0, -14.0, -11.5):
                    px_a = ext.get_pixel(int(round(mcx + dx_s)), int(round(mcy + dy_s)))[3]
                    self.assertEqual(px_a, 255, f"{label}: lit left face eaten at ({dx_s},{dy_s}) a={px_a}")

            # ZERO pixels eaten in the pure-white vertical specular canyon!
            for dy_s in (-12.0, -4.0, 4.0, 10.0):
                for dx_s in (-8.0, -6.0, -4.0):
                    px_a = ext.get_pixel(int(round(mcx + dx_s)), int(round(mcy + dy_s)))[3]
                    self.assertEqual(px_a, 255, f"{label}: specular canyon eaten at ({dx_s},{dy_s}) a={px_a}")

            # Handle cavity cleanly carved while outer handle arch + body stay intact!
            self.assertGreaterEqual(holes, 60, f"{label}: handle cavity failed to carve (holes={holes})")
            self.assertEqual(ext.get_pixel(int(round(mcx + 23.0)), int(round(mcy - 1.0))), (0, 0, 0, 0), label)
            self.assertEqual(ext.get_pixel(int(round(mcx + 32.0)), int(round(mcy - 1.0)))[3], 255, label)
            self.assertEqual(ext.get_pixel(int(round(mcx + 6.0)), int(round(mcy)))[3], 255, label)

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_std, _, holes_std = extract_object_foreground_rgba(lay_m, bytes(buf), backdrop_rgb=bg_rgb)
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext.pixels, ext_std.pixels, label)
                self.assertEqual(holes, holes_std, label)

        # Negative specular-recovery guard: slender crystal next to a lower shadow bar inside
        # seed_alpha > 0 must NOT get fake white background filled into its open L-corner!
        img_c, mask_c = render_rough_circle_blob(w, h, 72.0, 96.0, 26.0, LIGHT_BLUE_RGB)
        mat_c = make_material_spec("mat_crys_lcorner", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_c, w, h)
        lay_c = extract_object_layouts(img_c, (mat_c,))[0]
        cw, ch = lay_c.generation_width, lay_c.generation_height
        cx0, cy0, _, _ = lay_c.generation_box
        ccx, ccy = lay_c.centroid[0] - cx0, lay_c.centroid[1] - cy0
        bg_c = (248, 248, 250)
        buf_c = bytearray(bytes(bg_c) * (cw * ch))
        for y in range(ch):
            for x in range(cw):
                dx, dy = (x + 0.5) - ccx, (y + 0.5) - ccy
                o3 = (y * cw + x) * 3
                if -4.0 <= dx <= 12.0 and -26.0 <= dy <= 24.0:
                    buf_c[o3 : o3 + 3] = bytes((95, 206, 252))  # slender crystal shaft
                elif -36.0 <= dx < -4.0 and 20.0 <= dy <= 24.0:
                    buf_c[o3 : o3 + 3] = bytes((88, 178, 232))  # horizontal cast shadow bar
        ext_c, _, holes_c = extract_object_foreground_rgba(lay_c, bytes(buf_c), backdrop_rgb=bg_c)
        self.assertEqual(holes_c, 0)
        self.assertEqual(ext_c.get_pixel(int(round(ccx - 14.0)), int(round(ccy + 6.0))), (0, 0, 0, 0))
        self.assertEqual(ext_c.get_pixel(int(round(ccx + 4.0)), int(round(ccy)))[3], 255)

    def test_wave7_shaded_backdrop_bottle_aura_low_luma_magenta_and_border_corner_wash(self) -> None:
        # Wave 7 Defect 2 (Issue #86): verifies outer aura/halo peeling across all 3 Wave 6 A100
        # residual-halo failure modes:
        # 1) Shaded studio backdrops (`lum_bg = 200..225`) with glowing white inner backlight
        #    (`lum_px = 250 > lum_bg + 12`) + outer blue aura,
        # 2) `MOVE PINK` low-luma magenta outer aura (`L ~ 125, C ~ 126`) + 1-px AA step,
        # 3) `REDREF BLUE` preview cyan border corner wash + bright white circular spotlight,
        # plus negative guard for objects legitimately touching canvas borders.
        w, h = 160, 160

        # 1) Shaded studio backdrops (`bg=225` and `bg=200`) with bright inner backlight > lum_bg + 12
        img_b, mask_b = render_rough_circle_blob(w, h, 80.0, 96.0, 20.0, LIGHT_BLUE_RGB)
        mat_b = make_material_spec("mat_shaded_bot", "薬瓶", JP_POTION_PROMPT, LIGHT_BLUE_HEX, mask_b, w, h)
        lay_b = extract_object_layouts(img_b, (mat_b,))[0]
        bw, bh = lay_b.generation_width, lay_b.generation_height
        bx0, by0, _, _ = lay_b.generation_box
        bcx, bcy = lay_b.centroid[0] - bx0, lay_b.centroid[1] - by0

        for bg_v in (225, 200):
            bg_s = (bg_v, bg_v, bg_v + 2)
            buf_s = bytearray(bytes(bg_s) * (bw * bh))
            for y in range(bh):
                for x in range(bw):
                    dx, dy = (x + 0.5) - bcx, (y + 0.5) - bcy
                    d = math.hypot(dx, dy)
                    o3 = (y * bw + x) * 3
                    if abs(dx) <= 5.0 and -33.0 <= dy <= -24.0:
                        buf_s[o3 : o3 + 3] = bytes((248, 232, 196) if dy <= -30.0 else (122, 82, 58))
                    elif abs(dx) <= 4.5 and -24.0 < dy <= -16.0:
                        buf_s[o3 : o3 + 3] = bytes((24, 56, 92) if abs(dx) >= 3.0 else (98, 214, 254))
                    elif d <= 16.0:
                        buf_s[o3 : o3 + 3] = bytes((98, 214, 254))
                    elif d <= 18.0:
                        buf_s[o3 : o3 + 3] = bytes((20, 52, 88))
                    elif d <= 34.0 and dy > -30.0:
                        # Bright glowing white inner ring (`L=250 > lum_bg+12`) -> outer blue aura
                        t = (d - 18.0) / 16.0
                        buf_s[o3] = int(round(249 - 92 * t))
                        buf_s[o3 + 1] = int(round(252 - 30 * t))
                        buf_s[o3 + 2] = int(round(255 - 12 * t))

            ext_s, _, holes_s = extract_object_foreground_rgba(lay_b, bytes(buf_s), backdrop_rgb=bg_s)
            self.assertEqual(holes_s, 0, f"bg={bg_v}")
            self.assertEqual(count_invalid_transparent_pixels(ext_s), 0, f"bg={bg_v}")
            for r_chk in (20.5, 26.0, 31.5):
                self.assertEqual(
                    ext_s.get_pixel(int(round(bcx + r_chk)), int(round(bcy))),
                    (0, 0, 0, 0),
                    f"Shaded bg={bg_v}: bottle halo survived at r={r_chk}",
                )
                self.assertEqual(
                    ext_s.get_pixel(int(round(bcx - r_chk)), int(round(bcy))),
                    (0, 0, 0, 0),
                    f"Shaded bg={bg_v}: left bottle halo survived at r={r_chk}",
                )
            self.assertEqual(ext_s.get_pixel(int(round(bcx)), int(round(bcy - 28.0)))[3], 255, f"bg={bg_v}")
            self.assertEqual(ext_s.get_pixel(int(round(bcx)), int(round(bcy - 31.5)))[3], 255, f"bg={bg_v}")
            self.assertGreaterEqual(ext_s.get_pixel(int(round(bcx + 17.0)), int(round(bcy)))[3], 240, f"bg={bg_v}")
            self.assertEqual(ext_s.get_pixel(int(round(bcx)), int(round(bcy)))[3], 255, f"bg={bg_v}")

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_s_std, _, holes_s_std = extract_object_foreground_rgba(lay_b, bytes(buf_s), backdrop_rgb=bg_s)
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext_s.pixels, ext_s_std.pixels, f"bg={bg_v}")
                self.assertEqual(holes_s, holes_s_std, f"bg={bg_v}")

        # 2) `MOVE PINK` low-luma magenta outer aura (`L ~ 125, C ~ 126`) + 1-px AA rim
        img_p, mask_p = render_rough_circle_blob(w, h, 108.0, 66.0, 18.0, PINK_RGB)
        mat_p = make_material_spec("mat_mpink_w7", "薬瓶", JP_POTION_PROMPT, PINK_HEX, mask_p, w, h)
        lay_p = extract_object_layouts(img_p, (mat_p,))[0]
        pw, ph = lay_p.generation_width, lay_p.generation_height
        px0, py0, _, _ = lay_p.generation_box
        pcx, pcy = lay_p.centroid[0] - px0, lay_p.centroid[1] - py0

        for bg_p in ((248, 248, 250), (215, 215, 217)):
            buf_p = bytearray(bytes(bg_p) * (pw * ph))
            for y in range(ph):
                for x in range(pw):
                    dx, dy = (x + 0.5) - pcx, (y + 0.5) - pcy
                    d = math.hypot(dx, dy)
                    o3 = (y * pw + x) * 3
                    if abs(dx) <= 4.5 and -29.0 <= dy <= -21.0:
                        buf_p[o3 : o3 + 3] = bytes((128, 82, 56))
                    elif abs(dx) <= 4.0 and -21.0 < dy <= -15.0:
                        buf_p[o3 : o3 + 3] = bytes((68, 16, 52) if abs(dx) >= 2.8 else (228, 44, 198))
                    elif d <= 14.5:
                        buf_p[o3 : o3 + 3] = bytes((228, 44, 198))  # core_lum=116, C=184
                    elif d <= 16.5:
                        buf_p[o3 : o3 + 3] = bytes((64, 12, 48))
                    elif d <= 29.0 and dy > -26.0:
                        # Bright inner glow fading to low-luma magenta outer aura (`L=127 < 132`, `C=128`)
                        t = (d - 16.5) / 12.5
                        buf_p[o3] = int(round(248 - 42 * (t ** 1.3)))
                        buf_p[o3 + 1] = int(round(186 - 108 * (t ** 1.3)))
                        buf_p[o3 + 2] = int(round(238 - 60 * (t ** 1.3)))
                    elif d <= 30.2 and dy > -26.0:
                        # 1-px AA edge jump (`|dg| = 60 <= 64`) to backdrop (exercises d_cur==1 bridge)
                        buf_p[o3 : o3 + 3] = bytes((228, 138, 212))

            ext_p, _, holes_p = extract_object_foreground_rgba(lay_p, bytes(buf_p), backdrop_rgb=bg_p)
            self.assertEqual(holes_p, 0, f"bg_p={bg_p}")
            self.assertEqual(count_invalid_transparent_pixels(ext_p), 0, f"bg_p={bg_p}")
            self.assertEqual(ext_p.get_pixel(int(round(pcx + 24.0)), int(round(pcy))), (0, 0, 0, 0), f"bg_p={bg_p}")
            self.assertEqual(ext_p.get_pixel(int(round(pcx - 24.0)), int(round(pcy))), (0, 0, 0, 0), f"bg_p={bg_p}")
            self.assertEqual(ext_p.get_pixel(int(round(pcx)), int(round(pcy - 25.0)))[3], 255, f"bg_p={bg_p}")
            self.assertEqual(ext_p.get_pixel(int(round(pcx)), int(round(pcy)))[3], 255, f"bg_p={bg_p}")

        # 3) `REDREF BLUE` preview cyan border corner wash + bright white circular spotlight +
        #    bottle body protruding slightly outside `seed_alpha` (must suffer ZERO nicks!)
        bg_r = (248, 248, 250)
        buf_r = bytearray(bytes(bg_r) * (bw * bh))
        for y in range(bh):
            for x in range(bw):
                dx, dy = (x + 0.5) - bcx, (y + 0.5) - bcy
                d = math.hypot(dx, dy)
                d_bot = math.hypot(dx, dy - 3.0)  # shifted +3 px down so lower crescent protrudes outside seed!
                o3 = (y * bw + x) * 3
                if abs(dx) <= 5.0 and -31.0 <= dy <= -22.0:
                    buf_r[o3 : o3 + 3] = bytes((132, 88, 60))  # wooden cork
                elif abs(dx) <= 4.5 and -22.0 < dy <= -15.0:
                    buf_r[o3 : o3 + 3] = bytes((22, 54, 90) if abs(dx) >= 3.0 else (88, 219, 255))
                elif d_bot <= 18.0:
                    buf_r[o3 : o3 + 3] = bytes((88, 219, 255))  # bottle interior (C=167)
                elif d_bot <= 20.0:
                    buf_r[o3 : o3 + 3] = bytes((18, 48, 86))  # crisp dark glass outline
                elif d <= 31.0 and dy > -32.0:
                    # Bright white circular spotlight around bottle
                    buf_r[o3 : o3 + 3] = bytes((251, 252, 254))
                elif y >= int(round(bcy - 34.0)) and y <= int(round(bcy + 26.0)):
                    # Smooth cyan backdrop corner wash flush with left & right padded crop borders!
                    buf_r[o3 : o3 + 3] = bytes((102, 192, 224))  # C=122 < core_chroma-4, core_l1=72 > 36

        ext_r, _, holes_r = extract_object_foreground_rgba(lay_b, bytes(buf_r), backdrop_rgb=bg_r)
        self.assertEqual(holes_r, 0)
        self.assertEqual(count_invalid_transparent_pixels(ext_r), 0)
        # Left & right cyan corner washes AND white spotlight are cleanly stripped!
        for sx, sy in (
            (2, int(round(bcy - 10.0))),
            (bw - 3, int(round(bcy - 10.0))),
            (int(round(bcx - 26.0)), int(round(bcy - 8.0))),
            (int(round(bcx + 26.0)), int(round(bcy - 8.0))),
        ):
            self.assertEqual(ext_r.get_pixel(sx, sy), (0, 0, 0, 0), f"REDREF wash/spotlight survived at ({sx},{sy})")
        # Bottle body (including protruding lower crescent), dark rim, and wooden cork stay 100% intact!
        self.assertEqual(ext_r.get_pixel(int(round(bcx)), int(round(bcy - 26.0)))[3], 255)
        self.assertEqual(ext_r.get_pixel(int(round(bcx)), int(round(bcy + 18.0)))[3], 255)
        self.assertEqual(ext_r.get_pixel(int(round(bcx - 10.0)), int(round(bcy + 15.0)))[3], 255)
        self.assertEqual(ext_r.get_pixel(int(round(bcx)), int(round(bcy)))[3], 255)

        if ls_mod._NP is not None:
            saved_np = ls_mod._NP
            try:
                ls_mod._NP = None
                ext_r_std, _, holes_r_std = extract_object_foreground_rgba(lay_b, bytes(buf_r), backdrop_rgb=bg_r)
            finally:
                ls_mod._NP = saved_np
            self.assertEqual(ext_r.pixels, ext_r_std.pixels)
            self.assertEqual(holes_r, holes_r_std)

        # 4) Negative guard: outline-free crystal legitimately clamped to left canvas edge (< 8 px margin)
        img_edge, mask_edge = render_rough_circle_blob(w, h, 18.0, 80.0, 18.0, LIGHT_BLUE_RGB)
        mat_edge = make_material_spec("mat_crys_edge", "水晶", JP_CRYSTAL_PROMPT, LIGHT_BLUE_HEX, mask_edge, w, h)
        lay_edge = extract_object_layouts(img_edge, (mat_edge,))[0]
        ew, eh = lay_edge.generation_width, lay_edge.generation_height
        ex0, ey0, _, _ = lay_edge.generation_box
        ecx, ecy = lay_edge.centroid[0] - ex0, lay_edge.centroid[1] - ey0
        buf_edge = bytearray(bytes(bg_r) * (ew * eh))
        for y in range(eh):
            for x in range(ew):
                if x <= int(round(ecx + 14.0)) and abs((y + 0.5) - ecy) <= 18.0:
                    o3 = (y * ew + x) * 3
                    buf_edge[o3 : o3 + 3] = bytes((110, 200, 236))
        ext_edge, _, holes_edge = extract_object_foreground_rgba(lay_edge, bytes(buf_edge), backdrop_rgb=bg_r)
        self.assertEqual(holes_edge, 0)
        self.assertEqual(ext_edge.get_pixel(2, int(round(ecy)))[3], 255)
        self.assertEqual(ext_edge.get_pixel(int(round(ecx)), int(round(ecy)))[3], 255)

    def test_wave7_handle_carving_p75_chroma_shaded_backlit_deep_ao_and_pinhole_arch(self) -> None:
        # Wave 7 Defect 3 (Issue #86): validates p75 chroma resilience (immune to bright specular +
        # gray shadow lowering mean chroma), shaded-backdrop backlit handles, deeper AO (`-112` lum),
        # and thin protruding handle arches with a 1-px pinhole — with strict specular & parity safety.
        w, h = 160, 160
        img_m, mask_m = render_rough_circle_blob(w, h, 76.0, 88.0, 22.0, LIGHT_BLUE_RGB)
        mat_m = make_material_spec("mat_mug_w7_h", "マグカップ", JP_MUG_PROMPT, LIGHT_BLUE_HEX, mask_m, w, h)
        lay_m = extract_object_layouts(img_m, (mat_m,))[0]
        mw, mh = lay_m.generation_width, lay_m.generation_height
        mx0, my0, _, _ = lay_m.generation_box
        mcx, mcy = lay_m.centroid[0] - mx0, lay_m.centroid[1] - my0

        cases = [
            # (label, bg_rgb, h_cx, cav_rgb, body_rgb, handle_rgb, add_shadow_spec, pinhole)
            ("p75_chroma_with_specular_and_shadow", (248, 248, 250), 26.0, (148, 194, 222), (72, 164, 204), (48, 122, 162), True, False),
            ("shaded_backdrop_backlit_cavity", (210, 210, 212), 26.0, (228, 228, 232), (76, 152, 188), (50, 118, 156), True, False),
            ("seed202_deep_ao_minus_112_inside_seed", (248, 248, 250), 12.0, (134, 138, 144), (40, 102, 142), (30, 82, 122), False, False),
            ("protruding_handle_1px_pinhole", (248, 248, 250), 26.0, (158, 158, 158), (76, 154, 192), (50, 118, 156), False, True),
        ]
        for label, cur_bg, h_cx, cav_rgb, body_rgb, handle_rgb, add_shadow_spec, pinhole in cases:
            buf = bytearray(bytes(cur_bg) * (mw * mh))
            for y in range(mh):
                for x in range(mw):
                    dx, dy = (x + 0.5) - mcx, (y + 0.5) - mcy
                    o3 = (y * mw + x) * 3
                    in_body = (-20.0 <= dx <= (h_cx - 6.0)) and (-18.0 <= dy <= 18.0)
                    hd = math.hypot(dx - h_cx, dy)
                    in_handle = (dx >= h_cx - 7.0) and (6.0 <= hd <= 11.5)
                    in_cav = (dx > h_cx - 6.0) and (hd < 6.0)
                    if in_body:
                        if add_shadow_spec and (-16.0 <= dx <= -8.0) and (-10.0 <= dy <= 10.0):
                            # Bright glossy ceramic specular highlight core (low chroma, pulling mean_c down)
                            buf[o3 : o3 + 3] = bytes((253, 254, 255))
                        elif add_shadow_spec and (-19.0 <= dx <= -5.0) and (-13.0 <= dy <= 13.0):
                            # Soft glossy reflection halo around specular band
                            buf[o3 : o3 + 3] = bytes((208, 236, 250))
                        else:
                            buf[o3 : o3 + 3] = bytes(body_rgb)
                    elif add_shadow_spec and (-16.0 <= dx <= 28.0) and (18.0 < dy <= 24.0):
                        # Low-chroma neutral cast shadow under mug base
                        buf[o3 : o3 + 3] = bytes((110, 114, 122))
                    elif in_handle:
                        if pinhole and abs(dy) < 0.6 and dx > h_cx:
                            # Single 1-px pinhole in the thin outer handle arch
                            buf[o3 : o3 + 3] = bytes(cur_bg)
                        else:
                            buf[o3 : o3 + 3] = bytes(handle_rgb)
                    elif in_cav:
                        buf[o3 : o3 + 3] = bytes(cav_rgb)

            ext, _, holes = extract_object_foreground_rgba(lay_m, bytes(buf), backdrop_rgb=cur_bg)
            self.assertEqual(count_invalid_transparent_pixels(ext), 0, label)
            self.assertGreaterEqual(holes, 60, f"{label}: failed to carve handle cavity (holes={holes})")
            self.assertEqual(ext.get_pixel(int(round(mcx + h_cx)), int(round(mcy))), (0, 0, 0, 0), label)
            self.assertEqual(ext.get_pixel(int(round(mcx + 2.0)), int(round(mcy)))[3], 255, label)
            if add_shadow_spec:
                # Specular reflection on mug body must stay 100% opaque (never false-carved!)
                self.assertEqual(ext.get_pixel(int(round(mcx - 12.0)), int(round(mcy)))[3], 255, label)

            if ls_mod._NP is not None:
                saved_np = ls_mod._NP
                try:
                    ls_mod._NP = None
                    ext_std, _, holes_std = extract_object_foreground_rgba(lay_m, bytes(buf), backdrop_rgb=cur_bg)
                finally:
                    ls_mod._NP = saved_np
                self.assertEqual(ext.pixels, ext_std.pixels, label)
                self.assertEqual(holes, holes_std, label)


if __name__ == "__main__":
    unittest.main()
