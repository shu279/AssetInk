"""Unit tests for Issue #156 scene lighting & cross-layer cohesion (`server/inference/scene_cohesion.py`)."""

from __future__ import annotations

import json
from typing import Any
import unittest

from server.inference import scene_cohesion as scene_cohesion_mod
from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    MAX_GLOBAL_STYLE_REFERENCE_WEIGHT,
    SDXL_ROI_MIN_SIDE,
    SDXL_ROI_MULTIPLE,
    GlobalReferenceCue,
    SceneObjectInput,
    apply_directional_lighting_sketch_hint,
    build_scene_cohesion_plan,
    composite_roi_patch_into_canvas,
    describe_rgb_color_name,
    downsample_roi_patch_from_sdxl,
    estimate_clip_token_count,
    extract_global_reference_cue,
    fit_prompt_to_clip_budget,
    parse_object_category_profile,
    parse_scene_lighting_profile,
    plan_sdxl_roi_upscale,
    recommended_global_reference_weight,
    scene_cohesion_backends,
    suppress_translucent_glass_interior_stain,
    upscale_roi_patch_for_sdxl,
)
from server.png_codec import RgbaImage
from server.protocol import MaterialSpec, ReferenceImageSpec


def _make_framed_rgba(
    size: int,
    interior_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    *,
    stripe_amp: int = 20,
) -> RgbaImage:
    buf = bytearray(size * size * 4)
    border = max(4, size // 6)
    for y in range(size):
        for x in range(size):
            off = (y * size + x) * 4
            if x < border or x >= size - border or y < border or y >= size - border:
                r, g, b = border_rgb
            else:
                delta = stripe_amp if ((x // 4) % 2 == 0) else -stripe_amp
                r = max(0, min(255, interior_rgb[0] + delta))
                g = max(0, min(255, interior_rgb[1] + delta))
                b = max(0, min(255, interior_rgb[2] + delta))
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b
            buf[off + 3] = 255
    return RgbaImage(width=size, height=size, pixels=bytes(buf))


class TestSceneLightingProfileParsing(unittest.TestCase):
    """Tests for `parse_scene_lighting_profile` across Japanese, English, and optional ref cues."""

    def test_issue156_japanese_warm_left_apothecary_text_only(self) -> None:
        prompt = "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
        profile = parse_scene_lighting_profile(prompt)

        self.assertEqual(profile.light_direction, "left")
        self.assertEqual(profile.light_source, "window")
        self.assertEqual(profile.light_temperature, "warm")
        self.assertIn("warm", profile.light_color.lower())
        self.assertEqual(profile.light_hardness, "medium")
        self.assertEqual(profile.shadow_depth, "medium")
        self.assertEqual(profile.art_style, "hand-painted game background illustration")
        self.assertEqual(profile.scene_setting, "dusk apothecary")
        self.assertFalse(profile.has_global_reference)
        self.assertIsNone(profile.global_reference_cue)
        self.assertLess(profile.light_vector_2d[0], 0.0)
        self.assertEqual(profile.lit_side_label, "left side")
        self.assertEqual(profile.shadow_side_label, "right side")

    def test_issue156_japanese_cool_right_reversal_text_only(self) -> None:
        profile = parse_scene_lighting_profile("右から冷たい光が差し込む")

        self.assertEqual(profile.light_direction, "right")
        self.assertEqual(profile.light_temperature, "cool")
        self.assertIn("cool", profile.light_color.lower())
        self.assertIn("blue-white", profile.light_color.lower())
        self.assertEqual(profile.light_hardness, "crisp")
        self.assertGreater(profile.light_vector_2d[0], 0.0)
        self.assertEqual(profile.lit_side_label, "right side")
        self.assertEqual(profile.shadow_side_label, "left side")

    def test_english_lighting_directions_temperatures_and_styles(self) -> None:
        cases = (
            (
                "Apothecary shelf, warm amber light from the left window, soft shadows, hand-painted game background",
                "left",
                "warm",
                "window",
                "soft",
                "hand-painted game background illustration",
            ),
            (
                "Cool crisp blue-white light from the right, deep shadows, watercolor style",
                "right",
                "cool",
                "directional",
                "deep",
                "watercolor illustration",
            ),
            (
                "Overhead skylight neutral light, soft shadows, anime cel-shaded style",
                "top",
                "neutral",
                "skylight",
                "soft",
                "anime cel-shaded illustration",
            ),
            (
                "Dramatic rim light from behind, warm candlelight, high contrast",
                "back",
                "warm",
                "candlelight",
                "deep",
                "stylized game illustration",
            ),
            (
                "Soft diffused ambient light from the front, oil painting brushwork",
                "front",
                "neutral",
                "directional",
                "medium",
                "oil painting illustration",
            ),
            (
                "Top-left golden hour sunlight streaming across props",
                "top_left",
                "warm",
                "sunlight",
                "medium",
                "stylized game illustration",
            ),
            (
                "Top-right moonlight, cool pale glow",
                "top_right",
                "cool",
                "moonlight",
                "deep",
                "stylized game illustration",
            ),
        )
        for text, exp_dir, exp_temp, exp_src, exp_shad, exp_style in cases:
            with self.subTest(prompt=text):
                p = parse_scene_lighting_profile(text)
                self.assertEqual(p.light_direction, exp_dir)
                self.assertEqual(p.light_temperature, exp_temp)
                self.assertEqual(p.light_source, exp_src)
                self.assertEqual(p.shadow_depth, exp_shad)
                self.assertEqual(p.art_style, exp_style)

    def test_word_boundary_prevents_false_substring_matches(self) -> None:
        # "cleft" must not trigger "left", "school" must not trigger "cool"
        profile = parse_scene_lighting_profile("old school desk with cleft stone surface")
        self.assertEqual(profile.light_direction, "ambient")
        self.assertEqual(profile.light_temperature, "neutral")

    def test_explicit_light_phrase_takes_precedence_over_incidental_adjective(self) -> None:
        p1 = parse_scene_lighting_profile("warm light on cool stone shelf")
        self.assertEqual(p1.light_temperature, "warm")
        p2 = parse_scene_lighting_profile("cool light on warm wooden table")
        self.assertEqual(p2.light_temperature, "cool")

    def test_empty_prompt_falls_back_cleanly_to_ambient_neutral(self) -> None:
        profile = parse_scene_lighting_profile("")
        self.assertEqual(profile.light_direction, "ambient")
        self.assertEqual(profile.light_temperature, "neutral")
        self.assertEqual(profile.light_hardness, "soft")
        self.assertEqual(profile.shadow_depth, "soft")
        self.assertFalse(profile.has_global_reference)

    def test_global_reference_cue_ignores_outer_background_border_and_replaces_cleanly(self) -> None:
        warm_img_green_border = _make_framed_rgba(64, (220, 155, 85), (15, 190, 40), stripe_amp=45)
        warm_img_magenta_border = _make_framed_rgba(64, (220, 155, 85), (240, 20, 220), stripe_amp=45)
        cool_img = _make_framed_rgba(64, (85, 130, 225), (240, 20, 220), stripe_amp=12)

        cue_a1 = extract_global_reference_cue(ReferenceImageSpec(warm_img_green_border, "style", 0.6))
        cue_a2 = extract_global_reference_cue(ReferenceImageSpec(warm_img_magenta_border, "style", 0.6))
        cue_b = extract_global_reference_cue(ReferenceImageSpec(cool_img, "style", 0.7))

        assert cue_a1 is not None and cue_a2 is not None and cue_b is not None
        # Interior stats are invariant to the outer reference background border color!
        self.assertEqual(cue_a1.dominant_rgb, cue_a2.dominant_rgb)
        self.assertEqual(cue_a1.inferred_temperature, "warm")
        self.assertEqual(cue_a1.highlight_contrast, "high")
        self.assertEqual(cue_b.inferred_temperature, "cool")
        self.assertNotEqual(cue_a1.digest, cue_b.digest)
        self.assertIn("reference image background", cue_a1.negative_leak_guard)

        # Explicit text light temperature wins over conflicting ref temperature,
        # while neutral text prompt adopts ref temperature cleanly.
        p_explicit_cool = parse_scene_lighting_profile("右から冷たい光", global_reference=cue_a1)
        self.assertEqual(p_explicit_cool.light_temperature, "cool")
        self.assertTrue(p_explicit_cool.has_global_reference)

        p_neutral_with_cool_ref = parse_scene_lighting_profile("手描き風のゲーム背景", global_reference=cue_b)
        self.assertEqual(p_neutral_with_cool_ref.light_temperature, "cool")

        p_cleared = parse_scene_lighting_profile("夕暮れの薬屋。左の窓から暖かい光が差し込む", global_reference=None)
        self.assertFalse(p_cleared.has_global_reference)
        self.assertIsNone(p_cleared.global_reference_cue)


class TestObjectCategoryProfileParsing(unittest.TestCase):
    """Tests for `parse_object_category_profile` across categories, overrides, and shapes."""

    def test_all_material_categories_jp_and_en(self) -> None:
        cases = (
            ("丸いガラスの薬瓶", "", "glass"),
            ("コルク栓のある丸いガラスの薬瓶", "", "glass"),  # glass precedes cork/wood
            ("木の棚", "", "wood"),
            ("wooden apothecary shelf", "", "wood"),
            ("真鍮の金具", "", "metal"),
            ("brushed iron clasp", "", "metal"),
            ("花柄のレース", "", "fabric_lace"),
            ("woven linen cloth", "", "fabric_lace"),
            ("陶器のマグカップ", "", "ceramic"),
            ("porcelain teapot", "", "ceramic"),
            ("大理石の台座", "", "stone"),
            ("carved granite pillar", "", "stone"),
            ("薬草の葉", "", "foliage"),
            ("green botanical herbs", "", "foliage"),
            ("本革の装丁", "", "leather"),
            ("羊皮紙の巻物", "", "paper"),
            ("mystery blob", "", "generic"),
        )
        for name, prompt, expected_cat in cases:
            with self.subTest(name=name):
                prof = parse_object_category_profile(
                    SceneObjectInput(object_id="obj", name=name, prompt=prompt, color="#4EA8DE")
                )
                self.assertEqual(prof.category, expected_cat)

    def test_overrides_and_private_shapes(self) -> None:
        frosted = parse_object_category_profile(
            {
                "id": "b2",
                "name": "細長いガラスの薬瓶",
                "prompt": "すりガラスで古びた彫金入り",
                "color": "#7E6BC4",
                "layer_id": "layer_2",
            }
        )
        self.assertEqual(frosted.category, "glass")
        self.assertIn("frosted", frosted.overrides)
        self.assertIn("worn", frosted.overrides)
        self.assertIn("engraved", frosted.overrides)
        self.assertIn("slender elongated", frosted.shape_cues)
        self.assertNotIn("round", frosted.shape_cues)
        self.assertIn("clear transparent glass", frosted.negative_hints)
        self.assertEqual(frosted.base_color_hex, "#7E6BC4")
        self.assertEqual(frosted.base_color_name, "violet purple")

    def test_material_spec_duck_compatibility(self) -> None:
        mask_img = RgbaImage(width=2, height=2, pixels=b"\xff" * 16)
        spec = MaterialSpec(
            id="mat_1",
            name="木の棚",
            prompt="matte weathered oak shelf",
            color="#9C6B3F",
            palette_colors=("#9C6B3F",),
            opacity=1.0,
            mask_image=mask_img,
            mask_weights=b"\xff\xff\xff\xff",
        )
        prof = parse_object_category_profile(spec)
        self.assertEqual(prof.object_id, "mat_1")
        self.assertEqual(prof.category, "wood")
        self.assertIn("matte", prof.overrides)
        self.assertIn("worn", prof.overrides)
        self.assertEqual(prof.base_color_name, "warm brown")

    def test_describe_rgb_color_name_coverage(self) -> None:
        self.assertEqual(describe_rgb_color_name((63, 169, 166)), "teal cyan")
        self.assertEqual(describe_rgb_color_name((126, 107, 196)), "violet purple")
        self.assertEqual(describe_rgb_color_name((156, 107, 63)), "warm brown")
        self.assertEqual(describe_rgb_color_name((245, 245, 245)), "ivory white")
        self.assertEqual(describe_rgb_color_name((25, 25, 28)), "charcoal black")


class TestCrossLayerCohesionAndIsolation(unittest.TestCase):
    """Tests for Issue #156 cross-layer cohesion, wood-vs-glass response, frosted isolation & CLIP budget."""

    def _apothecary_objects(self, *, b2_prompt: str = "", b1_prompt: str = "") -> list[SceneObjectInput]:
        return [
            SceneObjectInput(
                object_id="bottle_round",
                name="丸いガラスの薬瓶",
                prompt=b1_prompt,
                color="#3FA9A6",
                layer_id="layer_bottle_1",
            ),
            SceneObjectInput(
                object_id="bottle_tall",
                name="細長いガラスの薬瓶",
                prompt=b2_prompt,
                color="#7E6BC4",
                layer_id="layer_bottle_2",
            ),
            SceneObjectInput(
                object_id="wood_shelf",
                name="木の棚",
                prompt="",
                color="#9C6B3F",
                layer_id="layer_shelf",
            ),
        ]

    def test_cross_layer_glass_cohesion_without_shape_copying_and_distinct_wood_response(self) -> None:
        plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(),
        )

        # Cross-layer glass cohesion active for the 2 bottles, NOT for singleton wood shelf
        self.assertIn("glass", plan.category_cohesion)
        self.assertNotIn("wood", plan.category_cohesion)
        glass_coh = plan.category_cohesion["glass"]
        self.assertTrue(glass_coh.is_cross_layer)
        self.assertEqual(glass_coh.member_object_ids, ("bottle_round", "bottle_tall"))
        self.assertEqual(glass_coh.layer_ids, ("layer_bottle_1", "layer_bottle_2"))

        b1 = plan.objects["bottle_round"]
        b2 = plan.objects["bottle_tall"]
        shelf = plan.objects["wood_shelf"]

        self.assertTrue(b1.shared_category_applied)
        self.assertEqual(b1.shared_category_peers, ("bottle_tall",))
        self.assertTrue(b2.shared_category_applied)
        self.assertEqual(b2.shared_category_peers, ("bottle_round",))
        self.assertFalse(shelf.shared_category_applied)

        # Shape isolation: round stays ONLY on b1, slender elongated stays ONLY on b2
        self.assertRegex(b1.compiled_prompt.lower(), r"\bround\b")
        self.assertNotIn("slender", b1.compiled_prompt.lower())
        self.assertNotIn("elongated", b1.compiled_prompt.lower())
        self.assertIn("slender", b2.compiled_prompt.lower())
        self.assertNotRegex(b2.compiled_prompt.lower(), r"\bround\b")

        # Shared lighting across ALL 3 objects (both bottles + shelf)
        for obj in (b1, b2, shelf):
            self.assertIn("left", obj.compiled_prompt.lower())
            self.assertIn("warm", obj.compiled_prompt.lower())
            self.assertIn("sketch placement", obj.compiled_prompt.lower())
            self.assertLessEqual(obj.clip_token_count, CLIP_MAX_TOKENS)
            self.assertTrue(obj.within_clip_budget)

        # Material-specific response: glass gets specular/refractive, wood gets soft diffuse wood grain
        self.assertIn("specular highlight", b1.material_light_response.lower())
        self.assertIn("specular highlight", b2.material_light_response.lower())
        self.assertIn("consistent glass thickness", b1.compiled_prompt.lower())
        self.assertIn("consistent glass thickness", b2.compiled_prompt.lower())
        self.assertIn("wood grain", shelf.material_light_response.lower())
        self.assertIn("soft diffuse", shelf.material_light_response.lower())
        self.assertNotIn("specular highlight", shelf.material_light_response.lower())
        self.assertIn("glassy mirror reflection", shelf.compiled_negative_prompt.lower())

        # Base-hue anchors preserved individually per object
        self.assertIn("teal cyan", b1.compiled_prompt.lower())
        self.assertIn("violet purple", b2.compiled_prompt.lower())
        self.assertIn("warm brown", shelf.compiled_prompt.lower())

    def test_global_prompt_lighting_flip_updates_all_objects_while_preserving_base_hues(self) -> None:
        warm_plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(),
        )
        cool_plan = build_scene_cohesion_plan(
            "右から冷たい光が差し込む",
            self._apothecary_objects(),
        )

        self.assertEqual(warm_plan.lighting.light_direction, "left")
        self.assertEqual(warm_plan.lighting.light_temperature, "warm")
        self.assertEqual(cool_plan.lighting.light_direction, "right")
        self.assertEqual(cool_plan.lighting.light_temperature, "cool")

        for oid, expected_color in (
            ("bottle_round", "teal cyan"),
            ("bottle_tall", "violet purple"),
            ("wood_shelf", "warm brown"),
        ):
            w_p = warm_plan.objects[oid].compiled_prompt.lower()
            c_p = cool_plan.objects[oid].compiled_prompt.lower()
            self.assertIn("left", w_p)
            self.assertIn("warm", w_p)
            self.assertIn("right", c_p)
            self.assertIn("cool", c_p)
            # Base color anchor stays identical across lighting shifts!
            self.assertIn(expected_color, w_p)
            self.assertIn(expected_color, c_p)

    def test_frosted_override_isolates_to_bottle2_without_bleeding_to_bottle1(self) -> None:
        baseline = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(),
        )
        frosted = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(b2_prompt="すりガラス"),
        )

        # Shared scene lighting remains strictly identical
        self.assertEqual(frosted.lighting.light_direction, baseline.lighting.light_direction)
        self.assertEqual(frosted.lighting.light_temperature, baseline.lighting.light_temperature)

        b1_base = baseline.objects["bottle_round"]
        b1_frost = frosted.objects["bottle_round"]
        b2_frost = frosted.objects["bottle_tall"]

        # Bottle #1 is completely unaffected by Bottle #2's frosted override!
        self.assertEqual(b1_frost.overrides_applied, ())
        self.assertEqual(b1_frost.compiled_prompt, b1_base.compiled_prompt)
        self.assertEqual(b1_frost.compiled_negative_prompt, b1_base.compiled_negative_prompt)
        self.assertIn("clear transparent glass", b1_frost.compiled_prompt.lower())
        self.assertNotIn("frosted", b1_frost.compiled_prompt.lower())

        # Bottle #2 gets frosted translucent diffused light cues + anti-clear negative hints
        self.assertEqual(b2_frost.overrides_applied, ("frosted",))
        self.assertIn("frosted", b2_frost.compiled_prompt.lower())
        self.assertIn("diffused", b2_frost.compiled_prompt.lower())
        self.assertIn("left", b2_frost.compiled_prompt.lower())
        self.assertIn("warm", b2_frost.compiled_prompt.lower())
        self.assertNotIn("clear transparent glass", b2_frost.compiled_prompt.lower())
        self.assertIn("clear transparent glass", b2_frost.compiled_negative_prompt.lower())

    def test_engraved_decoration_override_does_not_leak_across_same_category_siblings(self) -> None:
        plan = build_scene_cohesion_plan(
            "Warm light from the left window",
            self._apothecary_objects(b1_prompt="ornate engraved filigree gold stopper"),
        )
        b1 = plan.objects["bottle_round"]
        b2 = plan.objects["bottle_tall"]
        self.assertIn("engraved", b1.overrides_applied)
        self.assertIn("engraved", b1.compiled_prompt.lower())
        self.assertEqual(b2.overrides_applied, ())
        self.assertNotIn("engraved", b2.compiled_prompt.lower())
        self.assertNotIn("filigree", b2.compiled_prompt.lower())

    def test_applied_settings_is_json_serializable_with_zero_base64(self) -> None:
        ref = _make_framed_rgba(32, (200, 140, 80), (20, 100, 20))
        plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(b2_prompt="すりガラス"),
            global_reference=ReferenceImageSpec(ref, "style", 0.6),
        )
        telemetry = plan.to_applied_settings()
        encoded = json.dumps(telemetry, ensure_ascii=False)
        self.assertIn("hand-painted game background illustration", encoded)
        self.assertNotIn("image_png_base64", encoded)
        self.assertTrue(telemetry["all_within_clip_budget"])


class TestClipTokenBudgetHelper(unittest.TestCase):
    """Tests for deterministic CLIP 77-token estimation and priority-based truncation."""

    def test_estimate_clip_token_count_deterministic_and_special_tokens(self) -> None:
        self.assertEqual(estimate_clip_token_count(""), 2)
        self.assertEqual(estimate_clip_token_count("", include_special_tokens=False), 0)
        c1 = estimate_clip_token_count("round glass potion bottle, warm amber light from left window")
        c2 = estimate_clip_token_count("round glass potion bottle, warm amber light from left window")
        self.assertEqual(c1, c2)
        self.assertGreater(c1, 10)
        self.assertLess(c1, CLIP_MAX_TOKENS)

    def test_fit_prompt_enforces_77_token_cap_and_preserves_high_priority_clauses(self) -> None:
        huge_extra = ", ".join(f"extra decorative background flourish item {i}" for i in range(40))
        prompt, count, dropped = fit_prompt_to_clip_budget(
            [
                (1, "frosted glass slender potion bottle"),
                (2, "warm amber light from left window"),
                (3, "keep violet purple base hue and sketch placement"),
                (5, huge_extra),
            ],
            max_tokens=CLIP_MAX_TOKENS,
        )
        self.assertLessEqual(count, CLIP_MAX_TOKENS)
        self.assertEqual(count, estimate_clip_token_count(prompt))
        self.assertIn("frosted glass slender potion bottle", prompt)
        self.assertIn("warm amber light from left window", prompt)
        self.assertIn("keep violet purple base hue", prompt)
        self.assertGreater(len(dropped), 0)

    def test_plan_enforces_77_tokens_even_on_huge_custom_object_description(self) -> None:
        long_desc = " ".join(f"ornate_motif_{i}" for i in range(90))
        plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            [
                SceneObjectInput(
                    object_id="huge_bottle",
                    name="細長いガラスの薬瓶",
                    prompt=f"frosted glass {long_desc}",
                    color="#7E6BC4",
                )
            ],
            negative_prompt=", ".join(f"bad_artifact_{i}" for i in range(80)),
        )
        self.assertTrue(plan.all_within_clip_budget)
        obj = plan.objects["huge_bottle"]
        self.assertLessEqual(obj.clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(obj.negative_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(plan.global_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(plan.global_negative_clip_token_count, CLIP_MAX_TOKENS)

    def test_custom_tokenizer_hook_is_honored(self) -> None:
        def _fake_tokenizer(s: str) -> list[int]:
            return [0] + list(range(len(s.split()))) + [1]

        prompt, count, dropped = fit_prompt_to_clip_budget(
            [
                (1, "one two three four"),
                (2, "five six seven eight"),
                (3, "nine ten eleven twelve"),
            ],
            max_tokens=10,
            tokenizer=_fake_tokenizer,
        )
        self.assertLessEqual(count, 10)
        self.assertIn("one two three four", prompt)
        self.assertIn("five six seven eight", prompt)
        self.assertIn("nine ten eleven twelve", dropped)


class TestContrastiveDirectionalLightingCues(unittest.TestCase):
    """Tests for Wave 4 contrastive directional positive & negative lighting cues within CLIP <= 77."""

    def _apothecary_objects(self, *, b2_prompt: str = "") -> list[SceneObjectInput]:
        return [
            SceneObjectInput(
                object_id="bottle_round",
                name="丸いガラスの薬瓶",
                prompt="",
                color="#3FA9A6",
                layer_id="layer_bottle_1",
            ),
            SceneObjectInput(
                object_id="bottle_tall",
                name="細長いガラスの薬瓶",
                prompt=b2_prompt,
                color="#7E6BC4",
                layer_id="layer_bottle_2",
            ),
            SceneObjectInput(
                object_id="wood_shelf",
                name="木の棚",
                prompt="",
                color="#9C6B3F",
                layer_id="layer_shelf",
            ),
        ]

    def test_warm_left_vs_cool_right_contrastive_positive_and_negative_polarity(self) -> None:
        warm_plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(),
            negative_prompt="text, watermark, blurry",
        )
        cool_plan = build_scene_cohesion_plan(
            "右から冷たい光が差し込む",
            self._apothecary_objects(),
            negative_prompt="text, watermark, blurry",
        )

        self.assertTrue(warm_plan.all_within_clip_budget)
        self.assertTrue(cool_plan.all_within_clip_budget)

        for oid in ("bottle_round", "bottle_tall", "wood_shelf"):
            w_obj = warm_plan.objects[oid]
            c_obj = cool_plan.objects[oid]

            # Positive directional light/shadow polarity
            # Slender translucent glass softens "deep shadow" -> "soft shadow" to prevent dark clefts.
            w_pos = w_obj.compiled_prompt.lower()
            c_pos = c_obj.compiled_prompt.lower()
            expected_shadow = "soft shadow" if oid == "bottle_tall" else "deep shadow"
            self.assertIn("bright lit left edge", w_pos)
            self.assertIn(f"{expected_shadow} on right side", w_pos)
            self.assertIn("bright lit right edge", c_pos)
            self.assertIn(f"{expected_shadow} on left side", c_pos)
            if oid == "bottle_tall":
                self.assertNotIn("deep shadow", w_pos)
                self.assertNotIn("deep shadow", c_pos)
                self.assertIn("smooth translucent body", w_pos)
                self.assertIn("dark vertical crease", w_obj.compiled_negative_prompt.lower())
                self.assertIn("black interior crack", w_obj.compiled_negative_prompt.lower())
                self.assertIn("dark interior stain", w_obj.compiled_negative_prompt.lower())

            # Negative prompts actively suppress opposite direction AND opposite temperature
            w_neg = w_obj.compiled_negative_prompt.lower()
            c_neg = c_obj.compiled_negative_prompt.lower()
            self.assertIn("light from right", w_neg)
            self.assertIn("right-side highlight", w_neg)
            self.assertIn("cold blue light", w_neg)
            self.assertNotIn("light from left", w_neg)
            self.assertNotIn("warm amber glow", w_neg)

            self.assertIn("light from left", c_neg)
            self.assertIn("left-side highlight", c_neg)
            self.assertIn("warm amber glow", c_neg)
            self.assertIn("orange sunset light", c_neg)
            self.assertNotIn("light from right", c_neg)
            self.assertNotIn("cold blue light", c_neg)

            # Strict CLIP <= 77 budget on both positive and negative prompts
            self.assertLessEqual(w_obj.clip_token_count, CLIP_MAX_TOKENS)
            self.assertLessEqual(w_obj.negative_clip_token_count, CLIP_MAX_TOKENS)
            self.assertLessEqual(c_obj.clip_token_count, CLIP_MAX_TOKENS)
            self.assertLessEqual(c_obj.negative_clip_token_count, CLIP_MAX_TOKENS)

        # Global prompts also carry contrastive polarity within CLIP <= 77
        self.assertIn("bright lit left edge", warm_plan.global_compiled_prompt.lower())
        self.assertIn("light from right", warm_plan.global_negative_prompt.lower())
        self.assertIn("bright lit right edge", cool_plan.global_compiled_prompt.lower())
        self.assertIn("warm amber glow", cool_plan.global_negative_prompt.lower())
        self.assertLessEqual(warm_plan.global_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(warm_plan.global_negative_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(cool_plan.global_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(cool_plan.global_negative_clip_token_count, CLIP_MAX_TOKENS)

    def test_top_left_and_top_right_contrastive_polarity_and_clip_budget(self) -> None:
        tl_plan = build_scene_cohesion_plan(
            "Top-left golden hour sunlight streaming across props",
            self._apothecary_objects(),
        )
        tr_plan = build_scene_cohesion_plan(
            "Top-right moonlight, cool pale glow",
            self._apothecary_objects(),
        )
        self.assertTrue(tl_plan.all_within_clip_budget)
        self.assertTrue(tr_plan.all_within_clip_budget)

        for oid in ("bottle_round", "bottle_tall", "wood_shelf"):
            tl_obj = tl_plan.objects[oid]
            tr_obj = tr_plan.objects[oid]
            expected_shadow = "soft shadow" if oid == "bottle_tall" else "deep shadow"
            self.assertIn("bright lit top-left edge", tl_obj.compiled_prompt.lower())
            self.assertIn(f"{expected_shadow} on bottom-right side", tl_obj.compiled_prompt.lower())
            self.assertIn("light from right", tl_obj.compiled_negative_prompt.lower())
            self.assertIn("cold blue light", tl_obj.compiled_negative_prompt.lower())
            self.assertLessEqual(tl_obj.clip_token_count, CLIP_MAX_TOKENS)
            self.assertLessEqual(tl_obj.negative_clip_token_count, CLIP_MAX_TOKENS)

            self.assertIn("bright lit top-right edge", tr_obj.compiled_prompt.lower())
            self.assertIn(f"{expected_shadow} on bottom-left side", tr_obj.compiled_prompt.lower())
            self.assertIn("light from left", tr_obj.compiled_negative_prompt.lower())
            self.assertIn("warm amber glow", tr_obj.compiled_negative_prompt.lower())
            self.assertLessEqual(tr_obj.clip_token_count, CLIP_MAX_TOKENS)
            self.assertLessEqual(tr_obj.negative_clip_token_count, CLIP_MAX_TOKENS)

    def test_slender_and_frosted_glass_avoid_deep_shadow_cleft_unless_explicit(self) -> None:
        frosted_plan = build_scene_cohesion_plan(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
            self._apothecary_objects(b2_prompt="すりガラス"),
        )
        b2 = frosted_plan.objects["bottle_tall"]
        self.assertIn("bright lit left edge", b2.compiled_prompt.lower())
        self.assertIn("soft shadow on right side", b2.compiled_prompt.lower())
        self.assertNotIn("deep shadow", b2.compiled_prompt.lower())
        self.assertIn("dark vertical crease", b2.compiled_negative_prompt.lower())
        self.assertIn("black interior crack", b2.compiled_negative_prompt.lower())
        self.assertTrue(frosted_plan.all_within_clip_budget)

        # Explicit user request for deep shadows is still honored cleanly
        explicit_deep = build_scene_cohesion_plan(
            "左の窓から暖かい光、濃い影",
            self._apothecary_objects(),
        )
        self.assertIn("deep shadow on right side", explicit_deep.objects["bottle_tall"].compiled_prompt.lower())
        self.assertTrue(explicit_deep.all_within_clip_budget)

    def test_ambient_neutral_and_soft_explicit_shadow_behave_cleanly(self) -> None:
        ambient_plan = build_scene_cohesion_plan("", self._apothecary_objects())
        self.assertEqual(ambient_plan.lighting.negative_lighting_cues, ())
        for obj in ambient_plan.objects.values():
            self.assertNotIn("bright lit", obj.compiled_prompt.lower())
            self.assertNotIn("light from left", obj.compiled_negative_prompt.lower())
            self.assertNotIn("light from right", obj.compiled_negative_prompt.lower())
            self.assertNotIn("warm amber glow", obj.compiled_negative_prompt.lower())
            self.assertNotIn("cold blue light", obj.compiled_negative_prompt.lower())

        soft_plan = build_scene_cohesion_plan(
            "Apothecary shelf, warm amber light from the left window, soft shadows",
            self._apothecary_objects(),
        )
        self.assertIn("bright lit left edge", soft_plan.lighting.lighting_cue_prompt.lower())
        self.assertIn("soft shadow on right side", soft_plan.lighting.lighting_cue_prompt.lower())
        self.assertTrue(soft_plan.all_within_clip_budget)

    def test_frosted_isolation_and_huge_negative_prompt_preserve_contrastive_cues_under_clip_77(self) -> None:
        huge_neg = ", ".join(f"unwanted_artifact_{i}" for i in range(70))
        plan = build_scene_cohesion_plan(
            "右から冷たい光が差し込む",
            self._apothecary_objects(b2_prompt="すりガラス"),
            negative_prompt=huge_neg,
        )
        self.assertTrue(plan.all_within_clip_budget)
        b1 = plan.objects["bottle_round"]
        b2 = plan.objects["bottle_tall"]

        self.assertIn("clear transparent glass", b2.compiled_negative_prompt.lower())
        self.assertIn("light from left", b2.compiled_negative_prompt.lower())
        self.assertIn("warm amber glow", b2.compiled_negative_prompt.lower())
        self.assertNotIn("frosted", b1.compiled_prompt.lower())
        self.assertIn("frosted", b2.compiled_prompt.lower())
        self.assertLessEqual(b1.clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(b1.negative_clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(b2.clip_token_count, CLIP_MAX_TOKENS)
        self.assertLessEqual(b2.negative_clip_token_count, CLIP_MAX_TOKENS)


class TestDirectionalLightingSketchHint(unittest.TestCase):
    """Tests for `apply_directional_lighting_sketch_hint` pure-stdlib directional sketch prior."""

    @staticmethod
    def _build_flat_apothecary_rgb() -> tuple[
        bytes,
        int,
        int,
        dict[str, bytes],
        dict[str, tuple[int, int, int, int]],
        dict[str, tuple[int, int, int]],
    ]:
        w, h = 96, 96
        rgb = bytearray([255] * (w * h * 3))
        mask_round = bytearray(w * h)
        mask_tall = bytearray(w * h)
        mask_shelf = bytearray(w * h)

        colors = {
            "bottle_round": (63, 169, 166),   # teal cyan
            "bottle_tall": (126, 107, 196),   # violet purple
            "wood_shelf": (156, 107, 63),     # warm brown
        }
        bboxes = {
            "bottle_round": (12, 30, 40, 62),  # 28x32 compact round-ish bottle
            "bottle_tall": (62, 16, 76, 62),   # 14x46 narrow vertical tall bottle
            "wood_shelf": (8, 64, 88, 82),     # 80x18 wide flat wooden shelf
        }

        for oid, mask in (
            ("bottle_round", mask_round),
            ("bottle_tall", mask_tall),
            ("wood_shelf", mask_shelf),
        ):
            x0, y0, x1, y1 = bboxes[oid]
            cr, cg, cb = colors[oid]
            for y in range(y0, y1):
                for x in range(x0, x1):
                    idx = y * w + x
                    mask[idx] = 255
                    off3 = idx * 3
                    rgb[off3] = cr
                    rgb[off3 + 1] = cg
                    rgb[off3 + 2] = cb

        masks = {
            "bottle_round": bytes(mask_round),
            "bottle_tall": bytes(mask_tall),
            "wood_shelf": bytes(mask_shelf),
        }
        return bytes(rgb), w, h, masks, bboxes, colors

    @staticmethod
    def _measure_region_rgb_stats(
        rgb: bytes,
        width: int,
        mask: bytes,
        bbox: tuple[int, int, int, int],
    ) -> dict[str, Any]:
        x0, y0, x1, y1 = bbox
        mid_x = 0.5 * (x0 + x1)
        mid_y = 0.5 * (y0 + y1)
        l_sum = r_sum = t_sum = b_sum = 0.0
        l_n = r_n = t_n = b_n = 0
        sum_r = sum_g = sum_b = 0.0
        cx = cy = 0.0
        total = 0

        for y in range(y0, y1):
            row = y * width
            for x in range(x0, x1):
                idx = row + x
                if mask[idx] == 0:
                    continue
                off3 = idx * 3
                rr, gg, bb = float(rgb[off3]), float(rgb[off3 + 1]), float(rgb[off3 + 2])
                luma = 0.299 * rr + 0.587 * gg + 0.114 * bb
                sum_r += rr
                sum_g += gg
                sum_b += bb
                cx += float(x)
                cy += float(y)
                total += 1
                if (x + 0.5) < mid_x:
                    l_sum += luma
                    l_n += 1
                else:
                    r_sum += luma
                    r_n += 1
                if (y + 0.5) < mid_y:
                    t_sum += luma
                    t_n += 1
                else:
                    b_sum += luma
                    b_n += 1

        mean_rgb = (sum_r / total, sum_g / total, sum_b / total)
        return {
            "left_minus_right_luma": (l_sum / l_n) - (r_sum / r_n),
            "top_minus_bottom_luma": (t_sum / t_n) - (b_sum / b_n),
            "mean_r_minus_b": mean_rgb[0] - mean_rgb[2],
            "mean_rgb": mean_rgb,
            "centroid": (cx / total, cy / total),
        }

    def test_warm_left_vs_cool_right_reverses_luma_shifts_temperature_preserves_hue_and_outside_bytes(
        self,
    ) -> None:
        base_rgb, w, h, masks, bboxes, colors = self._build_flat_apothecary_rgb()
        warm_left = parse_scene_lighting_profile(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
        )
        cool_right = parse_scene_lighting_profile("右から冷たい光が差し込む")

        out_wl = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, warm_left)
        out_cr = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, cool_right)

        # Deterministic output across repeated invocations
        self.assertEqual(
            out_wl,
            apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, warm_left),
        )
        self.assertEqual(
            out_cr,
            apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, cool_right),
        )

        # Strictly zero bytes mutated outside object masks (100% byte-identical)
        outside_changed_wl = 0
        outside_changed_cr = 0
        for idx in range(w * h):
            if any(m[idx] > 0 for m in masks.values()):
                continue
            off3 = idx * 3
            if out_wl[off3 : off3 + 3] != base_rgb[off3 : off3 + 3]:
                outside_changed_wl += 1
            if out_cr[off3 : off3 + 3] != base_rgb[off3 : off3 + 3]:
                outside_changed_cr += 1
        self.assertEqual(outside_changed_wl, 0)
        self.assertEqual(outside_changed_cr, 0)

        # All 3 objects (round bottle, narrow tall bottle, wide flat shelf) reverse cleanly!
        for oid, base_c in colors.items():
            base_stats = self._measure_region_rgb_stats(base_rgb, w, masks[oid], bboxes[oid])
            wl_stats = self._measure_region_rgb_stats(out_wl, w, masks[oid], bboxes[oid])
            cr_stats = self._measure_region_rgb_stats(out_cr, w, masks[oid], bboxes[oid])

            # Strong clean directional L-R luma reversal
            self.assertGreater(wl_stats["left_minus_right_luma"], 15.0, oid)
            self.assertLess(cr_stats["left_minus_right_luma"], -15.0, oid)

            # Warmth R-B shifts warmer for warm_left and cooler for cool_right
            self.assertGreater(wl_stats["mean_r_minus_b"], base_stats["mean_r_minus_b"] + 5.0, oid)
            self.assertLess(cr_stats["mean_r_minus_b"], base_stats["mean_r_minus_b"] - 5.0, oid)
            self.assertGreater(wl_stats["mean_r_minus_b"] - cr_stats["mean_r_minus_b"], 20.0, oid)

            # Base hue family preserved across lighting shifts
            expected_hue = describe_rgb_color_name(base_c)
            wl_hue = describe_rgb_color_name(tuple(int(round(c)) for c in wl_stats["mean_rgb"]))
            cr_hue = describe_rgb_color_name(tuple(int(round(c)) for c in cr_stats["mean_rgb"]))
            self.assertEqual(wl_hue, expected_hue, oid)
            self.assertEqual(cr_hue, expected_hue, oid)

            # Zero centroid drift
            self.assertEqual(wl_stats["centroid"], base_stats["centroid"])
            self.assertEqual(cr_stats["centroid"], base_stats["centroid"])

    def test_top_left_vs_top_right_and_auto_bbox_fallback(self) -> None:
        base_rgb, w, h, masks, bboxes, _ = self._build_flat_apothecary_rgb()
        tl = parse_scene_lighting_profile("Top-left golden hour sunlight")
        tr = parse_scene_lighting_profile("Top-right moonlight, cool pale glow")

        # Passing empty bboxes falls back cleanly to exact tight mask bbox
        out_tl_explicit = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, tl)
        out_tl_auto = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, {}, tl)
        self.assertEqual(out_tl_explicit, out_tl_auto)

        out_tr = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, tr)
        st_tl = self._measure_region_rgb_stats(out_tl_explicit, w, masks["bottle_round"], bboxes["bottle_round"])
        st_tr = self._measure_region_rgb_stats(out_tr, w, masks["bottle_round"], bboxes["bottle_round"])
        self.assertGreater(st_tl["left_minus_right_luma"], 10.0)
        self.assertLess(st_tr["left_minus_right_luma"], -10.0)
        self.assertGreater(st_tl["top_minus_bottom_luma"], 10.0)
        self.assertGreater(st_tr["top_minus_bottom_luma"], 10.0)

    def test_ambient_neutral_non_explicit_and_zero_strength_return_unchanged(self) -> None:
        base_rgb, w, h, masks, bboxes, _ = self._build_flat_apothecary_rgb()

        # Ambient + neutral -> returns rgb_bytes unchanged
        ambient_neutral = parse_scene_lighting_profile("")
        self.assertEqual(
            apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, ambient_neutral),
            base_rgb,
        )

        # Explicit ambient + neutral -> still returns rgb_bytes unchanged
        explicit_ambient = parse_scene_lighting_profile("ambient light, neutral daylight")
        self.assertEqual(explicit_ambient.light_direction, "ambient")
        self.assertEqual(explicit_ambient.light_temperature, "neutral")
        self.assertEqual(
            apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, explicit_ambient),
            base_rgb,
        )

        # Non-explicit temperature inferred only from global reference -> returns unchanged
        cool_ref = extract_global_reference_cue(
            ReferenceImageSpec(_make_framed_rgba(32, (85, 130, 225), (240, 20, 220)), "style", 0.6)
        )
        ref_only = parse_scene_lighting_profile("手描き風のゲーム背景", global_reference=cool_ref)
        self.assertFalse(ref_only.direction_explicit)
        self.assertFalse(ref_only.temperature_explicit)
        self.assertEqual(
            apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, ref_only),
            base_rgb,
        )

        # Zero strength -> returns unchanged even on explicit directional lighting
        warm_left = parse_scene_lighting_profile("左から暖かい光")
        self.assertEqual(
            apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, warm_left, strength=0.0),
            base_rgb,
        )

    def test_temperature_only_direction_only_soft_mask_and_input_validation(self) -> None:
        base_rgb, w, h, masks, bboxes, _ = self._build_flat_apothecary_rgb()
        warm_only = parse_scene_lighting_profile("暖かい光")
        self.assertFalse(warm_only.direction_explicit)
        self.assertTrue(warm_only.temperature_explicit)
        out_warm = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, warm_only)
        base_st = self._measure_region_rgb_stats(base_rgb, w, masks["bottle_tall"], bboxes["bottle_tall"])
        warm_st = self._measure_region_rgb_stats(out_warm, w, masks["bottle_tall"], bboxes["bottle_tall"])
        self.assertAlmostEqual(warm_st["left_minus_right_luma"], 0.0, places=3)
        self.assertGreater(warm_st["mean_r_minus_b"], base_st["mean_r_minus_b"] + 5.0)

        # Explicit direction with neutral temperature applies luminance ramp without shifting R-B warmth
        dir_only = parse_scene_lighting_profile("左から光が差し込む")
        self.assertTrue(dir_only.direction_explicit)
        self.assertFalse(dir_only.temperature_explicit)
        self.assertEqual(dir_only.light_temperature, "neutral")
        out_dir = apply_directional_lighting_sketch_hint(base_rgb, w, h, masks, bboxes, dir_only)
        dir_st = self._measure_region_rgb_stats(out_dir, w, masks["bottle_tall"], bboxes["bottle_tall"])
        self.assertGreater(dir_st["left_minus_right_luma"], 15.0)
        self.assertAlmostEqual(dir_st["mean_r_minus_b"], base_st["mean_r_minus_b"], delta=1.0)

        # Soft anti-aliased mask weight (128) applies half the delta of opaque weight (255)
        half_mask = bytes(128 if b > 0 else 0 for b in masks["bottle_tall"])
        out_half = apply_directional_lighting_sketch_hint(
            base_rgb, w, h, {"bottle_tall": half_mask}, {"bottle_tall": bboxes["bottle_tall"]}, dir_only
        )
        half_st = self._measure_region_rgb_stats(
            out_half, w, masks["bottle_tall"], bboxes["bottle_tall"]
        )
        self.assertGreater(half_st["left_minus_right_luma"], 5.0)
        self.assertLess(half_st["left_minus_right_luma"], dir_st["left_minus_right_luma"] * 0.6)

        with self.assertRaises(ValueError):
            apply_directional_lighting_sketch_hint(b"\x00\x00", 2, 2, masks, bboxes, warm_only)
        with self.assertRaises(ValueError):
            apply_directional_lighting_sketch_hint(base_rgb, w, h, {"bad": b"\xff"}, bboxes, warm_only)
        with self.assertRaises(ValueError):
            apply_directional_lighting_sketch_hint(
                base_rgb, w, h, masks, bboxes, warm_only, strength=float("nan")
            )

    def test_narrow_tall_bottle_horizontal_luminance_smoothness_and_no_central_cleft(
        self,
    ) -> None:
        # Match Wave 4 tall narrow purple glass bottle aspect ratio (~74x255 -> 36x120)
        w, h = 128, 160
        bx0, by0, bx1, by1 = 46, 20, 82, 140  # 36x120 (aspect 3.33:1)
        base_color = (126, 107, 196)
        base_luma = 0.299 * base_color[0] + 0.587 * base_color[1] + 0.114 * base_color[2]

        rgb = bytearray([240] * (w * h * 3))
        mask = bytearray(w * h)
        for y in range(by0, by1):
            for x in range(bx0, bx1):
                idx = y * w + x
                mask[idx] = 255
                off3 = idx * 3
                rgb[off3 : off3 + 3] = bytes(base_color)

        masks = {"bottle_tall": bytes(mask)}
        bboxes = {"bottle_tall": (bx0, by0, bx1, by1)}
        warm_left = parse_scene_lighting_profile(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
        )
        cool_right = parse_scene_lighting_profile("右から冷たい光が差し込む")

        out_wl = apply_directional_lighting_sketch_hint(bytes(rgb), w, h, masks, bboxes, warm_left)
        out_cr = apply_directional_lighting_sketch_hint(bytes(rgb), w, h, masks, bboxes, cool_right)

        mid_y = (by0 + by1) // 2

        def _scanline_luma(buf: bytes) -> list[float]:
            vals: list[float] = []
            for x in range(bx0, bx1):
                off3 = (mid_y * w + x) * 3
                r, g, b = buf[off3], buf[off3 + 1], buf[off3 + 2]
                vals.append(0.299 * r + 0.587 * g + 0.114 * b)
            return vals

        wl_lumas = _scanline_luma(out_wl)
        cr_lumas = _scanline_luma(out_cr)

        # Monotonic cylindrical shading from lit edge to shadow edge (no central valley/cleft)
        for i in range(len(wl_lumas) - 1):
            self.assertGreaterEqual(wl_lumas[i], wl_lumas[i + 1] - 0.5)
            self.assertLessEqual(cr_lumas[i], cr_lumas[i + 1] + 0.5)

        # Smooth adjacent pixel steps (no abrupt midpoint drop)
        max_step_wl = max(abs(wl_lumas[i + 1] - wl_lumas[i]) for i in range(len(wl_lumas) - 1))
        max_step_cr = max(abs(cr_lumas[i + 1] - cr_lumas[i]) for i in range(len(cr_lumas) - 1))
        self.assertLess(max_step_wl, 5.0)
        self.assertLess(max_step_cr, 5.0)

        # Center receives soft cylindrical ambient bounce (never drops into a dark trough)
        mid_idx = len(wl_lumas) // 2
        self.assertGreater(wl_lumas[mid_idx], base_luma * 0.95)
        self.assertGreater(cr_lumas[mid_idx], base_luma * 0.95)
        self.assertGreater(wl_lumas[mid_idx], wl_lumas[-1] + 15.0)
        self.assertGreater(cr_lumas[mid_idx], cr_lumas[0] + 15.0)

        # Strong directional polarity & warm-vs-cool chroma shift preserved
        wl_stats = self._measure_region_rgb_stats(out_wl, w, masks["bottle_tall"], bboxes["bottle_tall"])
        cr_stats = self._measure_region_rgb_stats(out_cr, w, masks["bottle_tall"], bboxes["bottle_tall"])
        self.assertGreater(wl_stats["left_minus_right_luma"], 20.0)
        self.assertLess(cr_stats["left_minus_right_luma"], -20.0)
        self.assertGreater(wl_stats["mean_r_minus_b"] - cr_stats["mean_r_minus_b"], 20.0)

        # Outside-mask / outside-lasso pixels remain 100% byte-identical
        for idx in range(w * h):
            if mask[idx] == 0:
                off3 = idx * 3
                self.assertEqual(out_wl[off3 : off3 + 3], rgb[off3 : off3 + 3])
                self.assertEqual(out_cr[off3 : off3 + 3], rgb[off3 : off3 + 3])

    def test_narrow_bottle_interior_luma_floor_at_high_strength_and_smooth_center(self) -> None:
        # Wave 5 tall narrow violet bottle aspect ratio (~74x255) tested even at aggressive strength=0.55/0.65
        w, h = 96, 160
        bx0, by0, bx1, by1 = 30, 10, 66, 134  # 36x124 (aspect 3.44:1)
        base_color = (126, 107, 196)
        base_luma = 0.299 * base_color[0] + 0.587 * base_color[1] + 0.114 * base_color[2]

        rgb = bytearray([255] * (w * h * 3))
        mask = bytearray(w * h)
        for y in range(by0, by1):
            for x in range(bx0, bx1):
                idx = y * w + x
                mask[idx] = 255
                rgb[idx * 3 : idx * 3 + 3] = bytes(base_color)
        raw_rgb = bytes(rgb)
        masks = {"bottle_tall": bytes(mask)}
        bboxes = {"bottle_tall": (bx0, by0, bx1, by1)}
        warm_left = parse_scene_lighting_profile(
            "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
        )
        cool_right = parse_scene_lighting_profile("右から冷たい光が差し込む")

        for s_val in (0.22, 0.55, 0.65):
            for prof in (warm_left, cool_right):
                out = apply_directional_lighting_sketch_hint(
                    raw_rgb, w, h, masks, bboxes, prof, strength=s_val
                )
                mid_y = (by0 + by1) // 2
                row_lumas = [
                    0.299 * out[(mid_y * w + x) * 3]
                    + 0.587 * out[(mid_y * w + x) * 3 + 1]
                    + 0.114 * out[(mid_y * w + x) * 3 + 2]
                    for x in range(bx0, bx1)
                ]
                # Smooth interior luminance floor prevents shadow crush / dark vertical cleft
                self.assertGreaterEqual(
                    min(row_lumas),
                    base_luma * 0.73,
                    f"Interior luma crashed at strength={s_val}, dir={prof.light_direction}",
                )
                # No steep vertical cliff at center (adjacent center step stays gentle)
                mid_i = len(row_lumas) // 2
                center_step = abs(row_lumas[mid_i] - row_lumas[mid_i - 1])
                avg_step = abs(row_lumas[0] - row_lumas[-1]) / float(len(row_lumas) - 1)
                self.assertLessEqual(center_step, max(4.5, avg_step * 1.45))


class TestSdxlRoiUpscaleRoundTripAndParity(unittest.TestCase):
    """Tests for SDXL-friendly cropped lasso ROI upscaling, downsampling, 0-px leak, and NumPy/stdlib parity."""

    def test_plan_sdxl_roi_upscale_dimensions_alignment_and_aspect_ratio(self) -> None:
        cases = (
            (74, 255),   # Wave 5 crop_m0
            (106, 287),  # Wave 5 crop_m16
            (138, 319),  # Wave 5 crop_m32
            (170, 351),  # Wave 5 crop_m48
            (160, 160),  # square small crop
            (320, 100),  # wide horizontal crop
            (512, 512),  # already SDXL native
            (600, 640),  # large non-64-aligned crop
        )
        for sw, sh in cases:
            with self.subTest(size=f"{sw}x{sh}"):
                plan = plan_sdxl_roi_upscale(sw, sh)
                self.assertGreaterEqual(plan.sdxl_w, SDXL_ROI_MIN_SIDE)
                self.assertGreaterEqual(plan.sdxl_h, SDXL_ROI_MIN_SIDE)
                self.assertEqual(plan.sdxl_w % SDXL_ROI_MULTIPLE, 0)
                self.assertEqual(plan.sdxl_h % SDXL_ROI_MULTIPLE, 0)
                self.assertGreaterEqual(plan.upscaled_w, sw)
                self.assertGreaterEqual(plan.upscaled_h, sh)
                self.assertEqual(plan.pad_left + plan.upscaled_w + plan.pad_right, plan.sdxl_w)
                self.assertEqual(plan.pad_top + plan.upscaled_h + plan.pad_bottom, plan.sdxl_h)
                src_aspect = sw / float(sh)
                up_aspect = plan.upscaled_w / float(plan.upscaled_h)
                self.assertLess(abs(up_aspect - src_aspect) / src_aspect, 0.02)
                # Telemetry dict is JSON-serializable
                encoded = json.dumps(plan.to_dict())
                self.assertIn("sdxl_w", encoded)

        # Already 512x512 needs zero upscale or padding
        exact_512 = plan_sdxl_roi_upscale(512, 512)
        self.assertFalse(exact_512.upscaled)
        self.assertEqual((exact_512.sdxl_w, exact_512.sdxl_h), (512, 512))

        with self.assertRaises(ValueError):
            plan_sdxl_roi_upscale(0, 100)
        with self.assertRaises(ValueError):
            plan_sdxl_roi_upscale(100, 100, multiple=4)

    def test_upscale_downsample_round_trip_dimensions_halo_free_and_zero_outside_lasso_leak(
        self,
    ) -> None:
        cw, ch = 96, 128
        fg_rgb = (196, 148, 224)
        base_px = bytearray(cw * ch * 4)
        bottle_mask = bytearray(cw * ch)
        lasso_mask = bytearray(cw * ch)

        # Paint a narrow bottle with opaque interior, low-alpha 1..32 rim, and garbage transparent RGB
        for y in range(ch):
            for x in range(cw):
                idx = y * cw + x
                o4 = idx * 4
                if 40 <= x < 64 and 18 <= y < 106:
                    bottle_mask[idx] = 255
                    if x in (40, 63) or y in (18, 105):
                        alpha = 1 + ((x * 7 + y * 13) % 32)  # low-alpha 1..32 rim
                    elif x in (41, 62):
                        alpha = 160
                    else:
                        alpha = 255
                    base_px[o4 : o4 + 4] = bytes((*fg_rgb, alpha))
                elif 8 <= x < 28 and 60 <= y < 96:
                    # Sibling object strictly outside lasso (must stay 100% byte-identical!)
                    base_px[o4 : o4 + 4] = bytes((63, 169, 166, 255))
                elif (x + y) % 5 == 0:
                    # Canonical transparent background outside lasso, plus non-canonical inside lasso
                    if 36 <= x < 68 and 14 <= y < 110:
                        base_px[o4 : o4 + 4] = bytes((255, 0, 255, 0))

                if 36 <= x < 68 and 14 <= y < 110:
                    lasso_mask[idx] = 255 if (38 <= x < 66 and 16 <= y < 108) else 128

        base_canvas = RgbaImage(width=cw, height=ch, pixels=bytes(base_px))
        crop_box = (32, 10, 72, 114)  # 40x104 odd/narrow ROI (<512)
        cx0, cy0, cx1, cy1 = crop_box
        rw, rh = cx1 - cx0, cy1 - cy0

        crop_px = bytearray(rw * rh * 4)
        crop_bmask = bytearray(rw * rh)
        crop_lmask = bytearray(rw * rh)
        for dy in range(rh):
            for dx in range(rw):
                s_idx = (cy0 + dy) * cw + (cx0 + dx)
                d_idx = dy * rw + dx
                crop_px[d_idx * 4 : d_idx * 4 + 4] = base_canvas.pixels[s_idx * 4 : s_idx * 4 + 4]
                crop_bmask[d_idx] = bottle_mask[s_idx]
                crop_lmask[d_idx] = lasso_mask[s_idx]

        crop_img = RgbaImage(width=rw, height=rh, pixels=bytes(crop_px))
        up = upscale_roi_patch_for_sdxl(
            crop_img,
            crop_masks={"bottle_tall": bytes(crop_bmask)},
            region_mask_weights=bytes(crop_lmask),
            preserve_outside_image=crop_img,
            min_side=512,
            target_long_side=512,
            max_long_side=768,
            multiple=64,
        )

        # Upscaled patch is strictly SDXL-friendly (>= 512, multiple of 64)
        self.assertGreaterEqual(up.image.width, 512)
        self.assertGreaterEqual(up.image.height, 512)
        self.assertEqual(up.image.width % 64, 0)
        self.assertEqual(up.image.height % 64, 0)
        self.assertEqual((up.plan.sdxl_w, up.plan.sdxl_h), (up.image.width, up.image.height))
        assert up.region_mask_weights is not None
        self.assertEqual(len(up.region_mask_weights), up.image.width * up.image.height)
        self.assertIn("bottle_tall", up.bboxes)

        # Zero dark halo on upscaled low-alpha edges & zero garbage transparent RGB leak
        up_px = up.image.pixels
        for i in range(0, len(up_px), 4):
            r, g, b, a = up_px[i], up_px[i + 1], up_px[i + 2], up_px[i + 3]
            if a == 0:
                self.assertEqual((r, g, b), (0, 0, 0))
            else:
                self.assertLessEqual(abs(r - fg_rgb[0]), 2)
                self.assertLessEqual(abs(g - fg_rgb[1]), 2)
                self.assertLessEqual(abs(b - fg_rgb[2]), 2)

        # Simulate diffusion recoloring inside bottle at SDXL resolution (+20 R, -10 B)
        diff_px = bytearray(up_px)
        for i in range(0, len(diff_px), 4):
            if diff_px[i + 3] > 0:
                diff_px[i] = min(255, diff_px[i] + 20)
                diff_px[i + 2] = max(0, diff_px[i + 2] - 10)
        diff_img = RgbaImage(width=up.image.width, height=up.image.height, pixels=bytes(diff_px))

        down = downsample_roi_patch_from_sdxl(diff_img, up.plan)
        self.assertEqual((down.width, down.height), (rw, rh))

        composited = composite_roi_patch_into_canvas(
            base_canvas, down, crop_box, bytes(lasso_mask)
        )
        self.assertEqual((composited.width, composited.height), (cw, ch))

        # Strictly 0-px outside-lasso leakage, 0 alpha drift, canonical (0,0,0,0) on inside transparent
        cpx = composited.pixels
        bpx = base_canvas.pixels
        inside_changed = 0
        for idx in range(cw * ch):
            o4 = idx * 4
            self.assertEqual(cpx[o4 + 3], bpx[o4 + 3], f"Alpha drift at px {idx}")
            if lasso_mask[idx] == 0:
                self.assertEqual(cpx[o4 : o4 + 4], bpx[o4 : o4 + 4], f"Outside-lasso leak at px {idx}")
            elif bpx[o4 + 3] == 0:
                self.assertEqual(cpx[o4 : o4 + 4], b"\x00\x00\x00\x00")
            elif bottle_mask[idx] > 0 and lasso_mask[idx] == 255:
                if cpx[o4 : o4 + 3] != bpx[o4 : o4 + 3]:
                    inside_changed += 1
        self.assertGreater(inside_changed, 1000)

    def test_numpy_and_stdlib_0_lsb_parity(self) -> None:
        # Always verify pure-stdlib determinism & explicit resample modes; when NumPy is installed,
        # assert strict 0-LSB byte-for-byte parity between NumPy and stdlib paths across all helpers.
        w, h = 48, 84
        rgb = bytearray(w * h * 3)
        mask = bytearray(w * h)
        rgba = bytearray(w * h * 4)
        lasso = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                rgb[idx * 3 : idx * 3 + 3] = bytes(((x * 5 + 40) % 256, (y * 3 + 70) % 256, 180))
                if 14 <= x < 34 and 8 <= y < 76:
                    mask[idx] = 255 if (16 <= x < 32) else 128
                    alpha = 255 if (16 <= x < 32) else (1 + ((x + y) % 31))
                    rgba[idx * 4 : idx * 4 + 4] = bytes((126, 107, 196, alpha))
                if 10 <= x < 38 and 4 <= y < 80:
                    lasso[idx] = 255 if (12 <= x < 36) else 128

        raw_rgb = bytes(rgb)
        masks = {"bottle_tall": bytes(mask)}
        bboxes = {"bottle_tall": (14, 8, 34, 76)}
        canvas = RgbaImage(width=w, height=h, pixels=bytes(rgba))
        crop_box = (8, 4, 40, 80)  # 32x76
        crop_px = bytearray(32 * 76 * 4)
        for dy in range(76):
            for dx in range(32):
                s_off = ((4 + dy) * w + (8 + dx)) * 4
                d_off = (dy * 32 + dx) * 4
                crop_px[d_off : d_off + 4] = rgba[s_off : s_off + 4]
        crop_img = RgbaImage(width=32, height=76, pixels=bytes(crop_px))

        profiles = (
            parse_scene_lighting_profile("夕暮れの薬屋。左の窓から暖かい光が差し込む"),
            parse_scene_lighting_profile("右から冷たい光が差し込む"),
            parse_scene_lighting_profile("Top-left golden sunlight"),
            parse_scene_lighting_profile("Dramatic rim light from behind, warm candlelight"),
            parse_scene_lighting_profile("Soft diffused ambient light from the front"),
        )
        backends = scene_cohesion_backends()
        for prof in profiles:
            for s_val in (0.22, 0.55):
                std_out = apply_directional_lighting_sketch_hint(
                    raw_rgb, w, h, masks, bboxes, prof, strength=s_val, use_numpy=False
                )
                act_out = apply_directional_lighting_sketch_hint(
                    raw_rgb, w, h, masks, bboxes, prof, strength=s_val, use_numpy=True
                )
                self.assertEqual(act_out, std_out, f"0-LSB parity mismatch for {prof.light_direction} s={s_val}")

        # ROI upscale -> downsample -> composite 0-LSB parity (resample="stdlib" exercises Q16 NumPy vs stdlib)
        up_std = upscale_roi_patch_for_sdxl(
            crop_img,
            min_side=64,
            target_long_side=128,
            max_long_side=192,
            multiple=64,
            resample="stdlib",
            use_numpy=False,
        )
        up_np = upscale_roi_patch_for_sdxl(
            crop_img,
            min_side=64,
            target_long_side=128,
            max_long_side=192,
            multiple=64,
            resample="stdlib",
            use_numpy=True,
        )
        self.assertEqual(up_np.plan, up_std.plan)
        self.assertEqual(up_np.image.pixels, up_std.image.pixels)

        down_std = downsample_roi_patch_from_sdxl(up_std.image, up_std.plan, resample="stdlib", use_numpy=False)
        down_np = downsample_roi_patch_from_sdxl(up_np.image, up_np.plan, resample="stdlib", use_numpy=True)
        self.assertEqual(down_np.pixels, down_std.pixels)

        comp_std = composite_roi_patch_into_canvas(canvas, down_std, crop_box, bytes(lasso), use_numpy=False)
        comp_np = composite_roi_patch_into_canvas(canvas, down_np, crop_box, bytes(lasso), use_numpy=True)
        self.assertEqual(comp_np.pixels, comp_std.pixels)

        # Verify Pillow lanczos/bilinear modes cleanly when Pillow is installed
        if backends["pillow"]:
            for mode in ("auto", "lanczos", "bilinear"):
                up_p = upscale_roi_patch_for_sdxl(
                    crop_img, min_side=64, target_long_side=128, max_long_side=192, multiple=64, resample=mode
                )
                down_p = downsample_roi_patch_from_sdxl(up_p.image, up_p.plan, resample=mode)
                self.assertEqual((down_p.width, down_p.height), (32, 76))
                self.assertIsNotNone(scene_cohesion_mod._PIL_IMAGE)


class TestRecommendedGlobalReferenceWeight(unittest.TestCase):
    """Tests for `recommended_global_reference_weight` InstantStyle weight capping helper."""

    def test_style_mode_caps_conservatively_at_042_and_preserves_lower_weights(self) -> None:
        self.assertEqual(MAX_GLOBAL_STYLE_REFERENCE_WEIGHT, 0.42)
        self.assertEqual(recommended_global_reference_weight(0.0), 0.0)
        self.assertEqual(recommended_global_reference_weight(0.25), 0.25)
        self.assertEqual(recommended_global_reference_weight(0.40), 0.40)
        self.assertEqual(recommended_global_reference_weight(0.42), 0.42)
        self.assertEqual(recommended_global_reference_weight(0.60), 0.42)
        self.assertEqual(recommended_global_reference_weight(1.0), 0.42)
        self.assertEqual(recommended_global_reference_weight(1.5), 0.42)
        self.assertEqual(recommended_global_reference_weight(-0.3), 0.0)
        self.assertEqual(recommended_global_reference_weight(0.75, mode=" STYLE "), 0.42)

    def test_texture_pattern_and_unknown_modes_and_cue_property(self) -> None:
        self.assertEqual(recommended_global_reference_weight(0.80, mode="texture"), 0.55)
        self.assertEqual(recommended_global_reference_weight(0.45, mode="texture"), 0.45)
        self.assertEqual(recommended_global_reference_weight(0.90, mode="pattern"), 0.65)
        self.assertEqual(recommended_global_reference_weight(0.90, mode="unknown_mode"), 0.42)

        with self.assertRaises(ValueError):
            recommended_global_reference_weight(float("nan"))
        with self.assertRaises(ValueError):
            recommended_global_reference_weight(float("inf"))

        img = _make_framed_rgba(32, (210, 150, 85), (20, 180, 40))
        cue = extract_global_reference_cue(ReferenceImageSpec(img, "style", 0.65))
        assert cue is not None
        self.assertEqual(cue.weight, 0.65)
        self.assertEqual(cue.recommended_weight, 0.42)
        self.assertEqual(cue.to_dict()["recommended_weight"], 0.42)


class TestTranslucentGlassInteriorStainSuppression(unittest.TestCase):
    """Regression tests for Issue #156 `full_s055` / `LASSO B2` dark maroon interior stain."""

    @staticmethod
    def _clamp8(v: float) -> int:
        iv = int(round(v))
        return 0 if iv < 0 else (255 if iv > 255 else iv)

    @classmethod
    def _build_apothecary_rendered_scene(
        cls,
        *,
        tall_base_rgb: tuple[int, int, int] = (138, 117, 203),
        direction: str = "left",
        inject_tall_stain: bool = False,
        stain_rgb: tuple[int, int, int] = (36, 2, 19),
        inject_wood_dark_spot: bool = False,
        inject_round_potion: bool = False,
        inject_cool_shadow: bool = False,
        inject_clear_facets: bool = False,
    ) -> tuple[
        RgbaImage,
        dict[str, bytes],
        dict[str, tuple[int, int, int, int]],
        bytes,
    ]:
        w, h = 144, 160
        px = bytearray(w * h * 4)
        m_round = bytearray(w * h)
        m_tall = bytearray(w * h)
        m_shelf = bytearray(w * h)
        lasso_tall = bytearray(w * h)

        # Round clear glass flask (wide aspect ~ 1.09, left of shelf)
        rb_cx, rb_cy, rb_r = 36, 86, 22
        # Slender elongated glass bottle (36x116 -> aspect 3.22, matching Wave 6 74x255)
        tx0, ty0, tx1, ty1 = 86, 12, 122, 128
        # Wide wooden shelf underneath
        sx0, sy0, sx1, sy1 = 10, 128, 134, 150
        # Lasso tightly enclosing tall bottle only (with feathered border)
        lx0, ly0, lx1, ly1 = 80, 6, 128, 128

        for y in range(h):
            row = y * w
            for x in range(w):
                idx = row + x
                o4 = idx * 4
                if lx0 <= x < lx1 and ly0 <= y < ly1:
                    lasso_tall[idx] = (
                        255 if (lx0 + 2 <= x < lx1 - 2 and ly0 + 2 <= y < ly1 - 2) else 128
                    )

                # Wooden shelf
                if sx0 <= x < sx1 and sy0 <= y < sy1:
                    m_shelf[idx] = 255
                    t = (x - sx0) / float(max(1, sx1 - sx0 - 1))
                    grad = (1.0 - t) if direction == "left" else t
                    r = cls._clamp8(120 + 46 * grad)
                    g = cls._clamp8(76 + 32 * grad)
                    b = cls._clamp8(44 + 22 * grad)
                    if inject_wood_dark_spot and 64 <= x < 78 and 134 <= y < 144:
                        r, g, b = 34, 4, 18  # deliberate dark maroon wood knot
                    px[o4 : o4 + 4] = bytes((r, g, b, 255))

                # Round bottle
                dx = x - rb_cx
                dy = y - rb_cy
                if dx * dx + dy * dy <= rb_r * rb_r and y < sy0:
                    m_round[idx] = 255
                    t = (dx + rb_r) / float(2 * rb_r)
                    grad = (1.0 - t) if direction == "left" else t
                    r = cls._clamp8(62 + 52 * grad)
                    g = cls._clamp8(138 + 50 * grad)
                    b = cls._clamp8(146 + 44 * grad)
                    if inject_round_potion and y >= rb_cy + 4 and abs(dx) <= 13 and y <= rb_cy + 16:
                        r, g, b = 42, 6, 22  # contrasting dark crimson potion inside round flask
                    px[o4 : o4 + 4] = bytes((r, g, b, 255))

                # Slender tall glass bottle
                if tx0 <= x < tx1 and ty0 <= y < ty1:
                    # 1px semi-transparent anti-aliased edge on top shoulder
                    alpha = 180 if (y == ty0 and x in (tx0, tx1 - 1)) else 255
                    m_tall[idx] = 255 if alpha == 255 else 180
                    nx = ((x - tx0 + 0.5) / float(tx1 - tx0)) * 2.0 - 1.0  # -1..+1
                    ny = ((y - ty0 + 0.5) / float(ty1 - ty0)) * 2.0 - 1.0
                    lit = -nx if direction == "left" else nx
                    # Smooth cylindrical directional shading + subtle warm/cool shift
                    luma_shift = 26.0 * lit
                    if inject_cool_shadow and direction == "right" and nx < -0.55:
                        # Deep legitimate cool-right shadow hugging left silhouette (same violet hue!)
                        shadow_t = (-nx - 0.55) / 0.45
                        scale = 1.0 - 0.55 * shadow_t
                        r = cls._clamp8(tall_base_rgb[0] * scale - 10.0)
                        g = cls._clamp8(tall_base_rgb[1] * scale - 16.0)
                        b = cls._clamp8(tall_base_rgb[2] * scale + 10.0)
                    else:
                        r = cls._clamp8(tall_base_rgb[0] + luma_shift + (6.0 if direction == "left" else -10.0))
                        g = cls._clamp8(tall_base_rgb[1] + luma_shift)
                        b = cls._clamp8(tall_base_rgb[2] + luma_shift + (-4.0 if direction == "left" else 14.0))

                    # Shoulder specular highlight on lit side
                    if direction == "left" and -0.78 <= nx <= -0.45 and -0.68 <= ny <= -0.42:
                        r = cls._clamp8(r + 48.0)
                        g = cls._clamp8(g + 48.0)
                        b = cls._clamp8(b + 42.0)

                    # Legitimate clear-glass same-hue faceted reflections (full_s065 style)
                    if inject_clear_facets and 0.15 <= ny <= 0.72 and abs(nx + 0.12) <= 0.35:
                        # Same-hue deeper violet glass refraction facet (L ~ 65)
                        r = cls._clamp8(tall_base_rgb[0] * 0.58)
                        g = cls._clamp8(tall_base_rgb[1] * 0.46)
                        b = cls._clamp8(tall_base_rgb[2] * 0.78)

                    # Wave 6 full_s055 / LASSO B2 dark maroon S-curved vertical interior stain
                    if inject_tall_stain and 34 <= y < 110:
                        # S-curve center meandering between x=96..106 inside [86, 122)
                        phase = (y - 34) / 76.0
                        center_x = 101.0 + 4.5 * (
                            1.0 if phase < 0.25 else (-1.0 if phase < 0.65 else 0.6)
                        ) * (1.0 - abs(phase - 0.5))
                        dist_x = abs(x - center_x)
                        if dist_x <= 2.6:
                            r, g, b = stain_rgb
                        elif dist_x <= 4.4:
                            # Anti-aliased reddish-magenta transition fringe
                            t_f = (dist_x - 2.6) / 1.8
                            r = cls._clamp8(stain_rgb[0] * (1.0 - t_f) + r * t_f + 16.0 * (1.0 - t_f))
                            g = cls._clamp8(stain_rgb[1] * (1.0 - t_f) + g * t_f * 0.68)
                            b = cls._clamp8(stain_rgb[2] * (1.0 - t_f) + b * t_f * 0.85)

                    px[o4 : o4 + 4] = bytes((r, g, b, alpha))

        masks = {
            "bottle_round": bytes(m_round),
            "bottle_tall": bytes(m_tall),
            "wood_shelf": bytes(m_shelf),
        }
        bboxes = {
            "bottle_round": (rb_cx - rb_r, rb_cy - rb_r, rb_cx + rb_r + 1, min(sy0, rb_cy + rb_r + 1)),
            "bottle_tall": (tx0, ty0, tx1, ty1),
            "wood_shelf": (sx0, sy0, sx1, sy1),
        }
        return RgbaImage(width=w, height=h, pixels=bytes(px)), masks, bboxes, bytes(lasso_tall)

    @staticmethod
    def _measure_bottle_stats(
        img: RgbaImage,
        mask: bytes,
        bbox: tuple[int, int, int, int],
    ) -> dict[str, Any]:
        w = img.width
        px = img.pixels
        bx0, by0, bx1, by1 = bbox
        mid_x = 0.5 * (bx0 + bx1)
        min_luma = 999.0
        row_drops: list[float] = []
        l_sum = r_sum = 0.0
        l_n = r_n = 0
        sr = sg = sb = 0.0
        total = 0
        for y in range(by0, by1):
            row_l: list[float] = []
            for x in range(bx0, bx1):
                idx = y * w + x
                if mask[idx] == 0:
                    continue
                o4 = idx * 4
                if px[o4 + 3] == 0:
                    continue
                rr, gg, bb = float(px[o4]), float(px[o4 + 1]), float(px[o4 + 2])
                luma = 0.299 * rr + 0.587 * gg + 0.114 * bb
                row_l.append(luma)
                if luma < min_luma:
                    min_luma = luma
                sr += rr
                sg += gg
                sb += bb
                total += 1
                if (x + 0.5) < mid_x:
                    l_sum += luma
                    l_n += 1
                else:
                    r_sum += luma
                    r_n += 1
            if len(row_l) >= 3:
                row_drops.append((sum(row_l) / len(row_l)) - min(row_l))
        return {
            "min_luma": min_luma,
            "mean_min_luma_drop": sum(row_drops) / max(1, len(row_drops)),
            "left_minus_right_luma": (l_sum / max(1, l_n)) - (r_sum / max(1, r_n)),
            "mean_rgb": (sr / max(1, total), sg / max(1, total), sb / max(1, total)),
        }

    @staticmethod
    def _apothecary_plan(
        *,
        global_prompt: str = "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景",
        b2_prompt: str = "",
    ) -> Any:
        return build_scene_cohesion_plan(
            global_prompt,
            [
                SceneObjectInput(
                    object_id="bottle_round",
                    name="丸いガラスの薬瓶",
                    prompt="",
                    color="#3FA9A6",
                    layer_id="layer_bottle_round",
                ),
                SceneObjectInput(
                    object_id="bottle_tall",
                    name="細長いガラスの薬瓶",
                    prompt=b2_prompt,
                    color="#7E6BC4",
                    layer_id="layer_bottle_tall",
                ),
                SceneObjectInput(
                    object_id="wood_shelf",
                    name="木の棚",
                    prompt="",
                    color="#9C6B3F",
                    layer_id="layer_shelf",
                ),
            ],
        )

    def test_full_s055_dark_maroon_center_stain_repaired_preserving_lighting_hue_and_boundaries(
        self,
    ) -> None:
        img, masks, bboxes, _ = self._build_apothecary_rendered_scene(
            direction="left",
            inject_tall_stain=True,
            stain_rgb=(36, 2, 19),
        )
        plan = self._apothecary_plan()

        before = self._measure_bottle_stats(img, masks["bottle_tall"], bboxes["bottle_tall"])
        self.assertLess(before["min_luma"], 20.0)
        self.assertGreater(before["mean_min_luma_drop"], 60.0)

        repaired = suppress_translucent_glass_interior_stain(img, masks, bboxes, plan)
        repaired_auto = suppress_translucent_glass_interior_stain(img, masks, None, plan)
        self.assertEqual(repaired.pixels, repaired_auto.pixels)

        after = self._measure_bottle_stats(repaired, masks["bottle_tall"], bboxes["bottle_tall"])
        # Central dark maroon stain completely eliminated into smooth translucent violet glass
        self.assertGreater(after["min_luma"], 90.0)
        self.assertLess(after["mean_min_luma_drop"], 30.0)
        # Warm-left directional polarity & violet base hue strictly preserved
        self.assertGreater(after["left_minus_right_luma"], 20.0)
        mean_rgb_int = tuple(int(round(c)) for c in after["mean_rgb"])
        self.assertEqual(describe_rgb_color_name(mean_rgb_int), "violet purple")

        # Shoulder specular highlight on lit left edge strictly preserved
        spec_before = img.get_pixel(92, 40)
        spec_after = repaired.get_pixel(92, 40)
        self.assertEqual(spec_after, spec_before)

        # Strictly 0 changed pixels outside bottle_tall mask and exact alpha everywhere
        bpx = img.pixels
        rpx = repaired.pixels
        for idx in range(img.width * img.height):
            o4 = idx * 4
            self.assertEqual(rpx[o4 + 3], bpx[o4 + 3])
            if masks["bottle_tall"][idx] == 0:
                self.assertEqual(rpx[o4 : o4 + 4], bpx[o4 : o4 + 4])

    def test_frosted_lasso_b2_stain_repaired_with_zero_outside_lasso_leak(self) -> None:
        img, masks, bboxes, lasso = self._build_apothecary_rendered_scene(
            direction="left",
            inject_tall_stain=True,
            stain_rgb=(19, 0, 5),  # Wave 6 LASSO B2 L=6.0 maroon-black core
        )
        plan_frosted = self._apothecary_plan(b2_prompt="すりガラス")
        repaired = suppress_translucent_glass_interior_stain(
            img,
            masks,
            bboxes,
            plan_frosted,
            region_mask_weights=lasso,
        )
        after = self._measure_bottle_stats(repaired, masks["bottle_tall"], bboxes["bottle_tall"])
        self.assertGreater(after["min_luma"], 85.0)
        self.assertLess(after["mean_min_luma_drop"], 30.0)

        # Strictly 0 bytes mutated outside lasso and exact straight alpha preservation
        bpx = img.pixels
        rpx = repaired.pixels
        for idx, lv in enumerate(lasso):
            o4 = idx * 4
            self.assertEqual(rpx[o4 + 3], bpx[o4 + 3])
            if lv == 0:
                self.assertEqual(rpx[o4 : o4 + 4], bpx[o4 : o4 + 4])

    def test_zero_effect_on_legitimate_shadows_clear_facets_wood_round_flask_and_excluded_glass(
        self,
    ) -> None:
        # 1. Legitimate cool-right deep shadow on left edge + wood knot + round flask dark potion
        img_cool, masks, bboxes, _ = self._build_apothecary_rendered_scene(
            direction="right",
            inject_tall_stain=False,
            inject_cool_shadow=True,
            inject_wood_dark_spot=True,
            inject_round_potion=True,
        )
        plan_cool = self._apothecary_plan(global_prompt="右から冷たい光が差し込む")
        out_cool = suppress_translucent_glass_interior_stain(img_cool, masks, bboxes, plan_cool)
        self.assertEqual(out_cool.pixels, img_cool.pixels)

        # 2. Legitimate warm-left clear glass faceted reflections (full_s065 style)
        img_facets, masks_f, bboxes_f, _ = self._build_apothecary_rendered_scene(
            direction="left",
            inject_tall_stain=False,
            inject_clear_facets=True,
        )
        plan_warm = self._apothecary_plan()
        out_facets = suppress_translucent_glass_interior_stain(img_facets, masks_f, bboxes_f, plan_warm)
        self.assertEqual(out_facets.pixels, img_facets.pixels)

        # 3. Excluded glass overrides (stained, opaque, cracked) -> 0 bytes changed even with dark spot
        img_stained, masks_s, bboxes_s, _ = self._build_apothecary_rendered_scene(
            direction="left",
            inject_tall_stain=True,
        )
        for ov_prompt in ("stained glass", "opaque glass", "cracked glass"):
            with self.subTest(override=ov_prompt):
                plan_ov = self._apothecary_plan(b2_prompt=ov_prompt)
                out_ov = suppress_translucent_glass_interior_stain(
                    img_stained, masks_s, bboxes_s, plan_ov
                )
                self.assertEqual(out_ov.pixels, img_stained.pixels)

        # 4. Genuinely dark obsidian/smoke glass bottle (median luma < 64) -> 0 bytes changed
        img_dark, masks_d, bboxes_d, _ = self._build_apothecary_rendered_scene(
            tall_base_rgb=(36, 34, 52),
            direction="left",
            inject_tall_stain=True,
            stain_rgb=(18, 2, 10),
        )
        out_dark = suppress_translucent_glass_interior_stain(img_dark, masks_d, bboxes_d, plan_warm)
        self.assertEqual(out_dark.pixels, img_dark.pixels)

    def test_hue_agnostic_teal_emerald_and_colorless_glass_stain_repair(self) -> None:
        cases = (
            ("teal_glass_maroon_stain", (74, 174, 168), (42, 8, 16)),
            ("emerald_glass_purple_stain", (66, 172, 114), (44, 6, 48)),
            ("colorless_glass_maroon_stain", (206, 208, 212), (46, 4, 18)),
            ("colorless_glass_pitch_crack", (206, 208, 212), (8, 8, 10)),
        )
        plan = self._apothecary_plan(b2_prompt="すりガラス")
        for label, base_rgb, stain_rgb in cases:
            with self.subTest(case=label):
                img, masks, bboxes, _ = self._build_apothecary_rendered_scene(
                    tall_base_rgb=base_rgb,
                    direction="left",
                    inject_tall_stain=True,
                    stain_rgb=stain_rgb,
                )
                before = self._measure_bottle_stats(img, masks["bottle_tall"], bboxes["bottle_tall"])
                self.assertLess(before["min_luma"], 30.0)
                repaired = suppress_translucent_glass_interior_stain(img, masks, bboxes, plan)
                after = self._measure_bottle_stats(repaired, masks["bottle_tall"], bboxes["bottle_tall"])
                self.assertGreater(after["min_luma"], 90.0)
                self.assertLess(after["mean_min_luma_drop"], 30.0)

    def test_numpy_stdlib_0_lsb_parity_and_validation(self) -> None:
        img_stain, masks, bboxes, lasso = self._build_apothecary_rendered_scene(
            direction="left",
            inject_tall_stain=True,
            stain_rgb=(36, 2, 19),
        )
        img_clean, _, _, _ = self._build_apothecary_rendered_scene(
            direction="right",
            inject_tall_stain=False,
            inject_cool_shadow=True,
        )
        plan_warm = self._apothecary_plan()
        plan_frosted = self._apothecary_plan(b2_prompt="すりガラス")
        plan_cool = self._apothecary_plan(global_prompt="右から冷たい光が差し込む")

        parity_cases = (
            (img_stain, bboxes, plan_warm, None),
            (img_stain, None, plan_warm, None),
            (img_stain, bboxes, plan_frosted, lasso),
            (img_clean, bboxes, plan_cool, None),
        )
        for im, bb, pl, rm in parity_cases:
            out_std = suppress_translucent_glass_interior_stain(
                im, masks, bb, pl, region_mask_weights=rm, use_numpy=False
            )
            out_np = suppress_translucent_glass_interior_stain(
                im, masks, bb, pl, region_mask_weights=rm, use_numpy=True
            )
            self.assertEqual(out_np.pixels, out_std.pixels)

        # Input validation
        with self.assertRaises(ValueError):
            suppress_translucent_glass_interior_stain(
                img_stain, {"bottle_tall": b"\xff"}, bboxes, plan_warm
            )
        with self.assertRaises(ValueError):
            suppress_translucent_glass_interior_stain(
                img_stain, masks, bboxes, plan_warm, region_mask_weights=b"\xff"
            )

    def test_diffusers_engine_glass_stain_guard_wiring_preserves_wood_and_outside_lasso(
        self,
    ) -> None:
        from server.inference.diffusers_engine import _apply_scene_cohesion_glass_stain_guard

        img, masks, bboxes, lasso = self._build_apothecary_rendered_scene(
            direction="left",
            inject_tall_stain=True,
            inject_wood_dark_spot=True,
        )
        plan = self._apothecary_plan(b2_prompt="すりガラス")
        w, h = img.width, img.height
        materials = [
            MaterialSpec(
                id="bottle_round",
                name="丸いガラスの薬瓶",
                prompt="",
                color="#3FA9A6",
                palette_colors=("#3FA9A6",),
                opacity=1.0,
                mask_image=RgbaImage.blank(w, h),
                mask_weights=masks["bottle_round"],
            ),
            MaterialSpec(
                id="bottle_tall",
                name="細長いガラスの薬瓶",
                prompt="すりガラス",
                color="#7E6BC4",
                palette_colors=("#7E6BC4",),
                opacity=1.0,
                mask_image=RgbaImage.blank(w, h),
                mask_weights=masks["bottle_tall"],
            ),
            MaterialSpec(
                id="wood_shelf",
                name="木の棚",
                prompt="",
                color="#9C6B3F",
                palette_colors=("#9C6B3F",),
                opacity=1.0,
                mask_image=RgbaImage.blank(w, h),
                mask_weights=masks["wood_shelf"],
            ),
        ]
        repaired = _apply_scene_cohesion_glass_stain_guard(
            img, materials, plan, region_mask_weights=lasso
        )
        after = self._measure_bottle_stats(repaired, masks["bottle_tall"], bboxes["bottle_tall"])
        self.assertGreater(after["min_luma"], 90.0)
        # Wood dark spot & all outside-lasso pixels remain 100% byte-identical
        for idx, lv in enumerate(lasso):
            if lv == 0:
                o4 = idx * 4
                self.assertEqual(repaired.pixels[o4 : o4 + 4], img.pixels[o4 : o4 + 4])


if __name__ == "__main__":
    unittest.main()
