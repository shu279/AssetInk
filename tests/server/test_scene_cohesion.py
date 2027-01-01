"""Unit tests for Issue #156 scene lighting & cross-layer cohesion (`server/inference/scene_cohesion.py`)."""

from __future__ import annotations

import json
import unittest

from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    GlobalReferenceCue,
    SceneObjectInput,
    build_scene_cohesion_plan,
    describe_rgb_color_name,
    estimate_clip_token_count,
    extract_global_reference_cue,
    fit_prompt_to_clip_budget,
    parse_object_category_profile,
    parse_scene_lighting_profile,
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


if __name__ == "__main__":
    unittest.main()
