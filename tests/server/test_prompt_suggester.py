"""Unit & concurrency tests for `server/inference/prompt_suggester.py` (Issue #158)."""

from __future__ import annotations

import json
import threading
import time
import unittest
from typing import Any

from server.inference.base import EngineLoadError
from server.inference.prompt_suggester import (
    DEFAULT_LLM_MODEL_ID,
    ISSUE_158_SYSTEM_PROMPT,
    LLM_OVERSAMPLE_COUNT,
    SUGGESTION_COUNT,
    GpuShareArbitrator,
    HeuristicLocalPromptSuggester,
    LocalTransformersPromptSuggester,
    LocalTransformersSuggesterConfig,
    PromptSuggestionRequest,
    PromptSuggestionResult,
    build_suggestion_messages,
    create_prompt_suggester,
    detect_target_language,
    evaluate_suggestion_quality,
    has_contradiction,
    has_dangling_japanese_particle,
    has_non_cp932_cjk_ideograph,
    is_duplicate_or_paraphrase,
    parse_llm_suggestion_json,
    parse_llm_suggestions_with_repair,
    sanitize_and_select_suggestions,
)


class _FakeClock:
    def __init__(self, start_ms: float = 1000.0) -> None:
        self._lock = threading.Lock()
        self._now = start_ms

    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, delta_ms: float) -> float:
        with self._lock:
            self._now += delta_ms
            return self._now


class _FakeTokenizer:
    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        self.last_messages = list(messages)
        return f"SYSTEM:{messages[0]['content']}\nUSER:{messages[1]['content']}"


class _FakeLocalModel:
    def __init__(self, output_text: str, *, commit_hash: str | None = None) -> None:
        self.output_text = output_text
        self._commit_hash = commit_hash
        self.prompts_seen: list[str] = []

    def generate_text(self, prompt_text: str, *, max_new_tokens: int = 96) -> str:
        self.prompts_seen.append(prompt_text)
        return self.output_text


class TestPromptSuggestionContracts(unittest.TestCase):
    """Data contracts, language detection, JSON parser, and conflict rules."""

    def test_request_validation_and_roundtrip(self) -> None:
        req = PromptSuggestionRequest.from_dict(
            {
                "field_kind": "material",
                "current_text": "厚手のガラス",
                "material_name": "薬瓶",
                "global_style": "淡い水彩画",
                "previous_suggestions": ["厚手のガラス", "コルクの栓", "手書きのラベル"],
                "user_language": "ja",
                "request_id": "req-158-1",
            }
        )
        self.assertEqual(req.field_kind, "material")
        self.assertEqual(req.resolved_language(), "ja")
        self.assertEqual(req.to_dict()["request_id"], "req-158-1")

        with self.assertRaises(ValueError):
            PromptSuggestionRequest(field_kind="negative")
        with self.assertRaises(TypeError):
            PromptSuggestionRequest(field_kind="material", previous_suggestions="not-a-list")  # type: ignore[arg-type]

    def test_result_enforces_exact_three_distinct_strings(self) -> None:
        res = PromptSuggestionResult(
            suggestions=("厚手のガラス", "コルクの栓", "手書きのラベル"),
            language="ja",
            backend="heuristic",
            model_id="heuristic-local-v1",
            latency_ms=0.42,
            vram_mb=None,
        )
        self.assertEqual(len(res.to_dict()["suggestions"]), 3)
        self.assertIsNone(res.to_dict()["vram_mb"])
        self.assertFalse(res.json_repaired)
        self.assertIs(res.to_dict()["json_repaired"], False)

        with self.assertRaises(ValueError):
            PromptSuggestionResult(
                suggestions=("a", "b"),  # type: ignore[arg-type]
                language="en",
                backend="heuristic",
                model_id="m",
                latency_ms=0.1,
            )
        with self.assertRaises(ValueError):
            PromptSuggestionResult(
                suggestions=("thick glass", "Thick Glass", "cork"),
                language="en",
                backend="heuristic",
                model_id="m",
                latency_ms=0.1,
            )

    def test_language_resolution_follows_issue_158_priority(self) -> None:
        # 1. current_text wins over material_name and user_language
        self.assertEqual(
            detect_target_language("frosted glass", "薬瓶", "ja", field_kind="material"),
            "en",
        )
        self.assertEqual(
            detect_target_language("すりガラス", "potion bottle", "en", field_kind="material"),
            "ja",
        )
        # 2. When current_text is empty, material_name wins over user_language
        self.assertEqual(
            detect_target_language("", "薬瓶", "en", field_kind="material"),
            "ja",
        )
        self.assertEqual(
            detect_target_language("", "potion bottle", "ja", field_kind="material"),
            "en",
        )
        # 3. When both are empty (or global field empty), user_language decides
        self.assertEqual(
            detect_target_language("", "", "en-US", field_kind="global"),
            "en",
        )
        self.assertEqual(
            detect_target_language("", "", "ja-JP", field_kind="global"),
            "ja",
        )

    def test_contradiction_and_duplicate_detection(self) -> None:
        self.assertTrue(has_contradiction("澄んだガラス", "すりガラス"))
        self.assertTrue(has_contradiction("crystal clear glass", "frosted glass"))
        self.assertFalse(has_contradiction("表面の細かな凹凸", "すりガラス"))

        self.assertTrue(has_contradiction("花柄の刺繍", "無地の布"))
        self.assertTrue(has_contradiction("強いツヤ", "つや消しの塗装"))
        self.assertTrue(has_contradiction("半透明のヴェール", "不透明な陶器"))
        self.assertTrue(has_contradiction("写実的な油彩画", "淡い水彩画"))

        self.assertTrue(
            is_duplicate_or_paraphrase(
                "厚手のガラス",
                current_text="厚手のガラス、コルクの栓",
            )
        )
        self.assertTrue(
            is_duplicate_or_paraphrase(
                "厚手のガラス、底に小さな気泡",
                current_text="厚手のガラス",
            )
        )
        self.assertTrue(
            is_duplicate_or_paraphrase(
                "コルクの栓",
                current_text="厚手のガラス",
                previous_suggestions=("厚手のガラス", "コルクの栓", "手書きのラベル"),
            )
        )

    def test_strict_json_array_parser(self) -> None:
        self.assertEqual(
            parse_llm_suggestion_json('["厚手のガラス", "コルクの栓", "手書きのラベル"]'),
            ["厚手のガラス", "コルクの栓", "手書きのラベル"],
        )
        self.assertEqual(
            parse_llm_suggestion_json(
                '```json\n["tiny bubbles", "rounded lip", "heavy base"]\n```'
            ),
            ["tiny bubbles", "rounded lip", "heavy base"],
        )
        self.assertEqual(
            parse_llm_suggestion_json('Here are 3 ideas: ["a", "b", "c"] Enjoy!'),
            ["a", "b", "c"],
        )
        self.assertEqual(parse_llm_suggestion_json('{"not": "an array"}'), [])
        self.assertEqual(parse_llm_suggestion_json("not json at all"), [])

    def test_wave3_frosted_glass_bare_transparency_contradictions_and_allowed_details(
        self,
    ) -> None:
        # Exact Wave 3 Finding #1: bare `透明な` under `すりガラス`
        self.assertTrue(has_contradiction("薬瓶の透明な内側", "すりガラス"))
        self.assertTrue(
            has_contradiction("薬瓶の透明な内側", "すりガラス", material_name="薬瓶")
        )
        # Also caught when frosted glass is specified in material_name with empty current_text
        self.assertTrue(
            has_contradiction("薬瓶の透明な内側", "", material_name="すりガラスの小瓶")
        )

        jp_frosted_contexts = ("すりガラス", "曇りガラス")
        jp_clear_candidates = (
            "薬瓶の透明な内側",
            "透明のガラス肌",
            "透明感のある質感",
            "透き通る液面",
            "透き通った瓶",
            "クリアな表面",
        )
        for ctx in jp_frosted_contexts:
            for cand in jp_clear_candidates:
                with self.subTest(ctx=ctx, cand=cand):
                    self.assertTrue(has_contradiction(cand, ctx))

        en_frosted_contexts = ("frosted", "frosted glass", "etched glass", "sandblasted")
        en_clear_candidates = (
            "transparent inner wall",
            "crystal clear interior",
            "clear glass bottle neck",
            "crystal-clear finish",
            "see-through glass wall",
        )
        for ctx in en_frosted_contexts:
            for cand in en_clear_candidates:
                with self.subTest(ctx=ctx, cand=cand):
                    self.assertTrue(has_contradiction(cand, ctx))

        # Softly diffused / hazy frosted details MUST remain allowed
        for cand, ctx in (
            ("ぼんやり透ける液面", "すりガラス"),
            ("ぼんやり透ける", "曇りガラス"),
            ("表面の細かな凹凸", "すりガラス"),
            ("乾いたコルクの栓", "すりガラス"),
            ("softly diffused liquid glow", "frosted glass"),
            ("softly diffused", "etched glass"),
            ("fine sandblasted texture", "sandblasted"),
            ("半透明の柔らかい光", "すりガラス"),
            ("透明な色の重なり", "淡い水彩画"),
        ):
            with self.subTest(allowed_cand=cand, ctx=ctx):
                self.assertFalse(has_contradiction(cand, ctx))

    def test_wave3_glass_material_drift_rejected_while_accessories_allowed(
        self,
    ) -> None:
        # Exact Wave 3 Finding #2: glass -> ceramic / wood drift
        self.assertTrue(
            has_contradiction(
                "ceramic flask with gold accents",
                "thick blown glass",
                material_name="potion bottle",
            )
        )
        self.assertTrue(
            has_contradiction(
                "wooden vial with intricate carvings",
                "thick blown glass",
                material_name="potion bottle",
            )
        )

        # Glass in either current_text or material_name blocks conflicting primary vessel materials
        glass_contexts = (
            ("thick blown glass", "potion bottle"),
            ("すりガラス", "薬瓶"),
            ("", "ガラスの薬瓶"),
            ("", "吹き硝子の小瓶"),
            ("", "glass potion bottle"),
            ("faceted crystal", "amulet"),
        )
        conflicting_materials = (
            "ceramic flask with gold accents",
            "porcelain apothecary jar",
            "stoneware bottle body",
            "hand-thrown clay vial",
            "wooden vial with intricate carvings",
            "wood vial",
            "wooden flask",
            "plastic squeeze bottle",
            "metallic bottle",
            "metallic flask with brass clasp",
            "brushed metallic surface",
            "陶器の薬瓶",
            "磁器の小瓶",
            "木製のボトル",
            "プラスチックの容器",
            "金属製の瓶",
        )
        for cur_text, mat_name in glass_contexts:
            for cand in conflicting_materials:
                with self.subTest(cur_text=cur_text, mat_name=mat_name, cand=cand):
                    self.assertTrue(
                        has_contradiction(cand, cur_text, material_name=mat_name)
                    )

        # Legitimate glass-bottle accessories MUST remain allowed
        allowed_accessories = (
            "cork stopper",
            "tapered cork stopper",
            "parchment label",
            "handwritten parchment label",
            "twine",
            "twine tied around the neck",
            "wax seal",
            "cracked red wax seal",
            "brass clasp",
            "slender metallic prong setting",
            "コルクの栓",
            "手書きのラベル",
            "首に巻いた麻紐",
            "赤い封蝋の跡",
            "細身の金属爪による留め具",
        )
        for cur_text, mat_name in glass_contexts:
            for cand in allowed_accessories:
                with self.subTest(cur_text=cur_text, mat_name=mat_name, allowed=cand):
                    self.assertFalse(
                        has_contradiction(cand, cur_text, material_name=mat_name)
                    )

    def test_symmetric_material_family_exclusivity_wood_and_fabric_lace(self) -> None:
        # Wood vs metal / glass / ceramic (both directions)
        for cand in (
            "metallic plate",
            "brushed steel body",
            "blown glass vessel",
            "ceramic glaze",
            "porcelain trim",
            "金属製の棚",
            "ガラスの板",
            "陶器製",
        ):
            with self.subTest(wood_reject=cand):
                self.assertTrue(
                    has_contradiction(cand, "weathered oak wood", material_name="shelf")
                )
                self.assertTrue(has_contradiction(cand, "", material_name="木の棚"))
        self.assertFalse(
            has_contradiction("flowing natural wood grain", "weathered oak wood")
        )
        self.assertFalse(
            has_contradiction("antique brass hinge", "weathered oak wood")
        )

        # Metal vs wood / glass / ceramic / fabric (and satin sheen is NOT satin fabric!)
        for cand in ("wooden blade", "blown glass", "ceramic pot", "silk cloth", "木製", "ガラス"):
            with self.subTest(metal_reject=cand):
                self.assertTrue(has_contradiction(cand, "brushed steel", material_name="sword"))
        self.assertFalse(
            has_contradiction("fine brushed satin sheen", "brushed steel", material_name="sword")
        )

        # Fabric / lace vs metal / stone / ceramic (both directions)
        for cand in (
            "metallic armor",
            "forged steel plate",
            "stone wall",
            "rough granite surface",
            "ceramic vase",
            "porcelain figurine",
            "金属板",
            "石材",
            "大理石",
            "陶器",
            "磁器",
        ):
            with self.subTest(fabric_reject=cand):
                self.assertTrue(
                    has_contradiction(cand, "delicate silk fabric", material_name="floral lace")
                )
                self.assertTrue(has_contradiction(cand, "", material_name="花柄レース"))
        for cand in (
            "sheer delicate openwork mesh",
            "fine floral thread embroidery",
            "scalloped lace border trim",
            "brass clasp",
        ):
            with self.subTest(fabric_allow=cand):
                self.assertFalse(
                    has_contradiction(cand, "delicate floral lace", material_name="lace")
                )

        # Stone / ceramic vs fabric / lace
        self.assertTrue(has_contradiction("delicate lace trim", "carved marble", material_name="pillar"))
        self.assertTrue(has_contradiction("silk fabric", "glazed ceramic", material_name="vase"))

        # Explicit multi-material context allows both mentioned materials while still blocking others
        self.assertFalse(
            has_contradiction("flowing wood grain", "oak cabinet with frosted glass door")
        )
        self.assertFalse(
            has_contradiction("softly diffused glass panel", "oak cabinet with frosted glass door")
        )
        self.assertTrue(
            has_contradiction("plastic frame", "oak cabinet with frosted glass door")
        )
        self.assertTrue(
            has_contradiction("ceramic body", "oak cabinet with frosted glass door")
        )

        # Explicit current_text overrides conflicting material_name constraint
        self.assertTrue(
            has_contradiction("花柄の刺繍", "無地", material_name="花柄レース")
        )

    def test_evaluate_suggestion_quality_detects_wave3_defects_and_passes_valid(
        self,
    ) -> None:
        # Wave 3 Finding #1: `jp_mat_edit_frosted_glass`
        req_frosted = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            user_language="ja",
        )
        q_bad_frosted = evaluate_suggestion_quality(
            req_frosted,
            ("表面の細かな凹凸", "薬瓶の透明な内側", "瓶の肩に広がる淡い反射"),
        )
        self.assertEqual(q_bad_frosted["contradiction_count"], 1)
        self.assertFalse(q_bad_frosted["passed"])

        q_good_frosted = evaluate_suggestion_quality(
            req_frosted,
            ("表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓"),
        )
        self.assertEqual(q_good_frosted["contradiction_count"], 0)
        self.assertTrue(q_good_frosted["passed"])

        # Wave 3 Finding #2: `en_mat_tap_thick_glass`
        req_glass = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="thick blown glass",
            user_language="en",
        )
        q_bad_glass = evaluate_suggestion_quality(
            req_glass,
            (
                "ceramic flask with gold accents",
                "wooden vial with intricate carvings",
                "tiny trapped air bubbles",
            ),
        )
        self.assertEqual(q_bad_glass["contradiction_count"], 2)
        self.assertFalse(q_bad_glass["passed"])

        q_good_glass = evaluate_suggestion_quality(
            req_glass,
            ("tapered cork stopper", "handwritten parchment label", "brass clasp"),
        )
        self.assertEqual(q_good_glass["contradiction_count"], 0)
        self.assertTrue(q_good_glass["passed"])

        # Material-name-only glass context with empty current_text
        req_mat_glass = PromptSuggestionRequest(
            field_kind="material",
            material_name="ガラスの薬瓶",
            current_text="",
            user_language="ja",
        )
        q_bad_mat = evaluate_suggestion_quality(
            req_mat_glass,
            ("陶器の薬瓶", "コルクの栓", "手書きのラベル"),
        )
        self.assertEqual(q_bad_mat["contradiction_count"], 1)
        self.assertFalse(q_bad_mat["passed"])

    def test_parse_llm_suggestions_with_repair_and_prose_rejection(self) -> None:
        # 1. Strict JSON -> json_repaired=False
        items, repaired = parse_llm_suggestions_with_repair(
            '["底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"]'
        )
        self.assertEqual(items, ["底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"])
        self.assertFalse(repaired)

        # 2. Single-quoted list literal -> json_repaired=True
        items, repaired = parse_llm_suggestions_with_repair(
            "['tiny trapped air bubbles', 'rounded bottle lip', 'refractive heavy base']"
        )
        self.assertEqual(
            items,
            ["tiny trapped air bubbles", "rounded bottle lip", "refractive heavy base"],
        )
        self.assertTrue(repaired)

        # 3. Trailing comma -> json_repaired=True
        items, repaired = parse_llm_suggestions_with_repair(
            '["表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓",]'
        )
        self.assertEqual(
            items,
            ["表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓"],
        )
        self.assertTrue(repaired)

        # 4. Smart quotes + Japanese commas -> json_repaired=True
        items, repaired = parse_llm_suggestions_with_repair(
            "[“底に小さな気泡”、“瓶口の丸い縁”、“コルクの栓”]"
        )
        self.assertEqual(items, ["底に小さな気泡", "瓶口の丸い縁", "コルクの栓"])
        self.assertTrue(repaired)

        # 5. Truncated array missing closing bracket -> json_repaired=True
        items, repaired = parse_llm_suggestions_with_repair(
            '["表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓"'
        )
        self.assertEqual(
            items,
            ["表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓"],
        )
        self.assertTrue(repaired)

        # 6. Clean numbered & bulleted lists (with or without short 1-line intro) -> json_repaired=True
        items, repaired = parse_llm_suggestions_with_repair(
            "1. 表面の細かな凹凸\n2. ぼんやり透ける液面\n3. 乾いたコルクの栓"
        )
        self.assertEqual(
            items,
            ["表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓"],
        )
        self.assertTrue(repaired)

        items, repaired = parse_llm_suggestions_with_repair(
            "Here are 3 suggestions:\n- tiny trapped air bubbles\n- **rounded bottle lip**\n- refractive heavy base"
        )
        self.assertEqual(
            items,
            ["tiny trapped air bubbles", "rounded bottle lip", "refractive heavy base"],
        )
        self.assertTrue(repaired)

        items, repaired = parse_llm_suggestions_with_repair(
            "・底に小さな気泡\n・瓶口の丸い縁\n・手書きのラベル"
        )
        self.assertEqual(items, ["底に小さな気泡", "瓶口の丸い縁", "手書きのラベル"])
        self.assertTrue(repaired)

        # 7. Clean quoted lines without surrounding brackets -> json_repaired=True
        items, repaired = parse_llm_suggestions_with_repair(
            '"tapered cork stopper",\n"handwritten parchment label",\n"brass clasp"'
        )
        self.assertEqual(
            items,
            ["tapered cork stopper", "handwritten parchment label", "brass clasp"],
        )
        self.assertTrue(repaired)

        # 8. Strict rejection of prose, explanations, and non-list JSON -> ([], False)
        rejected_inputs = (
            "",
            '{"not": "an array"}',
            "not json at all",
            "Sorry, I cannot output JSON.",
            "Frosted glass diffuses light softly.\nAvoid clear highlights.\nTry subtle grain instead.",
            (
                "1. Explanation: Use frosted grain because transparent glass clashes.\n"
                "2. Reason: A cork stopper matches the vintage apothecary look.\n"
                "3. Note: Keep the wording concise."
            ),
            (
                "1. 表面の細かな凹凸がおすすめです\n"
                "2. ぼんやり透ける液面にしてみてください\n"
                "3. 乾いたコルクの栓が良いと思います"
            ),
            (
                "- tiny trapped air bubbles\n"
                "- rounded bottle lip\n"
                "- refractive heavy base\n"
                "Hope these suggestions help with your illustration!"
            ),
        )
        for bad in rejected_inputs:
            with self.subTest(rejected=bad):
                got_items, got_repaired = parse_llm_suggestions_with_repair(bad)
                self.assertEqual(got_items, [])
                self.assertFalse(got_repaired)


class TestHeuristicLocalPromptSuggester(unittest.TestCase):
    """Offline JP+EN heuristic suggester covering all Issue #158 scenarios."""

    def setUp(self) -> None:
        self.suggester = HeuristicLocalPromptSuggester()
        self.suggester.load()

    def test_issue_158_japanese_potion_bottle_flow(self) -> None:
        # Step 1: Material name = 薬瓶, current_text = ""
        req1 = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="",
            user_language="ja",
        )
        res1 = self.suggester.suggest(req1)
        self.assertEqual(res1.suggestions, ("厚手のガラス", "コルクの栓", "手書きのラベル"))
        self.assertEqual(res1.language, "ja")
        self.assertEqual(res1.backend, "heuristic")
        self.assertIsNone(res1.vram_mb)
        self.assertTrue(evaluate_suggestion_quality(req1, res1.suggestions)["passed"])

        # Step 2: Tap 厚手のガラス -> 3 deeper non-duplicate follow-ups
        req2 = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="厚手のガラス",
            previous_suggestions=res1.suggestions,
            user_language="ja",
        )
        res2 = self.suggester.suggest(req2)
        self.assertEqual(
            res2.suggestions,
            ("底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"),
        )
        for chip in res2.suggestions:
            self.assertNotIn(chip, res1.suggestions)
        self.assertTrue(evaluate_suggestion_quality(req2, res2.suggestions)["passed"])

        # Step 3: Manually edit text to すりガラス -> frosted-glass-consistent details
        req3 = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            previous_suggestions=res2.suggestions,
            user_language="ja",
        )
        res3 = self.suggester.suggest(req3)
        self.assertEqual(
            res3.suggestions,
            ("表面の細かな凹凸", "ぼんやり透ける液面", "瓶の肩に広がる淡い反射"),
        )
        q3 = evaluate_suggestion_quality(req3, res3.suggestions)
        self.assertEqual(q3["contradiction_count"], 0)
        self.assertEqual(q3["duplicate_count"], 0)
        self.assertTrue(q3["passed"])

    def test_issue_158_japanese_global_prompt_flow(self) -> None:
        # Empty Global Prompt -> 3 distinct art styles without locking down an object/scene
        req1 = PromptSuggestionRequest(
            field_kind="global",
            current_text="",
            user_language="ja",
        )
        res1 = self.suggester.suggest(req1)
        self.assertEqual(
            res1.suggestions,
            ("淡い水彩画", "くっきりしたセル画", "写実的な油彩画"),
        )
        q1 = evaluate_suggestion_quality(req1, res1.suggestions)
        self.assertFalse(q1["empty_global_object_leak"])
        self.assertTrue(q1["passed"])

        # Tap 淡い水彩画 -> deepen paper grain / pigment edges / translucent washes
        req2 = PromptSuggestionRequest(
            field_kind="global",
            current_text="淡い水彩画",
            previous_suggestions=res1.suggestions,
            user_language="ja",
        )
        res2 = self.suggester.suggest(req2)
        self.assertEqual(
            res2.suggestions,
            ("紙の細かな繊維", "輪郭ににじむ絵の具", "透明な色の重なり"),
        )
        self.assertTrue(evaluate_suggestion_quality(req2, res2.suggestions)["passed"])

    def test_english_material_and_global_flows(self) -> None:
        mat_req1 = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="",
            user_language="en",
        )
        mat_res1 = self.suggester.suggest(mat_req1)
        self.assertEqual(mat_res1.language, "en")
        self.assertEqual(len(mat_res1.suggestions), 3)
        self.assertTrue(evaluate_suggestion_quality(mat_req1, mat_res1.suggestions)["passed"])

        mat_req2 = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="frosted glass",
            previous_suggestions=mat_res1.suggestions,
            user_language="en",
        )
        mat_res2 = self.suggester.suggest(mat_req2)
        self.assertEqual(mat_res2.language, "en")
        q_mat2 = evaluate_suggestion_quality(mat_req2, mat_res2.suggestions)
        self.assertEqual(q_mat2["contradiction_count"], 0)
        self.assertTrue(q_mat2["passed"])

        glob_req1 = PromptSuggestionRequest(
            field_kind="global",
            current_text="",
            user_language="en",
        )
        glob_res1 = self.suggester.suggest(glob_req1)
        self.assertEqual(glob_res1.language, "en")
        self.assertTrue(evaluate_suggestion_quality(glob_req1, glob_res1.suggestions)["passed"])

        glob_req2 = PromptSuggestionRequest(
            field_kind="global",
            current_text=glob_res1.suggestions[0],
            previous_suggestions=glob_res1.suggestions,
            user_language="en",
        )
        glob_res2 = self.suggester.suggest(glob_req2)
        self.assertEqual(glob_res2.language, "en")
        self.assertTrue(evaluate_suggestion_quality(glob_req2, glob_res2.suggestions)["passed"])

    def test_global_style_harmonizes_material_suggestions(self) -> None:
        req_plain = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="",
            global_style="",
            user_language="ja",
        )
        req_watercolor = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="",
            global_style="淡い水彩画",
            user_language="ja",
        )
        res_plain = self.suggester.suggest(req_plain)
        res_wc = self.suggester.suggest(req_watercolor)
        self.assertNotEqual(res_plain.suggestions, res_wc.suggestions)
        self.assertTrue(any("水彩" in s for s in res_wc.suggestions))
        self.assertTrue(evaluate_suggestion_quality(req_watercolor, res_wc.suggestions)["passed"])

    def test_multi_turn_iterative_tapping_never_duplicates_or_exhausts(self) -> None:
        for field_kind, mat_name, lang in (
            ("material", "薬瓶", "ja"),
            ("material", "未知の古代装置", "ja"),
            ("material", "steampunk compass", "en"),
            ("global", "", "ja"),
            ("global", "", "en"),
        ):
            with self.subTest(field_kind=field_kind, mat_name=mat_name, lang=lang):
                current_text = ""
                prev_all: list[str] = []
                sep = "、" if lang == "ja" else ", "
                for _turn in range(6):
                    req = PromptSuggestionRequest(
                        field_kind=field_kind,
                        material_name=mat_name,
                        current_text=current_text,
                        previous_suggestions=tuple(prev_all[-6:]),
                        user_language=lang,
                    )
                    res = self.suggester.suggest(req)
                    self.assertEqual(len(res.suggestions), SUGGESTION_COUNT)
                    qual = evaluate_suggestion_quality(req, res.suggestions)
                    self.assertTrue(qual["passed"], f"Failed quality check on turn: {qual} -> {res.suggestions}")
                    # Simulate user tapping first chip
                    picked = res.suggestions[0]
                    current_text = f"{current_text}{sep}{picked}" if current_text else picked
                    prev_all.extend(res.suggestions)


class TestLocalTransformersPromptSuggester(unittest.TestCase):
    """Tests for local HF causal LM backend using injected mocks (0 downloads, 0 network)."""

    def test_prompt_template_uses_exact_issue_158_instructions(self) -> None:
        req = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            global_style="淡い水彩画",
            current_text="厚手のガラス",
            previous_suggestions=("厚手のガラス", "コルクの栓", "手書きのラベル"),
            user_language="ja",
        )
        msgs = build_suggestion_messages(req)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[0]["content"], ISSUE_158_SYSTEM_PROMPT)
        payload = json.loads(msgs[1]["content"])
        self.assertEqual(payload["field_kind"], "material")
        self.assertEqual(payload["material_name"], "薬瓶")
        self.assertEqual(payload["global_style"], "淡い水彩画")
        self.assertEqual(payload["target_language"], "ja")

    def test_valid_llm_json_returned_without_fallback(self) -> None:
        tok = _FakeTokenizer()
        sha = "a" * 40
        model = _FakeLocalModel(
            '["底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"]',
            commit_hash=sha,
        )
        cfg = LocalTransformersSuggesterConfig(
            model_id=DEFAULT_LLM_MODEL_ID,
            device="cpu",
            dtype="bf16",
            enforce_gpu_policy=False,
        )
        sug = LocalTransformersPromptSuggester(cfg, model=model, tokenizer=tok)
        load_info = sug.load()
        self.assertEqual(sug.load_count, 1)
        self.assertEqual(load_info["model_revision"], sha)
        self.assertIsNone(load_info["vram_mb"])

        req = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="厚手のガラス",
            user_language="ja",
        )
        res = sug.suggest(req)
        self.assertEqual(res.backend, "transformers")
        self.assertFalse(res.fallback_used)
        self.assertFalse(res.json_repaired)
        self.assertEqual(res.model_revision, sha)
        self.assertEqual(
            res.suggestions,
            ("底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"),
        )
        self.assertIsNotNone(tok.last_messages)
        self.assertEqual(tok.last_messages[0]["content"], ISSUE_158_SYSTEM_PROMPT)

    def test_malformed_or_contradictory_llm_output_sanitized_with_fallback(self) -> None:
        tok = _FakeTokenizer()
        # Contains 1 valid item, 1 contradiction ("澄んだガラス" vs "すりガラス"), 1 duplicate, 1 explanation
        raw = json.dumps(
            [
                "表面の細かな凹凸",
                "澄んだガラス",
                "すりガラス",
                "説明: これはガラスの質感について解説する長すぎる文章です",
            ],
            ensure_ascii=False,
        )
        model = _FakeLocalModel(raw)
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)
        sug = LocalTransformersPromptSuggester(cfg, model=model, tokenizer=tok)
        sug.load()

        req = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            user_language="ja",
        )
        res = sug.suggest(req)
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.suggestions[0], "表面の細かな凹凸")
        self.assertEqual(len(res.suggestions), 3)
        qual = evaluate_suggestion_quality(req, res.suggestions)
        self.assertTrue(qual["passed"], f"Fallback result failed quality: {qual} -> {res.suggestions}")

    def test_completely_broken_llm_output_falls_back_cleanly(self) -> None:
        tok = _FakeTokenizer()
        model = _FakeLocalModel("Sorry, I cannot output JSON.")
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)
        sug = LocalTransformersPromptSuggester(cfg, model=model, tokenizer=tok)
        sug.load()

        req = PromptSuggestionRequest(field_kind="global", current_text="", user_language="en")
        res = sug.suggest(req)
        self.assertTrue(res.fallback_used)
        self.assertEqual(res.fallback_reason, "empty_or_invalid_llm_output")
        self.assertEqual(len(res.suggestions), 3)
        self.assertTrue(evaluate_suggestion_quality(req, res.suggestions)["passed"])

    def test_suggest_before_load_raises_engine_load_error(self) -> None:
        sug = create_prompt_suggester(
            "transformers",
            config=LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False),
        )
        with self.assertRaises(EngineLoadError):
            sug.suggest(PromptSuggestionRequest(field_kind="global", current_text=""))

    def test_build_suggestion_messages_includes_material_constraints_and_valid_json(
        self,
    ) -> None:
        req_frosted = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            user_language="ja",
        )
        msgs_jp = build_suggestion_messages(req_frosted)
        self.assertEqual(msgs_jp[0]["content"], ISSUE_158_SYSTEM_PROMPT)
        payload_jp = json.loads(msgs_jp[1]["content"])
        self.assertEqual(payload_jp["target_language"], "ja")
        self.assertEqual(payload_jp["max_phrase_length"], 36)
        self.assertIn("output_format", payload_jp)
        joined_jp = " ".join(payload_jp["constraints"])
        self.assertIn("すりガラス", joined_jp)
        self.assertIn("透明な", joined_jp)
        self.assertIn("ガラス", joined_jp)

        req_glass = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="thick blown glass",
            user_language="en",
        )
        msgs_en = build_suggestion_messages(req_glass)
        self.assertEqual(msgs_en[0]["content"], ISSUE_158_SYSTEM_PROMPT)
        payload_en = json.loads(msgs_en[1]["content"])
        self.assertEqual(payload_en["target_language"], "en")
        joined_en = " ".join(payload_en["constraints"]).lower()
        self.assertIn("glass", joined_en)
        self.assertIn("ceramic", joined_en)
        self.assertIn("cork stopper", joined_en)

        req_global = PromptSuggestionRequest(
            field_kind="global",
            current_text="",
            user_language="en",
        )
        payload_glob = json.loads(build_suggestion_messages(req_global)[1]["content"])
        self.assertIn("art styles", " ".join(payload_glob["constraints"]).lower())

    def test_local_llm_json_repaired_flag_and_wave3_sanitization(self) -> None:
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)

        # 1. Single-quoted / trailing-comma / numbered-list outputs recover cleanly WITHOUT fallback
        for label, raw_output, req in (
            (
                "single_quoted_en",
                "['tapered cork stopper', 'handwritten parchment label', 'brass clasp']",
                PromptSuggestionRequest(
                    field_kind="material",
                    material_name="potion bottle",
                    current_text="thick blown glass",
                    user_language="en",
                ),
            ),
            (
                "trailing_comma_jp",
                '["表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓",]',
                PromptSuggestionRequest(
                    field_kind="material",
                    material_name="薬瓶",
                    current_text="すりガラス",
                    user_language="ja",
                ),
            ),
            (
                "numbered_list_jp",
                "1. 表面の細かな凹凸\n2. ぼんやり透ける液面\n3. 乾いたコルクの栓",
                PromptSuggestionRequest(
                    field_kind="material",
                    material_name="薬瓶",
                    current_text="すりガラス",
                    user_language="ja",
                ),
            ),
            (
                "bulleted_list_en",
                "- tiny trapped air bubbles\n- rounded bottle lip\n- refractive heavy base",
                PromptSuggestionRequest(
                    field_kind="material",
                    material_name="potion bottle",
                    current_text="thick blown glass",
                    user_language="en",
                ),
            ),
        ):
            with self.subTest(case=label):
                sug = LocalTransformersPromptSuggester(
                    cfg,
                    model=_FakeLocalModel(raw_output),
                    tokenizer=_FakeTokenizer(),
                )
                sug.load()
                res = sug.suggest(req)
                self.assertFalse(res.fallback_used)
                self.assertTrue(res.json_repaired)
                self.assertIs(res.to_dict()["json_repaired"], True)
                qual = evaluate_suggestion_quality(req, res.suggestions)
                self.assertTrue(qual["passed"], f"{label} failed quality: {qual}")

        # 2. Wave 3 Finding #1 end-to-end: bare `透明な` rejected & replaced cleanly
        req_w3_jp = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            user_language="ja",
        )
        sug_w3_jp = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(
                '["表面の細かな凹凸", "薬瓶の透明な内側", "乾いたコルクの栓"]'
            ),
            tokenizer=_FakeTokenizer(),
        )
        sug_w3_jp.load()
        res_w3_jp = sug_w3_jp.suggest(req_w3_jp)
        self.assertFalse(res_w3_jp.json_repaired)
        self.assertTrue(res_w3_jp.fallback_used)
        self.assertEqual(res_w3_jp.fallback_reason, "partial_llm_output_2_of_3")
        self.assertNotIn("薬瓶の透明な内側", res_w3_jp.suggestions)
        self.assertEqual(res_w3_jp.suggestions[:2], ("表面の細かな凹凸", "乾いたコルクの栓"))
        self.assertTrue(evaluate_suggestion_quality(req_w3_jp, res_w3_jp.suggestions)["passed"])

        # 3. Wave 3 Finding #2 end-to-end: ceramic & wood material drift rejected & replaced cleanly
        req_w3_en = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="thick blown glass",
            user_language="en",
        )
        sug_w3_en = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(
                json.dumps(
                    [
                        "ceramic flask with gold accents",
                        "wooden vial with intricate carvings",
                        "tiny trapped air bubbles",
                    ]
                )
            ),
            tokenizer=_FakeTokenizer(),
        )
        sug_w3_en.load()
        res_w3_en = sug_w3_en.suggest(req_w3_en)
        self.assertFalse(res_w3_en.json_repaired)
        self.assertTrue(res_w3_en.fallback_used)
        self.assertEqual(res_w3_en.fallback_reason, "partial_llm_output_1_of_3")
        self.assertEqual(res_w3_en.suggestions[0], "tiny trapped air bubbles")
        for bad in ("ceramic flask with gold accents", "wooden vial with intricate carvings"):
            self.assertNotIn(bad, res_w3_en.suggestions)
        self.assertTrue(evaluate_suggestion_quality(req_w3_en, res_w3_en.suggestions)["passed"])

        # 4. Wrong-language LLM output is rejected so returned suggestions match target_language
        sug_wrong_lang = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(
                '["tiny trapped air bubbles", "rounded bottle lip", "cork stopper"]'
            ),
            tokenizer=_FakeTokenizer(),
        )
        sug_wrong_lang.load()
        res_wrong_lang = sug_wrong_lang.suggest(req_w3_jp)
        self.assertTrue(res_wrong_lang.fallback_used)
        self.assertEqual(res_wrong_lang.fallback_reason, "empty_or_invalid_llm_output")
        qual_lang = evaluate_suggestion_quality(req_w3_jp, res_wrong_lang.suggestions)
        self.assertTrue(qual_lang["language_match"])
        self.assertTrue(qual_lang["passed"])

    def test_qwen3b_placeholder_stripping_bare_rejection_and_glossy_on_frosted(
        self,
    ) -> None:
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)

        # 0. Prompt instructions must not provide copyable placeholder arrays
        req_jp_bottle = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="",
            user_language="ja",
        )
        jp_payload = json.loads(build_suggestion_messages(req_jp_bottle)[1]["content"])
        self.assertNotIn('["案1", "案2", "案3"]', jp_payload["output_format"])

        req_en_bottle = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="",
            user_language="en",
        )
        en_payload = json.loads(build_suggestion_messages(req_en_bottle)[1]["content"])
        self.assertNotIn('["idea 1", "idea 2", "idea 3"]', en_payload["output_format"])

        # 1. Strip leading placeholder/numbering prefixes cleanly without fallback
        prefixed_raw = json.dumps(
            [
                "案1:薬瓶の細かい刻印",
                "案2：薄く曇った薬瓶の底",
                "候補1: 乾いたコルクの栓",
            ],
            ensure_ascii=False,
        )
        sug_prefixed = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(prefixed_raw),
            tokenizer=_FakeTokenizer(),
        )
        sug_prefixed.load()
        res_prefixed = sug_prefixed.suggest(req_jp_bottle)
        self.assertFalse(res_prefixed.fallback_used)
        self.assertEqual(
            res_prefixed.suggestions,
            ("薬瓶の細かい刻印", "薄く曇った薬瓶の底", "乾いたコルクの栓"),
        )

        # Also check 1., 1), -, ・ prefixes via sanitize_and_select_suggestions
        bullet_cleaned, fb_used, _ = sanitize_and_select_suggestions(
            ["1. 厚手のガラス", "1) コルクの栓", "- 手書きのラベル"],
            req_jp_bottle,
        )
        self.assertFalse(fb_used)
        self.assertEqual(bullet_cleaned, ("厚手のガラス", "コルクの栓", "手書きのラベル"))

        dot_cleaned, fb_dot, _ = sanitize_and_select_suggestions(
            ["・底に小さな気泡", "2. 瓶口の丸い縁", "3) 首に巻いた麻紐"],
            req_jp_bottle,
        )
        self.assertFalse(fb_dot)
        self.assertEqual(dot_cleaned, ("底に小さな気泡", "瓶口の丸い縁", "首に巻いた麻紐"))

        # 2. Reject bare placeholder tokens (never pass through as chips)
        req_global_jp = PromptSuggestionRequest(
            field_kind="global",
            current_text="",
            user_language="ja",
        )
        sug_bare = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel("['案1', '案2', '案3']"),
            tokenizer=_FakeTokenizer(),
        )
        sug_bare.load()
        res_bare = sug_bare.suggest(req_global_jp)
        self.assertTrue(res_bare.fallback_used)
        self.assertEqual(res_bare.fallback_reason, "empty_or_invalid_llm_output")
        for tok in ("案1", "案2", "案3"):
            self.assertNotIn(tok, res_bare.suggestions)
        self.assertTrue(evaluate_suggestion_quality(req_global_jp, res_bare.suggestions)["passed"])

        # Bare English & angle-bracket placeholders must also be rejected
        for bare_list, req in (
            (["候補1", "候補2", "<提案>"], req_global_jp),
            (["option 1", "suggestion 1", "phrase 1"], req_en_bottle),
            (["<phrase 1>", "option 2", "idea 3"], req_en_bottle),
        ):
            with self.subTest(bare_list=bare_list):
                selected, used_fb, reason = sanitize_and_select_suggestions(bare_list, req)
                self.assertTrue(used_fb)
                self.assertEqual(reason, "empty_or_invalid_llm_output")
                for b in bare_list:
                    self.assertNotIn(b, selected)

        # 3. Reject glossy/shiny finishes on frosted/matte contexts
        self.assertTrue(has_contradiction("光沢のある表面", "すりガラス"))
        self.assertTrue(has_contradiction("ツヤのある瓶肌", "すりガラス"))
        self.assertTrue(has_contradiction("つやのある質感", "すりガラス"))
        self.assertTrue(has_contradiction("glossy surface", "frosted glass"))
        self.assertTrue(has_contradiction("shiny glass neck", "frosted"))
        self.assertTrue(has_contradiction("shiny surface", "matte"))
        self.assertTrue(has_contradiction("光沢のある表面", "", material_name="すりガラスの小瓶"))
        self.assertFalse(has_contradiction("つや消しの表面", "すりガラス"))

        req_frosted = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            user_language="ja",
        )
        sug_glossy = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(
                '["表面の細かな凹凸", "光沢のある表面", "乾いたコルクの栓"]'
            ),
            tokenizer=_FakeTokenizer(),
        )
        sug_glossy.load()
        res_glossy = sug_glossy.suggest(req_frosted)
        self.assertTrue(res_glossy.fallback_used)
        self.assertEqual(res_glossy.fallback_reason, "partial_llm_output_2_of_3")
        self.assertNotIn("光沢のある表面", res_glossy.suggestions)
        self.assertEqual(res_glossy.suggestions[:2], ("表面の細かな凹凸", "乾いたコルクの栓"))
        self.assertTrue(evaluate_suggestion_quality(req_frosted, res_glossy.suggestions)["passed"])

    def test_wave4_qwen3b_edge_cases_and_fallback_reduction(self) -> None:
        """Reproduce exact Wave 4 A100 Qwen2.5-3B outputs and verify zero unnecessary fallback."""
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)

        # 1. Exact Wave 4 raw candidates for en_mat_initial_bottle:
        # Potion bottle empty text with smart quotes / trailing punctuation / prefix formatting
        req_en_mat_init = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="",
            user_language="en",
        )
        wave4_en_init_raw = (
            '["“thick blown glass”,", '
            '"‘tapered cork stopper’", '
            '"handwritten parchment label,"]'
        )
        sug_en_init = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(wave4_en_init_raw),
            tokenizer=_FakeTokenizer(),
        )
        sug_en_init.load()
        res_en_init = sug_en_init.suggest(req_en_mat_init)
        self.assertFalse(res_en_init.fallback_used)
        self.assertEqual(
            res_en_init.suggestions,
            ("thick blown glass", "tapered cork stopper", "handwritten parchment label"),
        )
        self.assertTrue(evaluate_suggestion_quality(req_en_mat_init, res_en_init.suggestions)["passed"])

        # 2. JSON object dictionary wrapper recovery (e.g. {"suggestions": [...]} or {"1": ...})
        for dict_payload, is_rep in (
            (
                json.dumps(
                    {
                        "suggestions": [
                            "thick blown glass",
                            "tapered cork stopper",
                            "handwritten parchment label",
                        ]
                    }
                ),
                True,
            ),
            (
                json.dumps(
                    {
                        "options": [
                            "thick blown glass",
                            "tapered cork stopper",
                            "handwritten parchment label",
                        ]
                    }
                ),
                True,
            ),
            (
                json.dumps(
                    {
                        "1": "thick blown glass",
                        "2": "tapered cork stopper",
                        "3": "handwritten parchment label",
                    }
                ),
                True,
            ),
            (
                json.dumps(
                    {
                        "案1": "厚手のガラス",
                        "案2": "コルクの栓",
                        "案3": "手書きのラベル",
                    },
                    ensure_ascii=False,
                ),
                True,
            ),
        ):
            with self.subTest(payload=dict_payload[:30]):
                items, rep = parse_llm_suggestions_with_repair(dict_payload)
                self.assertTrue(rep)
                self.assertEqual(len(items), 3)

        # 3. Clean numbered/option/candidate lists without JSON brackets
        list_raw = (
            "Option 1: thick blown glass\n"
            "Option 2: tapered cork stopper\n"
            "Option 3: handwritten parchment label"
        )
        items_list, rep_list = parse_llm_suggestions_with_repair(list_raw)
        self.assertTrue(rep_list)
        self.assertEqual(
            items_list,
            ["thick blown glass", "tapered cork stopper", "handwritten parchment label"],
        )

        jp_list_raw = (
            "案1: 厚手のガラス\n"
            "案2: コルクの栓\n"
            "案3: 手書きのラベル"
        )
        items_jp_list, rep_jp_list = parse_llm_suggestions_with_repair(jp_list_raw)
        self.assertTrue(rep_jp_list)
        self.assertEqual(
            items_jp_list,
            ["厚手のガラス", "コルクの栓", "手書きのラベル"],
        )

        # 4. Partial output: 2 valid LLM items + 1 diverse fallback fills strictly 3
        # without duplicating current_text, previous_suggestions, or chosen items
        req_frosted = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            previous_suggestions=("底に小さな気泡", "瓶口の丸い縁", "光が屈折する厚い底"),
            user_language="ja",
        )
        sug_partial_jp = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(
                '["ガラスの窪みに手が滑る", "薄く揺れる月光が透かす"]'
            ),
            tokenizer=_FakeTokenizer(),
        )
        sug_partial_jp.load()
        res_partial_jp = sug_partial_jp.suggest(req_frosted)
        self.assertTrue(res_partial_jp.fallback_used)
        self.assertEqual(res_partial_jp.fallback_reason, "partial_llm_output_2_of_3")
        self.assertEqual(len(res_partial_jp.suggestions), 3)
        self.assertEqual(res_partial_jp.suggestions[0], "ガラスの窪みに手が滑る")
        self.assertEqual(res_partial_jp.suggestions[1], "薄く揺れる月光が透かす")
        # 3rd item filled from frosted glass heuristic pool
        self.assertEqual(res_partial_jp.suggestions[2], "表面の細かな凹凸")
        qual_jp = evaluate_suggestion_quality(req_frosted, res_partial_jp.suggestions)
        self.assertTrue(qual_jp["passed"])
        self.assertTrue(qual_jp["exact_count_3"])
        self.assertEqual(qual_jp["contradiction_count"], 0)
        self.assertEqual(qual_jp["duplicate_count"], 0)

        # 5. Partial output EN: 2 valid LLM items + 1 diverse fallback fills strictly 3
        req_en_tap = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="thick blown glass",
            previous_suggestions=(
                "thick blown glass",
                "tapered cork stopper",
                "handwritten parchment label",
            ),
            user_language="en",
        )
        sug_partial_en = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(
                '["pearl-gold band around waist", "smoky quartz stopper fitting"]'
            ),
            tokenizer=_FakeTokenizer(),
        )
        sug_partial_en.load()
        res_partial_en = sug_partial_en.suggest(req_en_tap)
        self.assertTrue(res_partial_en.fallback_used)
        self.assertEqual(res_partial_en.fallback_reason, "partial_llm_output_2_of_3")
        self.assertEqual(len(res_partial_en.suggestions), 3)
        self.assertEqual(res_partial_en.suggestions[0], "pearl-gold band around waist")
        self.assertEqual(res_partial_en.suggestions[1], "smoky quartz stopper fitting")
        self.assertEqual(res_partial_en.suggestions[2], "tiny trapped air bubbles")
        qual_en = evaluate_suggestion_quality(req_en_tap, res_partial_en.suggestions)
        self.assertTrue(qual_en["passed"])
        self.assertTrue(qual_en["exact_count_3"])
        self.assertEqual(qual_en["contradiction_count"], 0)
        self.assertEqual(qual_en["duplicate_count"], 0)

        # 6. Strict contradiction filters remain 100% enforced:
        # - glossy/shiny on frosted/matte glass is ALWAYS rejected
        # - transparent/clear on frosted glass is ALWAYS rejected
        # - ceramic/wood vessel on glass bottle is ALWAYS rejected
        # - bare placeholders (案1, option 1, <提案>) are ALWAYS rejected
        for bad_cand, req, reason_tag in (
            ("光沢のある表面", req_frosted, "glossy_on_frosted"),
            ("glossy surface", req_frosted, "glossy_on_frosted_en"),
            ("透明なガラス", req_frosted, "transparent_on_frosted"),
            ("透き通った水面", req_frosted, "clear_on_frosted"),
            ("crystal-clear glass", req_frosted, "clear_on_frosted_en"),
            ("ceramic flask", req_en_tap, "ceramic_drift"),
            ("wooden vial", req_en_tap, "wood_drift"),
            ("案1", req_frosted, "bare_placeholder_jp"),
            ("option 1", req_en_tap, "bare_placeholder_en"),
            ("<phrase 1>", req_en_tap, "angle_bracket_placeholder"),
        ):
            with self.subTest(bad_cand=bad_cand, tag=reason_tag):
                res_filtered, fb_used, _ = sanitize_and_select_suggestions(
                    [bad_cand, "表面の細かな凹凸", "乾いたコルクの栓"]
                    if req.resolved_language() == "ja"
                    else [bad_cand, "smoky quartz stopper", "brass neck ring"],
                    req,
                )
                self.assertNotIn(bad_cand, res_filtered)
                qual = evaluate_suggestion_quality(req, res_filtered)
                self.assertEqual(qual["contradiction_count"], 0)
                self.assertTrue(qual["passed"])


class TestGpuShareArbitrator(unittest.TestCase):
    """Thread-safe 1-GPU arbitration tests covering Issue #158 invariants."""

    def test_input_priority_holds_auto_preview_without_cancelling_manual_finish_and_coalesces(
        self,
    ) -> None:
        arb = GpuShareArbitrator(mode="input_priority", hold_timeout_ms=5000.0)
        self.addCleanup(arb.shutdown)

        order: list[str] = []
        finish_started = threading.Event()
        finish_gate = threading.Event()

        def _manual_finish() -> str:
            finish_started.set()
            finish_gate.wait(timeout=2.0)
            order.append("manual_finish")
            return "finish_ok"

        h_finish = arb.submit_manual_finish(_manual_finish, task_id="fin-1")
        self.assertTrue(finish_started.wait(timeout=2.0))

        # User begins typing while manual finish is in flight.
        self.assertTrue(arb.begin_typing_hold(reason="typing"))

        # Multiple auto-previews arrive for layer_1 -> MUST be held and coalesced to latest rev 3!
        h_p1 = arb.submit_auto_preview(
            lambda: (order.append("preview_rev1"), "p1")[1],
            task_id="prev-1",
            layer_id="layer_1",
            revision=1,
        )
        h_p2 = arb.submit_auto_preview(
            lambda: (order.append("preview_rev2"), "p2")[1],
            task_id="prev-2",
            layer_id="layer_1",
            revision=2,
        )
        h_p3 = arb.submit_auto_preview(
            lambda: (order.append("preview_rev3"), "p3")[1],
            task_id="prev-3",
            layer_id="layer_1",
            revision=3,
        )

        # Two prompt suggestions arrive while finish is running -> s1 MUST be superseded by s2!
        h_s1 = arb.submit_prompt_suggestion(
            lambda: (order.append("suggest_1"), "s1")[1],
            task_id="sug-1",
        )
        h_s2 = arb.submit_prompt_suggestion(
            lambda: (order.append("suggest_2"), "s2")[1],
            task_id="sug-2",
        )

        # Release manual finish -> finish completes undisturbed, THEN s2 runs BEFORE previews!
        finish_gate.set()
        self.assertEqual(h_finish.wait(timeout=2.0), "finish_ok")
        self.assertEqual(h_s2.wait(timeout=2.0), "s2")
        self.assertEqual(h_s1.status, "superseded")
        self.assertEqual(h_p1.status, "superseded")
        self.assertEqual(h_p2.status, "superseded")
        # p3 is still held until draw resumes!
        self.assertEqual(h_p3.status, "held")
        self.assertEqual(order, ["manual_finish", "suggest_2"])

        # User resumes drawing -> ONLY latest coalesced preview (rev 3) executes!
        promoted = arb.on_draw_resume()
        self.assertEqual(promoted, 1)
        self.assertEqual(h_p3.wait(timeout=2.0), "p3")
        self.assertEqual(order, ["manual_finish", "suggest_2", "preview_rev3"])

        stats = arb.get_stats()
        self.assertEqual(stats["manual_finish_cancelled"], 0)
        self.assertEqual(stats["manual_finish_completed"], 1)
        self.assertEqual(stats["auto_preview_coalesced"], 2)
        self.assertEqual(stats["prompt_suggestion_superseded"], 1)

    def test_hold_release_never_resumes_user_disabled_auto_preview(self) -> None:
        arb = GpuShareArbitrator(
            mode="input_priority",
            hold_timeout_ms=5000.0,
            auto_preview_enabled=True,
        )
        self.addCleanup(arb.shutdown)

        ran_layers: list[str] = []
        arb.begin_typing_hold(reason="typing")

        h_l1 = arb.submit_auto_preview(
            lambda: (ran_layers.append("L1"), "ok")[1],
            layer_id="L1",
            revision=1,
        )
        h_l2 = arb.submit_auto_preview(
            lambda: (ran_layers.append("L2"), "ok")[1],
            layer_id="L2",
            revision=1,
        )

        # User disables auto-preview for L1 during hold.
        arb.set_auto_preview_enabled(False, layer_id="L1")
        self.assertEqual(h_l1.status, "skipped")

        # User disables global auto-preview before draw resume.
        arb.set_auto_preview_enabled(False)
        self.assertEqual(h_l2.status, "skipped")

        # Draw resume MUST NOT run any auto-preview!
        promoted = arb.on_draw_resume()
        self.assertEqual(promoted, 0)
        self.assertEqual(ran_layers, [])

        # Submitting a new auto-preview while disabled skips immediately.
        h_l3 = arb.submit_auto_preview(
            lambda: (ran_layers.append("L3"), "ok")[1],
            layer_id="L3",
            revision=1,
        )
        self.assertEqual(h_l3.status, "skipped")
        self.assertEqual(ran_layers, [])

    def test_idle_timeout_auto_releases_hold_with_fake_clock(self) -> None:
        clock = _FakeClock(start_ms=1000.0)
        arb = GpuShareArbitrator(
            mode="input_priority",
            hold_timeout_ms=2000.0,
            now_ms=clock.now,
        )
        self.addCleanup(arb.shutdown)

        arb.begin_typing_hold(reason="typing")
        h_prev = arb.submit_auto_preview(lambda: "released_after_timeout", layer_id="L1", revision=1)
        self.assertEqual(h_prev.status, "held")

        clock.advance(1500.0)
        self.assertFalse(arb.poll_hold_timeout())
        self.assertEqual(h_prev.status, "held")

        clock.advance(600.0)
        self.assertTrue(arb.poll_hold_timeout())
        self.assertEqual(h_prev.wait(timeout=2.0), "released_after_timeout")
        stats = arb.get_stats()
        self.assertFalse(stats["typing_hold_active"])
        self.assertEqual(stats["typing_holds_timed_out"], 1)

    def test_normal_order_vs_input_priority_and_no_suggestions_modes(self) -> None:
        # normal_order executes FIFO: queued auto_preview runs BEFORE later prompt_suggestion
        arb_fifo = GpuShareArbitrator(mode="normal_order")
        self.addCleanup(arb_fifo.shutdown)
        gate = threading.Event()
        started = threading.Event()
        fifo_order: list[str] = []

        h0 = arb_fifo.submit_manual_finish(
            lambda: (started.set(), gate.wait(timeout=2.0), fifo_order.append("f0"))[2]
        )
        self.assertTrue(started.wait(timeout=2.0))
        arb_fifo.begin_typing_hold()  # no-op in normal_order
        hp = arb_fifo.submit_auto_preview(lambda: fifo_order.append("prev"))
        hs = arb_fifo.submit_prompt_suggestion(lambda: fifo_order.append("sug"))
        gate.set()
        h0.wait(timeout=2.0)
        hp.wait(timeout=2.0)
        hs.wait(timeout=2.0)
        self.assertEqual(fifo_order, ["f0", "prev", "sug"])

        # no_suggestions skips prompt suggestion cleanly without blocking
        arb_none = GpuShareArbitrator(mode="no_suggestions")
        self.addCleanup(arb_none.shutdown)
        hs_none = arb_none.submit_prompt_suggestion(lambda: "should_not_run")
        self.assertEqual(hs_none.status, "skipped")
        self.assertTrue(hs_none.result["skipped"])

    def test_strict_single_gpu_mutual_exclusion_under_concurrent_load(self) -> None:
        arb = GpuShareArbitrator(mode="input_priority", hold_timeout_ms=50.0)
        self.addCleanup(arb.shutdown)

        active = 0
        max_active = 0
        active_lock = threading.Lock()

        def _gpu_work(label: str) -> str:
            nonlocal active, max_active
            with active_lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.002)
            with active_lock:
                active -= 1
            return label

        handles = []
        for i in range(12):
            if i % 3 == 0:
                handles.append(arb.submit_manual_finish(lambda k=i: _gpu_work(f"f{k}")))
            elif i % 3 == 1:
                handles.append(arb.submit_prompt_suggestion(lambda k=i: _gpu_work(f"s{k}")))
            else:
                handles.append(
                    arb.submit_auto_preview(
                        lambda k=i: _gpu_work(f"p{k}"),
                        layer_id=f"L{i % 2}",
                        revision=i,
                    )
                )
        for h in handles:
            h.wait(timeout=5.0)
        self.assertEqual(max_active, 1)


class TestWave6QwenQualityImprovements(unittest.TestCase):
    """Wave 6 Issue #158: 5-to-3 oversampling, JIS/CP932 purity, dangling particle & EN fixes."""

    def test_prompt_requests_four_candidates_for_oversampling(self) -> None:
        self.assertEqual(LLM_OVERSAMPLE_COUNT, 4)
        for req in (
            PromptSuggestionRequest(
                field_kind="material",
                material_name="薬瓶",
                current_text="すりガラス",
                user_language="ja",
            ),
            PromptSuggestionRequest(
                field_kind="material",
                material_name="potion bottle",
                current_text="",
                user_language="en",
            ),
        ):
            msgs = build_suggestion_messages(req)
            self.assertEqual(msgs[0]["content"], ISSUE_158_SYSTEM_PROMPT)
            payload = json.loads(msgs[1]["content"])
            self.assertEqual(payload["candidate_count"], 4)
            self.assertIn("4", payload["output_format"])
            joined = " ".join(payload["constraints"])
            self.assertIn("4", joined)
            if req.resolved_language() == "en":
                self.assertIn("English", joined)
                self.assertIn("no Japanese", joined)

    def test_oversample_five_to_three_prevents_partial_fallback(self) -> None:
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)

        # Case 1: jp_mat_edit_frosted_glass with 2 rejected out of 5 (contradiction + duplicate)
        req_jp = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="すりガラス",
            user_language="ja",
        )
        raw_jp = json.dumps(
            [
                "透明なガラス肌",        # contradiction -> rejected
                "表面の細かな凹凸",      # valid 1
                "すりガラス",            # duplicate -> rejected
                "ぼんやり透ける液面",    # valid 2
                "乾いたコルクの栓",      # valid 3
            ],
            ensure_ascii=False,
        )
        sug_jp = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(raw_jp),
            tokenizer=_FakeTokenizer(),
        )
        sug_jp.load()
        res_jp = sug_jp.suggest(req_jp)
        self.assertFalse(res_jp.fallback_used)
        self.assertIsNone(res_jp.fallback_reason)
        self.assertEqual(res_jp.raw_candidate_count, 5)
        self.assertEqual(
            res_jp.suggestions,
            ("表面の細かな凹凸", "ぼんやり透ける液面", "乾いたコルクの栓"),
        )
        self.assertTrue(evaluate_suggestion_quality(req_jp, res_jp.suggestions)["passed"])

        # Case 2: en_mat_tap_thick_glass with 2 rejected out of 5 (drift + too long)
        req_en = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="thick blown glass",
            previous_suggestions=(
                "thick blown glass",
                "tapered cork stopper",
                "handwritten parchment label",
            ),
            user_language="en",
        )
        raw_en = json.dumps(
            [
                "ceramic flask with gold accents",                      # material drift -> rejected
                "tiny trapped air bubbles",                             # valid 1
                "intricately engraved filigree collar wrapped tightly",  # > 36 chars -> rejected
                "cracked red wax seal",                                 # valid 2
                "twine tied around neck",                               # valid 3
            ]
        )
        sug_en = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(raw_en),
            tokenizer=_FakeTokenizer(),
        )
        sug_en.load()
        res_en = sug_en.suggest(req_en)
        self.assertFalse(res_en.fallback_used)
        self.assertIsNone(res_en.fallback_reason)
        self.assertEqual(res_en.raw_candidate_count, 5)
        self.assertEqual(
            res_en.suggestions,
            ("tiny trapped air bubbles", "cracked red wax seal", "twine tied around neck"),
        )
        self.assertTrue(evaluate_suggestion_quality(req_en, res_en.suggestions)["passed"])

    def test_japanese_cp932_purity_rejects_simplified_chinese_hanzi(self) -> None:
        self.assertTrue(has_non_cp932_cjk_ideograph("空気感のある薄雾"))
        self.assertFalse(has_non_cp932_cjk_ideograph("空気感のある薄霧"))
        self.assertFalse(has_non_cp932_cjk_ideograph("淡い水彩画"))

        req = PromptSuggestionRequest(
            field_kind="global",
            current_text="淡い水彩画",
            user_language="ja",
        )
        raw = json.dumps(
            [
                "空気感のある薄雾",   # SC Hanzi 雾 -> rejected
                "柔らかな夕日照らし", # valid 1
                "明るい陽射しに輝く", # valid 2
                "紙の細かな繊維",     # valid 3
                "透明な色の重なり",   # extra valid
            ],
            ensure_ascii=False,
        )
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)
        sug = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(raw),
            tokenizer=_FakeTokenizer(),
        )
        sug.load()
        res = sug.suggest(req)
        self.assertFalse(res.fallback_used)
        self.assertNotIn("空気感のある薄雾", res.suggestions)
        self.assertEqual(
            res.suggestions,
            ("柔らかな夕日照らし", "明るい陽射しに輝く", "紙の細かな繊維"),
        )
        self.assertFalse(
            evaluate_suggestion_quality(
                req,
                ("空気感のある薄雾", "柔らかな夕日照らし", "明るい陽射しに輝く"),
            )["passed"]
        )

    def test_japanese_dangling_trailing_particles_rejected(self) -> None:
        for bad in (
            "薬瓶の蓋に金箔を",
            "静かな森に",
            "紙の上へ",
            "細い筆で",
            "淡い光が",
            "背景は",
            "表面の",
        ):
            with self.subTest(bad=bad):
                self.assertTrue(has_dangling_japanese_particle(bad))

        for good in ("コルクの栓", "表面の細かな凹凸", "薬瓶の底に苔を生やす"):
            with self.subTest(good=good):
                self.assertFalse(has_dangling_japanese_particle(good))

        req = PromptSuggestionRequest(
            field_kind="material",
            material_name="薬瓶",
            current_text="厚手のガラス",
            user_language="ja",
        )
        raw = json.dumps(
            [
                "薬瓶の蓋に金箔を",       # dangling を -> rejected
                "薬瓶の底に苔を生やす",   # valid 1
                "表面の",                 # dangling の -> rejected
                "薬瓶の側面に絵を描く",   # valid 2
                "首に巻いた麻紐",         # valid 3
            ],
            ensure_ascii=False,
        )
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)
        sug = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(raw),
            tokenizer=_FakeTokenizer(),
        )
        sug.load()
        res = sug.suggest(req)
        self.assertFalse(res.fallback_used)
        self.assertNotIn("薬瓶の蓋に金箔を", res.suggestions)
        self.assertEqual(
            res.suggestions,
            ("薬瓶の底に苔を生やす", "薬瓶の側面に絵を描く", "首に巻いた麻紐"),
        )
        self.assertFalse(
            evaluate_suggestion_quality(
                req,
                ("薬瓶の蓋に金箔を", "薬瓶の底に苔を生やす", "薬瓶の側面に絵を描く"),
            )["passed"]
        )

    def test_en_mat_initial_bottle_accepts_valid_five_to_three_english_candidates(self) -> None:
        req = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="",
            user_language="en",
        )
        raw = json.dumps(
            [
                "厚手のガラス",                           # Japanese leak -> rejected
                "thick blown glass",                      # valid 1
                "ornate bottle with glowing liquid and runes",  # > 36 chars -> rejected
                "tapered cork stopper",                   # valid 2
                "handwritten parchment label",            # valid 3
            ],
            ensure_ascii=False,
        )
        cfg = LocalTransformersSuggesterConfig(device="cpu", enforce_gpu_policy=False)
        sug = LocalTransformersPromptSuggester(
            cfg,
            model=_FakeLocalModel(raw),
            tokenizer=_FakeTokenizer(),
        )
        sug.load()
        res = sug.suggest(req)
        self.assertFalse(res.fallback_used)
        self.assertIsNone(res.fallback_reason)
        self.assertEqual(
            res.suggestions,
            ("thick blown glass", "tapered cork stopper", "handwritten parchment label"),
        )
        self.assertTrue(evaluate_suggestion_quality(req, res.suggestions)["passed"])


class TestWave7LatencyAndEnEmptyMaterial(unittest.TestCase):
    """Wave 7 Issue #158: 4-to-3 oversampling, max_new_tokens=96, JSON stop & EN empty material."""

    def test_wave7_config_defaults_and_en_empty_material_cue(self) -> None:
        from server.inference.prompt_suggester import _has_complete_json_array

        self.assertEqual(LLM_OVERSAMPLE_COUNT, 4)
        self.assertEqual(LocalTransformersSuggesterConfig().max_new_tokens, 96)

        req = PromptSuggestionRequest(
            field_kind="material",
            material_name="potion bottle",
            current_text="",
            user_language="en",
        )
        msgs = build_suggestion_messages(req)
        payload = json.loads(msgs[1]["content"])
        self.assertEqual(payload["candidate_count"], 4)
        joined = " ".join(payload["constraints"])
        self.assertIn("potion bottle", joined)
        self.assertIn("English only", joined)

        self.assertTrue(_has_complete_json_array('["a", "b", "c", "d"]'))
        self.assertTrue(_has_complete_json_array('```json\n["a [1]", "b"]'))
        self.assertFalse(_has_complete_json_array('["a", "b"]'.rstrip("]")))
        self.assertFalse(_has_complete_json_array('["a \\"]", "b"'))
        self.assertFalse(_has_complete_json_array("plain prose without array"))


if __name__ == "__main__":
    unittest.main()
