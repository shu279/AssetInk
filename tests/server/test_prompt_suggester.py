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
    is_duplicate_or_paraphrase,
    parse_llm_suggestion_json,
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


if __name__ == "__main__":
    unittest.main()
