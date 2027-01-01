"""Comprehensive tests for Issue #73 Japanese material prompt i18n and regional pipeline.

Verifies:
1. `server/inference/prompt_i18n.py`:
   - Floral lace (`"美しいふんわりしたレース。装飾感のある花柄がある。"`) vs plain pink cloth
     (`"無地のピンクの布"`) produce unmistakably distinct English SDXL conditioning prompts.
   - Negation compounds (`模様のない`, `光沢のない`, `不透明`) never invert to positive roots.
   - Rich art/material/pattern/texture/style vocabulary (wood, metal, glass, crystal, gem,
     leather, stone, brick, fur, paper, clouds, sky, water, fire, leaves, flowers, styles).
   - Mixed JP+EN preserves existing English clauses & hex colors cleanly without duplicates.
   - Pure ASCII/English pass-through (`translated == False`).
   - Empty / whitespace strings and unknown Japanese fallback behavior.
   - Strict determinism across repeated invocations.
   - `translate_material_prompt` helper for blank `global_prompt` + material prompt/name fallback.
2. `server/inference/regional.py` (`build_regional_conditioning_plan` + `analyze_material_swap`)
   and `StubInferenceEngine` on the exact #72/#73 512x512 3-material payload (wood + metal +
   `#FFD4D4` pink lace band, blank global/negative prompts, no reference image):
   - Verifies `active_material_ids`, `material_prompts_applied`, `regional_conditioning_strategy`.
   - Verifies strictly disjoint masks and 0 cross-material interior bleed into wood or metal
     when swapping only the pink band between floral lace and plain cloth.
   - Verifies exact straight-alpha and transparent background preservation.
3. `experiments/verify_jp_materials.py` CLI end-to-end dry-run / CPU stub execution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest import mock

from experiments import verify_jp_materials as verify_mod
from experiments.verify_jp_materials import (
    JP_LACE_FLORAL_PROMPT,
    JP_LACE_PLAIN_PROMPT,
    JP_METAL_PROMPT,
    JP_WOOD_PROMPT,
    build_arg_parser,
    build_default_conditions,
    build_generate_payload,
    build_issue72_three_material_fixture,
    compute_region_mean_l1_rgb,
    main as verify_cli_main,
    resolve_auxiliary_model_revisions,
    run_jp_materials_verification,
)
from server.inference.base import InferenceEngineConfig, InferenceOutput, ModelMetadata
from server.inference.presets import build_capabilities_from_presets, load_inference_presets
from server.inference.prompt_i18n import (
    TranslatedPrompt,
    contains_japanese,
    normalize_english_prompt,
    translate_material_prompt,
    translate_prompt_to_english,
)
from server.inference.regional import (
    analyze_material_swap,
    build_regional_conditioning_plan,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage
from server.protocol import parse_generate_request


class PromptI18nTests(unittest.TestCase):
    def test_floral_lace_vs_plain_pink_cloth_unmistakable_contrast(self) -> None:
        floral = translate_prompt_to_english(JP_LACE_FLORAL_PROMPT)
        plain = translate_prompt_to_english(JP_LACE_PLAIN_PROMPT)

        self.assertIsInstance(floral, TranslatedPrompt)
        self.assertIsInstance(plain, TranslatedPrompt)
        self.assertTrue(floral.translated)
        self.assertTrue(plain.translated)
        self.assertEqual(floral.original, JP_LACE_FLORAL_PROMPT)
        self.assertEqual(plain.original, JP_LACE_PLAIN_PROMPT)

        # No raw Japanese bytes left to dilute SDXL English CLIP encoders
        self.assertFalse(contains_japanese(floral.english), floral.english)
        self.assertFalse(contains_japanese(plain.english), plain.english)

        floral_lower = floral.english.lower()
        plain_lower = plain.english.lower()

        # Floral lace must carry concrete lace, floral, ruffled, ornate, openwork cues
        for kw in ("lace", "floral", "ruffled", "ornate", "openwork"):
            self.assertIn(kw, floral_lower, f"Expected '{kw}' in floral prompt: {floral.english}")
        for unexpected in ("plain", "unpatterned", "uniform"):
            self.assertNotIn(unexpected, floral_lower)

        # Plain pink cloth must carry plain/unpatterned + pink + cloth/fabric, ZERO lace/floral
        for kw in ("plain", "unpatterned", "pink", "fabric"):
            self.assertIn(kw, plain_lower, f"Expected '{kw}' in plain prompt: {plain.english}")
        for unexpected in ("lace", "floral", "embroidery", "ornate", "openwork", "ruffled"):
            self.assertNotIn(unexpected, plain_lower)

        # Matched terms metadata accurately tracks source Japanese terms
        self.assertIn("レース", floral.matched_terms)
        self.assertIn("花柄", floral.matched_terms)
        self.assertIn("装飾感のある", floral.matched_terms)
        self.assertIn("ピンク", plain.matched_terms)
        self.assertIn("布", plain.matched_terms)
        self.assertTrue(any("無地" in t for t in plain.matched_terms))

        # Structured dict export for applied_settings transparency
        d = floral.to_dict()
        self.assertEqual(d["original"], JP_LACE_FLORAL_PROMPT)
        self.assertEqual(d["english"], floral.english)
        self.assertTrue(d["translated"])
        self.assertIsInstance(d["matched_terms"], list)

    def test_negation_compounds_do_not_invert_to_positive_roots(self) -> None:
        unpatterned = translate_prompt_to_english("模様のない布")
        self.assertTrue(unpatterned.translated)
        self.assertIn("unpatterned", unpatterned.english.lower())
        self.assertNotIn("intricate surface pattern", unpatterned.english.lower())

        matte_metal = translate_prompt_to_english("光沢のない金属")
        self.assertTrue(matte_metal.translated)
        self.assertIn("matte", matte_metal.english.lower())
        self.assertNotIn("glossy", matte_metal.english.lower())

        opaque_glass = translate_prompt_to_english("不透明なガラス")
        self.assertTrue(opaque_glass.translated)
        self.assertIn("opaque", opaque_glass.english.lower())

        semi_trans = translate_prompt_to_english("半透明の水晶")
        self.assertTrue(semi_trans.translated)
        self.assertIn("semi-translucent", semi_trans.english.lower())
        self.assertIn("crystal", semi_trans.english.lower())

    def test_rich_material_texture_and_style_vocabulary(self) -> None:
        cases = [
            ("温かみのある杉とオークの木目。自然な色むらと繊維。", ("cedar", "oak", "wood grain", "color variation", "fibers")),
            ("光沢のある銀と金と鉄と銅の金属飾り。反射と縁のハイライト。", ("silver", "gold", "iron", "copper", "metallic", "reflections", "rim highlights")),
            ("ガラスと水晶と宝石の質感", ("glass", "crystal", "gemstone", "texture")),
            ("革と石とレンガと毛皮と紙", ("leather", "stone", "brick", "fur", "paper")),
            ("青空と雲、水面と炎、葉と花", ("blue sky", "clouds", "water", "flames", "leaves", "flowers")),
            ("刺繍と網目のあるレース、柔らかい陰影と立体感", ("embroidered", "mesh", "lace", "shading", "volumetric")),
            ("アニメ風、ベクター、水彩、切り絵、ポップでダークな雰囲気", ("anime", "vector", "watercolor", "paper cutout", "pop", "dark")),
            ("パステルで淡い色と濃い色の細かい模様", ("pastel", "pale", "deep", "intricate", "pattern")),
        ]
        for jp, expected_tokens in cases:
            res = translate_prompt_to_english(jp)
            self.assertTrue(res.translated, f"Failed to translate: {jp}")
            self.assertFalse(contains_japanese(res.english), f"Residual JP in: {res.english}")
            lower = res.english.lower()
            for tok in expected_tokens:
                self.assertIn(tok, lower, f"Missing '{tok}' for '{jp}' -> '{res.english}'")

    def test_mixed_japanese_and_english_preserves_english_and_avoids_duplicates(self) -> None:
        mixed = "美しいレース, crisp cel-shaded edges, #FFD4D4, 美しいレース"
        res = translate_prompt_to_english(mixed)
        self.assertTrue(res.translated)
        self.assertFalse(contains_japanese(res.english))
        self.assertIn("crisp cel-shaded edges", res.english)
        self.assertIn("#FFD4D4", res.english)
        self.assertIn("delicate translucent lace fabric", res.english.lower())

        # Duplicate clauses suppressed cleanly
        clauses = [c.strip().lower() for c in res.english.split(",")]
        self.assertEqual(len(clauses), len(set(clauses)), f"Duplicate clauses found: {res.english}")

    def test_pure_english_and_empty_passthrough(self) -> None:
        en = "warm carved cedar wood handle, matte grain, crisp edges"
        res_en = translate_prompt_to_english(en)
        self.assertFalse(res_en.translated)
        self.assertEqual(res_en.original, en)
        self.assertEqual(res_en.english, en)
        self.assertEqual(res_en.matched_terms, ())

        for blank in ("", "   \n\t  "):
            res_blank = translate_prompt_to_english(blank)
            self.assertFalse(res_blank.translated)
            self.assertEqual(res_blank.english, "")
            self.assertEqual(res_blank.matched_terms, ())

    def test_unknown_only_japanese_graceful_fallback(self) -> None:
        unknown = "ぬるぽがっ"
        res = translate_prompt_to_english(unknown)
        self.assertFalse(res.translated)
        self.assertEqual(res.english, unknown)
        self.assertEqual(res.matched_terms, ())
        self.assertTrue(len(res.unmatched_japanese) > 0)

    def test_determinism_and_normalize_helper(self) -> None:
        first = translate_prompt_to_english(JP_LACE_FLORAL_PROMPT)
        for _ in range(10):
            again = translate_prompt_to_english(JP_LACE_FLORAL_PROMPT)
            self.assertEqual(first, again)

        norm = normalize_english_prompt("  lace fabric ,  floral pattern, Lace Fabric ,, ")
        self.assertEqual(norm, "lace fabric, floral pattern")

    def test_translate_material_prompt_blank_global_and_name_fallback(self) -> None:
        # Blank global_prompt -> material description comes FIRST for CLIP weight
        res = translate_material_prompt(JP_LACE_FLORAL_PROMPT, name="レース", global_prompt="")
        self.assertTrue(res.translated)
        self.assertFalse(contains_japanese(res.english))
        self.assertTrue(
            res.english.lower().index("lace") < res.english.lower().index("game asset"),
            f"Material cues should precede default fallback style: {res.english}",
        )

        # Empty material prompt falls back to Japanese material name
        res_name = translate_material_prompt("", name="花柄のレース", global_prompt="")
        self.assertTrue(res_name.translated)
        self.assertIn("floral lace", res_name.english.lower())

        # Japanese global_prompt + Japanese material prompt both translated cleanly
        res_both = translate_material_prompt(
            JP_METAL_PROMPT,
            name="金属",
            global_prompt="アニメ風の段階的な陰影",
        )
        self.assertTrue(res_both.translated)
        self.assertFalse(contains_japanese(res_both.english))
        self.assertIn("anime", res_both.english.lower())
        self.assertIn("metal", res_both.english.lower())


class Issue73RegionalPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_512 = build_issue72_three_material_fixture(size=512)
        cls.caps = build_capabilities_from_presets(
            load_inference_presets(), server_kind="gpu", mock_fault_injection=False
        )
        cls.engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", regional_feather_radius_px=1)
        )
        cls.engine.load()

    def test_512_three_material_fixture_masks_are_non_empty_and_strictly_disjoint(self) -> None:
        f = self.fixture_512
        self.assertEqual((f.width, f.height), (512, 512))
        wood_px = sum(1 for v in f.wood_mask if v > 0)
        metal_px = sum(1 for v in f.metal_mask if v > 0)
        lace_px = sum(1 for v in f.lace_mask if v > 0)
        self.assertGreater(wood_px, 10_000)
        self.assertGreater(metal_px, 10_000)
        self.assertGreater(lace_px, 10_000)

        overlap = sum(
            1
            for w, m, l in zip(f.wood_mask, f.metal_mask, f.lace_mask)
            if (w > 0) + (m > 0) + (l > 0) > 1
        )
        self.assertEqual(overlap, 0)

    def test_regional_plan_and_stub_inference_on_exact_issue72_512_payload(self) -> None:
        conds = {c.name: c for c in build_default_conditions()}
        floral_payload, floral_i18n = build_generate_payload(
            self.fixture_512,
            conds["three_mat_jp_translated_floral_lace"],
            mode="preview",
            seed=42,
        )
        plain_payload, plain_i18n = build_generate_payload(
            self.fixture_512,
            conds["three_mat_jp_translated_plain_cloth"],
            mode="preview",
            seed=42,
        )

        self.assertEqual(floral_payload["global_prompt"], "")
        self.assertEqual(floral_payload["negative_prompt"], "")
        self.assertIsNone(floral_payload["reference_image"])
        self.assertTrue(floral_i18n["mat_lace"]["translated"])
        self.assertTrue(plain_i18n["mat_lace"]["translated"])

        floral_req = parse_generate_request(floral_payload, self.caps)
        plain_req = parse_generate_request(plain_payload, self.caps)

        plan = build_regional_conditioning_plan(floral_req)
        self.assertEqual(plan.active_material_ids, ("mat_wood", "mat_metal", "mat_lace"))
        self.assertEqual(plan.strategy, "regional_multidiffusion")
        self.assertEqual(plan.unassigned_pixel_count, 0)
        lace_region = next(r for r in plan.regions if r.material_id == "mat_lace")
        self.assertIn("lace", lace_region.combined_prompt.lower())
        self.assertIn("floral", lace_region.combined_prompt.lower())

        out_floral = self.engine.generate(floral_req, cancel_event=threading.Event())
        out_plain = self.engine.generate(plain_req, cancel_event=threading.Event())

        aset = out_floral.applied_settings
        self.assertEqual(aset["active_material_ids"], ["mat_wood", "mat_metal", "mat_lace"])
        self.assertEqual(aset["regional_conditioning_strategy"], "regional_multidiffusion")
        self.assertIn("mat_lace", aset["material_prompts_applied"])
        self.assertIn("floral", aset["material_prompts_applied"]["mat_lace"].lower())
        self.assertIn("unpatterned", out_plain.applied_settings["material_prompts_applied"]["mat_lace"].lower())

        # Swapping ONLY lace prompt changes lace interior while leaving wood & metal interiors bit-identical!
        # Use 2px interior margin (feather radius is 1px) so seam pixels are separated from interior.
        from experiments.verify_jp_materials import _erode_mask_interior, verify_alpha_invariance

        lace_in = _erode_mask_interior(self.fixture_512.lace_mask, 512, 512, 2)
        wood_in = _erode_mask_interior(self.fixture_512.wood_mask, 512, 512, 2)
        metal_in = _erode_mask_interior(self.fixture_512.metal_mask, 512, 512, 2)

        lace_diff, _ = compute_region_mean_l1_rgb(out_floral.image, out_plain.image, lace_in)
        wood_drift, _ = compute_region_mean_l1_rgb(out_floral.image, out_plain.image, wood_in)
        metal_drift, _ = compute_region_mean_l1_rgb(out_floral.image, out_plain.image, metal_in)

        self.assertGreater(lace_diff, 1.0, "Floral lace vs plain cloth must produce distinct output inside lace mask")
        self.assertEqual(wood_drift, 0.0, "Changing lace prompt must have 0 bleed into wood interior")
        self.assertEqual(metal_drift, 0.0, "Changing lace prompt must have 0 bleed into metal interior")

        alpha_stats = verify_alpha_invariance(floral_req.image, out_floral.image)
        self.assertEqual(alpha_stats["transparent_bg_changed_pixels"], 0)
        self.assertEqual(alpha_stats["alpha_mismatched_pixels"], 0)

    def test_analyze_material_swap_on_issue72_three_material_payload(self) -> None:
        # Use a fast 128x128 rendering of the exact 3-material #72 layout for swap diagnostic
        fixture_128 = build_issue72_three_material_fixture(size=128)
        conds = {c.name: c for c in build_default_conditions()}
        payload, _ = build_generate_payload(
            fixture_128,
            conds["three_mat_jp_translated_floral_lace"],
            mode="preview",
            seed=42,
        )

        def _runner(req_dict: dict) -> RgbaImage:
            req = parse_generate_request(req_dict, self.caps)
            return self.engine.generate(req, cancel_event=threading.Event()).image

        report_distinct = analyze_material_swap(payload, _runner, capabilities=self.caps, same_color=False)
        report_same = analyze_material_swap(payload, _runner, capabilities=self.caps, same_color=True)

        for rep in (report_distinct, report_same):
            self.assertGreater(rep["material_0_interior_mean_l1_rgb_diff"], 0.0)
            self.assertGreater(rep["material_1_interior_mean_l1_rgb_diff"], 0.0)
            self.assertEqual(rep["transparent_bg_changed_pixels"], 0)
            self.assertEqual(rep["alpha_mismatched_pixels"], 0)
            self.assertEqual(rep["outside_region_changed_pixels"], 0)

    def test_verify_jp_materials_cli_dry_run_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rc = verify_cli_main(
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--modes",
                    "preview",
                    "finish",
                    "--output-dir",
                    tmpdir,
                ]
            )
            self.assertEqual(rc, 0)
            out_path = Path(tmpdir)
            manifest_file = out_path / "manifest.json"
            summary_file = out_path / "summary.md"
            self.assertTrue(manifest_file.is_file())
            self.assertTrue(summary_file.is_file())
            self.assertTrue((out_path / "input_sketch_3mat.png").is_file())
            self.assertTrue((out_path / "input_masks_overlay.png").is_file())
            self.assertTrue((out_path / "contact_sheet_preview.png").is_file())
            self.assertTrue((out_path / "contact_sheet_finish.png").is_file())

            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            self.assertFalse(manifest["real_gpu_verified"])
            self.assertEqual(manifest["execution_mode"], "cpu_stub_dry_run")
            self.assertEqual(manifest["silhouette_mode"], "preserve")
            self.assertEqual(manifest["global_prompt"], "")
            self.assertEqual(manifest["negative_prompt"], "")
            self.assertIsNone(manifest["peak_vram_allocated_mb"])
            self.assertIsNone(manifest["peak_vram_reserved_mb"])

            aux = manifest["auxiliary_model_revisions"]
            self.assertEqual(set(aux.keys()), {"lcm_lora_sdxl", "taesdxl"})
            self.assertEqual(aux["lcm_lora_sdxl"]["repo_id"], "latent-consistency/lcm-lora-sdxl")
            self.assertIsNone(aux["lcm_lora_sdxl"]["revision"])
            self.assertIs(aux["lcm_lora_sdxl"]["loaded"], False)
            self.assertEqual(aux["taesdxl"]["repo_id"], "madebyollin/taesdxl")
            self.assertIsNone(aux["taesdxl"]["revision"])
            self.assertIs(aux["taesdxl"]["loaded"], False)

            for mode in ("preview", "finish"):
                mode_data = manifest["modes"][mode]
                self.assertIsNone(mode_data["peak_vram_allocated_mb"])
                self.assertIsNone(mode_data["peak_vram_reserved_mb"])
                for cond_rec in mode_data["conditions"]:
                    self.assertIn("peak_vram_allocated_mb", cond_rec)
                    self.assertIn("peak_vram_reserved_mb", cond_rec)
                    self.assertIsNone(cond_rec["peak_vram_allocated_mb"])
                    self.assertIsNone(cond_rec["peak_vram_reserved_mb"])
                comp = mode_data["comparisons"]["jp_i18n_floral_vs_plain_3mat"]
                self.assertGreater(comp["lace_interior_mean_l1_rgb"], 0.0)
                self.assertEqual(comp["wood_interior_drift_l1_rgb"], 0.0)
                self.assertEqual(comp["metal_interior_drift_l1_rgb"], 0.0)

    def test_verify_jp_materials_cli_silhouette_mode_default_and_validation(self) -> None:
        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.silhouette_mode, "preserve")
        refine_args = parser.parse_args(["--silhouette-mode", "refine"])
        self.assertEqual(refine_args.silhouette_mode, "refine")

        with self.assertRaises(ValueError):
            run_jp_materials_verification(backend="stub", silhouette_mode="invalid_mode")

    def test_resolve_auxiliary_model_revisions_honest_on_stub_and_unloaded(self) -> None:
        lcm_sha = "a" * 40
        tae_sha = "b" * 40
        with tempfile.TemporaryDirectory() as td:
            hub_dir = Path(td)
            lcm_ref = hub_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs" / "main"
            lcm_ref.parent.mkdir(parents=True, exist_ok=True)
            lcm_ref.write_text(lcm_sha + "\n", encoding="utf-8")
            tae_ref = hub_dir / "models--madebyollin--taesdxl" / "refs" / "main"
            tae_ref.parent.mkdir(parents=True, exist_ok=True)
            tae_ref.write_text(tae_sha + "\n", encoding="utf-8")

            with mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None):
                # CPU stub MUST stay strictly None even when local HF cache has SHAs
                stub_aux = resolve_auxiliary_model_revisions(
                    backend="stub",
                    lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                    taesdxl_repo="madebyollin/taesdxl",
                    lcm_lora_loaded=True,
                    taesdxl_loaded=True,
                    cache_dir=hub_dir,
                )
                self.assertIsNone(stub_aux["lcm_lora_sdxl"]["revision"])
                self.assertIs(stub_aux["lcm_lora_sdxl"]["loaded"], False)
                self.assertIsNone(stub_aux["taesdxl"]["revision"])
                self.assertIs(stub_aux["taesdxl"]["loaded"], False)

                # Under diffusers, unloaded auxiliary repo keeps revision=None
                partial_aux = resolve_auxiliary_model_revisions(
                    backend="diffusers",
                    lcm_lora_repo="latent-consistency/lcm-lora-sdxl",
                    taesdxl_repo="madebyollin/taesdxl",
                    lcm_lora_loaded=True,
                    taesdxl_loaded=False,
                    cache_dir=hub_dir,
                )
                self.assertEqual(partial_aux["lcm_lora_sdxl"]["revision"], lcm_sha)
                self.assertIs(partial_aux["lcm_lora_sdxl"]["loaded"], True)
                self.assertIsNone(partial_aux["taesdxl"]["revision"])
                self.assertIs(partial_aux["taesdxl"]["loaded"], False)

    def test_verify_jp_materials_diffusers_records_silhouette_vram_and_aux_revisions(self) -> None:
        base_sha = "462165984030d82259a11f4367a4eed129e94a7b"
        lcm_sha = "1" * 40
        tae_sha = "2" * 40
        seen_configs: list[InferenceEngineConfig] = []

        class _FakeDiffusersEngine:
            def __init__(self, cfg: InferenceEngineConfig) -> None:
                seen_configs.append(cfg)
                self._cfg = cfg
                self._stub = StubInferenceEngine(
                    InferenceEngineConfig(backend="stub", device="cpu", silhouette_mode=cfg.silhouette_mode)
                )
                self._tiny_vae_loaded = True
                self._tiny_vae_mgr = types.SimpleNamespace(
                    tiny_vae=types.SimpleNamespace(_commit_hash=tae_sha)
                )
                self._pipe = types.SimpleNamespace(_commit_hash=base_sha)
                self._call_idx = 0

            def load(self) -> ModelMetadata:
                self._stub.load()
                return ModelMetadata(
                    backend="diffusers",
                    model_id=self._cfg.model_id,
                    model_revision=base_sha,
                    scheduler="euler",
                    dtype=self._cfg.dtype,
                    pipeline_class="FakeSDXLPipeline",
                    gpu_available=True,
                    gpu_device_name="NVIDIA A100-SXM4-40GB",
                    gpu_policy_matched="A100",
                    vram_total_mb=40440.38,
                    load_wall_ms=100.0,
                    model_load_count=1,
                    real_gpu_verified=True,
                    lcm_lora_loaded=True,
                )

            def generate(self, req: object, *, cancel_event: threading.Event) -> InferenceOutput:
                self._call_idx += 1
                stub_out = self._stub.generate(req, cancel_event=cancel_event)  # type: ignore[arg-type]
                alloc = 7200.0 + self._call_idx * 10.25
                resv = 8300.0 + self._call_idx * 5.5
                applied = dict(stub_out.applied_settings)
                applied["silhouette_mode"] = self._cfg.silhouette_mode
                applied["alpha_preserved"] = self._cfg.silhouette_mode == "preserve"
                applied["peak_vram_allocated_mb"] = alloc
                applied["peak_vram_reserved_mb"] = resv
                return InferenceOutput(
                    image=stub_out.image,
                    gpu_ms=1234.567,
                    timing_method="cuda_event",
                    peak_vram_allocated_mb=alloc,
                    peak_vram_reserved_mb=resv,
                    steps_executed=stub_out.steps_executed,
                    applied_settings=applied,
                )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hub_dir = root / "hf_hub"
            lcm_ref = hub_dir / "models--latent-consistency--lcm-lora-sdxl" / "refs" / "main"
            lcm_ref.parent.mkdir(parents=True, exist_ok=True)
            lcm_ref.write_text(lcm_sha + "\n", encoding="utf-8")

            out_preserve = root / "run_preserve"
            out_refine = root / "run_refine"
            with (
                mock.patch.object(verify_mod, "DiffusersInferenceEngine", _FakeDiffusersEngine),
                mock.patch("experiments.hf_revision._resolve_via_huggingface_hub", return_value=None),
                mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(hub_dir), "HF_HOME": str(root)}, clear=False),
            ):
                res_preserve = run_jp_materials_verification(
                    backend="diffusers",
                    device="cuda",
                    size=64,
                    modes=("preview",),
                    output_dir=out_preserve,
                )
                res_refine = run_jp_materials_verification(
                    backend="diffusers",
                    device="cuda",
                    silhouette_mode="refine",
                    size=64,
                    modes=("preview",),
                    output_dir=out_refine,
                )

            self.assertEqual([c.silhouette_mode for c in seen_configs], ["preserve", "refine"])

            m_pres = res_preserve["manifest"]
            self.assertTrue(m_pres["real_gpu_verified"])
            self.assertEqual(m_pres["silhouette_mode"], "preserve")
            self.assertEqual(m_pres["model_revision"], base_sha)
            self.assertEqual(
                m_pres["auxiliary_model_revisions"],
                {
                    "lcm_lora_sdxl": {
                        "repo_id": "latent-consistency/lcm-lora-sdxl",
                        "revision": lcm_sha,
                        "loaded": True,
                    },
                    "taesdxl": {
                        "repo_id": "madebyollin/taesdxl",
                        "revision": tae_sha,
                        "loaded": True,
                    },
                },
            )
            # 7 conditions -> call_idx 1..7 -> max alloc = 7271.75, max resv = 8338.5
            self.assertEqual(m_pres["peak_vram_allocated_mb"], 7271.75)
            self.assertEqual(m_pres["peak_vram_reserved_mb"], 8338.5)
            prev = m_pres["modes"]["preview"]
            self.assertEqual(prev["peak_vram_allocated_mb"], 7271.75)
            self.assertEqual(prev["peak_vram_reserved_mb"], 8338.5)
            self.assertEqual(prev["conditions"][0]["peak_vram_allocated_mb"], 7210.25)
            self.assertEqual(prev["conditions"][0]["peak_vram_reserved_mb"], 8305.5)
            self.assertEqual(prev["conditions"][0]["applied_settings"]["silhouette_mode"], "preserve")
            self.assertTrue(prev["conditions"][0]["applied_settings"]["alpha_preserved"])

            self.assertEqual(res_refine["manifest"]["silhouette_mode"], "refine")


class PromptI18nLruCacheTests(unittest.TestCase):
    def test_lru_cache_determinism_and_zero_mutable_leak(self) -> None:
        from server.inference import prompt_i18n

        prompt_i18n.clear_prompt_i18n_caches()
        jp = "美しいふんわりしたレース。装飾感のある花柄がある。"
        first = translate_prompt_to_english(jp)
        second = translate_prompt_to_english(jp)
        self.assertEqual(first, second)
        self.assertIs(first, second)
        self.assertGreaterEqual(prompt_i18n._translate_prompt_to_english_cached.cache_info().hits, 1)

        mat_first = translate_material_prompt("無地のピンクの布", "布", global_prompt="柔らかな陰影")
        mat_second = translate_material_prompt("無地のピンクの布", "布", global_prompt="柔らかな陰影")
        self.assertEqual(mat_first, mat_second)
        self.assertIs(mat_first, mat_second)
        self.assertGreaterEqual(prompt_i18n._translate_material_prompt_cached.cache_info().hits, 1)

        self.assertEqual(
            normalize_english_prompt("lace, floral, lace"),
            normalize_english_prompt("lace, floral, lace"),
        )
        self.assertGreaterEqual(prompt_i18n._normalize_english_prompt_cached.cache_info().hits, 1)

        prompt_i18n.clear_prompt_i18n_caches()
        self.assertEqual(prompt_i18n._translate_prompt_to_english_cached.cache_info().currsize, 0)


if __name__ == "__main__":
    unittest.main()
