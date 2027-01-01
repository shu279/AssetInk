"""Wave 4 Server & HTTP API Integration Test Suite.

Verifies cross-feature composition and regression prevention across Wave 4 issues:
- Issue #158: Prompt suggestion HTTP endpoint + contradiction filter & JSON hardening:
  `has_contradiction()` catches frosted bare transparent & glass->ceramic drift while
  keeping cork stopper / brass clasp, and `parse_llm_suggestions_with_repair()` tracks `json_repaired`.
- Issue #156: Directional lighting prompt & sketch hint:
  `top-left` vs `bottom-right` directional lighting changes interior shading direction while
  keeping outside-mask pixels bit-for-bit identical, and `recommended_global_reference_weight()`
  caps style weight <= 0.42.
- Issues #77 + #76: Stacked crop_detail + interior_alpha execution order:
  `crop_detail` runs BEFORE `interior_alpha` through HTTP `/api/generate` (or `/generate`) stub path
  with zero opaque wood/metal holes.
- Issue #86: Layout synthesis interior hole gate & halo suppression:
  `object_allows_interior_holes()` blocks interior carving on solid glass bottles while allowing
  mug handles/rings, and low-alpha halo suppression zeroes `a < 18`.
- Issue #149: Reference cache warm attach/detach ConfigMixin deprecation hygiene:
  Resident IP-Adapter attach/detach raises zero `FutureWarning`s under `warnings.catch_warnings(record=True)`.

All tests run fast, deterministic, CPU-only via `StubInferenceEngine` / local `ThreadingHTTPServer`.
"""

from __future__ import annotations

import base64
import json
import math
import threading
import types
import unittest
import urllib.error
import urllib.request
import warnings
from contextlib import contextmanager
from typing import Any, Iterator

from experiments.compare_layout_synthesis import (
    JP_POTION_PROMPT,
    make_material_spec,
    render_rough_circle_blob,
)
from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference.base import InferenceEngine, InferenceEngineConfig
from server.inference.layout_synthesis import (
    _MIN_BOUNDARY_ALPHA,
    extract_object_foreground_rgba,
    extract_object_layouts,
    object_allows_interior_holes,
)
from server.inference.material_reference import (
    MaterialReferenceSpec,
    ResidentIpAdapterManager,
    ResolvedRegionReference,
    prepare_material_reference_isolation_guard,
)
from server.inference.prompt_suggester import (
    HeuristicLocalPromptSuggester,
    has_contradiction,
    parse_llm_suggestions_with_repair,
)
from server.inference.scene_cohesion import (
    MAX_GLOBAL_STYLE_REFERENCE_WEIGHT,
    apply_directional_lighting_sketch_hint,
    build_scene_cohesion_plan,
    parse_scene_lighting_profile,
    recommended_global_reference_weight,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import parse_generate_response


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            code = resp.status
            resp_headers = dict(resp.headers.items())
            raw = resp.read()
            text = raw.decode("utf-8", errors="replace")
            try:
                parsed: Any = json.loads(text)
            except Exception:
                parsed = text
            return code, resp_headers, parsed
    except urllib.error.HTTPError as exc:
        code = exc.code
        resp_headers = dict(exc.headers.items())
        raw = exc.read()
        text = raw.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = text
        return code, resp_headers, parsed


@contextmanager
def _live_server(
    engine: InferenceEngine,
    *,
    enable_prompt_suggestions: bool = False,
    prompt_suggester: Any = None,
) -> Iterator[str]:
    runtime = GpuServerRuntime(
        engine,
        enable_prompt_suggestions=enable_prompt_suggestions,
        prompt_suggester=prompt_suggester,
        quiet=True,
    )
    runtime.start(load_sync=True)
    server = AssetInkGpuServer(("127.0.0.1", 0), runtime)
    host, port = server.server_address[:2]
    thread = threading.Thread(
        target=server.serve_forever,
        name=f"assetink-test-wave4-http-{port}",
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        runtime.shutdown()
        thread.join(timeout=5.0)


class TestWave4Issue158PromptSuggesterIntegration(unittest.TestCase):
    """Verifies Issue #158 prompt suggestion endpoint, contradiction filter, and JSON repair."""

    def test_has_contradiction_frosted_glass_and_material_drift(self) -> None:
        # Bare transparency under frosted glass is caught as contradiction
        self.assertTrue(has_contradiction("crystal clear glass", "frosted glass"))
        self.assertTrue(has_contradiction("薬瓶の透明な内側", "すりガラス"))
        self.assertTrue(has_contradiction("transparent inner wall", "frosted glass"))
        self.assertTrue(has_contradiction("クリアな表面", "すりガラス", material_name="薬瓶"))

        # Glass -> ceramic / wood material drift is caught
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
        self.assertTrue(
            has_contradiction(
                "陶器の薬瓶",
                "ガラスの薬瓶",
                material_name="ガラス瓶",
            )
        )

        # Accessories MUST remain allowed
        self.assertFalse(
            has_contradiction(
                "cork stopper",
                "thick blown glass",
                material_name="potion bottle",
            )
        )
        self.assertFalse(
            has_contradiction(
                "brass clasp",
                "thick blown glass",
                material_name="potion bottle",
            )
        )
        self.assertFalse(
            has_contradiction(
                "コルクの栓",
                "すりガラス",
                material_name="薬瓶",
            )
        )
        self.assertFalse(
            has_contradiction(
                "softly diffused liquid glow",
                "frosted glass",
                material_name="potion bottle",
            )
        )

    def test_parse_llm_suggestions_with_repair_tracks_json_repaired(self) -> None:
        # 1. Strict JSON array returns json_repaired = False
        strict_json = '["frosted glass with cork stopper", "brass clasp"]'
        items_strict, repaired_strict = parse_llm_suggestions_with_repair(strict_json)
        self.assertFalse(repaired_strict)
        self.assertEqual(items_strict, ["frosted glass with cork stopper", "brass clasp"])

        # 2. Markdown-fenced JSON with trailing comma returns json_repaired = True
        markdown_json = "```json\n[\"frosted glass with cork stopper\", \"brass clasp\",]\n```"
        items_md, repaired_md = parse_llm_suggestions_with_repair(markdown_json)
        self.assertTrue(repaired_md)
        self.assertEqual(items_md, ["frosted glass with cork stopper", "brass clasp"])

        # 3. Numbered list fallback returns json_repaired = True
        numbered_list = "1. frosted glass with cork stopper\n2. brass clasp"
        items_nl, repaired_nl = parse_llm_suggestions_with_repair(numbered_list)
        self.assertTrue(repaired_nl)
        self.assertEqual(items_nl, ["frosted glass with cork stopper", "brass clasp"])

        # 4. Arbitrary non-list JSON / prose returns ([], False)
        empty_res, repaired_empty = parse_llm_suggestions_with_repair('{"not": "a list"}')
        self.assertEqual(empty_res, [])
        self.assertFalse(repaired_empty)

    def test_prompt_suggestion_http_endpoint_live(self) -> None:
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        suggester = HeuristicLocalPromptSuggester()
        with _live_server(engine, enable_prompt_suggestions=True, prompt_suggester=suggester) as base_url:
            # Check capability advertisement
            code, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(code, 200)
            self.assertTrue(caps.get("features", {}).get("prompt_suggestions"))
            self.assertEqual(caps.get("prompt_suggestions", {}).get("endpoint"), "/suggest-prompts")

            # Call /suggest-prompts endpoint
            req_body = {
                "request_id": "suggest-w4-1",
                "field_kind": "material",
                "current_text": "すりガラス",
                "material_name": "薬瓶",
                "user_language": "ja",
            }
            code, _, body = _http_request(base_url, "POST", "/suggest-prompts", body=req_body)
            self.assertEqual(code, 200)
            self.assertIn("suggestions", body)
            suggestions = body["suggestions"]
            self.assertIsInstance(suggestions, list)
            self.assertGreater(len(suggestions), 0)
            # Ensure none of the suggestions contradict frosted glass
            for s in suggestions:
                self.assertFalse(has_contradiction(s, "すりガラス", material_name="薬瓶"))


class TestWave4Issue156DirectionalLightingIntegration(unittest.TestCase):
    """Verifies Issue #156 contrastive directional cues, sketch hints, and weight capping."""

    def test_recommended_global_reference_weight_caps_style_mode(self) -> None:
        self.assertEqual(MAX_GLOBAL_STYLE_REFERENCE_WEIGHT, 0.42)
        self.assertEqual(recommended_global_reference_weight(0.20, mode="style"), 0.20)
        self.assertEqual(recommended_global_reference_weight(0.42, mode="style"), 0.42)
        self.assertEqual(recommended_global_reference_weight(0.65, mode="style"), 0.42)
        self.assertEqual(recommended_global_reference_weight(1.0, mode="style"), 0.42)
        self.assertEqual(recommended_global_reference_weight(0.80, mode="texture"), 0.55)
        self.assertEqual(recommended_global_reference_weight(0.90, mode="pattern"), 0.65)

    def test_directional_lighting_prompt_contrastive_cues(self) -> None:
        objects = [
            {"id": "bottle", "name": "薬瓶", "prompt": "透明なガラスの薬瓶", "bbox": [10, 10, 50, 50]},
        ]
        # Top-left lighting
        plan_tl = build_scene_cohesion_plan(
            "Top-left golden sunlight, warm glow",
            objects,
        )
        obj_tl = plan_tl.objects["bottle"]
        self.assertIn("bright lit top-left edge", obj_tl.compiled_prompt.lower())
        self.assertIn("deep shadow on bottom-right side", obj_tl.compiled_prompt.lower())
        self.assertIn("light from right", obj_tl.compiled_negative_prompt.lower())
        self.assertIn("light from below", obj_tl.compiled_negative_prompt.lower())

        # Top-right lighting
        plan_tr = build_scene_cohesion_plan(
            "Top-right moonlight, cool glow",
            objects,
        )
        obj_tr = plan_tr.objects["bottle"]
        self.assertIn("bright lit top-right edge", obj_tr.compiled_prompt.lower())
        self.assertIn("deep shadow on bottom-left side", obj_tr.compiled_prompt.lower())
        self.assertIn("light from left", obj_tr.compiled_negative_prompt.lower())
        self.assertIn("light from below", obj_tr.compiled_negative_prompt.lower())

    def test_directional_sketch_hint_top_left_vs_bottom_right_and_outside_mask_bit_identical(self) -> None:
        w, h = 64, 64
        # Flat background (240, 240, 240) with a central square object (16..47, 16..47) of (128, 128, 128)
        base_rgb = bytearray(bytes((240, 240, 240)) * (w * h))
        mask = bytearray(w * h)
        for y in range(16, 48):
            for x in range(16, 48):
                idx = y * w + x
                base_rgb[idx * 3 : idx * 3 + 3] = bytes((128, 128, 128))
                mask[idx] = 255
        raw_base = bytes(base_rgb)
        masks = {"obj": bytes(mask)}
        bboxes = {"obj": (16, 16, 48, 48)}

        profile_tl = parse_scene_lighting_profile("Top-left golden sunlight")
        profile_br = parse_scene_lighting_profile("from below")

        out_tl = apply_directional_lighting_sketch_hint(raw_base, w, h, masks, bboxes, profile_tl)
        out_br = apply_directional_lighting_sketch_hint(raw_base, w, h, masks, bboxes, profile_br)

        # 1. Outside-mask pixels must be strictly bit-for-bit identical to raw_base
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                if mask[idx] == 0:
                    p3 = idx * 3
                    self.assertEqual(out_tl[p3 : p3 + 3], raw_base[p3 : p3 + 3])
                    self.assertEqual(out_br[p3 : p3 + 3], raw_base[p3 : p3 + 3])

        # 2. Inside object, top-left lighting makes top-left brighter than bottom-right
        tl_corner_tl = out_tl[(18 * w + 18) * 3]
        br_corner_tl = out_tl[(45 * w + 45) * 3]
        self.assertGreater(tl_corner_tl, br_corner_tl, "Top-left light must make top-left brighter")

        # 3. Inside object, bottom lighting reverses vertical shading (top is shaded, bottom is brighter)
        tl_corner_br = out_br[(18 * w + 18) * 3]
        br_corner_br = out_br[(45 * w + 45) * 3]
        self.assertLess(tl_corner_br, br_corner_br, "Bottom light must make bottom brighter than top")


class TestWave4Issues77And76CropDetailAndInteriorAlpha(unittest.TestCase):
    """Verifies #77 + #76 crop_detail runs BEFORE interior_alpha with zero opaque wood/metal holes."""

    def test_stacked_crop_detail_before_interior_alpha_via_http(self) -> None:
        w, h = 64, 64
        # Build canvas: background transparent, with 3 materials:
        # mat_lace: small (x: 8..20, y: 8..20)
        # mat_glass: small (x: 8..20, y: 24..36)
        # mat_metal: large (x: 28..56, y: 8..56) opaque gold
        # mat_wood: large (x: 8..24, y: 40..56) opaque wood
        canvas = bytearray(w * h * 4)
        mask_lace = bytearray(w * h)
        mask_glass = bytearray(w * h)
        mask_metal = bytearray(w * h)
        mask_wood = bytearray(w * h)

        for y in range(h):
            for x in range(w):
                p4 = (y * w + x) * 4
                idx = y * w + x
                if 8 <= x <= 20 and 8 <= y <= 20:
                    canvas[p4 : p4 + 4] = bytes((220, 215, 210, 255))
                    mask_lace[idx] = 255
                elif 8 <= x <= 20 and 24 <= y <= 36:
                    canvas[p4 : p4 + 4] = bytes((120, 180, 240, 220))
                    mask_glass[idx] = 255
                elif 28 <= x <= 56 and 8 <= y <= 56:
                    canvas[p4 : p4 + 4] = bytes((212, 175, 55, 255))
                    mask_metal[idx] = 255
                elif 8 <= x <= 24 and 40 <= y <= 56:
                    canvas[p4 : p4 + 4] = bytes((139, 69, 19, 255))
                    mask_wood[idx] = 255

        img = RgbaImage(w, h, bytes(canvas))
        img_b64 = img.to_base64()
        mask_lace_b64 = mask_weights_to_rgba_image(w, h, bytes(mask_lace)).to_base64()
        mask_glass_b64 = mask_weights_to_rgba_image(w, h, bytes(mask_glass)).to_base64()
        mask_metal_b64 = mask_weights_to_rgba_image(w, h, bytes(mask_metal)).to_base64()
        mask_wood_b64 = mask_weights_to_rgba_image(w, h, bytes(mask_wood)).to_base64()

        payload = {
            "request_id": "req-w4-stacked-77-76",
            "layer_id": "layer-1",
            "edit_revision": 1,
            "mode": "finish",
            "image_png_base64": img_b64,
            "global_prompt": "fantasy inventory props",
            "materials": [
                {
                    "id": "mat_lace",
                    "name": "レース",
                    "prompt": "美しい刺繍レース",
                    "color": "#DAD4CC",
                    "opacity": 1.0,
                    "mask_png_base64": mask_lace_b64,
                },
                {
                    "id": "mat_glass",
                    "name": "ガラスの小瓶",
                    "prompt": "透明なガラスの小瓶",
                    "color": "#8BBFF6",
                    "opacity": 0.8,
                    "mask_png_base64": mask_glass_b64,
                },
                {
                    "id": "mat_metal",
                    "name": "金属",
                    "prompt": "光沢のある金色の金属",
                    "color": "#D4AF37",
                    "opacity": 1.0,
                    "mask_png_base64": mask_metal_b64,
                },
                {
                    "id": "mat_wood",
                    "name": "木製台座",
                    "prompt": "磨かれた硬いオーク木材",
                    "color": "#8B4513",
                    "opacity": 1.0,
                    "mask_png_base64": mask_wood_b64,
                },
            ],
            "settings": {
                "steps": 10,
                "strength": 0.6,
                "seed": 42,
                "crop_detail_mode": "auto",
                "interior_alpha_mode": "auto",
            },
        }

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_server(engine) as base_url:
            # Verify /generate endpoint
            code, _, body = _http_request(base_url, "POST", "/generate", body=payload)
            self.assertEqual(code, 200)
            resp = parse_generate_response(body)
            aset = resp.applied_settings

            # Check telemetry: crop_detail ran and applied to small lace/glass ROIs
            self.assertEqual(aset["crop_detail_mode"], "auto")
            self.assertTrue(aset["crop_detail_applied"])
            self.assertEqual(aset["interior_alpha_mode"], "auto")
            self.assertTrue(aset["interior_alpha_applied"])

            # Decode output image
            out_img = resp.image
            self.assertEqual((out_img.width, out_img.height), (w, h))

            # Strictly ZERO holes in opaque wood & metal materials
            out_px = out_img.pixels
            metal_holes = 0
            for idx, mw in enumerate(mask_metal):
                if mw > 0 and out_px[idx * 4 + 3] < 255:
                    metal_holes += 1
            self.assertEqual(metal_holes, 0, "Opaque metal must have strictly 0 holes")

            wood_holes = 0
            for idx, ww in enumerate(mask_wood):
                if ww > 0 and out_px[idx * 4 + 3] < 255:
                    wood_holes += 1
            self.assertEqual(wood_holes, 0, "Opaque wood must have strictly 0 holes")


class TestWave4Issue86LayoutSynthesisHolesAndHalos(unittest.TestCase):
    """Verifies Issue #86 hole gating on solid glass vs handles/rings and low-alpha halo suppression."""

    def test_object_allows_interior_holes_gating(self) -> None:
        # Solid glass bottles / vials / crystals block interior holes
        self.assertFalse(object_allows_interior_holes(material_name="薬瓶", raw_prompt="potion bottle"))
        self.assertFalse(object_allows_interior_holes(material_name="ガラス瓶", positive_prompt="transparent glass vial"))
        self.assertFalse(object_allows_interior_holes(material_name="水晶", raw_prompt="crystal shard"))
        self.assertFalse(object_allows_interior_holes(material_name="吹き硝子の小瓶"))

        # Mug handles, rings, wreaths, hoops, arches allow interior holes
        self.assertTrue(object_allows_interior_holes(material_name="マグカップ", raw_prompt="ceramic mug with handle"))
        self.assertTrue(object_allows_interior_holes(material_name="指輪", raw_prompt="golden ring"))
        self.assertTrue(object_allows_interior_holes(material_name="花輪", raw_prompt="flower wreath"))
        self.assertTrue(object_allows_interior_holes(raw_prompt="archway doorway"))
        self.assertTrue(object_allows_interior_holes(raw_prompt="teapot with slender curved handle"))

        # False-positive guard phrases like "handleless" or "growth rings" block holes
        self.assertFalse(object_allows_interior_holes(material_name="木", raw_prompt="concentric wood growth rings"))
        self.assertFalse(object_allows_interior_holes(material_name="瓶", raw_prompt="handleless glass bottle"))
        self.assertFalse(object_allows_interior_holes(material_name="瓶", raw_prompt="取っ手のないガラス瓶"))

    def test_extract_object_foreground_solid_bottle_blocks_holes_and_zeroes_low_alpha_halo(self) -> None:
        w, h = 128, 128
        fg_rgb = (100, 180, 240)
        bg_rgb = (245, 240, 242)
        img, mask = render_rough_circle_blob(w, h, 64.0, 64.0, 20.0, fg_rgb)
        mat = make_material_spec("mat_bottle", "薬瓶", JP_POTION_PROMPT, "#64B4F0", mask, w, h)
        lay = extract_object_layouts(img, (mat,))[0]
        gw, gh = lay.generation_width, lay.generation_height
        gx0, gy0, _, _ = lay.generation_box
        cx, cy = lay.centroid[0] - gx0, lay.centroid[1] - gy0

        # Create a synthetic rendered buffer with a bright center resembling a hollow hole
        # and a faint outer glow fringe with alpha < 18
        buf = bytearray(bytes(bg_rgb) * (gw * gh))
        for y in range(gh):
            for x in range(gw):
                d = math.hypot((x + 0.5) - cx, (y + 0.5) - cy)
                o3 = (y * gw + x) * 3
                if d <= 6.0:
                    # Bright center that looks like backdrop
                    buf[o3 : o3 + 3] = bytes(bg_rgb)
                elif d <= 18.0:
                    # Foreground vessel body
                    buf[o3 : o3 + 3] = bytes(fg_rgb)
                elif d <= 23.0:
                    # Faint outer fringe / glow
                    t = max(0.0, min(1.0, (23.0 - d) / 5.0))
                    r_v = fg_rgb[0] * t + bg_rgb[0] * (1.0 - t)
                    g_v = fg_rgb[1] * t + bg_rgb[1] * (1.0 - t)
                    b_v = fg_rgb[2] * t + bg_rgb[2] * (1.0 - t)
                    buf[o3] = int(round(r_v))
                    buf[o3 + 1] = int(round(g_v))
                    buf[o3 + 2] = int(round(b_v))

        ext, _, holes = extract_object_foreground_rgba(lay, bytes(buf))
        # 1. Solid glass bottle must NOT carve the center
        self.assertEqual(holes, 0, "Solid glass bottle center must not be carved into a hole")
        center_a = ext.get_pixel(int(round(cx)), int(round(cy)))[3]
        self.assertEqual(center_a, 255, "Bottle center must remain fully opaque")

        # 2. Low-alpha halo suppression: any non-zero alpha must be >= _MIN_BOUNDARY_ALPHA (18)
        self.assertEqual(_MIN_BOUNDARY_ALPHA, 18)
        px = ext.pixels
        nz_alphas = [px[o + 3] for o in range(0, len(px), 4) if px[o + 3] > 0]
        self.assertGreater(len(nz_alphas), 0)
        self.assertGreaterEqual(min(nz_alphas), 18, f"Alpha < 18 survived suppression: min={min(nz_alphas)}")


class TestWave4Issue149ConfigMixinWarningIntegration(unittest.TestCase):
    """Verifies Issue #149 resident reference cache attach/detach raises zero FutureWarning."""

    def test_resident_ip_adapter_attach_detach_zero_future_warning(self) -> None:
        class _DiffusersFrozenDict(dict):
            def __setitem__(self, key: Any, value: Any) -> None:
                raise TypeError("FrozenDict does not support item assignment")

            def __getattr__(self, name: str) -> Any:
                if name in self:
                    return self[name]
                raise AttributeError(f"FrozenDict has no attribute {name!r}")

        class _MockConfigMixinUNet:
            def __init__(self) -> None:
                self.config = _DiffusersFrozenDict({"_class_name": "UNet2DConditionModel"})
                self.base_procs = {
                    "down.0.attn2.processor": types.SimpleNamespace(kind="base", idx=0),
                    "up.0.attn2.processor": types.SimpleNamespace(kind="base", idx=1),
                }
                self.attn_processors = dict(self.base_procs)
                self.encoder_hid_proj = None

            def __getattr__(self, name: str) -> Any:
                # Diffusers ConfigMixin __getattr__ deprecation behavior:
                if name in self.config:
                    warnings.warn(
                        f"Accessing config attribute '{name}' directly via UNet is deprecated. "
                        f"Please access it via `.config.{name}` instead.",
                        FutureWarning,
                        stacklevel=2,
                    )
                    return self.config[name]
                raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

            def set_attn_processor(self, procs: dict[str, Any]) -> None:
                self.attn_processors.update(procs)

        class _MockDiffusersPipe:
            def __init__(self) -> None:
                self.unet = _MockConfigMixinUNet()
                self.load_count = 0
                self.scale_calls: list[Any] = []
                self.image_encoder = None
                self.ip_procs = {
                    "down.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=0, scale=[0.0]),
                    "up.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=1, scale=0.0),
                }

            def load_ip_adapter(self, *args: Any, **kwargs: Any) -> None:
                self.load_count += 1
                self.image_encoder = types.SimpleNamespace(kind="clip", device="cuda:0", dtype="bf16")
                self.unet.encoder_hid_proj = types.SimpleNamespace(kind="ip_proj")
                self.unet.config = _DiffusersFrozenDict(
                    {"_class_name": "UNet2DConditionModel", "encoder_hid_dim_type": "ip_image_proj"}
                )
                self.unet.set_attn_processor(dict(self.ip_procs))

            def set_ip_adapter_scale(self, scale: Any) -> None:
                self.scale_calls.append(scale)

        pipe = _MockDiffusersPipe()
        mgr = ResidentIpAdapterManager()
        mgr.bind_pipeline(pipe)

        # Run multiple attach/detach cycles and ensure zero FutureWarning is emitted
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", FutureWarning)

            # 1. First ensure_loaded / attach
            mgr.ensure_loaded(pipe, device="cuda:0", torch_dtype="bf16")
            mgr.attach(pipe, 0.6)
            self.assertEqual(pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")

            # 2. Detach
            mgr.detach(pipe)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))

            # 3. Warm re-attach / detach
            mgr.attach(pipe, 0.75)
            self.assertEqual(pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")
            mgr.detach(pipe)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))

            # 4. Isolation guard full lifecycle
            ref_spec = MaterialReferenceSpec(
                image=RgbaImage(8, 8, bytes((180, 90, 45, 255)) * 64),
                mode="style",
                weight=0.5,
            )
            res_ref = ResolvedRegionReference(region_id="mat_wood", source="material", reference=ref_spec)
            res_none = ResolvedRegionReference(region_id="mat_none", source="none", reference=None)
            guard = prepare_material_reference_isolation_guard(
                pipe,
                method="instantstyle",
                resident_manager=mgr,
                device="cuda:0",
                torch_dtype="bf16",
                dtype_key="bf16",
            )
            for step_ref in (res_ref, res_none, res_ref):
                with guard.isolate(step_ref):
                    pass

        future_warnings = [w for w in recorded if issubclass(w.category, FutureWarning)]
        self.assertEqual(
            len(future_warnings),
            0,
            f"ConfigMixin __getattr__ FutureWarnings occurred: {[str(w.message) for w in future_warnings]}",
        )


if __name__ == "__main__":
    unittest.main()
