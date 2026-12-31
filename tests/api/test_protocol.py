"""Unit tests for protocol validation, fixture restoration, and CORS (`server/protocol.py`)."""

from __future__ import annotations

import base64
import copy
import json
import unittest
from pathlib import Path

from server.png_codec import RgbaImage
from server.protocol import (
    ApiError,
    CorsPolicy,
    default_mock_capabilities,
    parse_generate_request,
    serialize_generate_request,
)

FIXTURES_DIR = Path(__file__).resolve().parent.parent.parent / "fixtures" / "api"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


class TestProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self.caps = default_mock_capabilities()
        self.manifest = _load_fixture("manifest.json")

    def test_fixture_roundtrip_restores_all_fields(self) -> None:
        raw = _load_fixture("request_full_with_ref.json")
        req = parse_generate_request(raw, self.caps)

        # Dimensions & straight alpha pixels
        self.assertEqual((req.image.width, req.image.height), (64, 64))
        self.assertEqual(req.image.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(req.image.get_pixel(8, 20), (139, 90, 43, 128))
        self.assertEqual(req.image.get_pixel(16, 24), (139, 90, 43, 255))
        self.assertEqual(req.image.get_pixel(40, 24), (230, 236, 242, 255))
        self.assertEqual(req.image.get_pixel(55, 20), (176, 184, 193, 160))

        # Prompts & IDs
        self.assertEqual(req.request_id, "req-fixture-full-001")
        self.assertEqual(req.layer_id, "layer_01")
        self.assertEqual(req.edit_revision, 1)
        self.assertEqual(req.mode, "finish")
        self.assertIn("pop dark illustration", req.global_prompt)
        self.assertIn("photorealistic", req.negative_prompt)

        # Materials & disjoint semantic masks
        self.assertEqual([m.id for m in req.materials], ["mat_wood", "mat_metal"])
        wood, metal = req.materials
        self.assertEqual(wood.name, "木の柄")
        self.assertEqual(wood.color, "#8B5A2B")
        self.assertEqual(sum(1 for w in wood.mask_weights if w > 0), 768)
        self.assertEqual(sum(1 for w in metal.mask_weights if w > 0), 768)
        overlap = sum(
            1 for w1, w2 in zip(wood.mask_weights, metal.mask_weights) if w1 > 0 and w2 > 0
        )
        self.assertEqual(overlap, 0)

        # Lasso generation region mask
        self.assertIsNotNone(req.region_mask_weights)
        assert req.region_mask_weights is not None
        self.assertEqual(sum(1 for w in req.region_mask_weights if w > 0), 768)
        self.assertEqual(req.region_mask_weights[20 * 64 + 16], 0)  # wood outside lasso
        self.assertEqual(req.region_mask_weights[20 * 64 + 40], 255)  # metal inside lasso

        # Optional reference image
        self.assertIsNotNone(req.reference_image)
        assert req.reference_image is not None
        self.assertEqual((req.reference_image.image.width, req.reference_image.image.height), (64, 64))
        self.assertEqual(req.reference_image.mode, "style")
        self.assertAlmostEqual(req.reference_image.weight, 0.6)

        # Re-serialize and re-parse -> lossless round-trip
        reserialized = serialize_generate_request(req)
        reparsed = parse_generate_request(reserialized, self.caps)
        self.assertEqual(reparsed.image.pixels, req.image.pixels)
        self.assertEqual(reparsed.region_mask_weights, req.region_mask_weights)
        self.assertEqual([m.mask_weights for m in reparsed.materials], [m.mask_weights for m in req.materials])
        assert reparsed.reference_image is not None
        self.assertEqual(reparsed.reference_image.image.pixels, req.reference_image.image.pixels)

    def test_optional_reference_image_and_region_mask_can_be_omitted(self) -> None:
        whole = parse_generate_request(_load_fixture("request_whole_no_ref.json"), self.caps)
        self.assertIsNone(whole.region_mask_weights)
        self.assertIsNone(whole.reference_image)

        lasso_no_ref = parse_generate_request(
            _load_fixture("request_finish_lasso_no_ref.json"), self.caps
        )
        self.assertIsNotNone(lasso_no_ref.region_mask_weights)
        self.assertIsNone(lasso_no_ref.reference_image)

    def test_validation_errors(self) -> None:
        base = _load_fixture("request_whole_no_ref.json")

        # 1) Unsupported mode -> 422 UNSUPPORTED_MODE
        bad = copy.deepcopy(base)
        bad["mode"] = "ultra_upscale"
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_MODE")

        # 2) Unsupported setting key & out-of-range steps -> 422 UNSUPPORTED_SETTING
        bad = copy.deepcopy(base)
        bad["settings"]["cfg_scale"] = 7.5
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

        bad = copy.deepcopy(base)
        bad["settings"]["steps"] = 999
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

        # 3) Corrupted PNG -> 400 INVALID_PNG
        bad = copy.deepcopy(base)
        bad["image_png_base64"] = base64.b64encode(b"not a valid png file").decode("ascii")
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_PNG")

        # 4) Mismatched material mask dimensions -> 422 MASK_DIMENSION_MISMATCH
        bad = copy.deepcopy(base)
        bad["materials"][0]["mask_png_base64"] = RgbaImage.blank(32, 32, (255, 255, 255, 255)).to_base64()
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "MASK_DIMENSION_MISMATCH")

        # 5) Mismatched region mask dimensions -> 422 MASK_DIMENSION_MISMATCH
        bad = copy.deepcopy(base)
        bad["region_mask_png_base64"] = RgbaImage.blank(32, 64, (255, 255, 255, 255)).to_base64()
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "MASK_DIMENSION_MISMATCH")

        # 6) Resolution below min_width -> 422 UNSUPPORTED_RESOLUTION
        bad = copy.deepcopy(base)
        bad["image_png_base64"] = RgbaImage.blank(32, 32, (10, 20, 30, 255)).to_base64()
        bad["materials"] = []
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_RESOLUTION")

        # 7) Boolean edit_revision rejected -> 400 INVALID_FIELD_TYPE
        bad = copy.deepcopy(base)
        bad["edit_revision"] = True
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, self.caps)
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_FIELD_TYPE")

        # 8) Mock fields rejected when server does not support mock_fault_injection
        gpu_caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)
        bad = copy.deepcopy(base)
        bad["mock"] = {"delay_ms": 100}
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad, gpu_caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

    def test_negative_prompt_warning_when_unsupported_in_preview(self) -> None:
        caps = default_mock_capabilities(preview_supports_negative_prompt=False)
        req = parse_generate_request(_load_fixture("request_whole_no_ref.json"), caps)
        self.assertTrue(any("negative_prompt" in w for w in req.warnings))

    def test_cors_policy(self) -> None:
        policy = CorsPolicy(allowed_origins=["https://studio.example"], allow_loopback=True)
        self.assertTrue(policy.is_origin_allowed("http://127.0.0.1:4173"))
        self.assertTrue(policy.is_origin_allowed("http://localhost:4173"))
        self.assertTrue(policy.is_origin_allowed("http://[::1]:4173"))
        self.assertTrue(policy.is_origin_allowed("https://studio.example"))
        self.assertFalse(policy.is_origin_allowed("https://evil.example"))
        self.assertFalse(policy.is_origin_allowed("http://127.0.0.1.evil.example"))
        self.assertFalse(policy.is_origin_allowed("http://localhost@evil.example"))


if __name__ == "__main__":
    unittest.main()
