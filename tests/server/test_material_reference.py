"""Unit tests for per-material reference image foundation (`server/inference/material_reference.py`).

Covers Issue #79 core server guarantees:
- 3 distinct materials (`mat_wood`, `mat_metal`, `mat_lace`) with independent references.
- Replacing and clearing 1 material without mutating the other 2.
- Full 4-way priority matrix: none, global-only, material-only, combined (material overrides global).
- Unsupported-server guard (`server_supports_reference=False`) with zero global fallback leakage.
- Strict payload validation (raw Base64, 8-bit RGBA PNG, dimensions, mode, weight, unknown keys).
- Telemetry redaction (strictly zero raw Base64 in `applied_settings`, audits, and `ApiError`).
- `try/finally` IP-Adapter state isolation guard across multi-material passes and error paths.
- Bit-for-bit NumPy / stdlib parity for opaque RGB averaging.
"""

from __future__ import annotations

import base64
import json
import struct
import types
import unittest
import zlib
from typing import Any

from server.inference import material_reference as mat_ref_mod
from server.inference.base import JobCancelledError
from server.inference.material_reference import (
    DEFAULT_MATERIAL_REFERENCE_MODE,
    DEFAULT_MATERIAL_REFERENCE_WEIGHT,
    MaterialReferenceSpec,
    ResolvedRegionReference,
    _compute_average_opaque_rgb_stdlib,
    build_ip_adapter_scale,
    compute_average_opaque_rgb,
    prepare_material_reference_isolation_guard,
    resolve_regional_references,
    validate_material_reference_payload,
)
from server.png_codec import PNG_SIGNATURE, RgbaImage
from server.protocol import ApiError, ReferenceImageSpec


def _pack_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_rgb_png_base64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Create a valid 8-bit RGB (color_type=2, NOT RGBA) PNG for strict RGBA rejection tests."""
    row = b"\x00" + bytes(rgb) * width
    idat = zlib.compress(row * height)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = PNG_SIGNATURE + _pack_chunk(b"IHDR", ihdr) + _pack_chunk(b"IDAT", idat) + _pack_chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _make_gray_png_base64(width: int, height: int, gray: int = 128) -> str:
    """Create a valid 8-bit Grayscale (color_type=0) PNG for strict RGBA rejection tests."""
    row = b"\x00" + bytes((gray,)) * width
    idat = zlib.compress(row * height)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = PNG_SIGNATURE + _pack_chunk(b"IHDR", ihdr) + _pack_chunk(b"IDAT", idat) + _pack_chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def _make_rgba_image(
    width: int,
    height: int,
    rgba: tuple[int, int, int, int],
    *,
    accent_rgba: tuple[int, int, int, int] | None = None,
) -> RgbaImage:
    buf = bytearray(bytes(rgba) * (width * height))
    if accent_rgba is not None and width * height >= 4:
        buf[0:4] = bytes(accent_rgba)
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


class _FakeIpAdapterPipe:
    """Mock Diffusers pipeline tracking exact IP-Adapter lifecycle and call order."""

    def __init__(
        self,
        *,
        has_unload: bool = True,
        fail_on_set_scale: bool = False,
        fail_on_unload: bool = False,
    ) -> None:
        self.events: list[tuple[str, Any]] = []
        self.ip_adapter_loaded: bool = False
        self.current_scale: Any = None
        self.load_count: int = 0
        self.unload_count: int = 0
        self._fail_on_set_scale = fail_on_set_scale
        self._fail_on_unload = fail_on_unload
        if not has_unload:
            self.unload_ip_adapter = None  # type: ignore[assignment]

    def load_ip_adapter(
        self,
        repo: str,
        *,
        subfolder: str,
        weight_name: str,
        local_files_only: bool = False,
    ) -> None:
        self.ip_adapter_loaded = True
        self.load_count += 1
        self.events.append(("load", (repo, subfolder, weight_name, local_files_only)))

    def to(self, *, device: str | None = None, dtype: Any = None) -> "_FakeIpAdapterPipe":
        self.events.append(("to", (device, dtype)))
        return self

    def set_ip_adapter_scale(self, scale: Any) -> None:
        self.events.append(("set_scale", scale))
        if self._fail_on_set_scale:
            raise RuntimeError("Simulated set_ip_adapter_scale failure")
        self.current_scale = scale

    def unload_ip_adapter(self) -> None:
        self.events.append(("unload", None))
        if self._fail_on_unload:
            raise RuntimeError("Simulated unload failure")
        self.ip_adapter_loaded = False
        self.current_scale = None
        self.unload_count += 1


class TestMaterialReferenceValidation(unittest.TestCase):
    def setUp(self) -> None:
        self.wood_img = _make_rgba_image(16, 16, (139, 90, 43, 255), accent_rgba=(92, 58, 30, 255))
        self.metal_img = _make_rgba_image(16, 16, (186, 196, 208, 255), accent_rgba=(235, 240, 246, 255))
        self.lace_img = _make_rgba_image(16, 16, (255, 212, 212, 255), accent_rgba=(255, 255, 255, 180))
        self.wood_b64 = self.wood_img.to_base64()
        self.metal_b64 = self.metal_img.to_base64()
        self.lace_b64 = self.lace_img.to_base64()

    def test_valid_payloads_defaults_and_transparent_normalization(self) -> None:
        self.assertIsNone(validate_material_reference_payload(None, "mat_wood", 2048, 2048))

        # Defaults applied when mode & weight omitted
        spec_default = validate_material_reference_payload(
            {"image_png_base64": self.wood_b64},
            "mat_wood",
            2048,
            2048,
        )
        assert spec_default is not None
        self.assertEqual(spec_default.mode, DEFAULT_MATERIAL_REFERENCE_MODE)
        self.assertAlmostEqual(spec_default.weight, DEFAULT_MATERIAL_REFERENCE_WEIGHT)
        self.assertEqual(spec_default.image.pixels, self.wood_img.pixels)

        # Explicit modes and boundary weights (0.0, 1.0)
        for mode, weight in (("style", 0.0), ("texture", 0.55), ("pattern", 1.0)):
            spec = validate_material_reference_payload(
                {"image_png_base64": self.lace_b64, "mode": mode, "weight": weight},
                "mat_lace",
                2048,
                2048,
            )
            assert spec is not None
            self.assertEqual(spec.mode, mode)
            self.assertEqual(spec.weight, float(weight))

        # Dirty RGB under alpha == 0 is canonicalized to (0, 0, 0, 0)
        dirty_pixels = bytes((240, 12, 99, 0)) + bytes((10, 20, 30, 255)) * 15
        dirty_img = RgbaImage(width=4, height=4, pixels=dirty_pixels)
        spec_norm = validate_material_reference_payload(
            {"image_png_base64": dirty_img.to_base64(), "mode": "texture", "weight": 0.4},
            "mat_clean",
            64,
            64,
        )
        assert spec_norm is not None
        self.assertEqual(spec_norm.image.get_pixel(0, 0), (0, 0, 0, 0))
        self.assertEqual(spec_norm.image.get_pixel(1, 0), (10, 20, 30, 255))

    def test_invalid_png_and_base64_rejected(self) -> None:
        # Data URI prefix rejected
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {"image_png_base64": f"data:image/png;base64,{self.wood_b64}", "mode": "texture", "weight": 0.5},
                "mat_wood",
                2048,
                2048,
            )
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_BASE64")

        # Malformed Base64 rejected
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {"image_png_base64": "%%%not-base64%%%", "mode": "texture", "weight": 0.5},
                "mat_wood",
                2048,
                2048,
            )
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_BASE64")

        # Non-PNG bytes rejected
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {
                    "image_png_base64": base64.b64encode(b"JFIF not a png file").decode("ascii"),
                    "mode": "texture",
                    "weight": 0.5,
                },
                "mat_wood",
                2048,
                2048,
            )
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_PNG")

        # Corrupted CRC32 rejected
        raw_png = bytearray(self.wood_img.to_png_bytes())
        raw_png[-1] ^= 0xFF
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {
                    "image_png_base64": base64.b64encode(bytes(raw_png)).decode("ascii"),
                    "mode": "texture",
                    "weight": 0.5,
                },
                "mat_wood",
                2048,
                2048,
            )
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_PNG")

        # Non-RGBA 8-bit PNG (RGB color_type=2 and Grayscale color_type=0) rejected under strict 8-bit RGBA check
        for bad_b64 in (_make_rgb_png_base64(8, 8, (120, 80, 40)), _make_gray_png_base64(8, 8, 200)):
            with self.assertRaises(ApiError) as ctx:
                validate_material_reference_payload(
                    {"image_png_base64": bad_b64, "mode": "texture", "weight": 0.5},
                    "mat_wood",
                    2048,
                    2048,
                )
            self.assertEqual(ctx.exception.http_status, 400)
            self.assertEqual(ctx.exception.error_code, "INVALID_PNG")

    def test_invalid_weights_modes_dimensions_and_fields_rejected(self) -> None:
        # Invalid weights (out of [0, 1], NaN, Inf, bool, string)
        for bad_weight in (-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.5"):
            with self.assertRaises(ApiError) as ctx:
                validate_material_reference_payload(
                    {"image_png_base64": self.wood_b64, "mode": "texture", "weight": bad_weight},
                    "mat_wood",
                    2048,
                    2048,
                )
            self.assertEqual(ctx.exception.http_status, 422)
            self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

        # Invalid modes
        for bad_mode in ("color", "composition", "", None, 42):
            with self.assertRaises(ApiError) as ctx:
                validate_material_reference_payload(
                    {"image_png_base64": self.wood_b64, "mode": bad_mode, "weight": 0.5},
                    "mat_wood",
                    2048,
                    2048,
                )
            self.assertEqual(ctx.exception.http_status, 422)
            self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

        # Oversized & undersized dimensions
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {"image_png_base64": self.wood_b64, "mode": "texture", "weight": 0.5},
                "mat_wood",
                max_width=8,
                max_height=8,
            )
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_RESOLUTION")

        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {"image_png_base64": self.wood_b64, "mode": "texture", "weight": 0.5},
                "mat_wood",
                max_width=2048,
                max_height=2048,
                min_width=64,
                min_height=64,
            )
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_RESOLUTION")

        # Unknown key, missing image, non-dict, invalid material_id
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {"image_png_base64": self.wood_b64, "mode": "texture", "weight": 0.5, "extra": 1},
                "mat_wood",
                2048,
                2048,
            )
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload({"mode": "texture", "weight": 0.5}, "mat_wood", 2048, 2048)
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "MISSING_FIELD")

        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload("not-a-dict", "mat_wood", 2048, 2048)
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_FIELD_TYPE")

        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload({"image_png_base64": self.wood_b64}, "  ", 2048, 2048)
        self.assertEqual(ctx.exception.http_status, 400)
        self.assertEqual(ctx.exception.error_code, "INVALID_FIELD_VALUE")


class TestRegionalReferenceResolution(unittest.TestCase):
    def setUp(self) -> None:
        self.wood_ref = MaterialReferenceSpec(
            image=_make_rgba_image(16, 16, (139, 90, 43, 255)),
            mode="texture",
            weight=0.75,
        )
        self.metal_ref = MaterialReferenceSpec(
            image=_make_rgba_image(16, 16, (186, 196, 208, 255)),
            mode="style",
            weight=0.55,
        )
        self.lace_ref_a = MaterialReferenceSpec(
            image=_make_rgba_image(16, 16, (255, 212, 212, 255)),
            mode="pattern",
            weight=0.85,
        )
        self.lace_ref_b = MaterialReferenceSpec(
            image=_make_rgba_image(16, 16, (255, 160, 190, 255), accent_rgba=(255, 255, 255, 255)),
            mode="pattern",
            weight=0.92,
        )
        self.global_style_ref = ReferenceImageSpec(
            image=_make_rgba_image(16, 16, (40, 60, 110, 255)),
            mode="style",
            weight=0.6,
        )
        self.region_ids = ("mat_wood", "mat_metal", "mat_lace")

    def test_three_distinct_materials_and_replace_clear_isolation(self) -> None:
        refs = {
            "mat_wood": self.wood_ref,
            "mat_metal": self.metal_ref,
            "mat_lace": self.lace_ref_a,
        }
        res_initial = resolve_regional_references(refs, None, self.region_ids)

        self.assertTrue(res_initial.any_reference_applied)
        self.assertTrue(res_initial.has_per_material_overrides)
        self.assertIsNone(res_initial.global_reference)
        self.assertEqual(res_initial.unassigned.source, "none")
        self.assertIsNone(res_initial.unassigned.reference)

        self.assertEqual(res_initial.regions["mat_wood"].source, "material")
        self.assertEqual(res_initial.regions["mat_metal"].source, "material")
        self.assertEqual(res_initial.regions["mat_lace"].source, "material")
        digests = {
            res_initial.regions[rid].reference.image_digest()  # type: ignore[union-attr]
            for rid in self.region_ids
        }
        self.assertEqual(len(digests), 3)

        # Replace mat_lace reference without mutating mat_wood or mat_metal
        refs_replaced = dict(refs)
        refs_replaced["mat_lace"] = self.lace_ref_b
        res_replaced = resolve_regional_references(refs_replaced, None, self.region_ids)

        self.assertEqual(res_replaced.regions["mat_wood"].reference, self.wood_ref)
        self.assertEqual(res_replaced.regions["mat_metal"].reference, self.metal_ref)
        self.assertEqual(res_replaced.regions["mat_lace"].reference, self.lace_ref_b)
        self.assertNotEqual(
            res_replaced.regions["mat_lace"].reference.image_digest(),  # type: ignore[union-attr]
            res_initial.regions["mat_lace"].reference.image_digest(),  # type: ignore[union-attr]
        )

        # Clear mat_lace -> falls back to global style (when present) or none (when absent)
        refs_cleared = dict(refs_replaced)
        refs_cleared["mat_lace"] = None

        res_cleared_no_global = resolve_regional_references(refs_cleared, None, self.region_ids)
        self.assertEqual(res_cleared_no_global.regions["mat_lace"].source, "none")
        self.assertIsNone(res_cleared_no_global.regions["mat_lace"].reference)
        self.assertEqual(res_cleared_no_global.regions["mat_wood"].reference, self.wood_ref)
        self.assertEqual(res_cleared_no_global.regions["mat_metal"].reference, self.metal_ref)

        res_cleared_with_global = resolve_regional_references(
            refs_cleared, self.global_style_ref, self.region_ids
        )
        self.assertEqual(res_cleared_with_global.regions["mat_lace"].source, "global")
        assert res_cleared_with_global.regions["mat_lace"].reference is not None
        self.assertEqual(
            res_cleared_with_global.regions["mat_lace"].reference.image.pixels,
            self.global_style_ref.image.pixels,
        )
        self.assertEqual(res_cleared_with_global.regions["mat_wood"].source, "material")
        self.assertEqual(res_cleared_with_global.regions["mat_metal"].source, "material")

    def test_four_way_priority_matrix(self) -> None:
        # 1) No reference (neither global nor material)
        r_none = resolve_regional_references({}, None, self.region_ids)
        self.assertFalse(r_none.any_reference_applied)
        self.assertFalse(r_none.has_per_material_overrides)
        self.assertIsNone(r_none.global_reference)
        for rid in self.region_ids:
            self.assertEqual(r_none.regions[rid].source, "none")
            self.assertIsNone(r_none.regions[rid].reference)
        self.assertEqual(r_none.unassigned.source, "none")

        # 2) Global-only
        r_global = resolve_regional_references({}, self.global_style_ref, self.region_ids)
        self.assertTrue(r_global.any_reference_applied)
        self.assertFalse(r_global.has_per_material_overrides)
        self.assertIsNotNone(r_global.global_reference)
        for rid in self.region_ids:
            self.assertEqual(r_global.regions[rid].source, "global")
            assert r_global.regions[rid].reference is not None
            self.assertEqual(r_global.regions[rid].reference.mode, "style")
            self.assertAlmostEqual(r_global.regions[rid].reference.weight, 0.6)
        self.assertEqual(r_global.unassigned.source, "global")

        # 3) Material-only (wood & lace have refs; metal & unassigned must stay none!)
        r_mat = resolve_regional_references(
            {"mat_wood": self.wood_ref, "mat_lace": self.lace_ref_a},
            None,
            self.region_ids,
        )
        self.assertTrue(r_mat.any_reference_applied)
        self.assertTrue(r_mat.has_per_material_overrides)
        self.assertIsNone(r_mat.global_reference)
        self.assertEqual(r_mat.regions["mat_wood"].source, "material")
        self.assertEqual(r_mat.regions["mat_metal"].source, "none")
        self.assertEqual(r_mat.regions["mat_lace"].source, "material")
        self.assertEqual(r_mat.unassigned.source, "none")

        # 4) Combined: material overrides global inside its mask; metal & unassigned inherit global
        r_both = resolve_regional_references(
            {"mat_wood": self.wood_ref, "mat_lace": self.lace_ref_a},
            self.global_style_ref,
            self.region_ids,
        )
        self.assertTrue(r_both.any_reference_applied)
        self.assertTrue(r_both.has_per_material_overrides)
        self.assertIsNotNone(r_both.global_reference)
        self.assertEqual(r_both.regions["mat_wood"].source, "material")
        self.assertEqual(r_both.regions["mat_wood"].reference, self.wood_ref)
        self.assertEqual(r_both.regions["mat_metal"].source, "global")
        assert r_both.regions["mat_metal"].reference is not None
        self.assertEqual(r_both.regions["mat_metal"].reference.image.pixels, self.global_style_ref.image.pixels)
        self.assertEqual(r_both.regions["mat_lace"].source, "material")
        self.assertEqual(r_both.regions["mat_lace"].reference, self.lace_ref_a)
        self.assertEqual(r_both.unassigned.source, "global")

    def test_unsupported_server_guard_zero_global_leak(self) -> None:
        # Both per-material refs AND global ref present when server does NOT support reference images
        res = resolve_regional_references(
            {
                "mat_wood": self.wood_ref,
                "mat_metal": self.metal_ref,
                "mat_lace": self.lace_ref_a,
                "mat_orphan": self.lace_ref_b,
            },
            self.global_style_ref,
            self.region_ids,
            server_supports_reference=False,
        )
        self.assertFalse(res.server_supports_reference)
        self.assertFalse(res.any_reference_applied)
        self.assertFalse(res.has_per_material_overrides)
        self.assertIsNone(res.global_reference)
        self.assertEqual(res.unassigned.source, "none")
        self.assertIsNone(res.unassigned.reference)

        for rid in self.region_ids:
            entry = res.regions[rid]
            self.assertEqual(entry.source, "none")
            self.assertIsNone(entry.reference)
            self.assertIsNotNone(entry.warning)
            assert entry.warning is not None
            self.assertIn(rid, entry.warning)
            self.assertIn("without global fallback", entry.warning)

        # Orphan material ref outside active region_ids also warned & never promoted globally
        self.assertTrue(any("mat_orphan" in w for w in res.warnings))
        self.assertTrue(any("Global reference image" in w for w in res.warnings))

        # Material-only refs with unsupported server must ALSO produce 0 global leak
        res_mat_only = resolve_regional_references(
            {"mat_lace": self.lace_ref_a},
            None,
            ("mat_wood", "mat_lace"),
            server_supports_reference=False,
        )
        self.assertIsNone(res_mat_only.global_reference)
        self.assertEqual(res_mat_only.regions["mat_wood"].source, "none")
        self.assertIsNone(res_mat_only.regions["mat_wood"].warning)
        self.assertEqual(res_mat_only.regions["mat_lace"].source, "none")
        self.assertIsNotNone(res_mat_only.regions["mat_lace"].warning)
        self.assertEqual(res_mat_only.unassigned.source, "none")

    def test_zero_weight_override_and_unassigned_protection(self) -> None:
        # Weight 0.0 on a per-material reference remains a material override (does not silently revert to global)
        zero_weight_lace = MaterialReferenceSpec(
            image=self.lace_ref_a.image,
            mode="pattern",
            weight=0.0,
        )
        res = resolve_regional_references(
            {"mat_lace": zero_weight_lace, "unassigned": self.wood_ref},
            self.global_style_ref,
            ("mat_lace", "unassigned"),
        )
        self.assertEqual(res.regions["mat_lace"].source, "material")
        assert res.regions["mat_lace"].reference is not None
        self.assertEqual(res.regions["mat_lace"].reference.weight, 0.0)
        # Reserved "unassigned" region can NEVER be hijacked by a per-material ref entry
        self.assertEqual(res.regions["unassigned"].source, "global")
        assert res.regions["unassigned"].reference is not None
        self.assertEqual(
            res.regions["unassigned"].reference.image.pixels,
            self.global_style_ref.image.pixels,
        )
        self.assertEqual(res.unassigned.source, "global")

    def test_telemetry_redaction_never_leaks_base64(self) -> None:
        wood_b64 = self.wood_ref.image.to_base64()
        metal_b64 = self.metal_ref.image.to_base64()
        lace_b64 = self.lace_ref_a.image.to_base64()
        global_b64 = self.global_style_ref.image.to_base64()

        res = resolve_regional_references(
            {"mat_wood": self.wood_ref, "mat_lace": self.lace_ref_a},
            self.global_style_ref,
            self.region_ids,
        )

        # Exact applied_settings schema: material_id -> { source, weight, mode }
        self.assertEqual(
            res.applied_settings,
            {
                "mat_wood": {"source": "material", "weight": 0.75, "mode": "texture"},
                "mat_metal": {"source": "global", "weight": 0.6, "mode": "style"},
                "mat_lace": {"source": "material", "weight": 0.85, "mode": "pattern"},
            },
        )

        telemetry_blob = json.dumps(
            {
                "applied_settings": res.applied_settings,
                "summary": res.to_applied_settings_summary(),
                "spec_audit": self.wood_ref.to_audit_dict(),
                "warnings": list(res.warnings),
            }
        )
        self.assertNotIn("image_png_base64", telemetry_blob)
        self.assertNotIn("iVBOR", telemetry_blob)
        for secret_b64 in (wood_b64, metal_b64, lace_b64, global_b64):
            self.assertNotIn(secret_b64[:24], telemetry_blob)

        # Error serialization must also never echo raw Base64
        with self.assertRaises(ApiError) as ctx:
            validate_material_reference_payload(
                {"image_png_base64": wood_b64, "mode": "invalid_mode", "weight": 0.5},
                "mat_wood",
                2048,
                2048,
            )
        err_blob = json.dumps(ctx.exception.to_dict())
        self.assertNotIn("iVBOR", err_blob)
        self.assertNotIn(wood_b64[:24], err_blob)


class TestMaterialReferenceIsolationGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.wood_ref = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (139, 90, 43, 255)),
            mode="texture",
            weight=0.75,
        )
        self.metal_ref = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (186, 196, 208, 255)),
            mode="style",
            weight=0.55,
        )
        self.lace_ref = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (255, 212, 212, 255)),
            mode="pattern",
            weight=0.85,
        )
        self.fake_pil = types.SimpleNamespace(
            frombytes=lambda mode, size, data: types.SimpleNamespace(
                mode=mode, size=size, data=data
            )
        )

    def test_multi_material_passes_isolate_and_reset_between_regions(self) -> None:
        pipe = _FakeIpAdapterPipe()
        res = resolve_regional_references(
            {"mat_wood": self.wood_ref, "mat_metal": self.metal_ref, "mat_lace": None},
            None,
            ("mat_wood", "mat_metal", "mat_lace"),
        )
        guard = prepare_material_reference_isolation_guard(
            pipe,
            method="instantstyle",
            pil_image_module=self.fake_pil,
            device="cuda",
            torch_dtype="bf16",
        )

        # Pass 1: mat_wood (texture)
        with guard.isolate(res.regions["mat_wood"]) as ctx_wood:
            self.assertTrue(ctx_wood.active)
            self.assertTrue(pipe.ip_adapter_loaded)
            self.assertEqual(ctx_wood.scale, build_ip_adapter_scale(self.wood_ref, method="instantstyle"))
            kwargs = ctx_wood.call_kwargs()
            self.assertIn("ip_adapter_image", kwargs)
            self.assertEqual(kwargs["ip_adapter_image"].data[:3], bytes((139, 90, 43)))
        # Immediately unloaded after Pass 1
        self.assertFalse(pipe.ip_adapter_loaded)
        self.assertIsNone(ctx_wood.ip_adapter_image)
        self.assertTrue(ctx_wood.cleaned_up)
        self.assertEqual(pipe.unload_count, 1)

        # Pass 2: mat_metal (style) — sees ONLY metal image & style-block scale
        with guard.isolate(res.regions["mat_metal"]) as ctx_metal:
            self.assertTrue(ctx_metal.active)
            self.assertTrue(pipe.ip_adapter_loaded)
            self.assertEqual(ctx_metal.scale, {"up": {"block_0": [0.0, 0.55, 0.0]}})
            kwargs = ctx_metal.call_kwargs()
            self.assertEqual(kwargs["ip_adapter_image"].data[:3], bytes((186, 196, 208)))
        self.assertFalse(pipe.ip_adapter_loaded)
        self.assertEqual(pipe.unload_count, 2)

        # Pass 3: mat_lace (cleared -> source="none") — NO IP-Adapter loaded, ZERO bleed
        with guard.isolate(res.regions["mat_lace"]) as ctx_lace:
            self.assertFalse(ctx_lace.active)
            self.assertFalse(pipe.ip_adapter_loaded)
            self.assertEqual(ctx_lace.call_kwargs(), {})
        self.assertEqual(pipe.load_count, 2)
        self.assertEqual(pipe.unload_count, 2)
        self.assertEqual(guard.cleanup_count, 2)
        self.assertEqual(len(guard.pass_audit), 3)
        self.assertNotIn("iVBOR", json.dumps(guard.pass_audit))

    def test_direct_context_manager_and_exception_cleanup_guarantees(self) -> None:
        pipe = _FakeIpAdapterPipe()
        resolved_lace = ResolvedRegionReference(
            region_id="mat_lace",
            source="material",
            reference=self.lace_ref,
        )

        # Mid-pass cancellation / exception still unloads IP-Adapter cleanly
        with self.assertRaises(JobCancelledError):
            with prepare_material_reference_isolation_guard(
                pipe, resolved_lace, method="instantstyle"
            ) as ctx:
                self.assertTrue(pipe.ip_adapter_loaded)
                self.assertEqual(ctx.scale, 0.85)  # pattern uses full scalar scale
                raise JobCancelledError("Cancelled mid-denoising")

        self.assertFalse(pipe.ip_adapter_loaded)
        self.assertIsNone(pipe.current_scale)
        self.assertEqual(pipe.unload_count, 1)

        # Partial __enter__ failure (set_ip_adapter_scale raises AFTER load_ip_adapter succeeded)
        failing_pipe = _FakeIpAdapterPipe(fail_on_set_scale=True)
        with self.assertRaises(RuntimeError):
            with prepare_material_reference_isolation_guard(
                failing_pipe, resolved_lace, method="instantstyle"
            ):
                pass
        self.assertFalse(failing_pipe.ip_adapter_loaded)
        self.assertEqual(failing_pipe.unload_count, 1)

        # Pipe without unload_ip_adapter falls back to zeroing scale
        no_unload_pipe = _FakeIpAdapterPipe(has_unload=False)
        with prepare_material_reference_isolation_guard(
            no_unload_pipe, resolved_lace, method="ip_adapter"
        ) as ctx2:
            self.assertEqual(no_unload_pipe.current_scale, 0.85)
            self.assertTrue(ctx2.active)
        self.assertEqual(no_unload_pipe.current_scale, 0.0)

        # Stateless fallback pipe without load_ip_adapter
        stateless_pipe = types.SimpleNamespace()
        with prepare_material_reference_isolation_guard(stateless_pipe, resolved_lace) as ctx3:
            self.assertTrue(ctx3.active)
            self.assertEqual(ctx3.fallback_rgb, (255, 212, 212))
            self.assertEqual(ctx3.call_kwargs(), {})
            self.assertIsNotNone(ctx3.warning)
        self.assertFalse(ctx3.active)
        self.assertIsNone(ctx3.fallback_rgb)
        self.assertTrue(ctx3.cleaned_up)

        # Nested pass raises RuntimeError instead of silently clobbering active IP-Adapter
        guard = prepare_material_reference_isolation_guard(pipe)
        with guard.isolate(resolved_lace):
            with self.assertRaises(RuntimeError):
                with guard.isolate(resolved_lace):
                    pass
        self.assertFalse(pipe.ip_adapter_loaded)

        # Unload failure still zeroes scale as fallback and releases active guard lock
        bad_unload_pipe = _FakeIpAdapterPipe(fail_on_unload=True)
        bad_guard = prepare_material_reference_isolation_guard(bad_unload_pipe)
        with self.assertRaises(RuntimeError):
            with bad_guard.isolate(resolved_lace):
                pass
        self.assertEqual(bad_unload_pipe.current_scale, 0.0)
        # Guard is unlocked so subsequent passes are not deadlocked
        resolved_none = ResolvedRegionReference(region_id="mat_wood", source="none", reference=None)
        with bad_guard.isolate(resolved_none) as next_ctx:
            self.assertFalse(next_ctx.active)

    def test_average_opaque_rgb_numpy_stdlib_parity(self) -> None:
        samples = [
            RgbaImage.blank(4, 4, (0, 0, 0, 0)),
            RgbaImage.blank(4, 4, (139, 90, 43, 255)),
            RgbaImage(
                width=2,
                height=2,
                pixels=bytes(
                    [
                        255, 0, 0, 0,       # fully transparent with dirty RGB -> excluded
                        100, 150, 200, 1,   # semi-transparent -> included
                        201, 51, 101, 128,  # semi-transparent -> included
                        10, 20, 30, 255,    # opaque -> included
                    ]
                ),
            ),
        ]
        for img in samples:
            expected = _compute_average_opaque_rgb_stdlib(img)
            actual = compute_average_opaque_rgb(img)
            self.assertEqual(actual, expected)
            if mat_ref_mod._NP is not None:
                self.assertEqual(mat_ref_mod._compute_average_opaque_rgb_numpy(img), expected)


if __name__ == "__main__":
    unittest.main()
