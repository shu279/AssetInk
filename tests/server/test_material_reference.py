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
import threading
import types
import unittest
import warnings
import zlib
from typing import Any

from server.inference import material_reference as mat_ref_mod
from server.inference.base import JobCancelledError
from server.inference.material_reference import (
    DEFAULT_MATERIAL_REFERENCE_MODE,
    DEFAULT_MATERIAL_REFERENCE_WEIGHT,
    IpAdapterEmbedCache,
    MaterialReferenceSpec,
    ResidentIpAdapterManager,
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


class _FakeResidentTensor:
    def __init__(self, tag: str, size_bytes: int, device: str = "cuda:0", dtype: str = "bf16") -> None:
        self.tag = tag
        self._size_bytes = size_bytes
        self.device = device
        self.dtype = dtype

    def element_size(self) -> int:
        return 1

    def nelement(self) -> int:
        return self._size_bytes

    def to(self, device: Any = None, dtype: Any = None) -> "_FakeResidentTensor":
        if device is not None:
            self.device = str(device)
        if dtype is not None:
            self.dtype = str(dtype)
        return self


class _FakeResidentPipe:
    """Mock Diffusers pipe exposing UNet `attn_processors` / `set_attn_processor` & embeds API."""

    def __init__(self, *, fail_on_load: bool = False, fail_on_scale: bool = False) -> None:
        self.base_procs = {
            "down.0.attn2.processor": types.SimpleNamespace(kind="base", idx=0),
            "up.0.attn2.processor": types.SimpleNamespace(kind="base", idx=1),
        }
        self._procs = dict(self.base_procs)
        self.encoder_hid_proj: Any = None
        self.config: dict[str, Any] = {"encoder_hid_dim_type": None}
        self.unet = self
        self.image_encoder: Any = None
        self.load_count = 0
        self.unload_count = 0
        self.encode_count = 0
        self.pipe_to_count = 0
        self.last_load_kwargs: dict[str, Any] = {}
        self.current_scale: Any = None
        self.scale_calls: list[Any] = []
        self.fail_on_load = fail_on_load
        self.fail_on_scale = fail_on_scale

    @property
    def attn_processors(self) -> dict[str, Any]:
        return dict(self._procs)

    def register_to_config(self, **kwargs: Any) -> None:
        self.config.update(kwargs)

    def set_attn_processor(self, processor: dict[str, Any]) -> None:
        # Pop keys like real Diffusers UNet2DConditionModel.set_attn_processor
        new_procs = {}
        for k in list(self._procs.keys()):
            new_procs[k] = processor.pop(k)
        self._procs = new_procs

    def to(self, device: Any = None, dtype: Any = None) -> "_FakeResidentPipe":
        self.pipe_to_count += 1
        return self

    def load_ip_adapter(
        self,
        repo: str,
        *,
        subfolder: str = "",
        weight_name: str = "",
        local_files_only: bool = False,
        low_cpu_mem_usage: bool = False,
    ) -> None:
        self.last_load_kwargs = {
            "repo": repo,
            "subfolder": subfolder,
            "weight_name": weight_name,
            "local_files_only": local_files_only,
            "low_cpu_mem_usage": low_cpu_mem_usage,
        }
        if self.fail_on_load:
            # Partially mutate UNet before raising to verify rollback
            self.encoder_hid_proj = types.SimpleNamespace(kind="partial_broken")
            self.register_to_config(encoder_hid_dim_type="ip_image_proj")
            raise RuntimeError("Simulated mid-load weight failure")
        self.load_count += 1
        self.image_encoder = types.SimpleNamespace(kind="clip", device="cuda:0", dtype="bf16")
        self.encoder_hid_proj = types.SimpleNamespace(kind="ip_proj", device="cuda:0", dtype="bf16")
        self.register_to_config(encoder_hid_dim_type="ip_image_proj")
        self.set_attn_processor(
            {
                "down.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=0, scale=[1.0]),
                "up.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=1, scale=[1.0]),
            }
        )

    def unload_ip_adapter(self) -> None:
        self.unload_count += 1
        self.image_encoder = None
        self.encoder_hid_proj = None
        self.register_to_config(encoder_hid_dim_type=None)
        self.set_attn_processor(dict(self.base_procs))

    def set_ip_adapter_scale(self, scale: Any) -> None:
        if self.fail_on_scale and scale != 0.0:
            raise RuntimeError("Simulated scale failure")
        self.scale_calls.append(scale)
        self.current_scale = scale
        for proc in self._procs.values():
            if hasattr(proc, "scale"):
                if isinstance(proc.scale, list):
                    val = float(scale) if isinstance(scale, (int, float)) else 1.0
                    proc.scale = [val] * len(proc.scale)
                else:
                    proc.scale = float(scale) if isinstance(scale, (int, float)) else 1.0

    def prepare_ip_adapter_image_embeds(
        self,
        ip_adapter_image: Any,
        ip_adapter_image_embeds: Any,
        device: Any,
        num_images_per_prompt: int,
        do_classifier_free_guidance: bool,
    ) -> list[_FakeResidentTensor]:
        self.encode_count += 1
        return [_FakeResidentTensor(f"emb-{self.encode_count}", size_bytes=1024)]

    def __call__(self, *, ip_adapter_image_embeds: Any = None, ip_adapter_image: Any = None) -> None:
        return None


class TestResidentIpAdapterAndEmbedCache(unittest.TestCase):
    def test_embed_cache_lru_bounds_oversized_and_thread_safety(self) -> None:
        cache = IpAdapterEmbedCache(max_entries=3, max_bytes=2500)
        k1 = cache.make_key(image_sha256="a" * 64, adapter_key="adp", do_cfg=True)
        k2 = cache.make_key(image_sha256="b" * 64, adapter_key="adp", do_cfg=True)
        k3 = cache.make_key(image_sha256="c" * 64, adapter_key="adp", do_cfg=True)
        k4 = cache.make_key(image_sha256="d" * 64, adapter_key="adp", do_cfg=True)

        # Put k1 (1000B) and k2 (1000B) -> 2000B <= 2500B
        stored1, _ = cache.put(k1, [_FakeResidentTensor("t1", 1000)])
        stored2, _ = cache.put(k2, [_FakeResidentTensor("t2", 1000)])
        self.assertTrue(stored1 and stored2)
        self.assertEqual(cache.entry_count, 2)
        self.assertEqual(cache.total_bytes, 2000)

        # Touch k1 so k2 becomes LRU; inserting k3 (1000B) evicts k2 (not k1!)
        self.assertIsNotNone(cache.get(k1))
        stored3, _ = cache.put(k3, [_FakeResidentTensor("t3", 1000)])
        self.assertTrue(stored3)
        self.assertIsNotNone(cache.get(k1))
        self.assertIsNone(cache.get(k2))
        self.assertIsNotNone(cache.get(k3))
        self.assertLessEqual(cache.total_bytes, 2500)

        # Oversized single entry (> max_bytes) is never stored and never breaches cap
        stored_big, _ = cache.put(k4, [_FakeResidentTensor("huge", 9999)])
        self.assertFalse(stored_big)
        self.assertLessEqual(cache.total_bytes, 2500)
        self.assertEqual(cache.stats()["oversized_skips"], 1)

        # Key separation across do_cfg / num_images_per_prompt / device / dtype / adapter_key
        k_nocfg = cache.make_key(image_sha256="a" * 64, adapter_key="adp", do_cfg=False)
        k_fp16 = cache.make_key(image_sha256="a" * 64, adapter_key="adp", do_cfg=True, dtype="fp16")
        k_n2 = cache.make_key(image_sha256="a" * 64, adapter_key="adp", do_cfg=True, num_images_per_prompt=2)
        self.assertEqual(len({k1, k_nocfg, k_fp16, k_n2}), 4)

        # Clear empties cache completely
        cleared = cache.clear()
        self.assertEqual(cleared, 2)
        self.assertEqual(cache.entry_count, 0)
        self.assertEqual(cache.total_bytes, 0)

        # Multi-threaded put/get/clear stress
        errors: list[Exception] = []

        def _worker(tid: int) -> None:
            try:
                for step in range(40):
                    kk = cache.make_key(
                        image_sha256=f"{tid:02d}_{step % 5:02d}",
                        adapter_key="adp",
                        do_cfg=True,
                    )
                    cache.put(kk, [_FakeResidentTensor(f"{tid}-{step}", 500)])
                    cache.get(kk)
                    if step == 20 and tid == 0:
                        cache.clear()
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertLessEqual(cache.entry_count, 3)
        self.assertLessEqual(cache.total_bytes, 2500)

    def test_resident_manager_swap_rollback_preload_and_guard_isolation(self) -> None:
        ref_spec = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (139, 90, 43, 255)),
            mode="texture",
            weight=0.7,
        )
        resolved = ResolvedRegionReference(region_id="mat_wood", source="material", reference=ref_spec)

        # 1) Normal resident lifecycle across 12 passes: load once, encode once, unload 0 times
        pipe = _FakeResidentPipe()
        mgr = ResidentIpAdapterManager()
        mgr.bind_pipeline(pipe)
        guard = prepare_material_reference_isolation_guard(
            pipe,
            method="instantstyle",
            resident_manager=mgr,
            do_cfg=True,
            dtype_key="bf16",
        )
        for _ in range(12):
            with guard.isolate(resolved) as ctx:
                self.assertTrue(ctx.used_resident_swap)
                self.assertIn("ip_adapter_image_embeds", ctx.call_kwargs())
                self.assertNotIn("ip_adapter_image", ctx.call_kwargs())
                self.assertIsNotNone(pipe.encoder_hid_proj)
                self.assertEqual(pipe.config["encoder_hid_dim_type"], "ip_image_proj")
            # Detached back to exact original base processors after EVERY pass
            for k, bp in pipe.base_procs.items():
                self.assertIs(pipe.attn_processors[k], bp)
            self.assertIsNone(pipe.encoder_hid_proj)
            self.assertIsNone(pipe.config["encoder_hid_dim_type"])
            # Detached IP processors have their `.scale` zeroed directly without
            # invoking a redundant `pipe.set_ip_adapter_scale(0.0)` walk on detach.
            assert mgr._ip_attn_processors is not None
            for ip_proc in mgr._ip_attn_processors.values():
                self.assertEqual(ip_proc.scale, [0.0])

        self.assertEqual(pipe.load_count, 1)
        self.assertEqual(pipe.unload_count, 0)
        self.assertEqual(pipe.encode_count, 1)
        self.assertEqual(pipe.pipe_to_count, 0)
        self.assertEqual(len(pipe.scale_calls), 12)
        self.assertNotIn(0.0, pipe.scale_calls)
        self.assertTrue(pipe.last_load_kwargs["low_cpu_mem_usage"])
        self.assertEqual(guard.cache_hits, 11)
        self.assertEqual(guard.cache_misses, 1)

        # 2) Mid-pass JobCancelledError and set_ip_adapter_scale failure still detach back to base!
        with self.assertRaises(JobCancelledError):
            with guard.isolate(resolved):
                raise JobCancelledError("Cancelled mid-step")
        for k, bp in pipe.base_procs.items():
            self.assertIs(pipe.attn_processors[k], bp)
        self.assertIsNone(pipe.encoder_hid_proj)

        pipe_bad_scale = _FakeResidentPipe(fail_on_scale=True)
        guard_bad_scale = prepare_material_reference_isolation_guard(pipe_bad_scale)
        with self.assertRaises(RuntimeError):
            with guard_bad_scale.isolate(resolved):
                pass
        for k, bp in pipe_bad_scale.base_procs.items():
            self.assertIs(pipe_bad_scale.attn_processors[k], bp)
        self.assertIsNone(pipe_bad_scale.encoder_hid_proj)

        # 3) Partial load_ip_adapter failure rolls back UNet cleanly and allows later recovery
        pipe_bad_load = _FakeResidentPipe(fail_on_load=True)
        mgr_bad = ResidentIpAdapterManager()
        with self.assertRaises(RuntimeError):
            mgr_bad.ensure_loaded(pipe_bad_load)
        self.assertEqual(mgr_bad.load_count, 0)
        self.assertIsNone(pipe_bad_load.encoder_hid_proj)
        self.assertIsNone(pipe_bad_load.config["encoder_hid_dim_type"])
        pipe_bad_load.fail_on_load = False
        supported, _ = mgr_bad.ensure_loaded(pipe_bad_load)
        self.assertTrue(supported)
        self.assertEqual(mgr_bad.load_count, 1)

        # 4) preload() loads once and immediately leaves UNet detached on exact base_procs
        pipe_pre = _FakeResidentPipe()
        mgr_pre = ResidentIpAdapterManager()
        mgr_pre.preload(pipe_pre)
        self.assertEqual(pipe_pre.load_count, 1)
        self.assertFalse(mgr_pre.is_attached)
        for k, bp in pipe_pre.base_procs.items():
            self.assertIs(pipe_pre.attn_processors[k], bp)
        self.assertIsNone(pipe_pre.encoder_hid_proj)

    def test_diffusers_frozendict_instance_attr_survives_attach_detach_cycles(self) -> None:
        """Regression test for Diffusers 0.33.1 FrozenDict instance-attribute bug (Issue #149).

        Real Diffusers `pipe.load_ip_adapter()` sets `unet.config.encoder_hid_dim_type = "ip_image_proj"`
        as an instance attribute on `FrozenDict` WITHOUT mutating the underlying dict mapping
        (so `unet.config.get("encoder_hid_dim_type")` stays `None`), while `register_to_config(...)`
        replaces `unet._internal_dict` / `unet.config` with a fresh `FrozenDict`.
        """

        class _DiffusersFrozenDict(dict):
            def __setitem__(self, key: Any, value: Any) -> None:
                raise TypeError("FrozenDict does not support item assignment")

            def __getattr__(self, name: str) -> Any:
                if name in self:
                    return self[name]
                raise AttributeError(f"FrozenDict has no attribute {name!r}")

        class _DiffusersFrozenUNet:
            def __init__(self) -> None:
                self.base_procs = {
                    "down.0.attn2.processor": types.SimpleNamespace(kind="base", idx=0),
                    "up.0.attn2.processor": types.SimpleNamespace(kind="base", idx=1),
                }
                self._procs = dict(self.base_procs)
                self.encoder_hid_proj: Any = None
                self._internal_dict = _DiffusersFrozenDict(encoder_hid_dim_type=None)
                self.register_calls: list[dict[str, Any]] = []

            @property
            def config(self) -> _DiffusersFrozenDict:
                return self._internal_dict

            @property
            def attn_processors(self) -> dict[str, Any]:
                return dict(self._procs)

            def register_to_config(self, **kwargs: Any) -> None:
                self.register_calls.append(dict(kwargs))
                # Matches Diffusers ConfigMixin.register_to_config: builds a fresh FrozenDict from dict items!
                merged = dict(self._internal_dict)
                merged.update(kwargs)
                self._internal_dict = _DiffusersFrozenDict(merged)

            def set_attn_processor(self, processor: dict[str, Any]) -> None:
                new_procs = {}
                for k in list(self._procs.keys()):
                    new_procs[k] = processor.pop(k)
                self._procs = new_procs

        class _DiffusersFrozenPipe:
            def __init__(self) -> None:
                self.unet = _DiffusersFrozenUNet()
                self.image_encoder: Any = None
                self.load_count = 0
                self.unload_count = 0
                self.encode_count = 0
                self.current_scale: Any = None
                self.observed_dim_types_on_call: list[Any] = []

            def load_ip_adapter(
                self,
                repo: str,
                *,
                subfolder: str = "",
                weight_name: str = "",
                local_files_only: bool = False,
                low_cpu_mem_usage: bool = False,
            ) -> None:
                self.load_count += 1
                self.image_encoder = types.SimpleNamespace(kind="clip", device="cuda:0", dtype="bf16")
                self.unet.encoder_hid_proj = types.SimpleNamespace(
                    kind="ip_proj", device="cuda:0", dtype="bf16"
                )
                # Exact Diffusers 0.33.1 behavior: setattr on FrozenDict WITHOUT mutating dict!
                setattr(self.unet.config, "encoder_hid_dim_type", "ip_image_proj")
                assert self.unet.config.get("encoder_hid_dim_type") is None
                assert self.unet.config.encoder_hid_dim_type == "ip_image_proj"
                self.unet.set_attn_processor(
                    {
                        "down.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=0),
                        "up.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=1),
                    }
                )

            def set_ip_adapter_scale(self, scale: Any) -> None:
                self.current_scale = scale

            def prepare_ip_adapter_image_embeds(
                self,
                ip_adapter_image: Any,
                ip_adapter_image_embeds: Any,
                device: Any,
                num_images_per_prompt: int,
                do_classifier_free_guidance: bool,
            ) -> list[_FakeResidentTensor]:
                self.encode_count += 1
                return [_FakeResidentTensor(f"frozen-emb-{self.encode_count}", size_bytes=1024)]

            def __call__(self, *, ip_adapter_image_embeds: Any = None) -> None:
                self.observed_dim_types_on_call.append(self.unet.config.encoder_hid_dim_type)

        # 1) Direct lifecycle: ensure_loaded -> attach #1 -> detach #1 -> attach #2 -> detach #2 -> attach #3
        pipe = _DiffusersFrozenPipe()
        mgr = ResidentIpAdapterManager()
        mgr.bind_pipeline(pipe)

        self.assertIsNone(pipe.unet.config.encoder_hid_dim_type)
        self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))

        supported, _ = mgr.ensure_loaded(pipe, device="cuda:0", torch_dtype="bf16")
        self.assertTrue(supported)
        self.assertEqual(pipe.load_count, 1)
        self.assertEqual(pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
        self.assertEqual(pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")

        # attach #1
        mgr.attach(pipe, 0.6)
        self.assertEqual(pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
        self.assertEqual(pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")
        self.assertIsNotNone(pipe.unet.encoder_hid_proj)
        cfg_after_attach_1 = pipe.unet.config

        # detach #1 (replaces unet.config with a fresh FrozenDict where value is None)
        mgr.detach(pipe)
        self.assertIsNot(pipe.unet.config, cfg_after_attach_1)
        self.assertIsNone(pipe.unet.config.encoder_hid_dim_type)
        self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))
        self.assertIsNone(pipe.unet.encoder_hid_proj)
        cfg_after_detach_1 = pipe.unet.config

        # attach #2 (previously regressed to None on real A100!)
        mgr.attach(pipe, 0.7)
        self.assertIsNot(pipe.unet.config, cfg_after_detach_1)
        self.assertEqual(pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
        self.assertEqual(pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")
        self.assertIsNotNone(pipe.unet.encoder_hid_proj)

        # detach #2
        mgr.detach(pipe)
        self.assertIsNone(pipe.unet.config.encoder_hid_dim_type)
        self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))
        self.assertIsNone(pipe.unet.encoder_hid_proj)

        # attach #3
        mgr.attach(pipe, 0.8)
        self.assertEqual(pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
        self.assertEqual(pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")
        self.assertIsNotNone(pipe.unet.encoder_hid_proj)
        mgr.detach(pipe)
        self.assertIsNone(pipe.unet.config.encoder_hid_dim_type)
        self.assertEqual(pipe.load_count, 1)

        # 2) Full isolation-guard passes across repeated strokes & interleaved no-ref pass
        ref_a = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (210, 48, 52, 255)),
            mode="texture",
            weight=0.6,
        )
        ref_b = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (36, 128, 224, 255)),
            mode="pattern",
            weight=0.75,
        )
        res_a = ResolvedRegionReference(region_id="mat_a", source="material", reference=ref_a)
        res_none = ResolvedRegionReference(region_id="mat_ctrl", source="none", reference=None)
        res_b = ResolvedRegionReference(region_id="mat_b", source="material", reference=ref_b)

        guard_pipe = _DiffusersFrozenPipe()
        guard_mgr = ResidentIpAdapterManager()
        guard_mgr.bind_pipeline(guard_pipe)
        guard = prepare_material_reference_isolation_guard(
            guard_pipe,
            method="instantstyle",
            resident_manager=guard_mgr,
            device="cuda:0",
            torch_dtype="bf16",
            dtype_key="bf16",
        )
        for resolved_step in (res_a, res_a, res_none, res_b, res_a):
            with guard.isolate(resolved_step) as ctx:
                if resolved_step.source == "none":
                    self.assertIsNone(guard_pipe.unet.config.encoder_hid_dim_type)
                    self.assertIsNone(guard_pipe.unet.encoder_hid_proj)
                else:
                    self.assertEqual(guard_pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
                    self.assertEqual(guard_pipe.unet.config.get("encoder_hid_dim_type"), "ip_image_proj")
                    self.assertIsNotNone(guard_pipe.unet.encoder_hid_proj)
                    guard_pipe(**ctx.call_kwargs())
            self.assertIsNone(guard_pipe.unet.config.encoder_hid_dim_type)
            self.assertIsNone(guard_pipe.unet.config.get("encoder_hid_dim_type"))
            self.assertIsNone(guard_pipe.unet.encoder_hid_proj)

        self.assertEqual(
            guard_pipe.observed_dim_types_on_call,
            ["ip_image_proj", "ip_image_proj", "ip_image_proj", "ip_image_proj"],
        )
        self.assertEqual(guard_pipe.load_count, 1)
        self.assertEqual(guard_pipe.encode_count, 2)

        # 3) Defensive ensure_loaded() check: if load_ip_adapter sets encoder_hid_proj without
        # setting encoder_hid_dim_type anywhere, ensure_loaded() falls back to "ip_image_proj"
        # rather than silently snapshotting None.
        class _SilentDimTypePipe(_DiffusersFrozenPipe):
            def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
                self.load_count += 1
                self.image_encoder = types.SimpleNamespace(kind="clip", device="cuda:0", dtype="bf16")
                self.unet.encoder_hid_proj = types.SimpleNamespace(
                    kind="ip_proj", device="cuda:0", dtype="bf16"
                )
                self.unet.set_attn_processor(
                    {
                        "down.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=0),
                        "up.0.attn2.processor": types.SimpleNamespace(kind="ip", idx=1),
                    }
                )

        silent_pipe = _SilentDimTypePipe()
        silent_mgr = ResidentIpAdapterManager()
        silent_mgr.ensure_loaded(silent_pipe, device="cuda:0", torch_dtype="bf16")
        self.assertEqual(silent_pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
        silent_mgr.detach(silent_pipe)
        self.assertIsNone(silent_pipe.unet.config.encoder_hid_dim_type)
        silent_mgr.attach(silent_pipe, 0.6)
        self.assertEqual(silent_pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")

    def test_configmixin_getattr_never_triggered_and_detach_skips_scale_walk(self) -> None:
        """Regression test for Issue #149 Wave 3 v2 findings on Diffusers 0.33.1.

        1. Verifies zero `ConfigMixin.__getattr__` deprecation warnings/calls when
           `unet.config` is present across `ensure_loaded -> attach -> detach -> attach -> detach`
           and full `MaterialReferenceIsolationGuard.isolate` cycles.
        2. Verifies `ResidentIpAdapterManager.detach()` skips the redundant
           `pipe.set_ip_adapter_scale(0.0)` walk when base UNet processors are swapped back,
           while directly zeroing `.scale` (preserving list length for Diffusers
           `IPAdapterAttnProcessor2_0`) and falling back to `pipe.set_ip_adapter_scale(0.0)`
           only if restoring base processors raises.
        3. Verifies non-`ConfigMixin` UNets (no `config` object) and UNets with a direct
           `unet.__dict__["encoder_hid_dim_type"]` still synchronize cleanly.
        """

        class _DiffusersFrozenDict(dict):
            def __setitem__(self, key: Any, value: Any) -> None:
                raise TypeError("FrozenDict does not support item assignment")

            def __getattr__(self, name: str) -> Any:
                if name in self:
                    return self[name]
                raise AttributeError(f"FrozenDict has no attribute {name!r}")

        class _ConfigMixinUNetStub:
            """Mirrors Diffusers 0.33.1 `ConfigMixin.__getattr__` FutureWarning behavior."""

            def __init__(self, *, fail_on_base_restore: bool = False) -> None:
                self.base_procs = {
                    "down_blocks.1.attentions.0.attn2.processor": types.SimpleNamespace(
                        kind="base", idx=0
                    ),
                    "mid_block.attentions.0.attn2.processor": types.SimpleNamespace(
                        kind="base", idx=1
                    ),
                    "up_blocks.0.attentions.0.attn2.processor": types.SimpleNamespace(
                        kind="base", idx=2
                    ),
                }
                self._procs = dict(self.base_procs)
                self.encoder_hid_proj: Any = None
                self._internal_dict = _DiffusersFrozenDict(encoder_hid_dim_type=None)
                self.deprecated_getattr_calls: list[str] = []
                self.fail_on_base_restore = fail_on_base_restore

            @property
            def config(self) -> _DiffusersFrozenDict:
                return self._internal_dict

            @property
            def attn_processors(self) -> dict[str, Any]:
                return dict(self._procs)

            def register_to_config(self, **kwargs: Any) -> None:
                merged = dict(self._internal_dict)
                merged.update(kwargs)
                self._internal_dict = _DiffusersFrozenDict(merged)

            def set_attn_processor(self, processor: dict[str, Any]) -> None:
                if self.fail_on_base_restore and any(
                    v is bp for v in processor.values() for bp in self.base_procs.values()
                ):
                    raise RuntimeError("Simulated base processor restore failure")
                new_procs = {}
                for k in list(self._procs.keys()):
                    new_procs[k] = processor.pop(k)
                self._procs = new_procs

            def __getattr__(self, name: str) -> Any:
                internal = self.__dict__.get("_internal_dict")
                if internal is not None and name in internal:
                    self.deprecated_getattr_calls.append(name)
                    warnings.warn(
                        f"Accessing config attribute `{name}` directly via "
                        f"'{type(self).__name__}' object attribute is deprecated.",
                        FutureWarning,
                        stacklevel=2,
                    )
                    return internal[name]
                raise AttributeError(
                    f"'{type(self).__name__}' object has no attribute '{name}'"
                )

        class _ConfigMixinPipeStub:
            def __init__(self, *, fail_on_base_restore: bool = False) -> None:
                self.unet = _ConfigMixinUNetStub(fail_on_base_restore=fail_on_base_restore)
                self.image_encoder: Any = None
                self.load_count = 0
                self.encode_count = 0
                self.scale_calls: list[Any] = []
                self.ip_procs: dict[str, Any] = {}

            def load_ip_adapter(
                self,
                repo: str,
                *,
                subfolder: str = "",
                weight_name: str = "",
                local_files_only: bool = False,
                low_cpu_mem_usage: bool = False,
            ) -> None:
                self.load_count += 1
                self.image_encoder = types.SimpleNamespace(
                    kind="clip", device="cuda:0", dtype="bf16"
                )
                self.unet.encoder_hid_proj = types.SimpleNamespace(
                    kind="ip_proj", device="cuda:0", dtype="bf16"
                )
                setattr(self.unet.config, "encoder_hid_dim_type", "ip_image_proj")
                self.ip_procs = {
                    # List scale (Diffusers IPAdapterAttnProcessor2_0 contract) + scalar + base shared
                    "down_blocks.1.attentions.0.attn2.processor": types.SimpleNamespace(
                        kind="ip", scale=[1.0]
                    ),
                    "mid_block.attentions.0.attn2.processor": types.SimpleNamespace(
                        kind="ip", scale=[1.0, 0.5]
                    ),
                    "up_blocks.0.attentions.0.attn2.processor": types.SimpleNamespace(
                        kind="ip_scalar", scale=1.0
                    ),
                }
                self.unet.set_attn_processor(dict(self.ip_procs))

            def set_ip_adapter_scale(self, scale: Any) -> None:
                self.scale_calls.append(scale)
                for proc in self.unet.attn_processors.values():
                    if not hasattr(proc, "scale"):
                        continue
                    if isinstance(proc.scale, list):
                        # Mirror Diffusers 0.33.1 length check: len(proc.scale) must survive detach!
                        if len(proc.scale) < 1:
                            raise ValueError("Corrupted empty IP-Adapter scale list")
                        if isinstance(scale, (int, float)):
                            proc.scale = [float(scale)] * len(proc.scale)
                        elif isinstance(scale, dict):
                            proc.scale = [0.55] * len(proc.scale)
                    elif isinstance(scale, (int, float)):
                        proc.scale = float(scale)

            def prepare_ip_adapter_image_embeds(
                self,
                ip_adapter_image: Any,
                ip_adapter_image_embeds: Any,
                device: Any,
                num_images_per_prompt: int,
                do_classifier_free_guidance: bool,
            ) -> list[_FakeResidentTensor]:
                self.encode_count += 1
                return [_FakeResidentTensor(f"cm-emb-{self.encode_count}", size_bytes=512)]

            def __call__(self, *, ip_adapter_image_embeds: Any = None) -> None:
                return None

        # 0) Sanity-check the stub itself: direct getattr/hasattr MUST raise FutureWarning
        #    under error filter, proving the regression test is non-vacuous.
        canary_unet = _ConfigMixinUNetStub()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with self.assertRaises(FutureWarning):
                _ = getattr(canary_unet, "encoder_hid_dim_type", None)
            with self.assertRaises(FutureWarning):
                _ = hasattr(canary_unet, "encoder_hid_dim_type")
        self.assertEqual(
            canary_unet.deprecated_getattr_calls,
            ["encoder_hid_dim_type", "encoder_hid_dim_type"],
        )

        # 1) Full ResidentIpAdapterManager lifecycle under strict FutureWarning -> error filter
        pipe = _ConfigMixinPipeStub()
        mgr = ResidentIpAdapterManager()
        mgr.bind_pipeline(pipe)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error", FutureWarning)

            supported, _ = mgr.ensure_loaded(pipe, device="cuda:0", torch_dtype="bf16")
            self.assertTrue(supported)
            self.assertEqual(pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")

            # attach #1 -> detach #1 -> attach #2 -> detach #2
            mgr.attach(pipe, 0.75)
            self.assertEqual(
                pipe.ip_procs["down_blocks.1.attentions.0.attn2.processor"].scale, [0.75]
            )
            self.assertEqual(
                pipe.ip_procs["mid_block.attentions.0.attn2.processor"].scale, [0.75, 0.75]
            )
            self.assertEqual(
                pipe.ip_procs["up_blocks.0.attentions.0.attn2.processor"].scale, 0.75
            )

            mgr.detach(pipe)
            self.assertIsNone(pipe.unet.config.encoder_hid_dim_type)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))
            self.assertIsNone(pipe.unet.encoder_hid_proj)
            for k, bp in pipe.unet.base_procs.items():
                self.assertIs(pipe.unet.attn_processors[k], bp)
            # Scales zeroed directly in-place while preserving list lengths
            self.assertEqual(
                pipe.ip_procs["down_blocks.1.attentions.0.attn2.processor"].scale, [0.0]
            )
            self.assertEqual(
                pipe.ip_procs["mid_block.attentions.0.attn2.processor"].scale, [0.0, 0.0]
            )
            self.assertEqual(
                pipe.ip_procs["up_blocks.0.attentions.0.attn2.processor"].scale, 0.0
            )

            mgr.attach(pipe, {"up": {"block_0": [0.0, 0.55, 0.0]}})
            self.assertEqual(pipe.unet.config.encoder_hid_dim_type, "ip_image_proj")
            self.assertEqual(
                pipe.ip_procs["down_blocks.1.attentions.0.attn2.processor"].scale, [0.55]
            )

            mgr.detach(pipe)
            self.assertIsNone(pipe.unet.config.encoder_hid_dim_type)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))
            self.assertEqual(
                pipe.ip_procs["down_blocks.1.attentions.0.attn2.processor"].scale, [0.0]
            )
            self.assertEqual(
                pipe.ip_procs["mid_block.attentions.0.attn2.processor"].scale, [0.0, 0.0]
            )
            self.assertEqual(
                pipe.ip_procs["up_blocks.0.attentions.0.attn2.processor"].scale, 0.0
            )

        self.assertEqual(caught, [])
        self.assertEqual(pipe.unet.deprecated_getattr_calls, [])
        self.assertNotIn("encoder_hid_dim_type", pipe.unet.__dict__)
        # `set_ip_adapter_scale` called ONLY on the 2 attach() calls — never on detach()!
        self.assertEqual(
            pipe.scale_calls,
            [0.75, {"up": {"block_0": [0.0, 0.55, 0.0]}}],
        )

        # 2) Full MaterialReferenceIsolationGuard passes under strict FutureWarning -> error filter
        guard_pipe = _ConfigMixinPipeStub()
        guard_mgr = ResidentIpAdapterManager()
        guard_mgr.bind_pipeline(guard_pipe)
        ref_spec = MaterialReferenceSpec(
            image=_make_rgba_image(8, 8, (180, 90, 45, 255)),
            mode="style",
            weight=0.6,
        )
        res_ref = ResolvedRegionReference(region_id="mat_wood", source="material", reference=ref_spec)
        res_none = ResolvedRegionReference(region_id="mat_plain", source="none", reference=None)
        guard = prepare_material_reference_isolation_guard(
            guard_pipe,
            method="instantstyle",
            resident_manager=guard_mgr,
            device="cuda:0",
            torch_dtype="bf16",
            dtype_key="bf16",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            for step_ref in (res_ref, res_ref, res_none, res_ref):
                with guard.isolate(step_ref) as ctx:
                    if step_ref.source == "none":
                        self.assertIsNone(guard_pipe.unet.config.encoder_hid_dim_type)
                    else:
                        self.assertEqual(
                            guard_pipe.unet.config.encoder_hid_dim_type, "ip_image_proj"
                        )
                        guard_pipe(**ctx.call_kwargs())
        self.assertEqual(guard_pipe.unet.deprecated_getattr_calls, [])
        self.assertNotIn("encoder_hid_dim_type", guard_pipe.unet.__dict__)
        self.assertEqual(len(guard_pipe.scale_calls), 3)
        self.assertNotIn(0.0, guard_pipe.scale_calls)

        # 3) Defensive fallback: if restoring base processors raises during detach(),
        #    detach() falls back to `pipe.set_ip_adapter_scale(0.0)` before re-raising.
        broken_pipe = _ConfigMixinPipeStub(fail_on_base_restore=True)
        broken_mgr = ResidentIpAdapterManager()
        broken_mgr.ensure_loaded(broken_pipe, device="cuda:0", torch_dtype="bf16")
        broken_mgr.attach(broken_pipe, 0.8)
        with self.assertRaises(RuntimeError):
            broken_mgr.detach(broken_pipe)
        self.assertEqual(broken_pipe.scale_calls, [0.8, 0.0])

        # 4) Non-ConfigMixin UNets (no `config` object) & UNets with direct instance attr
        #    in `unet.__dict__` still synchronize cleanly without warnings.
        no_cfg_unet = types.SimpleNamespace(encoder_hid_dim_type=None)
        mat_ref_mod._set_encoder_hid_dim_type(no_cfg_unet, "ip_image_proj")
        self.assertEqual(mat_ref_mod._get_encoder_hid_dim_type(no_cfg_unet), "ip_image_proj")
        self.assertEqual(no_cfg_unet.encoder_hid_dim_type, "ip_image_proj")
        mat_ref_mod._set_encoder_hid_dim_type(no_cfg_unet, None)
        self.assertIsNone(mat_ref_mod._get_encoder_hid_dim_type(no_cfg_unet))
        self.assertIsNone(no_cfg_unet.encoder_hid_dim_type)

        direct_unet = _ConfigMixinUNetStub()
        direct_unet.__dict__["encoder_hid_dim_type"] = "legacy_direct"
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            self.assertEqual(
                mat_ref_mod._get_encoder_hid_dim_type(direct_unet), "legacy_direct"
            )
            mat_ref_mod._set_encoder_hid_dim_type(direct_unet, "ip_image_proj")
            self.assertEqual(direct_unet.__dict__["encoder_hid_dim_type"], "ip_image_proj")
            self.assertEqual(direct_unet.config.encoder_hid_dim_type, "ip_image_proj")
            mat_ref_mod._set_encoder_hid_dim_type(direct_unet, None)
            self.assertIsNone(direct_unet.__dict__["encoder_hid_dim_type"])
            self.assertIsNone(direct_unet.config.encoder_hid_dim_type)
        self.assertEqual(direct_unet.deprecated_getattr_calls, [])


class TestMaterialReferencePerfAndParity(unittest.TestCase):
    def test_compute_average_opaque_rgb_mixed_transparent_and_opaque_parity(self) -> None:
        # All transparent -> (128, 128, 128)
        all_trans = RgbaImage(
            width=2,
            height=2,
            pixels=bytes([10, 20, 30, 0, 40, 50, 60, 0, 70, 80, 90, 0, 100, 110, 120, 0]),
        )
        self.assertEqual(_compute_average_opaque_rgb_stdlib(all_trans), (128, 128, 128))
        self.assertEqual(compute_average_opaque_rgb(all_trans), (128, 128, 128))

        # All opaque -> exact integer floor division
        all_opaque = RgbaImage(
            width=2,
            height=2,
            pixels=bytes([10, 20, 30, 255, 11, 21, 31, 1, 12, 22, 32, 128, 14, 24, 34, 255]),
        )
        self.assertEqual(_compute_average_opaque_rgb_stdlib(all_opaque), (47 // 4, 87 // 4, 127 // 4))
        self.assertEqual(compute_average_opaque_rgb(all_opaque), (47 // 4, 87 // 4, 127 // 4))

        # Mixed transparent (non-zero RGB under alpha=0) + opaque
        mixed = RgbaImage(
            width=2,
            height=2,
            pixels=bytes([250, 250, 250, 0, 10, 20, 30, 255, 200, 200, 200, 0, 21, 41, 61, 128]),
        )
        self.assertEqual(_compute_average_opaque_rgb_stdlib(mixed), (31 // 2, 61 // 2, 91 // 2))
        self.assertEqual(compute_average_opaque_rgb(mixed), (31 // 2, 61 // 2, 91 // 2))

    def test_image_digest_weakref_cache_hit_and_gc_eviction(self) -> None:
        import gc

        img = _make_rgba_image(16, 16, (120, 90, 60, 255), accent_rgba=(10, 20, 30, 255))
        obj_id = id(img)
        spec = MaterialReferenceSpec(image=img, mode="texture", weight=0.6)
        d1 = spec.image_digest()
        d2 = spec.image_digest()
        sha1 = mat_ref_mod._compute_reference_image_sha256(img, (255, 255, 255))
        sha2 = mat_ref_mod._compute_reference_image_sha256(img, (255, 255, 255))
        self.assertEqual(d1, d2)
        self.assertEqual(sha1, sha2)
        self.assertEqual(len(d1), 16)
        self.assertEqual(len(sha1), 64)
        self.assertNotEqual(d1, sha1[:16])
        self.assertIn(obj_id, mat_ref_mod._IMAGE_DIGEST_CACHE)

        del spec
        del img
        gc.collect()
        self.assertNotIn(obj_id, mat_ref_mod._IMAGE_DIGEST_CACHE)


if __name__ == "__main__":
    unittest.main()
