"""Cross-feature invariance tests across Issues #86, #79, #73, and #70.

Verifies deep cross-module invariants without third-party dependencies:
1. Same painted color (#66CCEE) assigned to distinct `material.id` entries
   (e.g., potion bottle vs hexagonal crystal, including directly touching blobs):
   strict mask separation in `extract_object_layouts` & `expand_material_masks_for_refinement`,
   zero per-material reference bleed across `resolve_regional_references`,
   `MaterialReferenceIsolationGuard` (even across mid-pass exceptions),
   `build_object_synthesis_plan`, and `run_layout_guided_synthesis`.
2. Blank `material.prompt` fallback to `material.name` (Japanese e.g. `薬瓶`, `六角柱の水晶`
   and English) with deterministic Japanese -> English translation and negation handling
   (`模様のない`, `無地の`, `光沢のない`, `装飾のない`, `不透明`, plus mixed-prompt conflict filtering).
3. Jagged brush-bump invariance: sinusoidal and irregular spiky perimeter bumps keep the
   smoothed coarse color-layout guide smooth and preserve centroid, spread, and dominant RGB
   within tight bounds, plus `#70` studio backdrop selection & interior highlight protection.
4. Selective dirty-object fingerprinting (`compute_object_layout_fingerprints`,
   `diff_dirty_object_ids`, `diff_object_layout_changes`): moving, recoloring, changing prompt,
   or swapping per-material reference on Object A marks ONLY Object A dirty and protects
   Object B's confirmed pixels (including protruding parts) with strictly 0px diff;
   outside-lasso invariance (binary & feathered) is strictly 0px.
5. Pure stdlib vs NumPy equivalence (bit-for-bit parity when NumPy is installed, or
   deterministic pure-stdlib verification with independent reference math when absent).
"""

from __future__ import annotations

import json
import math
import unittest
from typing import Any

from server.inference import layout_synthesis as ls_mod
from server.inference import material_reference as mr_mod
from server.inference import regional as reg_mod
from server.inference import silhouette as sil_mod
from server.inference.base import composite_rgba_over_rgb
from server.inference.layout_synthesis import (
    CoarseColorGuidanceConfig,
    ConflictResolutionPolicy,
    blend_coarse_color_guidance,
    blend_latent_coarse_guidance,
    build_object_synthesis_plan,
    compute_coarse_guidance_weight,
    compute_object_layout_fingerprints,
    diff_dirty_object_ids,
    diff_object_layout_changes,
    extract_object_layouts,
    resolve_object_prompt,
    run_layout_guided_synthesis,
)
from server.inference.material_reference import (
    MaterialReferenceSpec,
    compute_average_opaque_rgb,
    prepare_material_reference_isolation_guard,
    resolve_regional_references,
    validate_material_reference_payload,
)
from server.inference.prompt_i18n import (
    contains_japanese,
    merge_negative_prompts,
    translate_material_prompt,
    translate_prompt_to_english,
)
from server.inference.regional import (
    build_regional_conditioning_plan,
    composite_regional_rgb,
    feather_mask_weights,
)
from server.inference.silhouette import (
    DEFAULT_DARK_BACKDROP_RGB,
    DEFAULT_LIGHT_BACKDROP_RGB,
    analyze_silhouette_context,
    expand_material_masks_for_refinement,
    extract_refined_foreground_alpha,
    select_studio_backdrop_rgb,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    ApiError,
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    MockFaultSpec,
    ReferenceImageSpec,
)

SHARED_CYAN_HEX = "#66CCEE"
SHARED_CYAN_RGB = (0x66, 0xCC, 0xEE)  # (102, 204, 238)
PINK_HEX = "#F472B6"
PINK_RGB = (0xF4, 0x72, 0xB6)
AMBER_HEX = "#F4A261"
AMBER_RGB = (0xF4, 0xA2, 0x61)

JP_POTION_NAME = "薬瓶"
JP_POTION_PROMPT = "コルク栓のある丸いガラスの薬瓶"
JP_CRYSTAL_NAME = "六角柱の水晶"
JP_CRYSTAL_PROMPT = "六角柱の水晶、鋭い稜線と平らな面"
JP_MUG_NAME = "マグカップ"
JP_MUG_PROMPT = "取っ手付きの丸い陶器のマグカップ"


# ---------------------------------------------------------------------------
# Deterministic synthetic canvas, blob, reference, and diff helpers
# ---------------------------------------------------------------------------


def _make_material(
    mat_id: str,
    name: str,
    prompt: str,
    color_hex: str,
    mask_weights: bytes,
    width: int,
    height: int,
    *,
    opacity: float = 1.0,
    reference: MaterialReferenceSpec | None = None,
) -> MaterialSpec:
    return MaterialSpec(
        id=mat_id,
        name=name,
        prompt=prompt,
        color=color_hex,
        palette_colors=(color_hex,),
        opacity=opacity,
        mask_image=mask_weights_to_rgba_image(width, height, mask_weights),
        mask_weights=mask_weights,
        reference=reference,
    )


def _render_blob(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int],
    *,
    jagged_amp: float = 0.0,
    jagged_freq: int = 11,
    spiky_bumps: bool = False,
    clip_x: tuple[int, int] | None = None,
    bottom_rgb: tuple[int, int, int] | None = None,
) -> tuple[RgbaImage, bytes]:
    """Render a solid (or two-tone) blob with optional sinusoidal or spiky hand-drawn bumps."""
    px = bytearray(width * height * 4)
    mask = bytearray(width * height)
    x_min = clip_x[0] if clip_x is not None else 0
    x_max = clip_x[1] if clip_x is not None else width
    for y in range(height):
        dy = (y + 0.5) - cy
        row = y * width
        for x in range(x_min, x_max):
            dx = (x + 0.5) - cx
            dist = math.hypot(dx, dy)
            eff_r = radius
            if jagged_amp > 0.0 or spiky_bumps:
                angle = math.atan2(dy, dx)
                if jagged_amp > 0.0:
                    eff_r += radius * jagged_amp * math.sin(angle * jagged_freq)
                if spiky_bumps:
                    # Irregular multi-harmonic spikes + notches mimicking rough hand-drawn brush jitter
                    eff_r += radius * (
                        0.13 * math.sin(7.0 * angle + 0.4)
                        + 0.09 * math.cos(13.0 * angle - 0.9)
                        + 0.06 * math.sin(19.0 * angle + 1.7)
                    )
            if dist <= eff_r:
                idx = row + x
                o = idx * 4
                col = bottom_rgb if (bottom_rgb is not None and dy >= 0.0) else rgb
                px[o] = col[0]
                px[o + 1] = col[1]
                px[o + 2] = col[2]
                px[o + 3] = 255
                mask[idx] = 255
    return RgbaImage(width, height, bytes(px)), bytes(mask)


def _merge_layers(width: int, height: int, layers: tuple[RgbaImage, ...]) -> RgbaImage:
    out = bytearray(width * height * 4)
    for img in layers:
        assert img.width == width and img.height == height
        src = img.pixels
        for i in range(0, len(src), 4):
            if src[i + 3] > 0:
                out[i : i + 4] = src[i : i + 4]
    return RgbaImage(width, height, bytes(out))


def _make_floral_ref(size: int = 48, *, weight: float = 0.72) -> ReferenceImageSpec:
    px = bytearray(size * size * 4)
    cx = cy = size * 0.5
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            ang = math.atan2(y - cy, x - cx)
            rad = math.hypot(x - cx, y - cy) / max(1.0, size * 0.45)
            petal = 0.55 + 0.35 * math.cos(6.0 * ang)
            if rad < petal:
                px[o : o + 4] = bytes((245, 225, 238, 255))
            else:
                px[o : o + 4] = bytes((110, 175, 195, 255))
    return ReferenceImageSpec(image=RgbaImage(size, size, bytes(px)), mode="style", weight=weight)


def _make_stripes_ref(size: int = 48, *, weight: float = 0.75) -> ReferenceImageSpec:
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            if (x // 4) % 2 == 0:
                px[o : o + 4] = bytes((45, 90, 120, 255))
            else:
                px[o : o + 4] = bytes((240, 248, 255, 255))
    return ReferenceImageSpec(image=RgbaImage(size, size, bytes(px)), mode="pattern", weight=weight)


def _make_red_conflict_ref(size: int = 48, *, weight: float = 0.70) -> ReferenceImageSpec:
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            shade = 200 + ((x + y) % 35)
            px[o : o + 4] = bytes((min(255, shade), 38, 42, 255))
    return ReferenceImageSpec(image=RgbaImage(size, size, bytes(px)), mode="style", weight=weight)


def _make_solid_ref(
    rgb: tuple[int, int, int],
    *,
    size: int = 32,
    mode: str = "texture",
    weight: float = 0.65,
) -> MaterialReferenceSpec:
    px = bytes((rgb[0], rgb[1], rgb[2], 255)) * (size * size)
    return MaterialReferenceSpec(image=RgbaImage(size, size, px), mode=mode, weight=weight)


def _make_rect_mask(width: int, height: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
    buf = bytearray(width * height)
    for y in range(max(0, y0), min(height, y1)):
        row = y * width
        for x in range(max(0, x0), min(width, x1)):
            buf[row + x] = 255
    return bytes(buf)


def _count_rgba_diff_pixels(
    a: RgbaImage,
    b: RgbaImage,
    *,
    mask: bytes | None = None,
    box: tuple[int, int, int, int] | None = None,
) -> tuple[int, float]:
    assert a.width == b.width and a.height == b.height
    w, h = a.width, a.height
    pa, pb = a.pixels, b.pixels
    x0, y0, x1, y1 = box if box is not None else (0, 0, w, h)
    changed = 0
    l1_sum = 0
    count = 0
    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            idx = row + x
            if mask is not None and mask[idx] == 0:
                continue
            o = idx * 4
            d = (
                abs(pa[o] - pb[o])
                + abs(pa[o + 1] - pb[o + 1])
                + abs(pa[o + 2] - pb[o + 2])
                + abs(pa[o + 3] - pb[o + 3])
            )
            if d > 0:
                changed += 1
                l1_sum += d
            count += 1
    return changed, (l1_sum / float(max(1, count * 4)))


def _count_changed_where_mask_zero(orig: RgbaImage, cand: RgbaImage, mask: bytes) -> int:
    pa, pb = orig.pixels, cand.pixels
    changed = 0
    for idx, mv in enumerate(mask):
        if mv == 0:
            o = idx * 4
            if pa[o : o + 4] != pb[o : o + 4]:
                changed += 1
    return changed


def _count_invalid_transparent(img: RgbaImage) -> int:
    px = img.pixels
    bad = 0
    for o in range(0, len(px), 4):
        if px[o + 3] == 0 and (px[o] != 0 or px[o + 1] != 0 or px[o + 2] != 0):
            bad += 1
    return bad


def _make_generate_request(
    image: RgbaImage,
    materials: tuple[MaterialSpec, ...],
    *,
    global_prompt: str = "",
    negative_prompt: str = "",
    region_mask_weights: bytes | None = None,
    reference_image: ReferenceImageSpec | None = None,
    mode: str = "finish",
) -> GenerateRequest:
    rm_img = (
        mask_weights_to_rgba_image(image.width, image.height, region_mask_weights)
        if region_mask_weights is not None
        else None
    )
    return GenerateRequest(
        request_id="req-invariance-test",
        layer_id="layer_01",
        edit_revision=1,
        mode=mode,
        image=image,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        materials=materials,
        region_mask_image=rm_img,
        region_mask_weights=region_mask_weights,
        reference_image=reference_image,
        settings=GenerationSettings(steps=8, strength=0.65, guidance_scale=7.0, seed=42),
        mock=MockFaultSpec(),
    )


def _mean_squared_gradient_rgb(rgb: bytes, width: int, height: int) -> float:
    """Measure mean-squared RGB gradient energy (L2 roughness) over a WxH 3-channel buffer."""
    total = 0
    samples = 0
    for y in range(height - 1):
        row = y * width
        for x in range(width - 1):
            o = (row + x) * 3
            ox = (row + x + 1) * 3
            oy = (row + width + x) * 3
            dx0 = rgb[ox] - rgb[o]
            dx1 = rgb[ox + 1] - rgb[o + 1]
            dx2 = rgb[ox + 2] - rgb[o + 2]
            dy0 = rgb[oy] - rgb[o]
            dy1 = rgb[oy + 1] - rgb[o + 1]
            dy2 = rgb[oy + 2] - rgb[o + 2]
            total += dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + dy0 * dy0 + dy1 * dy1 + dy2 * dy2
            samples += 1
    return total / float(max(1, samples * 6))


# ---------------------------------------------------------------------------
# 1. Same-Color (#66CCEE) Material Separation & Per-Material Reference Isolation
# ---------------------------------------------------------------------------


class TestSameColorSeparationAndReferenceIsolation(unittest.TestCase):
    def test_same_color_66ccee_touching_materials_strictly_separated_never_merged(self) -> None:
        w, h = 160, 160
        # Two distinct objects painted with IDENTICAL #66CCEE and literally touching along x=80!
        img_l, mask_l = _render_blob(w, h, 62.0, 92.0, 22.0, SHARED_CYAN_RGB, clip_x=(0, 80))
        img_r, mask_r = _render_blob(w, h, 98.0, 92.0, 22.0, SHARED_CYAN_RGB, clip_x=(80, w))
        canvas = _merge_layers(w, h, (img_l, img_r))

        # Verify the two blobs genuinely touch across the x=79 | x=80 boundary with identical RGB!
        self.assertEqual(canvas.get_pixel(79, 92), (*SHARED_CYAN_RGB, 255))
        self.assertEqual(canvas.get_pixel(80, 92), (*SHARED_CYAN_RGB, 255))
        self.assertEqual(mask_l[92 * w + 79], 255)
        self.assertEqual(mask_r[92 * w + 80], 255)

        mat_potion = _make_material(
            "mat_potion", JP_POTION_NAME, JP_POTION_PROMPT, SHARED_CYAN_HEX, mask_l, w, h
        )
        mat_crystal = _make_material(
            "mat_crystal", JP_CRYSTAL_NAME, JP_CRYSTAL_PROMPT, SHARED_CYAN_HEX, mask_r, w, h
        )

        layouts = extract_object_layouts(canvas, (mat_potion, mat_crystal))
        self.assertEqual([l.material_id for l in layouts], ["mat_potion", "mat_crystal"])
        la, lb = layouts

        # Masks remain strictly disjoint (0 overlap) despite touching & sharing exact #66CCEE
        overlap = sum(
            1
            for a, b in zip(la.active_mask_weights, lb.active_mask_weights)
            if a > 0 and b > 0
        )
        self.assertEqual(overlap, 0)
        self.assertEqual(la.dominant_rgb, SHARED_CYAN_RGB)
        self.assertEqual(lb.dominant_rgb, SHARED_CYAN_RGB)
        self.assertLess(la.bbox[2], lb.bbox[0] + 1)
        self.assertLess(la.centroid[0], 80.0)
        self.assertGreater(lb.centroid[0], 80.0)

        # Each crop_seed_rgba strictly carries only its own material pixels
        la_seed_px = sum(1 for a in la.crop_seed_rgba.pixels[3::4] if a > 0)
        lb_seed_px = sum(1 for a in lb.crop_seed_rgba.pixels[3::4] if a > 0)
        self.assertEqual(la_seed_px, la.pixel_count)
        self.assertEqual(lb_seed_px, lb.pixel_count)

        # Cross-check #70 expand_material_masks_for_refinement also preserves strict disjointness
        req_touch = _make_generate_request(canvas, (mat_potion, mat_crystal))
        expanded = expand_material_masks_for_refinement(req_touch, w, h, margin_px=12)
        self.assertEqual(set(expanded.keys()), {"mat_potion", "mat_crystal"})
        exp_overlap = sum(
            1
            for a, b in zip(expanded["mat_potion"], expanded["mat_crystal"])
            if a > 0 and b > 0
        )
        self.assertEqual(exp_overlap, 0)
        self.assertEqual(expanded["mat_potion"][92 * w + 80], 0)
        self.assertEqual(expanded["mat_crystal"][92 * w + 79], 0)

    def test_resolve_regional_references_priority_clear_unassigned_and_unsupported_guard(self) -> None:
        ref_potion = _make_solid_ref((230, 80, 140), mode="pattern", weight=0.80)
        ref_global = _make_solid_ref((80, 110, 220), mode="style", weight=0.50)

        # 1. Per-material overrides global inside mat_potion; same-color sibling mat_crystal
        #    and unassigned area NEVER inherit mat_potion's per-material reference!
        res = resolve_regional_references(
            {"mat_potion": ref_potion, "mat_crystal": None},
            ref_global,
            ["mat_potion", "mat_crystal"],
            server_supports_reference=True,
        )
        self.assertEqual(res.get("mat_potion").source, "material")
        self.assertEqual(res.get("mat_potion").reference, ref_potion)
        self.assertEqual(res.get("mat_crystal").source, "global")
        self.assertEqual(res.get("mat_crystal").reference, ref_global)
        self.assertEqual(res.unassigned.source, "global")
        self.assertEqual(res.unassigned.reference, ref_global)
        self.assertTrue(res.has_per_material_overrides)

        # 2. Without global ref, sibling & unassigned stay strictly source="none"
        res_no_global = resolve_regional_references(
            {"mat_potion": ref_potion},
            None,
            ["mat_potion", "mat_crystal"],
            server_supports_reference=True,
        )
        self.assertEqual(res_no_global.get("mat_potion").source, "material")
        self.assertEqual(res_no_global.get("mat_crystal").source, "none")
        self.assertIsNone(res_no_global.get("mat_crystal").reference)
        self.assertEqual(res_no_global.unassigned.source, "none")
        self.assertIsNone(res_no_global.unassigned.reference)

        # 3. Clearing mat_potion ref reverts cleanly to global (or none)
        res_cleared = resolve_regional_references(
            {"mat_potion": None},
            ref_global,
            ["mat_potion", "mat_crystal"],
            server_supports_reference=True,
        )
        self.assertEqual(res_cleared.get("mat_potion").source, "global")
        self.assertFalse(res_cleared.has_per_material_overrides)

        # 4. Unsupported server returns source="none" everywhere with structured warnings,
        #    and NEVER leaks or promotes per-material ref to global_reference!
        res_unsup = resolve_regional_references(
            {"mat_potion": ref_potion},
            ref_global,
            ["mat_potion", "mat_crystal"],
            server_supports_reference=False,
        )
        self.assertFalse(res_unsup.server_supports_reference)
        self.assertFalse(res_unsup.any_reference_applied)
        self.assertIsNone(res_unsup.global_reference)
        self.assertEqual(res_unsup.get("mat_potion").source, "none")
        self.assertEqual(res_unsup.get("mat_crystal").source, "none")
        self.assertEqual(res_unsup.unassigned.source, "none")
        self.assertGreaterEqual(len(res_unsup.warnings), 2)

        # 5. Audit summary & validation error details contain strictly ZERO raw Base64
        raw_b64 = ref_potion.image.to_base64()
        summary_json = json.dumps(res.to_applied_settings_summary())
        self.assertNotIn(raw_b64[:24], summary_json)
        self.assertNotIn("image_png_base64", summary_json)

        validated = validate_material_reference_payload(
            {"image_png_base64": raw_b64, "mode": "pattern", "weight": 0.75},
            "mat_potion",
        )
        assert validated is not None
        self.assertEqual(validated.mode, "pattern")
        self.assertAlmostEqual(validated.weight, 0.75)

        # Reject data: URI without echoing Base64 payload in ApiError details
        with self.assertRaises(ApiError) as ctx_err:
            validate_material_reference_payload(
                {"image_png_base64": f"data:image/png;base64,{raw_b64}", "mode": "texture", "weight": 0.5},
                "mat_potion",
            )
        self.assertEqual(ctx_err.exception.http_status, 400)
        self.assertNotIn(raw_b64[:20], json.dumps(ctx_err.exception.to_dict()))

    def test_ip_adapter_isolation_guard_cleans_up_on_exception_with_zero_sibling_bleed(self) -> None:
        events: list[str] = []

        class _MockPipe:
            def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
                events.append(f"load:{repo}")

            def to(self, **kwargs: Any) -> "_MockPipe":
                events.append(f"to:{kwargs.get('device')}")
                return self

            def set_ip_adapter_scale(self, scale: Any) -> None:
                events.append(f"scale:{type(scale).__name__}")

            def unload_ip_adapter(self) -> None:
                events.append("unload")

        ref_a = _make_solid_ref((220, 40, 80), mode="pattern", weight=0.8)
        resolution = resolve_regional_references(
            {"mat_potion": ref_a},
            None,
            ["mat_potion", "mat_crystal"],
            server_supports_reference=True,
        )
        guard = prepare_material_reference_isolation_guard(_MockPipe(), method="instantstyle")

        # Pass 1 raises mid-pass -> finally MUST still unload IP-Adapter and scrub active context
        with self.assertRaisesRegex(RuntimeError, "simulated CUDA OOM"):
            with guard.isolate(resolution.get("mat_potion")) as ctx_a:
                self.assertTrue(ctx_a.active)
                self.assertIn("ip_adapter_image", ctx_a.call_kwargs())
                raise RuntimeError("simulated CUDA OOM")

        self.assertEqual(guard.cleanup_count, 1)
        self.assertEqual(events[-1], "unload")
        self.assertFalse(ctx_a.active)
        self.assertTrue(ctx_a.cleaned_up)
        self.assertIsNone(ctx_a.ip_adapter_image)

        # Pass 2 (adjacent same-color sibling with no reference) receives ZERO IP-Adapter state
        events_before_b = len(events)
        with guard.isolate(resolution.get("mat_crystal")) as ctx_b:
            self.assertFalse(ctx_b.active)
            self.assertEqual(ctx_b.source, "none")
            self.assertEqual(ctx_b.call_kwargs(), {})
        self.assertEqual(len(events), events_before_b)
        self.assertEqual(len(guard.pass_audit), 2)

    def test_synthesis_never_leaks_pattern_or_conflict_ref_between_adjacent_66ccee_siblings(self) -> None:
        w, h = 180, 160
        img_l, mask_l = _render_blob(w, h, 58.0, 96.0, 20.0, SHARED_CYAN_RGB)
        img_r, mask_r = _render_blob(w, h, 122.0, 96.0, 20.0, SHARED_CYAN_RGB)
        canvas = _merge_layers(w, h, (img_l, img_r))

        mat_potion = _make_material(
            "mat_potion", JP_POTION_NAME, JP_POTION_PROMPT, SHARED_CYAN_HEX, mask_l, w, h
        )
        mat_crystal = _make_material(
            "mat_crystal", JP_CRYSTAL_NAME, JP_CRYSTAL_PROMPT, SHARED_CYAN_HEX, mask_r, w, h
        )

        ref_floral = _make_floral_ref(48)
        ref_stripes = _make_stripes_ref(48)
        ref_red = _make_red_conflict_ref(48)

        out_floral, plan_floral, _ = run_layout_guided_synthesis(
            canvas,
            (mat_potion, mat_crystal),
            per_material_references={"mat_potion": ref_floral},
            mode="finish",
            seed=77,
            steps=8,
        )
        out_stripes, plan_stripes, _ = run_layout_guided_synthesis(
            canvas,
            (mat_potion, mat_crystal),
            per_material_references={"mat_potion": ref_stripes},
            mode="finish",
            seed=77,
            steps=8,
        )
        out_red, plan_red, _ = run_layout_guided_synthesis(
            canvas,
            (mat_potion, mat_crystal),
            per_material_references={"mat_potion": ref_red},
            mode="finish",
            seed=77,
            steps=8,
        )

        # Plan isolation: crystal never inherits potion's reference or color conflict
        for pl in (plan_floral, plan_stripes, plan_red):
            c_item = pl.get_item("mat_crystal")
            assert c_item is not None
            self.assertIsNone(c_item.reference_image)
            self.assertFalse(c_item.has_reference_color_conflict)
        p_red_item = plan_red.get_item("mat_potion")
        assert p_red_item is not None
        self.assertTrue(p_red_item.has_reference_color_conflict)

        # Potion output visibly changes between floral vs vertical stripes references
        potion_box = plan_floral.items[0].layout.generation_box
        potion_changed, potion_l1 = _count_rgba_diff_pixels(
            out_floral.image, out_stripes.image, box=potion_box
        )
        self.assertGreater(potion_changed, 80)
        self.assertGreater(potion_l1, 0.5)

        # Adjacent same-color crystal has STRICTLY 0 changed pixels across all 3 potion refs!
        crystal_box = plan_floral.items[1].layout.generation_box
        for label, other in (("floral_vs_stripes", out_stripes), ("floral_vs_red", out_red)):
            c_changed, c_l1 = _count_rgba_diff_pixels(
                out_floral.image, other.image, mask=mask_r
            )
            self.assertEqual(c_changed, 0, f"Crystal mask pixels leaked on {label}")
            self.assertEqual(c_l1, 0.0)
            # Also check crystal's entire non-potion protruding box
            for y in range(crystal_box[1], crystal_box[3]):
                for x in range(crystal_box[0], crystal_box[2]):
                    if mask_l[y * w + x] == 0:
                        self.assertEqual(
                            out_floral.image.get_pixel(x, y),
                            other.image.get_pixel(x, y),
                            f"Crystal protruding pixel ({x},{y}) leaked on {label}",
                        )

        # Painted #66CCEE base color beats conflicting red reference on potion body (B > R)
        potion_center = out_red.image.get_pixel(58, 96)
        self.assertEqual(potion_center[3], 255)
        self.assertGreater(potion_center[2], potion_center[0] + 20)
        self.assertEqual(_count_invalid_transparent(out_red.image), 0)

        # Bidirectional isolation: when BOTH same-color siblings have distinct references,
        # swapping mat_crystal's reference causes strictly 0px diff on mat_potion!
        out_both_a, _, _ = run_layout_guided_synthesis(
            canvas,
            (mat_potion, mat_crystal),
            per_material_references={"mat_potion": ref_floral, "mat_crystal": ref_stripes},
            mode="finish",
            seed=77,
            steps=8,
        )
        out_both_b, _, _ = run_layout_guided_synthesis(
            canvas,
            (mat_potion, mat_crystal),
            per_material_references={"mat_potion": ref_floral, "mat_crystal": ref_red},
            mode="finish",
            seed=77,
            steps=8,
        )
        p_changed, p_l1 = _count_rgba_diff_pixels(out_both_a.image, out_both_b.image, mask=mask_l)
        self.assertEqual(p_changed, 0, "Swapping mat_crystal ref leaked into mat_potion")
        self.assertEqual(p_l1, 0.0)


# ---------------------------------------------------------------------------
# 2. Blank Prompt Fallback to Name (JP & EN), Translation, and Negations (#73 + #86)
# ---------------------------------------------------------------------------


class TestPromptFallbackTranslationAndNegation(unittest.TestCase):
    def test_blank_prompt_falls_back_to_japanese_and_english_material_name(self) -> None:
        w, h = 128, 128
        img_a, mask_a = _render_blob(w, h, 36.0, 64.0, 16.0, SHARED_CYAN_RGB)
        img_b, mask_b = _render_blob(w, h, 92.0, 64.0, 16.0, SHARED_CYAN_RGB)
        canvas = _merge_layers(w, h, (img_a, img_b))

        # 1. Blank & whitespace-only prompts with Japanese object names (`薬瓶`, `六角柱の水晶`)
        mat_jp_a = _make_material("mat_jp_a", JP_POTION_NAME, "", SHARED_CYAN_HEX, mask_a, w, h)
        mat_jp_b = _make_material("mat_jp_b", JP_CRYSTAL_NAME, "   ", SHARED_CYAN_HEX, mask_b, w, h)
        plan_jp = build_object_synthesis_plan(canvas, (mat_jp_a, mat_jp_b))

        ia = plan_jp.get_item("mat_jp_a")
        ib = plan_jp.get_item("mat_jp_b")
        assert ia is not None and ib is not None
        self.assertEqual(ia.prompt_source, "name")
        self.assertEqual(ia.raw_prompt, JP_POTION_NAME)
        self.assertTrue(ia.translated_prompt.translated)
        self.assertIn("bottle", ia.positive_prompt.lower())
        self.assertFalse(contains_japanese(ia.positive_prompt))

        self.assertEqual(ib.prompt_source, "name")
        self.assertEqual(ib.raw_prompt, JP_CRYSTAL_NAME)
        self.assertTrue(ib.translated_prompt.translated)
        self.assertIn("hexagonal", ib.positive_prompt.lower())
        self.assertIn("crystal", ib.positive_prompt.lower())
        self.assertFalse(contains_japanese(ib.positive_prompt))

        # 2. Blank prompt with English material name preserves English verbatim
        mat_en = _make_material(
            "mat_en", "Faceted Cyan Ice Crystal", "", SHARED_CYAN_HEX, mask_a, w, h
        )
        src_en, raw_en, tr_en, shape_en, pos_en, _ = resolve_object_prompt(mat_en)
        self.assertEqual(src_en, "name")
        self.assertEqual(raw_en, "Faceted Cyan Ice Crystal")
        self.assertFalse(tr_en.translated)
        self.assertEqual(shape_en, ())
        self.assertIn("Faceted Cyan Ice Crystal", pos_en)

        # 3. Non-blank prompt strictly overrides name
        mat_override = _make_material(
            "mat_ov", JP_POTION_NAME, "antique brass compass", SHARED_CYAN_HEX, mask_a, w, h
        )
        src_ov, raw_ov, _, _, pos_ov, _ = resolve_object_prompt(mat_override)
        self.assertEqual(src_ov, "prompt")
        self.assertEqual(raw_ov, "antique brass compass")
        self.assertIn("antique brass compass", pos_ov)
        self.assertNotIn("potion bottle", pos_ov.lower())

        # 4. Both prompt & name blank -> graceful English fallback
        mat_blank = _make_material("mat_blank", "  ", "", SHARED_CYAN_HEX, mask_a, w, h)
        src_bl, raw_bl, _, _, pos_bl, _ = resolve_object_prompt(mat_blank)
        self.assertEqual(src_bl, "fallback")
        self.assertEqual(raw_bl, "")
        self.assertTrue(len(pos_bl) > 0)
        self.assertFalse(contains_japanese(pos_bl))

    def test_prompt_i18n_japanese_negations_and_conflict_filtering(self) -> None:
        # Pattern negation via blank prompt -> name fallback
        t_plain = translate_material_prompt("", "模様のない布")
        self.assertTrue(t_plain.translated)
        self.assertIn("plain unpatterned", t_plain.english.lower())
        self.assertNotIn("intricate surface pattern", t_plain.english.lower())
        self.assertIn("patterned", t_plain.negative_hints)
        self.assertIn("floral pattern", t_plain.negative_hints)
        self.assertIn("lace", t_plain.negative_hints)

        # Gloss negation
        t_matte = translate_material_prompt("光沢のない金属飾り", "金属")
        self.assertTrue(t_matte.translated)
        self.assertIn("matte non-reflective finish", t_matte.english.lower())
        self.assertNotIn("polished glossy", t_matte.english.lower())
        self.assertIn("glossy", t_matte.negative_hints)
        self.assertIn("specular highlights", t_matte.negative_hints)

        # Ornament negation
        t_minimal = translate_material_prompt("", "装飾のない木")
        self.assertTrue(t_minimal.translated)
        self.assertIn("minimal simple unornamented", t_minimal.english.lower())
        self.assertIn("ornate decoration", t_minimal.negative_hints)
        self.assertIn("frills", t_minimal.negative_hints)

        # Transparency negation
        t_opaque = translate_material_prompt("透けない不透明な陶器", "")
        self.assertTrue(t_opaque.translated)
        self.assertIn("opaque solid", t_opaque.english.lower())
        self.assertIn("transparent", t_opaque.negative_hints)
        self.assertIn("translucent", t_opaque.negative_hints)
        self.assertIn("sheer", t_opaque.negative_hints)

        # Mixed prompt: positive "花柄のレース" must filter conflicting negative hints
        t_mixed = translate_prompt_to_english("無地の花柄のレース")
        self.assertTrue(t_mixed.translated)
        self.assertIn("lace", t_mixed.english.lower())
        self.assertNotIn("lace", t_mixed.negative_hints)
        self.assertNotIn("floral pattern", t_mixed.negative_hints)
        self.assertNotIn("embroidery", t_mixed.negative_hints)

        # merge_negative_prompts appends deduplicated hints without mutating base string
        base_neg = "blurry, Lace, low quality"
        merged = merge_negative_prompts(base_neg, t_plain.negative_hints)
        self.assertEqual(base_neg, "blurry, Lace, low quality")
        self.assertIn("patterned", merged)
        self.assertIn("floral pattern", merged)
        # Case-insensitive dedupe: "Lace" already present, so lowercase "lace" not duplicated
        self.assertEqual(merged.lower().split(", ").count("lace"), 1)

    def test_layout_object_prompt_with_negated_japanese_name_fallback(self) -> None:
        w, h = 64, 64
        _, mask = _render_blob(w, h, 32.0, 32.0, 14.0, SHARED_CYAN_RGB)

        mat_plain_bottle = _make_material(
            "mat_plain_bottle", "模様のない薬瓶", "", SHARED_CYAN_HEX, mask, w, h
        )
        src1, raw1, tr1, shapes1, pos1, _ = resolve_object_prompt(mat_plain_bottle)
        self.assertEqual(src1, "name")
        self.assertEqual(raw1, "模様のない薬瓶")
        self.assertTrue(tr1.translated)
        self.assertIn("薬瓶", shapes1)
        self.assertIn("bottle", pos1.lower())
        self.assertIn("plain unpatterned", pos1.lower())
        self.assertFalse(contains_japanese(pos1))

        mat_matte_crystal = _make_material(
            "mat_matte_crystal", "光沢のない六角柱の水晶", "", SHARED_CYAN_HEX, mask, w, h
        )
        src2, raw2, tr2, shapes2, pos2, _ = resolve_object_prompt(mat_matte_crystal)
        self.assertEqual(src2, "name")
        self.assertEqual(raw2, "光沢のない六角柱の水晶")
        self.assertTrue(tr2.translated)
        self.assertIn("六角柱の水晶", shapes2)
        self.assertIn("hexagonal", pos2.lower())
        self.assertIn("crystal", pos2.lower())
        self.assertIn("matte non-reflective finish", pos2.lower())
        self.assertFalse(contains_japanese(pos2))


# ---------------------------------------------------------------------------
# 3. Jagged Brush-Bump Invariance & Silhouette (#70) Cross-Feature Invariants
# ---------------------------------------------------------------------------


class TestJaggedBumpAndSilhouetteInvariance(unittest.TestCase):
    def test_sinusoidal_and_spiky_brush_bumps_preserve_smooth_guide_centroid_and_color(self) -> None:
        w, h = 160, 160
        img_clean, mask_clean = _render_blob(w, h, 80.0, 88.0, 26.0, SHARED_CYAN_RGB)
        img_sine, mask_sine = _render_blob(
            w, h, 80.0, 88.0, 26.0, SHARED_CYAN_RGB, jagged_amp=0.14, jagged_freq=11
        )
        img_spiky, mask_spiky = _render_blob(
            w, h, 80.0, 88.0, 26.0, SHARED_CYAN_RGB, spiky_bumps=True
        )

        lc = extract_object_layouts(
            img_clean,
            (_make_material("m", JP_POTION_NAME, JP_POTION_PROMPT, SHARED_CYAN_HEX, mask_clean, w, h),),
        )[0]

        for label, img_j, mask_j in (("sinusoidal", img_sine, mask_sine), ("spiky", img_spiky, mask_spiky)):
            lj = extract_object_layouts(
                img_j,
                (_make_material("m", JP_POTION_NAME, JP_POTION_PROMPT, SHARED_CYAN_HEX, mask_j, w, h),),
            )[0]

            # Tight bounds on moment-based centroid, spread, and dominant RGB
            centroid_shift = math.hypot(lc.centroid[0] - lj.centroid[0], lc.centroid[1] - lj.centroid[1])
            self.assertLess(centroid_shift, 1.5, f"{label} centroid shifted by {centroid_shift:.2f}px")
            self.assertLess(abs(lc.spread[0] - lj.spread[0]) / lc.spread[0], 0.08, f"{label} rx drift")
            self.assertLess(abs(lc.spread[1] - lj.spread[1]) / lc.spread[1], 0.08, f"{label} ry drift")
            self.assertEqual(lj.dominant_rgb, SHARED_CYAN_RGB, f"{label} dominant RGB drifted")

            # Compare raw sketch difference vs smoothed coarse guide difference on shared intersection
            ix0 = max(lc.generation_box[0], lj.generation_box[0])
            iy0 = max(lc.generation_box[1], lj.generation_box[1])
            ix1 = min(lc.generation_box[2], lj.generation_box[2])
            iy1 = min(lc.generation_box[3], lj.generation_box[3])
            raw_clean = composite_rgba_over_rgb(img_clean, lc.backdrop_rgb)
            raw_jag = composite_rgba_over_rgb(img_j, lj.backdrop_rgb)

            raw_l1_sum = 0
            guide_l1_sum = 0
            cnt = 0
            for y in range(iy0, iy1):
                for x in range(ix0, ix1):
                    ro = (y * w + x) * 3
                    raw_l1_sum += (
                        abs(raw_clean[ro] - raw_jag[ro])
                        + abs(raw_clean[ro + 1] - raw_jag[ro + 1])
                        + abs(raw_clean[ro + 2] - raw_jag[ro + 2])
                    )
                    oc = ((y - lc.generation_box[1]) * lc.generation_width + (x - lc.generation_box[0])) * 3
                    oj = ((y - lj.generation_box[1]) * lj.generation_width + (x - lj.generation_box[0])) * 3
                    guide_l1_sum += (
                        abs(lc.coarse_guide_rgb[oc] - lj.coarse_guide_rgb[oj])
                        + abs(lc.coarse_guide_rgb[oc + 1] - lj.coarse_guide_rgb[oj + 1])
                        + abs(lc.coarse_guide_rgb[oc + 2] - lj.coarse_guide_rgb[oj + 2])
                    )
                    cnt += 1

            raw_l1 = raw_l1_sum / float(cnt)
            guide_l1 = guide_l1_sum / float(cnt)
            self.assertGreater(raw_l1, 4.0, f"{label} perturbation too weak")
            self.assertLess(guide_l1, raw_l1 * 0.35, f"{label} guide did not suppress rough bumps")

            # Verify smoothed guide has dramatically lower L2 edge-gradient energy than raw jagged crop
            crop_raw_jag = composite_rgba_over_rgb(lj.crop_seed_rgba, lj.backdrop_rgb)
            raw_grad = _mean_squared_gradient_rgb(crop_raw_jag, lj.generation_width, lj.generation_height)
            guide_grad = _mean_squared_gradient_rgb(lj.coarse_guide_rgb, lj.generation_width, lj.generation_height)
            self.assertLess(guide_grad, raw_grad * 0.25, f"{label} coarse guide not smoother than raw crop")

        # Two-tone blob with spiky bumps also keeps dominant RGB within tight tolerance (<= 3/ch)
        img_2c, mask_2c = _render_blob(w, h, 80.0, 88.0, 26.0, SHARED_CYAN_RGB, bottom_rgb=AMBER_RGB)
        img_2j, mask_2j = _render_blob(
            w, h, 80.0, 88.0, 26.0, SHARED_CYAN_RGB, bottom_rgb=AMBER_RGB, spiky_bumps=True
        )
        l2c = extract_object_layouts(
            img_2c, (_make_material("m2", "二色", "", SHARED_CYAN_HEX, mask_2c, w, h),)
        )[0]
        l2j = extract_object_layouts(
            img_2j, (_make_material("m2", "二色", "", SHARED_CYAN_HEX, mask_2j, w, h),)
        )[0]
        for ch in range(3):
            self.assertLessEqual(abs(l2c.dominant_rgb[ch] - l2j.dominant_rgb[ch]), 3)

    def test_silhouette_backdrop_selection_and_interior_highlight_and_smudge_cleanup(self) -> None:
        w, h = 128, 128
        img_cyan, mask_cyan = _render_blob(w, h, 64.0, 64.0, 22.0, SHARED_CYAN_RGB)
        img_white, mask_white = _render_blob(w, h, 64.0, 64.0, 22.0, (250, 249, 247))

        # #70 backdrop selection propagates through #86 layout extraction
        self.assertEqual(select_studio_backdrop_rgb(img_cyan), DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual(select_studio_backdrop_rgb(img_white), DEFAULT_DARK_BACKDROP_RGB)
        l_cyan = extract_object_layouts(
            img_cyan, (_make_material("c", "瓶", "", SHARED_CYAN_HEX, mask_cyan, w, h),)
        )[0]
        l_white = extract_object_layouts(
            img_white, (_make_material("w", "雲", "white cloud", "#FAF9F7", mask_white, w, h),)
        )[0]
        self.assertEqual(l_cyan.backdrop_rgb, DEFAULT_LIGHT_BACKDROP_RGB)
        self.assertEqual(l_white.backdrop_rgb, DEFAULT_DARK_BACKDROP_RGB)

        # Build simulated SDXL RGB render over white backdrop containing:
        # - the cyan object with a pure-white (255,255,255) specular highlight INSIDE the body
        # - a disconnected stray dark smudge near top-left corner (4..9, 4..9) outside envelope
        gen_rgb = bytearray(composite_rgba_over_rgb(img_cyan, DEFAULT_LIGHT_BACKDROP_RGB))
        for y in range(56, 62):
            for x in range(56, 62):
                o = (y * w + x) * 3
                gen_rgb[o : o + 3] = bytes((255, 255, 255))
        for y in range(4, 9):
            for x in range(4, 9):
                o = (y * w + x) * 3
                gen_rgb[o : o + 3] = bytes((50, 60, 70))

        extracted = extract_refined_foreground_alpha(
            img_cyan, bytes(gen_rgb), DEFAULT_LIGHT_BACKDROP_RGB
        )
        # Interior white highlight MUST remain opaque (zero Swiss-cheese hole!)
        self.assertEqual(extracted.get_pixel(58, 58)[3], 255)
        # Disconnected stray corner smudge MUST be removed to canonical (0,0,0,0)!
        self.assertEqual(extracted.get_pixel(6, 6), (0, 0, 0, 0))
        self.assertEqual(_count_invalid_transparent(extracted), 0)

        # With region mask covering only right half (x >= 64), left half has 0px diff
        right_lasso = _make_rect_mask(w, h, 64, 0, w, h)
        extracted_rm = extract_refined_foreground_alpha(
            img_cyan, bytes(gen_rgb), DEFAULT_LIGHT_BACKDROP_RGB, region_mask_weights=right_lasso
        )
        self.assertEqual(_count_changed_where_mask_zero(img_cyan, extracted_rm, right_lasso), 0)

    def test_two_phase_coarse_guidance_schedule_and_late_zero_mutation(self) -> None:
        cfg = CoarseColorGuidanceConfig(guidance_end_ratio=0.40, early_blend_strength=0.36)
        self.assertEqual(compute_coarse_guidance_weight(float("nan"), cfg), 0.0)
        self.assertEqual(compute_coarse_guidance_weight(float("inf"), cfg), 0.0)
        self.assertGreater(compute_coarse_guidance_weight(0.0, cfg), compute_coarse_guidance_weight(0.2, cfg))
        self.assertGreater(compute_coarse_guidance_weight(0.2, cfg), compute_coarse_guidance_weight(0.4, cfg))
        self.assertEqual(compute_coarse_guidance_weight(0.401, cfg), 0.0)
        self.assertEqual(compute_coarse_guidance_weight(0.95, cfg), 0.0)

        w, h = 12, 12
        # Build red-biased candidate with distinct highlight / midtone / shadow bands
        cur = bytearray(w * h * 3)
        for y in range(h):
            for x in range(w):
                o = (y * w + x) * 3
                if y < 4:
                    cur[o : o + 3] = bytes((248, 180, 180))
                elif y < 8:
                    cur[o : o + 3] = bytes((215, 52, 52))
                else:
                    cur[o : o + 3] = bytes((110, 24, 24))
        guide = bytes(SHARED_CYAN_RGB) * (w * h)
        env = bytearray(w * h)
        for y in range(h):
            for x in range(w - 2):
                env[y * w + x] = 255  # rightmost 2 columns outside envelope
        env_b = bytes(env)

        # Late phase: 0 bytes mutated
        late = blend_coarse_color_guidance(
            bytes(cur), guide, w, h, step_ratio=0.50, config=cfg, layout_envelope_mask=env_b
        )
        self.assertEqual(late, bytes(cur))
        lat_in = [1.0, 2.0, 3.0]
        lat_out, w_lat = blend_latent_coarse_guidance(lat_in, [9.0, 9.0, 9.0], step_ratio=0.50, config=cfg)
        self.assertEqual(w_lat, 0.0)
        self.assertIs(lat_out, lat_in)

        # Early phase with painted_over_reference policy: cyan beats red while preserving 3D luma hierarchy
        state = bytes(cur)
        for sr in (0.0, 0.15, 0.30):
            state = blend_coarse_color_guidance(
                state,
                guide,
                w,
                h,
                step_ratio=sr,
                config=cfg,
                layout_envelope_mask=env_b,
                painted_base_rgb=SHARED_CYAN_RGB,
                reference_dominant_rgb=(220, 40, 40),
                policy=ConflictResolutionPolicy(),
            )
        # Rightmost 2 columns (envelope == 0) remain untouched
        for y in range(h):
            for x in range(w - 2, w):
                o = (y * w + x) * 3
                self.assertEqual(state[o : o + 3], bytes(cur)[o : o + 3])

        def _luma(x: int, y: int) -> int:
            o = (y * w + x) * 3
            return (77 * state[o] + 150 * state[o + 1] + 29 * state[o + 2]) >> 8

        mid_o = (6 * w + 4) * 3
        self.assertGreater(state[mid_o + 2], state[mid_o] + 35)  # Blue > Red
        self.assertGreater(_luma(4, 2), _luma(4, 6) + 25)
        self.assertGreater(_luma(4, 6), _luma(4, 10) + 25)


# ---------------------------------------------------------------------------
# 4. Selective Dirty-Object Fingerprinting & Strict Outside-Lasso Invariance
# ---------------------------------------------------------------------------


class TestSelectiveDirtyFingerprintsAndOutsideLassoInvariance(unittest.TestCase):
    def _build_three_object_scene(self) -> tuple[
        int,
        int,
        RgbaImage,
        MaterialSpec,
        MaterialSpec,
        MaterialSpec,
        bytes,
        bytes,
        bytes,
    ]:
        w, h = 192, 160
        # Place mat_a and mat_b close enough that padded generation boxes overlap!
        img_a, mask_a = _render_blob(w, h, 56.0, 96.0, 18.0, SHARED_CYAN_RGB)
        img_b, mask_b = _render_blob(w, h, 104.0, 96.0, 18.0, SHARED_CYAN_RGB)
        img_c, mask_c = _render_blob(w, h, 158.0, 96.0, 16.0, AMBER_RGB)
        canvas = _merge_layers(w, h, (img_a, img_b, img_c))
        mat_a = _make_material("mat_a", JP_POTION_NAME, "", SHARED_CYAN_HEX, mask_a, w, h)
        mat_b = _make_material("mat_b", JP_CRYSTAL_NAME, "", SHARED_CYAN_HEX, mask_b, w, h)
        mat_c = _make_material("mat_c", JP_MUG_NAME, JP_MUG_PROMPT, AMBER_HEX, mask_c, w, h)
        return w, h, canvas, mat_a, mat_b, mat_c, mask_a, mask_b, mask_c

    def _assert_protected_object_zero_diff(
        self,
        w: int,
        confirmed_img: RgbaImage,
        updated_img: RgbaImage,
        protected_box: tuple[int, int, int, int],
        dirty_mask: bytes,
        label: str,
    ) -> None:
        for y in range(protected_box[1], protected_box[3]):
            row = y * w
            for x in range(protected_box[0], protected_box[2]):
                if dirty_mask[row + x] == 0 and confirmed_img.get_pixel(x, y)[3] > 0:
                    self.assertEqual(
                        updated_img.get_pixel(x, y),
                        confirmed_img.get_pixel(x, y),
                        f"[{label}] Protected confirmed pixel ({x},{y}) drifted",
                    )

    def test_selective_dirty_fingerprints_move_recolor_prompt_ref_protect_object_b_0px(self) -> None:
        w, h, canvas, mat_a, mat_b, mat_c, mask_a, mask_b, mask_c = self._build_three_object_scene()
        ref_floral = _make_floral_ref(32)
        ref_stripes = _make_stripes_ref(32)

        # Initial full confirmation pass
        confirmed, plan1, _ = run_layout_guided_synthesis(
            canvas,
            (mat_a, mat_b, mat_c),
            per_material_references={"mat_a": ref_floral},
            mode="finish",
            seed=42,
            steps=8,
        )
        item_a1 = plan1.get_item("mat_a")
        item_b1 = plan1.get_item("mat_b")
        item_c1 = plan1.get_item("mat_c")
        assert item_a1 is not None and item_b1 is not None and item_c1 is not None
        # Confirm generation boxes of A and B genuinely overlap
        self.assertGreater(item_a1.layout.generation_box[2], item_b1.layout.generation_box[0])
        self.assertGreater(confirmed.protruding_pixel_counts["mat_b"], 0)

        # 0. Unchanged scene -> 0 dirty objects, 0 synthesized
        self.assertEqual(diff_dirty_object_ids(plan1.fingerprints, plan1.fingerprints), ())
        _, plan_noop, res_noop = run_layout_guided_synthesis(
            canvas,
            (mat_a, mat_b, mat_c),
            per_material_references={"mat_a": ref_floral},
            confirmed_image=confirmed.image,
            previous_fingerprints=plan1.fingerprints,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual(plan_noop.dirty_material_ids, ())
        self.assertEqual(res_noop, {})

        # 1. Move Object A upward (keep Object B & C untouched)
        img_a_mv, mask_a_mv = _render_blob(w, h, 56.0, 48.0, 18.0, SHARED_CYAN_RGB)
        img_b_raw, _ = _render_blob(w, h, 104.0, 96.0, 18.0, SHARED_CYAN_RGB)
        img_c_raw, _ = _render_blob(w, h, 158.0, 96.0, 16.0, AMBER_RGB)
        canvas_mv = _merge_layers(w, h, (img_a_mv, img_b_raw, img_c_raw))
        mat_a_mv = _make_material("mat_a", JP_POTION_NAME, "", SHARED_CYAN_HEX, mask_a_mv, w, h)

        fp_mv = compute_object_layout_fingerprints(
            canvas_mv, (mat_a_mv, mat_b, mat_c), per_material_references={"mat_a": ref_floral}
        )
        self.assertEqual(diff_dirty_object_ids(plan1.fingerprints, fp_mv), ("mat_a",))
        self.assertEqual(fp_mv["mat_b"], plan1.fingerprints["mat_b"])
        self.assertEqual(fp_mv["mat_c"], plan1.fingerprints["mat_c"])

        out_mv, plan_mv, res_mv = run_layout_guided_synthesis(
            canvas_mv,
            (mat_a_mv, mat_b, mat_c),
            per_material_references={"mat_a": ref_floral},
            confirmed_image=confirmed.image,
            previous_fingerprints=plan1.fingerprints,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual(plan_mv.dirty_material_ids, ("mat_a",))
        self.assertEqual(plan_mv.protected_material_ids, ("mat_b", "mat_c"))
        self.assertEqual(list(res_mv.keys()), ["mat_a"])
        self._assert_protected_object_zero_diff(
            w, confirmed.image, out_mv.image, item_b1.layout.generation_box, mask_a_mv, "move_A"
        )
        self._assert_protected_object_zero_diff(
            w, confirmed.image, out_mv.image, item_c1.layout.generation_box, mask_a_mv, "move_A_C"
        )

        # 2. Recolor Object A from #66CCEE -> #F472B6
        img_a_pink, mask_a_pink = _render_blob(w, h, 56.0, 96.0, 18.0, PINK_RGB)
        canvas_pink = _merge_layers(w, h, (img_a_pink, img_b_raw, img_c_raw))
        mat_a_pink = _make_material("mat_a", JP_POTION_NAME, "", PINK_HEX, mask_a_pink, w, h)
        out_pink, plan_pink, res_pink = run_layout_guided_synthesis(
            canvas_pink,
            (mat_a_pink, mat_b, mat_c),
            per_material_references={"mat_a": ref_floral},
            confirmed_image=confirmed.image,
            previous_fingerprints=plan1.fingerprints,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual(plan_pink.dirty_material_ids, ("mat_a",))
        self.assertEqual(list(res_pink.keys()), ["mat_a"])
        self._assert_protected_object_zero_diff(
            w, confirmed.image, out_pink.image, item_b1.layout.generation_box, mask_a_pink, "recolor_A"
        )

        # 3. Change Object A prompt (from blank name-fallback to explicit prompt)
        mat_a_prompt = _make_material(
            "mat_a", JP_POTION_NAME, "魔法の瓶、金色の装飾", SHARED_CYAN_HEX, mask_a, w, h
        )
        out_pr, plan_pr, res_pr = run_layout_guided_synthesis(
            canvas,
            (mat_a_prompt, mat_b, mat_c),
            per_material_references={"mat_a": ref_floral},
            confirmed_image=confirmed.image,
            previous_fingerprints=plan1.fingerprints,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual(plan_pr.dirty_material_ids, ("mat_a",))
        self.assertEqual(list(res_pr.keys()), ["mat_a"])
        self._assert_protected_object_zero_diff(
            w, confirmed.image, out_pr.image, item_b1.layout.generation_box, mask_a, "prompt_A"
        )

        # 4. Swap Object A per-material reference image
        out_rf, plan_rf, res_rf = run_layout_guided_synthesis(
            canvas,
            (mat_a, mat_b, mat_c),
            per_material_references={"mat_a": ref_stripes},
            confirmed_image=confirmed.image,
            previous_fingerprints=plan1.fingerprints,
            mode="finish",
            seed=42,
            steps=8,
        )
        self.assertEqual(plan_rf.dirty_material_ids, ("mat_a",))
        self.assertEqual(list(res_rf.keys()), ["mat_a"])
        self._assert_protected_object_zero_diff(
            w, confirmed.image, out_rf.image, item_b1.layout.generation_box, mask_a, "ref_swap_A"
        )

        # 5. Removing mat_c records removed_ids accurately without dirtying mat_a / mat_b
        fp_no_c = compute_object_layout_fingerprints(
            canvas, (mat_a, mat_b), per_material_references={"mat_a": ref_floral}
        )
        diff_rem = diff_object_layout_changes(plan1.fingerprints, fp_no_c)
        self.assertEqual(diff_rem.removed_ids, ("mat_c",))
        self.assertEqual(diff_rem.dirty_ids, ())
        self.assertEqual(diff_rem.unchanged_ids, ("mat_a", "mat_b"))

        # 6. Preview and Finish plans produce identical fingerprints and layout metadata
        p_prev = build_object_synthesis_plan(
            canvas, (mat_a, mat_b, mat_c), per_material_references={"mat_a": ref_floral}, mode="preview"
        )
        p_fin = build_object_synthesis_plan(
            canvas, (mat_a, mat_b, mat_c), per_material_references={"mat_a": ref_floral}, mode="finish"
        )
        self.assertEqual(p_prev.fingerprints, p_fin.fingerprints)

    def test_outside_lasso_strict_zero_pixel_invariance_binary_and_feathered(self) -> None:
        w, h, canvas, mat_a, mat_b, mat_c, _, mask_b, mask_c = self._build_three_object_scene()

        # Case 1: Strict binary lasso covering ONLY mat_a (x in [12..84), y in [40..140))
        binary_lasso = _make_rect_mask(w, h, 12, 40, 84, 140)
        out_bin, plan_bin, _ = run_layout_guided_synthesis(
            canvas,
            (mat_a, mat_b, mat_c),
            region_mask_weights=binary_lasso,
            mode="finish",
            seed=101,
            steps=8,
        )
        self.assertEqual([it.material_id for it in plan_bin.items], ["mat_a"])
        self.assertEqual(_count_changed_where_mask_zero(canvas, out_bin.image, binary_lasso), 0)
        self.assertEqual(_count_rgba_diff_pixels(canvas, out_bin.image, mask=mask_b)[0], 0)
        self.assertEqual(_count_rgba_diff_pixels(canvas, out_bin.image, mask=mask_c)[0], 0)
        self.assertEqual(_count_invalid_transparent(out_bin.image), 0)

        # Case 2: Feathered lasso slicing partway through mat_a's right edge (rw = 192, 128, 64)
        feathered = bytearray(_make_rect_mask(w, h, 12, 40, 62, 140))
        for y in range(40, 140):
            feathered[y * w + 62] = 192
            feathered[y * w + 63] = 128
            feathered[y * w + 64] = 64
        feathered_b = bytes(feathered)

        out_fth, plan_fth, _ = run_layout_guided_synthesis(
            canvas,
            (mat_a, mat_b, mat_c),
            region_mask_weights=feathered_b,
            mode="finish",
            seed=101,
            steps=8,
        )
        self.assertEqual([it.material_id for it in plan_fth.items], ["mat_a"])
        self.assertEqual(_count_changed_where_mask_zero(canvas, out_fth.image, feathered_b), 0)
        self.assertEqual(_count_invalid_transparent(out_fth.image), 0)


# ---------------------------------------------------------------------------
# 5. Pure Stdlib vs NumPy Equivalence (or Deterministic Stdlib Verification)
# ---------------------------------------------------------------------------


class TestStdlibNumpyEquivalence(unittest.TestCase):
    def _run_cross_module_pipeline(self) -> dict[str, Any]:
        w, h = 96, 96
        img_a, mask_a = _render_blob(
            w, h, 34.0, 54.0, 15.0, SHARED_CYAN_RGB, bottom_rgb=AMBER_RGB, jagged_amp=0.10, jagged_freq=9
        )
        img_b, mask_b = _render_blob(w, h, 68.0, 54.0, 14.0, SHARED_CYAN_RGB)
        canvas = _merge_layers(w, h, (img_a, img_b))

        mat_a = _make_material("mat_a", JP_POTION_NAME, JP_POTION_PROMPT, SHARED_CYAN_HEX, mask_a, w, h)
        mat_b = _make_material("mat_b", JP_CRYSTAL_NAME, "", SHARED_CYAN_HEX, mask_b, w, h)
        ref_red = _make_red_conflict_ref(32)

        lasso = bytearray(_make_rect_mask(w, h, 0, 0, 56, h))
        for y in range(h):
            lasso[y * w + 56] = 128
        lasso_b = bytes(lasso)

        composed, plan, _ = run_layout_guided_synthesis(
            canvas,
            (mat_a, mat_b),
            per_material_references={"mat_a": ref_red},
            region_mask_weights=lasso_b,
            mode="finish",
            seed=42,
            steps=6,
        )
        avg_ref = compute_average_opaque_rgb(ref_red.image)
        sil_ctx = analyze_silhouette_context(canvas, lasso_b)
        backdrop = select_studio_backdrop_rgb(canvas)
        feathered_a = feather_mask_weights(mask_a, w, h, 4)
        req_reg = _make_generate_request(
            canvas, (mat_a, mat_b), global_prompt="clean game prop", region_mask_weights=lasso_b
        )
        reg_plan = build_regional_conditioning_plan(req_reg)
        gen_rgb_a = composite_rgba_over_rgb(img_a, DEFAULT_LIGHT_BACKDROP_RGB)
        gen_rgb_b = composite_rgba_over_rgb(img_b, DEFAULT_LIGHT_BACKDROP_RGB)
        reg_passes = [
            (r.mask_weights, gen_rgb_a if r.material_id == "mat_a" else gen_rgb_b)
            for r in reg_plan.regions
        ]
        reg_comp = composite_regional_rgb(
            w,
            h,
            reg_passes,
            fallback_rgb=composite_rgba_over_rgb(canvas, DEFAULT_LIGHT_BACKDROP_RGB),
            feather_radius=2,
        )
        sil_alpha = extract_refined_foreground_alpha(
            canvas,
            composite_rgba_over_rgb(composed.image, backdrop),
            backdrop,
            region_mask_weights=lasso_b,
        )

        return {
            "fingerprints": plan.fingerprints,
            "coarse_guide_rgb": plan.items[0].layout.coarse_guide_rgb,
            "coarse_alpha_mask": plan.items[0].layout.coarse_alpha_mask,
            "composed_pixels": composed.image.pixels,
            "avg_ref_rgb": avg_ref,
            "sil_ctx_bbox": sil_ctx.bbox,
            "sil_ctx_margin": sil_ctx.margin_px,
            "backdrop": backdrop,
            "feathered_a": feathered_a,
            "reg_comp": reg_comp,
            "sil_alpha_pixels": sil_alpha.pixels,
            "outside_lasso_diff": _count_changed_where_mask_zero(canvas, composed.image, lasso_b),
            "invalid_transparent": _count_invalid_transparent(composed.image),
            "ref_image": ref_red.image,
        }

    def test_cross_module_stdlib_numpy_parity_or_deterministic_stdlib(self) -> None:
        has_numpy = any(
            getattr(mod, "_NP", None) is not None for mod in (ls_mod, mr_mod, sil_mod, reg_mod)
        )

        if has_numpy:
            np_out = self._run_cross_module_pipeline()
            saved = (ls_mod._NP, mr_mod._NP, sil_mod._NP, reg_mod._NP)
            try:
                ls_mod._NP = None
                mr_mod._NP = None
                sil_mod._NP = None
                reg_mod._NP = None
                std_out = self._run_cross_module_pipeline()
            finally:
                ls_mod._NP, mr_mod._NP, sil_mod._NP, reg_mod._NP = saved

            for key in (
                "fingerprints",
                "coarse_guide_rgb",
                "coarse_alpha_mask",
                "composed_pixels",
                "avg_ref_rgb",
                "sil_ctx_bbox",
                "sil_ctx_margin",
                "backdrop",
                "feathered_a",
                "reg_comp",
                "sil_alpha_pixels",
            ):
                self.assertEqual(np_out[key], std_out[key], f"NumPy vs stdlib mismatch on '{key}'")
            self.assertEqual(std_out["outside_lasso_diff"], 0)
            self.assertEqual(std_out["invalid_transparent"], 0)
            return

        # Pure-stdlib runtime (no NumPy installed): verify exact cross-run determinism + reference math
        run1 = self._run_cross_module_pipeline()
        run2 = self._run_cross_module_pipeline()
        for key in (
            "fingerprints",
            "coarse_guide_rgb",
            "coarse_alpha_mask",
            "composed_pixels",
            "avg_ref_rgb",
            "sil_ctx_bbox",
            "sil_ctx_margin",
            "backdrop",
            "feathered_a",
            "reg_comp",
            "sil_alpha_pixels",
        ):
            self.assertEqual(run1[key], run2[key], f"Pure-stdlib non-determinism on '{key}'")

        # Independent arithmetic check for compute_average_opaque_rgb
        ref_px = run1["ref_image"].pixels
        r_s = g_s = b_s = cnt = 0
        for o in range(0, len(ref_px), 4):
            if ref_px[o + 3] > 0:
                r_s += ref_px[o]
                g_s += ref_px[o + 1]
                b_s += ref_px[o + 2]
                cnt += 1
        self.assertEqual(run1["avg_ref_rgb"], (r_s // cnt, g_s // cnt, b_s // cnt))
        self.assertEqual(run1["outside_lasso_diff"], 0)
        self.assertEqual(run1["invalid_transparent"], 0)


if __name__ == "__main__":
    unittest.main()
