"""Unit tests for Wave 6 server/inference performance & parity (Issues #149, #75, #159)."""

from __future__ import annotations

import json
import math
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import MappingProxyType

from server.inference.base import (
    InferenceEngineConfig,
    composite_rgba_over_rgb,
)
from server.inference.dual_gpu_scheduler import (
    DualGpuInferenceScheduler,
    DualGpuSchedulerConfig,
    _intersect_mask_bytes,
    _masks_overlap,
    composite_sharded_rgba_outputs,
)
from server.inference.presets import (
    build_capabilities_from_presets,
    clear_presets_cache,
    load_inference_presets,
)
from server.inference.scene_cohesion import (
    SceneObjectInput,
    build_scene_cohesion_plan,
)
from server.inference.stub_engine import (
    StubInferenceEngine,
    _apply_scene_cohesion_directional_shading,
    _overlay_masked_rgb_exact,
    _prepare_stub_lace_backdrop_rgb,
)
from server.png_codec import RgbaImage
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec


def _ref_overlay_masked_rgb_exact(base_rgb: bytes, overlay_rgb: bytes, mask_weights: bytes) -> bytes:
    out = bytearray(base_rgb)
    for px_idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        off = px_idx * 3
        if mw == 255:
            out[off] = overlay_rgb[off]
            out[off + 1] = overlay_rgb[off + 1]
            out[off + 2] = overlay_rgb[off + 2]
        else:
            inv = 255 - mw
            out[off] = (base_rgb[off] * inv + overlay_rgb[off] * mw + 127) // 255
            out[off + 1] = (base_rgb[off + 1] * inv + overlay_rgb[off + 1] * mw + 127) // 255
            out[off + 2] = (base_rgb[off + 2] * inv + overlay_rgb[off + 2] * mw + 127) // 255
    return bytes(out)


def _ref_intersect_mask_bytes(mask_a: bytes, mask_b: bytes | None) -> bytes:
    if mask_b is None:
        return mask_a
    n = len(mask_a)
    out = bytearray(n)
    for i in range(n):
        a = mask_a[i]
        b = mask_b[i]
        if a == 0 or b == 0:
            continue
        out[i] = a if b == 255 else (b if a == 255 else (a * b + 127) // 255)
    return bytes(out)


def _ref_composite_sharded_rgba(
    original: RgbaImage,
    shard_outputs: list[tuple[RgbaImage, bytes]],
    region_mask_weights: bytes | None = None,
) -> RgbaImage:
    n_px = original.width * original.height
    out = bytearray(original.pixels)
    for shard_img, raw_mask in shard_outputs:
        eff_mask = _ref_intersect_mask_bytes(raw_mask, region_mask_weights)
        sp = shard_img.pixels
        for i in range(n_px):
            w_val = eff_mask[i]
            if w_val == 0:
                continue
            o4 = i * 4
            if w_val == 255:
                sa = sp[o4 + 3]
                if sa == 0:
                    out[o4 : o4 + 4] = b"\x00\x00\x00\x00"
                else:
                    out[o4 : o4 + 4] = sp[o4 : o4 + 4]
            else:
                inv = 255 - w_val
                na = (out[o4 + 3] * inv + sp[o4 + 3] * w_val + 127) // 255
                if na == 0:
                    out[o4 : o4 + 4] = b"\x00\x00\x00\x00"
                else:
                    out[o4] = (out[o4] * inv + sp[o4] * w_val + 127) // 255
                    out[o4 + 1] = (out[o4 + 1] * inv + sp[o4 + 1] * w_val + 127) // 255
                    out[o4 + 2] = (out[o4 + 2] * inv + sp[o4 + 2] * w_val + 127) // 255
                    out[o4 + 3] = na
    return RgbaImage(width=original.width, height=original.height, pixels=bytes(out))


class TestInferenceBasePerfAndParity(unittest.TestCase):
    def test_preset_caching_immutability_and_mtime_invalidation(self) -> None:
        clear_presets_cache()
        p1 = load_inference_presets()
        p2 = load_inference_presets()
        self.assertIs(p1, p2)

        # Immutability: MappingProxyType prevents external cache corruption
        self.assertIsInstance(p1.preview.recommended_limits, MappingProxyType)
        with self.assertRaises(TypeError):
            p1.preview.recommended_limits["steps"] = {"min": 1, "max": 99}  # type: ignore[index]
        first_limit_key = next(iter(p1.preview.recommended_limits))
        with self.assertRaises(TypeError):
            p1.preview.recommended_limits[first_limit_key]["min"] = 999  # type: ignore[index]
        if p1.unsupported_combinations:
            with self.assertRaises(TypeError):
                p1.unsupported_combinations[0]["reason"] = "mutated"  # type: ignore[index]

        # Capabilities builder returns fresh JSON-serializable dicts
        caps1 = build_capabilities_from_presets(p1, enable_stream_preview=True)
        encoded = json.dumps(caps1)
        self.assertIn("assetink-mvp-sdxl-preview-finish-v1", encoded)
        caps1["modes"]["preview"]["recommended_limits"]["steps"]["min"] = 999
        caps2 = build_capabilities_from_presets(p1, enable_stream_preview=True)
        self.assertNotEqual(caps2["modes"]["preview"]["recommended_limits"]["steps"]["min"], 999)

        # File modification invalidates cache cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "presets.json"
            tmp_path.write_text(
                json.dumps({"preset_id": "v1", "modes": {"preview": {}, "finish": {}}}),
                encoding="utf-8",
            )
            loaded_v1 = load_inference_presets(tmp_path)
            self.assertEqual(loaded_v1.preset_id, "v1")
            self.assertIs(loaded_v1, load_inference_presets(tmp_path))

            # Ensure size and mtime change
            tmp_path.write_text(
                json.dumps({"preset_id": "v2-updated", "modes": {"preview": {}, "finish": {}}}),
                encoding="utf-8",
            )
            loaded_v2 = load_inference_presets(tmp_path)
            self.assertEqual(loaded_v2.preset_id, "v2-updated")
            self.assertIsNot(loaded_v1, loaded_v2)

    def test_stub_overlay_and_sharded_composite_zero_lsb_parity(self) -> None:
        w, h = 24, 20
        n = w * h
        base_rgb = bytes((i * 17 + 13) % 256 for i in range(n * 3))
        ov_rgb = bytes((i * 31 + 7) % 256 for i in range(n * 3))
        # Mix of 0, semi-transparent, and 255 weights
        mask = bytes(0 if i % 5 == 0 else (255 if i % 3 == 0 else (i * 29) % 254 + 1) for i in range(n))

        got_overlay = _overlay_masked_rgb_exact(base_rgb, ov_rgb, mask)
        ref_overlay = _ref_overlay_masked_rgb_exact(base_rgb, ov_rgb, mask)
        self.assertEqual(got_overlay, ref_overlay)

        # Sharded RGBA composite + mask intersection parity
        orig_px = bytearray(n * 4)
        for i in range(n):
            orig_px[i * 4 : i * 4 + 4] = bytes(
                ((i * 11) % 256, (i * 23) % 256, (i * 37) % 256, 0 if i % 7 == 0 else (i * 19) % 255 + 1)
            )
        orig_img = RgbaImage(width=w, height=h, pixels=bytes(orig_px))
        shard0_img = RgbaImage(
            width=w,
            height=h,
            pixels=bytes((i * 41) % 256 for i in range(n * 4)),
        )
        shard1_img = RgbaImage(
            width=w,
            height=h,
            pixels=bytes((i * 53) % 256 for i in range(n * 4)),
        )
        m0 = bytes(mask[i] if i < n // 2 else 0 for i in range(n))
        m1 = bytes(mask[i] if i >= n // 2 else 0 for i in range(n))
        region = bytes(255 if i % 4 != 0 else 128 for i in range(n))

        self.assertFalse(_masks_overlap(m0, m1))
        self.assertTrue(_masks_overlap(m0, mask))
        self.assertEqual(_intersect_mask_bytes(mask, region), _ref_intersect_mask_bytes(mask, region))

        got_comp = composite_sharded_rgba_outputs(
            orig_img,
            [(shard0_img, m0), (shard1_img, m1)],
            region_mask_weights=region,
        )
        ref_comp = _ref_composite_sharded_rgba(
            orig_img,
            [(shard0_img, m0), (shard1_img, m1)],
            region_mask_weights=region,
        )
        self.assertEqual(got_comp.pixels, ref_comp.pixels)

    def test_stub_lace_backdrop_and_directional_shading_parity(self) -> None:
        w, h = 28, 28
        n = w * h
        # Solid opaque image matching backdrop in a few pixels
        px = bytearray(n * 4)
        for i in range(n):
            if i % 11 == 0:
                px[i * 4 : i * 4 + 4] = bytes((255, 255, 255, 255))
            else:
                px[i * 4 : i * 4 + 4] = bytes((120, 80, 140, 255))
        orig = RgbaImage(width=w, height=h, pixels=bytes(px))
        stylized = bytes((i * 19 + 5) % 256 for i in range(n * 3))

        lace_mask = bytes(255 if (2 <= (i % w) < 26 and 2 <= (i // w) < 26) else 0 for i in range(n))
        preserve_mask = bytes(255 if i < n // 4 else 0 for i in range(n))
        dummy_mask_img = RgbaImage(width=w, height=h, pixels=b"\x00\x00\x00\xff" * n)
        mats = (
            MaterialSpec(
                id="m_lace",
                name="lace trim",
                prompt="white lace",
                color="#ffffff",
                palette_colors=("#ffffff",),
                opacity=1.0,
                mask_image=dummy_mask_img,
                mask_weights=lace_mask,
            ),
            MaterialSpec(
                id="m_solid",
                name="armor",
                prompt="steel armor",
                color="#888888",
                palette_colors=("#888888",),
                opacity=1.0,
                mask_image=dummy_mask_img,
                mask_weights=preserve_mask,
            ),
        )
        modes = {"m_lace": "lace_mesh", "m_solid": "preserve"}
        out_lace = _prepare_stub_lace_backdrop_rgb(orig, stylized, mats, modes, (255, 255, 255))
        self.assertEqual(len(out_lace), n * 3)
        # Inside lace (not blocked by preserve), backdrop pixels stay (255, 255, 255)
        for i in range(n):
            if lace_mask[i] > 0 and preserve_mask[i] == 0 and i % 11 == 0:
                self.assertEqual(out_lace[i * 3 : i * 3 + 3], b"\xff\xff\xff")

        # Directional shading across categories preserves pixels outside mask
        plan = build_scene_cohesion_plan(
            "warm sunlight from top left",
            [
                SceneObjectInput(object_id="g1", name="clear glass", prompt="clear glass"),
                SceneObjectInput(object_id="g2", name="frosted glass", prompt="frosted glass"),
                SceneObjectInput(object_id="w1", name="oak wood", prompt="wooden shield"),
                SceneObjectInput(object_id="m1", name="steel", prompt="polished metal"),
                SceneObjectInput(object_id="c1", name="cloth", prompt="cotton cloth"),
            ],
        )
        for obj in plan.objects.values():
            shaded = _apply_scene_cohesion_directional_shading(
                stylized,
                w,
                h,
                lace_mask,
                (2, 2, 26, 26),
                plan.lighting,
                obj,
                eff_strength=0.7,
            )
            # Zero bleed outside mask
            for i in range(n):
                if lace_mask[i] == 0:
                    self.assertEqual(shaded[i * 3 : i * 3 + 3], stylized[i * 3 : i * 3 + 3])

    def test_composite_rgba_over_rgb_fast_paths_and_stub_determinism(self) -> None:
        w, h = 16, 16
        n = w * h
        opaque = RgbaImage(width=w, height=h, pixels=bytes((10, 20, 30, 255)) * n)
        transparent = RgbaImage(width=w, height=h, pixels=bytes((10, 20, 30, 0)) * n)
        self.assertEqual(composite_rgba_over_rgb(opaque, (255, 255, 255)), bytes((10, 20, 30)) * n)
        self.assertEqual(composite_rgba_over_rgb(transparent, (255, 255, 255)), bytes((255, 255, 255)) * n)

        eng = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        eng.load()
        req = GenerateRequest(
            request_id="det-1",
            layer_id="layer-1",
            edit_revision=1,
            mode="preview",
            image=opaque,
            global_prompt="stylized sword",
            negative_prompt="",
            materials=(),
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=GenerationSettings(steps=4, strength=0.7, guidance_scale=1.5, seed=42),
        )
        out1 = eng.generate(req, cancel_event=threading.Event())
        out2 = eng.generate(req, cancel_event=threading.Event())
        self.assertEqual(out1.image.pixels, out2.image.pixels)

    def test_dual_gpu_scheduler_health_snapshot_non_blocking_under_lock_contention(self) -> None:
        eng0 = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu", stub_step_delay_ms=5))
        eng1 = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu", stub_step_delay_ms=5))
        sched = DualGpuInferenceScheduler(eng0, eng1, config=DualGpuSchedulerConfig())
        sched.start(load_sync=True)
        try:
            lock_acquired = threading.Event()
            release_lock = threading.Event()

            def _hold_scheduler_lock() -> None:
                with sched._lock:
                    lock_acquired.set()
                    release_lock.wait(timeout=1.0)

            blocker = threading.Thread(target=_hold_scheduler_lock, daemon=True)
            blocker.start()
            self.assertTrue(lock_acquired.wait(timeout=1.0))

            t0 = time.perf_counter()
            for _ in range(50):
                snap = sched.health_snapshot()
                self.assertTrue(snap["started"])
                self.assertEqual(snap["healthy_gpu_count"], 2)
                # Mutating returned snapshot must not corrupt published state
                snap["gpus"]["gpu0"]["queue_depth"] = 9999
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            release_lock.set()
            blocker.join(timeout=1.0)

            # 50 snapshots while _lock is held must finish in a few ms (definitely < 50ms)
            self.assertLess(elapsed_ms, 50.0)
            fresh = sched.health_snapshot()
            self.assertEqual(fresh["gpus"]["gpu0"]["queue_depth"], 0)
        finally:
            sched.shutdown()


if __name__ == "__main__":
    unittest.main()
