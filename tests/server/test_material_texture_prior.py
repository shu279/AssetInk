"""Comprehensive unit & integration tests for `server.inference.material_texture_prior` (Issues #75 & #77).

Covers:
1. Material classification & plain/solid/smooth/negation guards (English & Japanese).
2. Strict zero-mutation invariants:
   - 0 bytes changed outside material masks, outside lasso (`region_mask_weights`),
     and on `alpha == 0` transparent pixels (canonical `(0, 0, 0, 0)` preserved).
   - Bit-for-bit straight-alpha preservation (`1 <= alpha <= 254` and `255`).
   - 0 bytes changed on already-textured sketches (`luma_std >= 8.0`) and exact
     threshold boundary check (`luma_std < 8.0` vs `luma_std >= 8.0`).
   - 0 bytes changed on plain/solid/smooth `#FFD4D4` (`plain`, `solid`, `smooth`,
     `無地`, `シンプル`, `つるつる`, `matte plain`, and `#75` `DEFAULT_PLAIN_CLOTH_PROMPT`).
3. Material-specific quantitative quality & hue preservation:
   - Openwork lace on `#FFD4D4`, mid-pink, and ivory: strong high-frequency energy vs
     plain `#FFD4D4`, recessed low-chroma eyelet pores that `interior_alpha.py` carves
     cleanly to `transparent_ratio > 0.08` with `check_multi_background_fringe` passing.
   - Non-lace floral fabric on `#FFD4D4`: strong contrast separability vs plain `#FFD4D4`,
     mean-RGB preserved within `<= 4/255` L1 (and `<= 4/255` per channel).
   - Wood (`#8B5A2B`): high directional grain anisotropy & structure coherence (both
     horizontal & vertical orientations), 0 holes under `interior_alpha(auto)`, mean RGB
     drift `< 1/255`.
   - Metal (`#B0B8C1`): measurable specular highlight & beveled rim contrast, 100% opaque
     & 0 holes under `interior_alpha(auto)`, mean RGB drift `< 1/255`.
4. Pure-stdlib execution (`use_numpy=False`) + `<= 1 LSB` NumPy parity test when installed,
   plus input validation & degenerate-size edge cases.
5. Mocked-CUDA `DiffusersInferenceEngine` integration verifying:
   - Default `enable_texture_prior=True` vs opt-out `enable_texture_prior=False`,
   - Both main pass (`preserve` & `refine`) and `#76` crop-detail pass,
   - Zero outside-lasso mutation & end-to-end `#77` lace pore carving (`> 8%`) with 0
     opaque holes on wood/metal.
"""

from __future__ import annotations

import math
import threading
import types
import unittest
from typing import Any

from server.inference.base import InferenceEngineConfig, composite_rgba_over_rgb
from server.inference.detail_metrics import (
    compute_contrast_pair_separability,
    compute_directional_anisotropy,
    compute_high_freq_texture_energy,
    compute_highlight_contrast,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.interior_alpha import (
    apply_interior_material_translucency,
    check_multi_background_fringe,
)
from server.inference.material_texture_prior import (
    DEFAULT_FLAT_LUMA_STD_THRESHOLD,
    VALID_TEXTURE_PRIOR_KINDS,
    _NP,
    apply_material_texture_prior,
    apply_material_texture_prior_with_report,
    classify_material_texture_prior,
    compute_region_luma_std,
    texture_prior_backend,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rect_mask(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    weight: int = 255,
) -> bytes:
    buf = bytearray(width * height)
    row = bytes((weight,)) * (x1 - x0)
    for y in range(y0, y1):
        off = y * width + x0
        buf[off : off + len(row)] = row
    return bytes(buf)


def _make_flat_patch_rgba(
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgb: tuple[int, int, int],
    *,
    alpha: int = 255,
    semi_border: bool = False,
) -> tuple[RgbaImage, bytes]:
    px = bytearray(width * height * 4)
    mask = bytearray(width * height)
    r, g, b = rgb
    for y in range(y0, y1):
        for x in range(x0, x1):
            idx = y * width + x
            is_border = semi_border and (x == x0 or x == x1 - 1 or y == y0 or y == y1 - 1)
            a = 160 if is_border else alpha
            px[idx * 4 : idx * 4 + 4] = bytes((r, g, b, a))
            mask[idx] = 255
    return RgbaImage(width=width, height=height, pixels=bytes(px)), bytes(mask)


def _mean_rgb_in_mask(img: RgbaImage, mask: bytes) -> tuple[float, float, float]:
    px = img.pixels
    sr = sg = sb = 0
    cnt = 0
    for idx, mv in enumerate(mask):
        if mv == 0:
            continue
        o = idx * 4
        if px[o + 3] == 0:
            continue
        sr += px[o]
        sg += px[o + 1]
        sb += px[o + 2]
        cnt += 1
    if cnt == 0:
        return (0.0, 0.0, 0.0)
    return (sr / cnt, sg / cnt, sb / cnt)


def _count_diff_outside_mask(a: RgbaImage, b: RgbaImage, mask: bytes) -> int:
    pa, pb = a.pixels, b.pixels
    return sum(
        1
        for i, mv in enumerate(mask)
        if mv == 0 and pa[i * 4 : i * 4 + 4] != pb[i * 4 : i * 4 + 4]
    )


def _count_transparent_ratio(img: RgbaImage, mask: bytes) -> float:
    px = img.pixels
    total = 0
    trans = 0
    for i, mv in enumerate(mask):
        if mv == 0:
            continue
        total += 1
        if px[i * 4 + 3] == 0:
            trans += 1
    return (trans / float(total)) if total > 0 else 0.0


def _build_mock_cuda_stack_recording_inputs(
    *,
    crop_echo_input: bool = True,
    main_flatten_pink: bool = False,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Minimal zero-GPU mocked CUDA/Diffusers/PIL stack that records every input RGB image."""
    trace: dict[str, Any] = {"calls": []}

    class FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _other: "FakeEvent") -> float:
            return 8.0

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakeInferenceMode:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> bool:
            return False

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=RuntimeError,
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 4 * 1024**3,
        memory_reserved=lambda idx=0: 5 * 1024**3,
        max_memory_allocated=lambda idx=0: 6 * 1024**3,
        max_memory_reserved=lambda idx=0: 7 * 1024**3,
        empty_cache=lambda: None,
        Event=FakeEvent,
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        Generator=FakeGenerator,
        inference_mode=FakeInferenceMode,
    )

    class FakePil:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePil":
            return self

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePil(mode, size, data),
    )

    class FakeSched:
        def __init__(self) -> None:
            self.config = {"beta_schedule": "scaled_linear"}

        @classmethod
        def from_config(cls, _cfg: Any) -> "FakeSched":
            return cls()

    class FakePipe:
        def __init__(self) -> None:
            self.scheduler = FakeSched()
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FakePipe":
            return cls()

        def to(self, *args: Any, **kwargs: Any) -> "FakePipe":
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_lora_weights(self, *args: Any, **kwargs: Any) -> None:
            pass

        def enable_lora(self) -> None:
            pass

        def disable_lora(self) -> None:
            pass

        def set_adapters(self, *args: Any, **kwargs: Any) -> None:
            pass

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePil,
            strength: float = 0.65,
            num_inference_steps: int = 8,
            guidance_scale: float = 7.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
        ) -> Any:
            in_rgb = image.tobytes()
            w, h = image.size
            is_crop = ("crisp fine detail" in (prompt or "").lower()) or (w > 128 or h > 128)
            trace["calls"].append(
                {
                    "prompt": prompt,
                    "size": (w, h),
                    "is_crop": is_crop,
                    "input_rgb": in_rgb,
                }
            )
            if main_flatten_pink and not is_crop:
                # Simulate SDXL collapsing a coarse pass back to flat solid pink
                out_rgb = bytes((255, 212, 212)) * (w * h)
            elif crop_echo_input:
                out_rgb = in_rgb
            else:
                out_rgb = in_rgb
            return types.SimpleNamespace(images=[FakePil("RGB", (w, h), out_rgb)])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakePipe,
        EulerDiscreteScheduler=FakeSched,
        EulerAncestralDiscreteScheduler=FakeSched,
        DPMSolverMultistepScheduler=FakeSched,
        DDIMScheduler=FakeSched,
        LCMScheduler=FakeSched,
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, trace


# ---------------------------------------------------------------------------
# 1. Classification & Plain / Smooth / Negation Guard Tests
# ---------------------------------------------------------------------------


class TestMaterialTexturePriorClassification(unittest.TestCase):
    def test_openwork_lace_keywords_en_and_jp(self) -> None:
        lace_cases = [
            ("delicate pale pink openwork floral lace mesh", "Floral Lace"),
            ("美しいふんわりしたレース。花柄の刺繍。", "レース"),
            ("fine mesh netting", "Mesh"),
            ("繊細な網目模様", "網"),
            ("white cotton eyelet trim", "Eyelet"),
            ("vintage crocheted doily", "Doily"),
            ("sheer ballet tulle skirt", "Tulle"),
            ("ornate filigree veil", "Filigree"),
            ("", "花柄のレース"),
        ]
        for prompt, name in lace_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(classify_material_texture_prior(prompt, name), "lace")

    def test_floral_fabric_non_lace_keywords_en_and_jp(self) -> None:
        floral_cases = [
            ("pale pink floral silk fabric", "Floral"),
            ("小花の可愛い花柄生地", "花柄"),
            ("embroidered flower motif cloth", "Fabric"),
            ("botanical cotton print", "Botanical"),
            ("rich crimson brocade cloth", "Brocade"),
            ("woven damask curtain", "Damask"),
            ("delicate silk embroidery", "Cloth"),
            ("金糸の刺繍入り布", "布地"),
        ]
        for prompt, name in floral_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(classify_material_texture_prior(prompt, name), "floral")

    def test_wood_keywords_en_and_jp(self) -> None:
        wood_cases = [
            ("carved natural oak wood grain, directional horizontal timber fibers", "Wood"),
            ("warm cedar plank", "Cedar"),
            ("dark walnut timber panel", "Panel"),
            ("aged pine bark", "Bark"),
            ("木目の濃い茶色", ""),
            ("", "木の棚"),
            ("古びた木製の板", "木"),
        ]
        for prompt, name in wood_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(classify_material_texture_prior(prompt, name), "wood")

    def test_metal_keywords_en_and_jp(self) -> None:
        metal_cases = [
            ("brushed polished silver metal plate", "Metal"),
            ("forged steel armor plate", "Armor"),
            ("antique gold and brass trim", "Trim"),
            ("shiny chrome iron clasp", "Clasp"),
            ("metallic luster surface", ""),
            ("光沢のある金属プレート", "金属"),
        ]
        for prompt, name in metal_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(classify_material_texture_prior(prompt, name), "metal")

    def test_plain_solid_smooth_and_negations_strictly_return_none(self) -> None:
        plain_cases = [
            (
                "plain smooth matte pale pink cotton cloth, uniform solid unpatterned "
                "fabric, simple soft shading, no floral pattern, no lace embroidery",
                "Plain Cloth",
            ),
            ("plain pink fabric", "Plain"),
            ("solid #FFD4D4 fill", "Solid"),
            ("smooth pastel pink silk", "Smooth"),
            ("matte plain cotton", "Cotton"),
            ("無地のピンクの布、装飾なし", "布"),
            ("シンプルなピンクの生地", "シンプル"),
            ("つるつるしたピンクの表面", "つるつる"),
            ("cotton fabric, no floral pattern, no lace", "Cotton"),
            ("レースなし、花柄なしのピンクの布", "布"),
            ("translucent sky-blue tinted crystal glass pane", "Tinted Glass"),
            ("木綿の白い布", "木綿"),  # Japanese cotton compound must NOT match 木!
            ("丸いガラスの花瓶", "花瓶"),  # Vase must NOT match floral!
            ("", ""),
        ]
        for prompt, name in plain_cases:
            with self.subTest(prompt=prompt, name=name):
                self.assertEqual(classify_material_texture_prior(prompt, name), "none")


# ---------------------------------------------------------------------------
# 2. Strict Zero-Mutation & Flat-Region Guard Tests
# ---------------------------------------------------------------------------


class TestMaterialTexturePriorInvariants(unittest.TestCase):
    def test_zero_byte_mutation_outside_mask_and_on_transparent_pixels(self) -> None:
        w, h = 96, 64
        # Build 2 patches inside image: lace patch + untouched neighbor patch + transparent border
        px = bytearray(w * h * 4)
        m_lace = _make_rect_mask(w, h, 8, 8, 48, 56)
        m_other = _make_rect_mask(w, h, 52, 8, 88, 56)
        for y in range(8, 56):
            for x in range(8, 48):
                i = y * w + x
                a = 145 if x == 8 else 255
                px[i * 4 : i * 4 + 4] = bytes((255, 212, 212, a))
            for x in range(52, 88):
                i = y * w + x
                px[i * 4 : i * 4 + 4] = bytes((120, 175, 220, 255))
        orig = RgbaImage(width=w, height=h, pixels=bytes(px))
        orig_copy = bytes(orig.pixels)

        # Put a transparent hole INSIDE m_lace mask to verify alpha==0 stays (0,0,0,0)
        m_lace_ba = bytearray(m_lace)
        px_ba = bytearray(orig.pixels)
        for y in range(24, 32):
            for x in range(24, 32):
                i = y * w + x
                px_ba[i * 4 : i * 4 + 4] = b"\x00\x00\x00\x00"
                m_lace_ba[i] = 255
        orig = RgbaImage(width=w, height=h, pixels=bytes(px_ba))
        m_lace_bytes = bytes(m_lace_ba)

        out = apply_material_texture_prior(
            orig,
            [{"id": "lace", "name": "Lace", "prompt": "openwork floral lace", "mask_weights": m_lace_bytes}],
            use_numpy=False,
        )

        # Original image never mutated
        self.assertEqual(orig.pixels, bytes(px_ba))
        self.assertNotEqual(orig_copy, b"")
        # 0 bytes changed outside m_lace (including m_other and transparent border)
        self.assertEqual(_count_diff_outside_mask(orig, out, m_lace_bytes), 0)
        # Straight alpha channel byte-for-byte identical everywhere
        self.assertEqual(out.pixels[3::4], orig.pixels[3::4])
        # Every alpha==0 pixel (including transparent hole INSIDE m_lace) stays canonical (0,0,0,0)
        for o in range(0, len(orig.pixels), 4):
            if orig.pixels[o + 3] == 0:
                self.assertEqual(out.pixels[o : o + 4], b"\x00\x00\x00\x00")
        # Inside opaque lace pixels DID change
        changed_in = sum(
            1
            for i in range(w * h)
            if m_lace_bytes[i] > 0
            and orig.pixels[i * 4 + 3] > 0
            and orig.pixels[i * 4 : i * 4 + 4] != out.pixels[i * 4 : i * 4 + 4]
        )
        self.assertGreater(changed_in, 500)

    def test_zero_byte_mutation_outside_lasso_region_mask(self) -> None:
        w, h = 96, 96
        img, m_wood = _make_flat_patch_rgba(w, h, 8, 8, 88, 88, (139, 90, 43))
        lasso = _make_rect_mask(w, h, 0, 0, 48, h)

        out = apply_material_texture_prior(
            img,
            [{"id": "wood", "name": "Wood", "prompt": "carved oak wood grain", "mask_weights": m_wood}],
            region_mask_weights=lasso,
            use_numpy=False,
        )
        self.assertEqual(_count_diff_outside_mask(img, out, lasso), 0)
        self.assertEqual(out.pixels[3::4], img.pixels[3::4])
        changed_in_lasso = sum(
            1
            for i in range(w * h)
            if lasso[i] > 0 and m_wood[i] > 0 and img.pixels[i * 4 : i * 4 + 4] != out.pixels[i * 4 : i * 4 + 4]
        )
        self.assertGreater(changed_in_lasso, 1000)

    def test_zero_byte_mutation_on_already_textured_sketch_guard(self) -> None:
        w, h = 80, 80
        px = bytearray(w * h * 4)
        mask = _make_rect_mask(w, h, 8, 8, 72, 72)

        # 1) Hand-drawn textured sketch with luma_std >= 8.0 -> strictly 0 bytes changed
        for y in range(8, 72):
            for x in range(8, 72):
                i = y * w + x
                delta = 10 if ((x + y) % 2 == 0) else -10  # exact luma_std == 10.0 >= 8.0
                px[i * 4 : i * 4 + 4] = bytes((245 + delta, 200 + delta, 200 + delta, 255))
        textured_img = RgbaImage(width=w, height=h, pixels=bytes(px))
        std_val, cnt = compute_region_luma_std(textured_img, mask, use_numpy=False)
        self.assertGreaterEqual(std_val, DEFAULT_FLAT_LUMA_STD_THRESHOLD)
        self.assertEqual(cnt, 64 * 64)

        for kind_prompt in (
            "delicate pink openwork floral lace",
            "floral embroidered silk",
            "carved oak wood grain",
            "brushed silver metal",
        ):
            res = apply_material_texture_prior_with_report(
                textured_img,
                [{"id": "m1", "name": "", "prompt": kind_prompt, "mask_weights": mask}],
                use_numpy=False,
            )
            self.assertFalse(res.applied)
            self.assertEqual(res.entries[0].skip_reason, "already_textured")
            self.assertEqual(res.image.pixels, textured_img.pixels)

        # 2) Exact boundary test: luma_std == 8.0 -> skipped; luma_std == 7.0 -> applied!
        for delta_val, expect_applied in ((8, False), (7, True)):
            bpx = bytearray(w * h * 4)
            for y in range(8, 72):
                for x in range(8, 72):
                    i = y * w + x
                    d = delta_val if (x % 2 == 0) else -delta_val
                    bpx[i * 4 : i * 4 + 4] = bytes((140 + d, 90 + d, 50 + d, 255))
            b_img = RgbaImage(width=w, height=h, pixels=bytes(bpx))
            b_std, _ = compute_region_luma_std(b_img, mask, use_numpy=False)
            self.assertAlmostEqual(b_std, float(delta_val), places=5)
            res = apply_material_texture_prior_with_report(
                b_img,
                [{"id": "wood", "name": "Wood", "prompt": "oak wood grain", "mask_weights": mask}],
                use_numpy=False,
            )
            self.assertEqual(res.applied, expect_applied)
            if not expect_applied:
                self.assertEqual(res.image.pixels, b_img.pixels)

    def test_zero_byte_mutation_on_plain_ffd4d4_variants(self) -> None:
        img, mask = _make_flat_patch_rgba(96, 96, 8, 8, 88, 88, (255, 212, 212))
        for prompt, name in (
            ("plain smooth matte pale pink cotton cloth, uniform solid unpatterned fabric, no floral pattern, no lace embroidery", "Plain Cloth"),
            ("無地のピンクの布、装飾なし", "無地"),
            ("plain pink", "Plain"),
            ("smooth solid pink", "Solid"),
            ("シンプルでつるつるした布", "シンプル"),
            ("matte plain #FFD4D4", ""),
        ):
            with self.subTest(prompt=prompt, name=name):
                res = apply_material_texture_prior_with_report(
                    img,
                    [{"id": "plain", "name": name, "prompt": prompt, "mask_weights": mask}],
                    use_numpy=False,
                )
                self.assertFalse(res.applied)
                self.assertEqual(res.entries[0].kind, "none")
                self.assertEqual(res.image.pixels, img.pixels)

    def test_disable_flag_zero_strength_and_determinism(self) -> None:
        img, mask = _make_flat_patch_rgba(64, 64, 8, 8, 56, 56, (255, 212, 212))
        mats = [{"id": "lace", "name": "Lace", "prompt": "floral openwork lace", "mask_weights": mask}]

        out_off = apply_material_texture_prior(img, mats, enable_texture_prior=False, use_numpy=False)
        self.assertEqual(out_off.pixels, img.pixels)

        out_zero = apply_material_texture_prior(img, mats, strength=0.0, use_numpy=False)
        self.assertEqual(out_zero.pixels, img.pixels)

        out_a = apply_material_texture_prior(img, mats, use_numpy=False)
        out_b = apply_material_texture_prior(img, mats, use_numpy=False)
        self.assertEqual(out_a.pixels, out_b.pixels)
        self.assertNotEqual(out_a.pixels, img.pixels)


# ---------------------------------------------------------------------------
# 3. Quantitative Material Differentiation, Pore Carving & Mean-RGB Tests
# ---------------------------------------------------------------------------


class TestMaterialTexturePriorQualityMetrics(unittest.TestCase):
    def test_flat_ffd4d4_lace_vs_plain_contrast_and_interior_alpha_carving(self) -> None:
        w, h = 192, 192
        base_rgb = (255, 212, 212)
        img, mask = _make_flat_patch_rgba(w, h, 8, 8, 184, 184, base_rgb, semi_border=True)

        lace_mat = [
            {
                "id": "mat_lace",
                "name": "Floral Lace",
                "prompt": "delicate pale pink openwork floral lace mesh with fine embroidered holes",
                "opacity": 0.85,
                "mask_weights": mask,
            }
        ]
        plain_mat = [
            {
                "id": "mat_plain",
                "name": "Plain Cloth",
                "prompt": "plain smooth matte pale pink cotton cloth, no floral pattern, no lace embroidery",
                "opacity": 1.0,
                "mask_weights": mask,
            }
        ]

        res_lace = apply_material_texture_prior_with_report(img, lace_mat, use_numpy=False)
        res_plain = apply_material_texture_prior_with_report(img, plain_mat, use_numpy=False)

        self.assertTrue(res_lace.applied)
        self.assertEqual(res_lace.entries[0].kind, "lace")
        self.assertGreater(res_lace.entries[0].luma_std_after, 9.0)
        self.assertFalse(res_plain.applied)
        self.assertEqual(res_plain.image.pixels, img.pixels)

        # Strong measurable contrast differentiation vs plain #FFD4D4
        sep = compute_contrast_pair_separability(
            res_lace.image, res_plain.image, mask, use_numpy=False
        )
        self.assertGreater(sep["high_freq_energy_a"], 0.010)
        self.assertEqual(sep["high_freq_energy_b"], 0.0)
        self.assertGreater(sep["separability_score"], 0.018)

        # Mean interior RGB preserved within <= 4/255 L1
        mr, mg, mb = _mean_rgb_in_mask(res_lace.image, mask)
        mean_l1 = (abs(mr - base_rgb[0]) + abs(mg - base_rgb[1]) + abs(mb - base_rgb[2])) / 3.0
        self.assertLessEqual(mean_l1, 4.0)
        self.assertLessEqual(abs(mg - base_rgb[1]), 2.0)
        self.assertLessEqual(abs(mb - base_rgb[2]), 2.0)

        # End-to-end #77 verification: interior_alpha carves real openwork holes (> 8%) cleanly!
        carved = apply_interior_material_translucency(
            img,
            res_lace.image,
            lace_mat,
            backdrop_rgb=(255, 255, 255),
            mode_overrides="auto",
        )
        trans_ratio = _count_transparent_ratio(carved, mask)
        self.assertGreater(
            trans_ratio,
            0.08,
            f"Expected lace transparent_ratio > 0.08 after interior_alpha, got {trans_ratio:.4f}",
        )
        fringe = check_multi_background_fringe(
            carved,
            mask_weights=mask,
            backgrounds=((255, 255, 255), (0, 0, 0), (34, 197, 94)),
            backdrop_rgb=(255, 255, 255),
        )
        self.assertTrue(fringe["passed"], msg=str(fringe))
        self.assertEqual(fringe["non_canonical_transparent_pixels"], 0)
        self.assertEqual(fringe["max_transparent_bleed"], 0.0)

    def test_mid_pink_and_ivory_lace_carve_cleanly_with_tight_hue_preservation(self) -> None:
        for label, rgb in (("mid_pink", (224, 168, 176)), ("ivory", (245, 242, 238))):
            with self.subTest(label=label):
                img, mask = _make_flat_patch_rgba(128, 128, 12, 12, 116, 116, rgb)
                mat = [{"id": "lace", "name": "Lace", "prompt": "delicate openwork lace", "mask_weights": mask}]
                res = apply_material_texture_prior_with_report(img, mat, use_numpy=False)
                self.assertTrue(res.applied)
                mr, mg, mb = _mean_rgb_in_mask(res.image, mask)
                for got, exp in zip((mr, mg, mb), rgb):
                    self.assertLessEqual(abs(got - exp), 2.0)

                carved = apply_interior_material_translucency(
                    img, res.image, mat, backdrop_rgb=(255, 255, 255), mode_overrides="auto"
                )
                self.assertGreater(_count_transparent_ratio(carved, mask), 0.08)
                fringe = check_multi_background_fringe(carved, mask_weights=mask)
                self.assertTrue(fringe["passed"], msg=str(fringe))

    def test_flat_ffd4d4_non_lace_floral_vs_plain_differentiation_and_hue_preservation(self) -> None:
        base_rgb = (255, 212, 212)
        img, mask = _make_flat_patch_rgba(160, 160, 8, 8, 152, 152, base_rgb)
        floral_mat = [
            {
                "id": "mat_floral",
                "name": "花柄の布",
                "prompt": "delicate pale pink floral botanical brocade fabric",
                "mask_weights": mask,
            }
        ]
        res = apply_material_texture_prior_with_report(img, floral_mat, use_numpy=False)
        self.assertTrue(res.applied)
        self.assertEqual(res.entries[0].kind, "floral")
        self.assertGreater(res.entries[0].luma_std_after, 7.5)

        sep = compute_contrast_pair_separability(res.image, img, mask, use_numpy=False)
        self.assertGreater(sep["high_freq_energy_a"], 0.006)
        self.assertGreater(sep["mean_l1_rgb"], 0.015)

        # Every single RGB channel mean preserved within <= 4/255 even on R=255 #FFD4D4
        mr, mg, mb = _mean_rgb_in_mask(res.image, mask)
        self.assertLessEqual(abs(mr - base_rgb[0]), 4.0)
        self.assertLessEqual(abs(mg - base_rgb[1]), 1.0)
        self.assertLessEqual(abs(mb - base_rgb[2]), 1.0)
        self.assertEqual(res.image.pixels[3::4], img.pixels[3::4])

    def test_wood_directional_grain_energy_hue_preservation_and_zero_holes(self) -> None:
        base_rgb = (139, 90, 43)
        img, mask = _make_flat_patch_rgba(160, 160, 8, 8, 152, 152, base_rgb)
        mat_h = [
            {
                "id": "mat_wood",
                "name": "Carved Wood",
                "prompt": "carved natural oak wood grain, directional horizontal timber fibers",
                "opacity": 1.0,
                "mask_weights": mask,
            }
        ]
        res_h = apply_material_texture_prior_with_report(img, mat_h, use_numpy=False)
        self.assertTrue(res_h.applied)
        self.assertEqual(res_h.entries[0].kind, "wood")

        aniso_flat = compute_directional_anisotropy(img, mask, use_numpy=False)
        aniso_wood = compute_directional_anisotropy(res_h.image, mask, use_numpy=False)
        self.assertEqual(aniso_flat["directional_grain_score"], 0.0)
        self.assertGreater(aniso_wood["directional_grain_score"], 0.60)
        self.assertGreater(aniso_wood["anisotropy"], 0.50)
        self.assertEqual(aniso_wood["dominant_grain_orientation"], "horizontal")

        # Vertical explicit grain switches dominant orientation cleanly
        mat_v = [
            {
                "id": "mat_wood_v",
                "name": "木目",
                "prompt": "vertical carved walnut timber fibers",
                "mask_weights": mask,
            }
        ]
        res_v = apply_material_texture_prior_with_report(img, mat_v, use_numpy=False)
        aniso_v = compute_directional_anisotropy(res_v.image, mask, use_numpy=False)
        self.assertEqual(aniso_v["dominant_grain_orientation"], "vertical")

        # Warm wood base RGB preserved tightly (<= 1/255) & 0 holes under interior_alpha(auto)
        mr, mg, mb = _mean_rgb_in_mask(res_h.image, mask)
        for got, exp in zip((mr, mg, mb), base_rgb):
            self.assertLessEqual(abs(got - exp), 1.0)
        carved = apply_interior_material_translucency(img, res_h.image, mat_h, mode_overrides="auto")
        self.assertEqual(_count_transparent_ratio(carved, mask), 0.0)
        self.assertEqual(carved.pixels[3::4], img.pixels[3::4])

    def test_metal_specular_contrast_hue_preservation_and_full_opacity(self) -> None:
        base_rgb = (176, 184, 193)
        img, mask = _make_flat_patch_rgba(160, 160, 8, 8, 152, 152, base_rgb)
        mat = [
            {
                "id": "mat_metal",
                "name": "Brushed Metal",
                "prompt": "brushed polished silver metal plate with crisp beveled rim specular highlights",
                "opacity": 1.0,
                "mask_weights": mask,
            }
        ]
        res = apply_material_texture_prior_with_report(img, mat, use_numpy=False)
        self.assertTrue(res.applied)
        self.assertEqual(res.entries[0].kind, "metal")

        hl_flat = compute_highlight_contrast(img, mask, use_numpy=False)
        hl_metal = compute_highlight_contrast(res.image, mask, use_numpy=False)
        self.assertEqual(hl_flat["highlight_contrast_score"], 0.0)
        self.assertGreater(hl_metal["highlight_contrast_score"], 0.05)
        self.assertGreater(hl_metal["rim_specular_score"], 0.05)
        self.assertGreater(hl_metal["dynamic_range_p95_p05"], 0.10)

        mr, mg, mb = _mean_rgb_in_mask(res.image, mask)
        for got, exp in zip((mr, mg, mb), base_rgb):
            self.assertLessEqual(abs(got - exp), 1.0)
        self.assertEqual(res.image.pixels[3::4], img.pixels[3::4])

        carved = apply_interior_material_translucency(img, res.image, mat, mode_overrides="auto")
        self.assertEqual(_count_transparent_ratio(carved, mask), 0.0)


# ---------------------------------------------------------------------------
# 4. Stdlib / NumPy Parity & Input Validation Tests
# ---------------------------------------------------------------------------


class TestMaterialTexturePriorParityAndValidation(unittest.TestCase):
    def test_stdlib_runs_cleanly_and_matches_numpy_within_1_lsb_when_installed(self) -> None:
        w, h = 96, 96
        px = bytearray(w * h * 4)
        masks = {
            "lace": _make_rect_mask(w, h, 4, 4, 46, 46),
            "floral": _make_rect_mask(w, h, 50, 4, 92, 46),
            "wood": _make_rect_mask(w, h, 4, 50, 46, 92),
            "metal": _make_rect_mask(w, h, 50, 50, 92, 92),
        }
        colors = {
            "lace": (255, 212, 212),
            "floral": (248, 206, 210),
            "wood": (139, 90, 43),
            "metal": (176, 184, 193),
        }
        for k, mb in masks.items():
            r, g, b = colors[k]
            for i, mv in enumerate(mb):
                if mv:
                    px[i * 4 : i * 4 + 4] = bytes((r, g, b, 255))
        img = RgbaImage(width=w, height=h, pixels=bytes(px))
        mats = [
            {"id": "m_lace", "name": "Lace", "prompt": "openwork floral lace", "mask_weights": masks["lace"]},
            {"id": "m_floral", "name": "Floral", "prompt": "floral embroidered fabric", "mask_weights": masks["floral"]},
            {"id": "m_wood", "name": "Wood", "prompt": "oak wood grain", "mask_weights": masks["wood"]},
            {"id": "m_metal", "name": "Metal", "prompt": "brushed silver metal", "mask_weights": masks["metal"]},
        ]

        res_std = apply_material_texture_prior_with_report(img, mats, use_numpy=False)
        self.assertEqual(res_std.backend, "stdlib")
        self.assertTrue(res_std.applied)
        self.assertEqual(len(res_std.entries), 4)
        self.assertTrue(all(e.applied for e in res_std.entries))
        self.assertIn(texture_prior_backend(), ("stdlib", "numpy"))
        self.assertEqual(VALID_TEXTURE_PRIOR_KINDS, ("none", "lace", "floral", "wood", "metal"))

        if _NP is not None:
            res_np = apply_material_texture_prior_with_report(img, mats, use_numpy=True)
            self.assertEqual(res_np.backend, "numpy")
            max_diff = max(
                abs(a - b) for a, b in zip(res_std.image.pixels, res_np.image.pixels)
            )
            self.assertLessEqual(max_diff, 1, f"NumPy vs stdlib max LSB diff = {max_diff}")
            self.assertEqual(res_std.image.pixels[3::4], res_np.image.pixels[3::4])
        else:
            with self.assertRaises(RuntimeError):
                apply_material_texture_prior_with_report(img, mats, use_numpy=True)

    def test_validation_and_degenerate_inputs(self) -> None:
        img, mask = _make_flat_patch_rgba(32, 32, 4, 4, 28, 28, (139, 90, 43))
        mats = [{"id": "w", "name": "Wood", "prompt": "oak wood", "mask_weights": mask}]

        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, mats, flat_luma_std_threshold=-1.0)
        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, mats, flat_luma_std_threshold=float("nan"))
        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, mats, strength=-0.1)
        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, mats, scale_factor=0.0)
        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, mats, scale_factor=float("inf"))
        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, [{"id": "bad", "prompt": "wood", "mask_weights": b"\xff"}])
        with self.assertRaises(ValueError):
            apply_material_texture_prior(img, mats, region_mask_weights=b"\xff\x00")

        # Empty mask and tiny 2px mask skip cleanly without error
        empty_mask = b"\x00" * (32 * 32)
        res_empty = apply_material_texture_prior_with_report(
            img,
            [{"id": "e", "name": "Wood", "prompt": "oak wood", "mask_weights": empty_mask}],
            use_numpy=False,
        )
        self.assertFalse(res_empty.applied)
        self.assertEqual(res_empty.entries[0].skip_reason, "empty_mask")
        self.assertEqual(res_empty.image.pixels, img.pixels)

        tiny_mask = bytearray(32 * 32)
        tiny_mask[5 * 32 + 5] = 255
        tiny_mask[5 * 32 + 6] = 255
        res_tiny = apply_material_texture_prior_with_report(
            img,
            [{"id": "t", "name": "Wood", "prompt": "oak wood", "mask_weights": bytes(tiny_mask)}],
            use_numpy=False,
        )
        self.assertFalse(res_tiny.applied)
        self.assertEqual(res_tiny.entries[0].skip_reason, "too_small")
        self.assertEqual(res_tiny.image.pixels, img.pixels)


# ---------------------------------------------------------------------------
# 5. DiffusersInferenceEngine Integration Tests (Main Pass + #76 Crop-Detail)
# ---------------------------------------------------------------------------


class TestDiffusersEngineTexturePriorIntegration(unittest.TestCase):
    def _build_four_material_request(
        self,
        *,
        size: int = 128,
        crop_detail_mode: str = "off",
        interior_alpha_mode: str = "auto",
        region_mask_weights: bytes | None = None,
        plain_pink: bool = False,
    ) -> tuple[GenerateRequest, dict[str, bytes]]:
        w = h = size
        px = bytearray(w * h * 4)
        m_wood = _make_rect_mask(w, h, 8, 8, 60, 60)
        m_metal = _make_rect_mask(w, h, 68, 8, 120, 60)
        m_lace = _make_rect_mask(w, h, 8, 68, 60, 120)
        m_plain = _make_rect_mask(w, h, 68, 68, 120, 120)

        for i in range(w * h):
            o = i * 4
            if m_wood[i]:
                px[o : o + 4] = bytes((139, 90, 43, 255))
            elif m_metal[i]:
                px[o : o + 4] = bytes((176, 184, 193, 255))
            elif m_lace[i]:
                px[o : o + 4] = bytes((255, 212, 212, 255))
            elif m_plain[i]:
                px[o : o + 4] = bytes((255, 212, 212, 255))

        img = RgbaImage(width=w, height=h, pixels=bytes(px))
        mats = (
            MaterialSpec(
                id="mat_wood",
                name="Carved Wood",
                prompt="carved oak wood grain",
                color="#8B5A2B",
                palette_colors=("#8B5A2B",),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(w, h, m_wood),
                mask_weights=m_wood,
            ),
            MaterialSpec(
                id="mat_metal",
                name="Brushed Metal",
                prompt="brushed polished silver metal plate",
                color="#B0B8C1",
                palette_colors=("#B0B8C1",),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(w, h, m_metal),
                mask_weights=m_metal,
            ),
            MaterialSpec(
                id="mat_lace",
                name="Plain Cloth" if plain_pink else "Floral Lace",
                prompt=(
                    "plain smooth matte pale pink cotton cloth, no floral pattern, no lace embroidery"
                    if plain_pink
                    else "delicate pale pink openwork floral lace mesh"
                ),
                color="#FFD4D4",
                palette_colors=("#FFD4D4",),
                opacity=1.0 if plain_pink else 0.85,
                mask_image=mask_weights_to_rgba_image(w, h, m_lace),
                mask_weights=m_lace,
            ),
            MaterialSpec(
                id="mat_plain",
                name="無地の布",
                prompt="無地のピンクの布、装飾なし",
                color="#FFD4D4",
                palette_colors=("#FFD4D4",),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(w, h, m_plain),
                mask_weights=m_plain,
            ),
        )
        req = GenerateRequest(
            request_id="tp-diffusers-test",
            layer_id="layer_01",
            edit_revision=1,
            mode="finish",
            image=img,
            global_prompt="detailed stylized game material swatch",
            negative_prompt="",
            materials=mats,
            region_mask_image=(
                mask_weights_to_rgba_image(w, h, region_mask_weights)
                if region_mask_weights is not None
                else None
            ),
            region_mask_weights=region_mask_weights,
            reference_image=None,
            settings=GenerationSettings(
                steps=8,
                strength=0.65,
                guidance_scale=7.5,
                seed=42,
                crop_detail_mode=crop_detail_mode,
                interior_alpha_mode=interior_alpha_mode,
            ),
        )
        return req, {"mat_wood": m_wood, "mat_metal": m_metal, "mat_lace": m_lace, "mat_plain": m_plain}

    def test_diffusers_engine_default_enabled_vs_disabled_and_plain_honesty(self) -> None:
        req, masks = self._build_four_material_request(interior_alpha_mode="auto")

        # 1) Default enable_texture_prior=True
        ft, fd, fp, trace_on = _build_mock_cuda_stack_recording_inputs()
        eng_on = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="preserve",
                regional_strategy="pixel",
                use_prompt_cache=False,
                use_preview_tiny_vae=False,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
        )
        self.assertTrue(eng_on.enable_texture_prior)
        eng_on.load()
        out_on = eng_on.generate(req, cancel_event=threading.Event())

        self.assertTrue(out_on.applied_settings["texture_prior_enabled"])
        self.assertTrue(out_on.applied_settings["texture_prior_applied"])
        self.assertEqual(
            out_on.applied_settings["texture_prior_materials"],
            {"mat_wood": "wood", "mat_metal": "metal", "mat_lace": "lace"},
        )
        # Plain #FFD4D4 quadrant stayed completely flat (0 bytes changed vs raw input RGB!)
        raw_rgb = composite_rgba_over_rgb(req.image, (255, 255, 255))
        pipe_in_rgb = trace_on["calls"][0]["input_rgb"]
        plain_diffs = sum(
            1
            for i, mv in enumerate(masks["mat_plain"])
            if mv > 0 and pipe_in_rgb[i * 3 : i * 3 + 3] != raw_rgb[i * 3 : i * 3 + 3]
        )
        self.assertEqual(plain_diffs, 0)

        # End-to-end #77 lace pore carving (> 8%) while opaque wood, metal & plain keep 0 holes!
        self.assertGreater(_count_transparent_ratio(out_on.image, masks["mat_lace"]), 0.08)
        self.assertEqual(_count_transparent_ratio(out_on.image, masks["mat_wood"]), 0.0)
        self.assertEqual(_count_transparent_ratio(out_on.image, masks["mat_metal"]), 0.0)
        self.assertEqual(_count_transparent_ratio(out_on.image, masks["mat_plain"]), 0.0)

        # 2) Opt-out enable_texture_prior=False -> raw flat RGB passed unchanged
        ft2, fd2, fp2, trace_off = _build_mock_cuda_stack_recording_inputs()
        eng_off = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="preserve",
                regional_strategy="pixel",
                use_prompt_cache=False,
                use_preview_tiny_vae=False,
            ),
            torch_module=ft2,
            diffusers_module=fd2,
            pil_image_module=fp2,
            enable_texture_prior=False,
        )
        self.assertFalse(eng_off.enable_texture_prior)
        eng_off.load()
        out_off = eng_off.generate(req, cancel_event=threading.Event())
        self.assertFalse(out_off.applied_settings["texture_prior_enabled"])
        self.assertFalse(out_off.applied_settings["texture_prior_applied"])
        self.assertEqual(out_off.applied_settings["texture_prior_materials"], {})
        self.assertEqual(trace_off["calls"][0]["input_rgb"], raw_rgb)
        self.assertEqual(_count_transparent_ratio(out_off.image, masks["mat_lace"]), 0.0)

    def test_diffusers_crop_detail_pass_injects_prior_when_coarse_output_is_flat(self) -> None:
        # Simulate coarse SDXL output collapsing flat back to #FFD4D4 so crop-detail receives flat lace
        req, masks = self._build_four_material_request(
            crop_detail_mode="force",
            interior_alpha_mode="auto",
        )
        ft, fd, fp, trace = _build_mock_cuda_stack_recording_inputs(
            crop_echo_input=True,
            main_flatten_pink=True,
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="preserve",
                regional_strategy="pixel",
                use_prompt_cache=False,
                use_preview_tiny_vae=False,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
        )
        eng.load()
        out = eng.generate(req, cancel_event=threading.Event())

        self.assertTrue(out.applied_settings["crop_detail_applied"])
        self.assertTrue(out.applied_settings["texture_prior_applied"])
        crop_calls = [c for c in trace["calls"] if c["is_crop"]]
        self.assertGreaterEqual(len(crop_calls), 3)

        # Lace crop pass received textured openwork lace prior & carved > 8% transparent pores!
        self.assertGreater(_count_transparent_ratio(out.image, masks["mat_lace"]), 0.08)
        self.assertEqual(_count_transparent_ratio(out.image, masks["mat_wood"]), 0.0)
        self.assertEqual(_count_transparent_ratio(out.image, masks["mat_metal"]), 0.0)
        self.assertEqual(_count_transparent_ratio(out.image, masks["mat_plain"]), 0.0)

        # Plain #FFD4D4 crop call remained strictly flat (zero pattern injected!)
        plain_crop_calls = [
            c for c in crop_calls if ("plain" in c["prompt"].lower() or "unpatterned" in c["prompt"].lower())
        ]
        self.assertEqual(len(plain_crop_calls), 1)
        cw, ch = plain_crop_calls[0]["size"]
        c_rgb = plain_crop_calls[0]["input_rgb"]
        # Center of plain crop is exact flat #FFD4D4 (zero variation)
        cy, cx = ch // 2, cw // 2
        center_px = c_rgb[(cy * cw + cx) * 3 : (cy * cw + cx) * 3 + 3]
        self.assertEqual(center_px, bytes((255, 212, 212)))
        # And final output interior of mat_plain (away from 2px crop-resampling edge) stays strictly flat #FFD4D4
        plain_interior_mask = _make_rect_mask(128, 128, 72, 72, 116, 116)
        plain_std, _ = compute_region_luma_std(out.image, plain_interior_mask, use_numpy=False)
        self.assertEqual(plain_std, 0.0)

    def test_diffusers_lasso_and_refine_mode_preserve_zero_outside_mutation(self) -> None:
        lasso = _make_rect_mask(128, 128, 0, 0, 64, 128)
        for sil_mode in ("preserve", "refine"):
            with self.subTest(silhouette_mode=sil_mode):
                req, masks = self._build_four_material_request(
                    interior_alpha_mode="auto",
                    region_mask_weights=lasso,
                )
                ft, fd, fp, _ = _build_mock_cuda_stack_recording_inputs()
                eng = DiffusersInferenceEngine(
                    InferenceEngineConfig(
                        backend="diffusers",
                        device="cuda",
                        silhouette_mode=sil_mode,
                        regional_strategy="pixel",
                        use_prompt_cache=False,
                        use_preview_tiny_vae=False,
                    ),
                    torch_module=ft,
                    diffusers_module=fd,
                    pil_image_module=fp,
                )
                eng.load()
                out = eng.generate(req, cancel_event=threading.Event())
                # Strictly 0 bytes changed outside lasso!
                self.assertEqual(_count_diff_outside_mask(req.image, out.image, lasso), 0)
                # Lace inside lasso carved cleanly; wood inside lasso kept 0 holes
                self.assertGreater(_count_transparent_ratio(out.image, masks["mat_lace"]), 0.08)
                self.assertEqual(_count_transparent_ratio(out.image, masks["mat_wood"]), 0.0)


if __name__ == "__main__":
    unittest.main()
