"""Parity, edge-case, and CPU performance tests for Issues #16 / #75 / #149.

Covers:
- `server/inference/latent_multidiffusion.py`: SWAR / uniform-row `downsample_mask_to_latent`,
  `build_normalized_latent_masks`, hoisted step-loop invariants in `run_latent_multidiffusion_img2img`.
- `server/inference/preview_accel.py`: `_resize_rgb_bilinear_stdlib` (2x fast path, `wy1==0`
  row-hit fast path, precomputed `x_table`), `PromptEmbedCache`, `PreviewResolutionAdapter`.
- `server/inference/detail_metrics.py`: single-pass `_active_bbox_stdlib`, `need_rgb=False`
  luma extraction, localized 3x3 stencil, shared bundle in `evaluate_material_detail_report`,
  and identical-image fast path in `compute_untouched_region_stability`.
- Zero `experiments.*` imports in `server/inference/` (Studio archive boot safety).

Run tests:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/server/test_preview_accel_perf.py -v

Run 512x512 & 1024x1024 reference-vs-optimized benchmark:
    PYTHONDONTWRITEBYTECODE=1 python3 -B tests/server/test_preview_accel_perf.py --benchmark
"""

from __future__ import annotations

import ast
from pathlib import Path
import random
import sys
import time
import types
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from server.inference import detail_metrics as dm
from server.inference import latent_multidiffusion as lmd
from server.inference import preview_accel as pa
from server.png_codec import RgbaImage

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Naïve reference implementations (pre-optimization)
# ---------------------------------------------------------------------------


def _ref_downsample_mask_to_latent(
    mask_weights: bytes,
    width: int,
    height: int,
    *,
    vae_scale_factor: int = 8,
) -> tuple[list[float], int, int]:
    padded, pad_w, pad_h = lmd.pad_mask_to_multiple(mask_weights, width, height, vae_scale_factor)
    lat_w = pad_w // vae_scale_factor
    lat_h = pad_h // vae_scale_factor
    denom = float(vae_scale_factor * vae_scale_factor * 255)
    mv = memoryview(padded)
    out = [0.0] * (lat_w * lat_h)
    for ly in range(lat_h):
        py0 = ly * vae_scale_factor
        row_offsets = [(py0 + dy) * pad_w for dy in range(vae_scale_factor)]
        dst_row = ly * lat_w
        for lx in range(lat_w):
            px0 = lx * vae_scale_factor
            px1 = px0 + vae_scale_factor
            acc = 0
            for roff in row_offsets:
                acc += sum(mv[roff + px0 : roff + px1])
            out[dst_row + lx] = acc / denom
    return out, lat_w, lat_h


def _ref_resize_rgb_bilinear_stdlib(
    rgb: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> bytes:
    if src_w == dst_w and src_h == dst_h:
        return rgb
    scale_x = src_w / float(dst_w)
    scale_y = src_h / float(dst_h)
    max_x = src_w - 1
    max_y = src_h - 1
    x_table: list[tuple[int, int, int, int]] = []
    for x in range(dst_w):
        sx = (x + 0.5) * scale_x - 0.5
        if sx <= 0.0:
            x_table.append((0, 0, 256, 0))
        elif sx >= max_x:
            off = max_x * 3
            x_table.append((off, off, 256, 0))
        else:
            x0 = int(sx)
            x1 = x0 + 1
            wx1 = int(round((sx - x0) * 256.0))
            wx0 = 256 - wx1
            x_table.append((x0 * 3, x1 * 3, wx0, wx1))
    src_stride = src_w * 3
    dst_stride = dst_w * 3
    out = bytearray(dst_w * dst_h * 3)
    for y in range(dst_h):
        sy = (y + 0.5) * scale_y - 0.5
        if sy <= 0.0:
            y0 = y1 = 0
            wy0, wy1 = 256, 0
        elif sy >= max_y:
            y0 = y1 = max_y
            wy0, wy1 = 256, 0
        else:
            y0 = int(sy)
            y1 = y0 + 1
            wy1 = int(round((sy - y0) * 256.0))
            wy0 = 256 - wy1
        row0 = y0 * src_stride
        row1 = y1 * src_stride
        dst_row = y * dst_stride
        for x, (x0_3, x1_3, wx0, wx1) in enumerate(x_table):
            p00 = row0 + x0_3
            p01 = row0 + x1_3
            p10 = row1 + x0_3
            p11 = row1 + x1_3
            d = dst_row + x * 3
            w00 = wx0 * wy0
            w01 = wx1 * wy0
            w10 = wx0 * wy1
            w11 = wx1 * wy1
            out[d] = (rgb[p00] * w00 + rgb[p01] * w01 + rgb[p10] * w10 + rgb[p11] * w11 + 32768) >> 16
            out[d + 1] = (rgb[p00 + 1] * w00 + rgb[p01 + 1] * w01 + rgb[p10 + 1] * w10 + rgb[p11 + 1] * w11 + 32768) >> 16
            out[d + 2] = (rgb[p00 + 2] * w00 + rgb[p01 + 2] * w01 + rgb[p10 + 2] * w10 + rgb[p11 + 2] * w11 + 32768) >> 16
    return bytes(out)


def _make_synthetic_scene(size: int, seed: int = 123) -> tuple[RgbaImage, bytes, bytes, bytes]:
    rng = random.Random(seed)
    n = size * size
    px = bytearray(n * 4)
    m_wood = bytearray(n)
    m_metal = bytearray(n)
    m_bg = bytearray(n)
    margin = max(2, size // 16)
    half = size // 2
    three_q = (3 * size) // 4
    for y in range(size):
        row = y * size
        for x in range(size):
            i = row + x
            o = i * 4
            px[o] = (x * 3 + y + rng.randint(0, 15)) & 255
            px[o + 1] = (x + y * 5 + rng.randint(0, 15)) & 255
            px[o + 2] = (x * 7 ^ y) & 255
            if margin <= x < size - margin and margin <= y < size - margin:
                px[o + 3] = 255
            elif (margin - 1) <= x <= size - margin and (margin - 1) <= y <= size - margin:
                px[o + 3] = 128
            else:
                px[o + 3] = 0
            if x < half:
                m_wood[i] = 255
            elif x < three_q:
                m_metal[i] = 255
            else:
                m_bg[i] = 255
    return (
        RgbaImage(width=size, height=size, pixels=bytes(px)),
        bytes(m_wood),
        bytes(m_metal),
        bytes(m_bg),
    )


# ---------------------------------------------------------------------------
# Unit + Parity + Perf Tests
# ---------------------------------------------------------------------------


class TestStudioSafetyImports(unittest.TestCase):
    def test_no_experiments_imports_in_owned_inference_modules(self) -> None:
        owned = [
            REPO_ROOT / "server" / "inference" / "latent_multidiffusion.py",
            REPO_ROOT / "server" / "inference" / "preview_accel.py",
            REPO_ROOT / "server" / "inference" / "detail_metrics.py",
        ]
        for path in owned:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == "experiments" or alias.name.startswith("experiments."),
                            f"{path.name} imports {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module == "experiments" or node.module.startswith("experiments."),
                        f"{path.name} imports from {node.module}",
                    )


class TestLatentMultiDiffusionParity(unittest.TestCase):
    def test_downsample_mask_to_latent_exact_parity_and_edge_cases(self) -> None:
        rng = random.Random(42)
        cases = [
            (64, 64, 8, bytes(64 * 64)),
            (64, 64, 8, bytes([255]) * (64 * 64)),
            (13, 11, 8, bytes(rng.randint(0, 255) for _ in range(13 * 11))),
            (65, 63, 8, bytes(rng.randint(0, 255) for _ in range(65 * 63))),
            (48, 32, 4, bytes(rng.randint(0, 255) for _ in range(48 * 32))),
            (128, 128, 8, bytes((i * 17) & 255 for i in range(128 * 128))),
        ]
        for w, h, scale, mask in cases:
            ref, r_w, r_h = _ref_downsample_mask_to_latent(mask, w, h, vae_scale_factor=scale)
            opt, o_w, o_h = lmd.downsample_mask_to_latent(mask, w, h, vae_scale_factor=scale)
            self.assertEqual((o_w, o_h), (r_w, r_h))
            self.assertEqual(len(opt), len(ref))
            for a, b in zip(opt, ref):
                self.assertAlmostEqual(a, b, delta=1e-12)

    def test_build_normalized_latent_masks_sum_to_one(self) -> None:
        w, h = 64, 64
        m1 = bytes([255 if (i % w) < 24 else 0 for i in range(w * h)])
        m2 = bytes([255 if 24 <= (i % w) < 48 else 0 for i in range(w * h)])
        m3 = bytes(w * h)
        regions = [
            lmd.LatentRegionSpec("wood", "wood", m1),
            lmd.LatentRegionSpec("metal", "metal", m2),
            lmd.LatentRegionSpec("bg", "bg", m3, is_fallback=True),
        ]
        grid = lmd.build_normalized_latent_masks(regions, w, h, latent_feather_px=1)
        self.assertEqual(grid.latent_width, 8)
        self.assertEqual(grid.latent_height, 8)
        for cell in range(64):
            total = sum(grid.weights[k][cell] for k in range(3))
            self.assertAlmostEqual(total, 1.0, delta=1e-9)

    def test_run_latent_multidiffusion_img2img_hoists_step_invariants(self) -> None:
        class _FakeTensor:
            def __init__(self, val: float = 0.0) -> None:
                self.val = val
                self.shape = (1, 4, 8, 8)
                self.dtype = "bf16"

            def to(self, *args: object, **kwargs: object) -> "_FakeTensor":
                return self

            def detach(self) -> "_FakeTensor":
                return self

            def float(self) -> "_FakeTensor":
                return self

            def chunk(self, n: int) -> tuple["_FakeTensor", "_FakeTensor"]:
                return (_FakeTensor(self.val), _FakeTensor(self.val + 0.1))

            def __mul__(self, other: object) -> "_FakeTensor":
                return _FakeTensor(self.val)

            def __rmul__(self, other: object) -> "_FakeTensor":
                return _FakeTensor(self.val)

            def __add__(self, other: object) -> "_FakeTensor":
                return _FakeTensor(self.val)

            def __sub__(self, other: object) -> "_FakeTensor":
                return _FakeTensor(self.val)

            def __truediv__(self, other: object) -> "_FakeTensor":
                return _FakeTensor(self.val)

            def to_rgb_bytes(self) -> bytes:
                return b"\x80" * (64 * 64 * 3)

        class _FakeScheduler:
            order = 1
            timesteps = [900, 600, 300]

            def set_timesteps(self, steps: int, device: str = "cpu") -> None:
                self.timesteps = [900, 600, 300]

            def set_begin_index(self, idx: int) -> None:
                pass

            def add_noise(self, init: _FakeTensor, noise: _FakeTensor, t: object) -> _FakeTensor:
                return init

            def scale_model_input(self, x: _FakeTensor, t: object) -> _FakeTensor:
                return x

            def step(
                self,
                noise_pred: _FakeTensor,
                t: object,
                latents: _FakeTensor,
                return_dict: bool = False,
                generator: object = None,
            ) -> tuple[_FakeTensor]:
                return (latents,)

        seen_added_cond_ids: list[int] = []

        class _FakeUnet:
            dtype = "bf16"

            def __call__(
                self,
                x: _FakeTensor,
                t: object,
                encoder_hidden_states: object = None,
                added_cond_kwargs: dict[str, object] | None = None,
                return_dict: bool = False,
            ) -> tuple[_FakeTensor]:
                assert added_cond_kwargs is not None
                seen_added_cond_ids.append(id(added_cond_kwargs))
                return (_FakeTensor(0.1),)

        class _FakeVae:
            dtype = "bf16"
            config = types.SimpleNamespace(scaling_factor=0.13025)

            def encode(self, x: _FakeTensor) -> types.SimpleNamespace:
                return types.SimpleNamespace(latents=_FakeTensor(0.0))

            def decode(self, x: _FakeTensor, return_dict: bool = False) -> tuple[_FakeTensor]:
                return (_FakeTensor(0.0),)

        class _FakePipe:
            vae = _FakeVae()
            unet = _FakeUnet()
            scheduler = _FakeScheduler()
            vae_scale_factor = 8
            config = types.SimpleNamespace(requires_aesthetics_score=False)

            def encode_prompt(self, **kwargs: object) -> tuple[_FakeTensor, ...]:
                return (_FakeTensor(), _FakeTensor(), _FakeTensor(), _FakeTensor())

        class _FakeCtx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *args: object) -> None:
                return None

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float32="fp32",
            inference_mode=lambda: _FakeCtx(),
            Generator=lambda device="cpu": types.SimpleNamespace(manual_seed=lambda s: None),
            tensor=lambda data, device="cpu", dtype=None: _FakeTensor(),
            cat=lambda xs, dim=0: xs[0],
            randn=lambda shape, generator=None, device="cpu", dtype=None: _FakeTensor(),
        )

        w, h = 64, 64
        m1 = bytes([255] * (w * h))
        m2 = bytes([0] * (w * h))
        res = lmd.run_latent_multidiffusion_img2img(
            _FakePipe(),
            rgb_bytes=b"\x7f" * (w * h * 3),
            width=w,
            height=h,
            regions=[
                lmd.LatentRegionSpec("wood", "wood", m1),
                lmd.LatentRegionSpec("metal", "metal", m2),
            ],
            global_prompt="asset",
            strength=1.0,
            num_inference_steps=3,
            guidance_scale=7.5,
            device="cpu",
            torch_module=fake_torch,
        )
        self.assertEqual(res.steps_executed, 3)
        self.assertEqual(res.unet_forward_count, 6)
        # Hoisted added_cond_kwargs means only 2 dict instances (one per region) across all 3 steps
        self.assertEqual(len(set(seen_added_cond_ids)), 2)


class TestPreviewAccelParity(unittest.TestCase):
    def test_stdlib_bilinear_zero_lsb_parity_all_paths(self) -> None:
        rng = random.Random(99)
        cases = [
            (64, 64, 64, 64),     # identity
            (128, 128, 64, 64),   # exact 2x downscale fast path
            (128, 96, 64, 48),    # exact 2x rectangular
            (128, 128, 96, 96),   # non-2x downscale
            (65, 49, 40, 32),     # odd dimensions
            (40, 32, 65, 49),     # upscale
        ]
        for sw, sh, dw, dh in cases:
            rgb = bytes(rng.randint(0, 255) for _ in range(sw * sh * 3))
            ref = _ref_resize_rgb_bilinear_stdlib(rgb, sw, sh, dw, dh)
            opt = pa._resize_rgb_bilinear_stdlib(rgb, sw, sh, dw, dh)
            self.assertEqual(
                opt,
                ref,
                f"0-LSB mismatch for {sw}x{sh} -> {dw}x{dh}",
            )

    def test_prompt_embed_cache_lru_and_resolution_adapter(self) -> None:
        cache = pa.PromptEmbedCache(maxsize=2)
        calls = 0

        class _Pipe:
            def encode_prompt(self, **kwargs: object) -> tuple[str, ...]:
                nonlocal calls
                calls += 1
                p = str(kwargs["prompt"])
                return (f"pe:{p}", f"npe:{p}", f"ppe:{p}", f"nppe:{p}")

        pipe = _Pipe()
        e1 = cache.get_or_encode(pipe, prompt="wood", guidance_scale=7.5)
        e2 = cache.get_or_encode(pipe, prompt="wood", guidance_scale=7.5)
        self.assertEqual(e1, e2)
        self.assertEqual(calls, 1)
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertEqual(cache.stats()["misses"], 1)

        adapter = pa.PreviewResolutionAdapter(max_side=512, force_stdlib_fallback=True)
        self.assertEqual(adapter.compute_target_size(1024, 1024), (512, 512))
        self.assertEqual(adapter.compute_target_size(512, 512), (512, 512))


class TestDetailMetricsParity(unittest.TestCase):
    def test_bundle_matches_individual_metrics_and_edge_cases(self) -> None:
        img, m_wood, m_metal, m_bg = _make_synthetic_scene(96, seed=7)
        # Include empty, 1px, 2px thin mask, and semi-transparent-only mask
        m_empty = bytes(96 * 96)
        m_1px = bytearray(96 * 96)
        m_1px[48 * 96 + 48] = 255
        m_2px = bytearray(96 * 96)
        m_2px[48 * 96 + 48] = 255
        m_2px[48 * 96 + 49] = 255

        masks = {
            "mat_wood": m_wood,
            "mat_metal": m_metal,
            "empty": m_empty,
            "one_px": bytes(m_1px),
            "two_px": bytes(m_2px),
        }
        report = dm.evaluate_material_detail_report(
            img,
            masks,
            contrast_control_image=img,
            contrast_mask_key="mat_wood",
            previous_stroke_image=img,
            untouched_mask_weights=m_bg,
            use_numpy=False,
        )

        for key, mw in masks.items():
            self.assertEqual(
                report["materials"][key]["texture"],
                dm.compute_high_freq_texture_energy(img, mw, use_numpy=False),
            )
            self.assertEqual(
                report["materials"][key]["anisotropy"],
                dm.compute_directional_anisotropy(img, mw, use_numpy=False),
            )
            self.assertEqual(
                report["materials"][key]["highlight"],
                dm.compute_highlight_contrast(img, mw, use_numpy=False),
            )

        self.assertEqual(report["stroke_stability"]["stability_score"], 1.0)
        self.assertEqual(report["stroke_stability"]["high_freq_drift"], 0.0)
        self.assertEqual(report["contrast_pair"]["high_freq_delta"], 0.0)

    def test_numpy_parity_when_installed(self) -> None:
        if dm._NP is None:
            return
        img, m_wood, m_metal, m_bg = _make_synthetic_scene(64, seed=11)
        rep_std = dm.evaluate_material_detail_report(
            img,
            {"mat_wood": m_wood, "mat_metal": m_metal},
            contrast_control_image=img,
            contrast_mask_key="mat_wood",
            previous_stroke_image=img,
            untouched_mask_weights=m_bg,
            use_numpy=False,
        )
        rep_np = dm.evaluate_material_detail_report(
            img,
            {"mat_wood": m_wood, "mat_metal": m_metal},
            contrast_control_image=img,
            contrast_mask_key="mat_wood",
            previous_stroke_image=img,
            untouched_mask_weights=m_bg,
            use_numpy=True,
        )
        self.assertEqual(rep_std["materials"], rep_np["materials"])
        self.assertEqual(rep_std["contrast_pair"], rep_np["contrast_pair"])
        self.assertEqual(rep_std["stroke_stability"], rep_np["stroke_stability"])


def _run_benchmark() -> None:
    print("AssetInk Preview / MultiDiffusion / DetailMetrics CPU Benchmark")
    for size in (512, 1024):
        img, m_wood, m_metal, m_bg = _make_synthetic_scene(size, seed=123)
        regions = [
            lmd.LatentRegionSpec("wood", "wood", m_wood),
            lmd.LatentRegionSpec("metal", "metal", m_metal),
            lmd.LatentRegionSpec("bg", "bg", m_bg, is_fallback=True),
        ]
        rgb = bytes((i & 255) for i in range(size * size * 3))
        dst = 512 if size == 1024 else 384

        t0 = time.perf_counter()
        _ref_downsample_mask_to_latent(m_wood, size, size)
        t1 = time.perf_counter()
        lmd.downsample_mask_to_latent(m_wood, size, size)
        t2 = time.perf_counter()

        lmd.build_normalized_latent_masks(regions, size, size, latent_feather_px=1)
        t3 = time.perf_counter()

        _ref_resize_rgb_bilinear_stdlib(rgb, size, size, dst, dst)
        t4 = time.perf_counter()
        pa._resize_rgb_bilinear_stdlib(rgb, size, size, dst, dst)
        t5 = time.perf_counter()

        dm.evaluate_material_detail_report(
            img,
            {"mat_wood": m_wood, "mat_metal": m_metal},
            contrast_control_image=img,
            contrast_mask_key="mat_wood",
            previous_stroke_image=img,
            untouched_mask_weights=m_bg,
            use_numpy=False,
        )
        t6 = time.perf_counter()

        print(f"=== {size}x{size} ===")
        print(
            f"  downsample_mask_to_latent: {(t1-t0)*1000:.2f} ms (ref) -> "
            f"{(t2-t1)*1000:.2f} ms (opt)"
        )
        print(f"  build_normalized_latent_masks (3 regions): {(t3-t2)*1000:.2f} ms")
        print(
            f"  resize_rgb_bilinear_stdlib ({size}->{dst}): {(t4-t3)*1000:.2f} ms (ref) -> "
            f"{(t5-t4)*1000:.2f} ms (opt)"
        )
        print(f"  evaluate_material_detail_report: {(t6-t5)*1000:.2f} ms")


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        sys.argv.remove("--benchmark")
        _run_benchmark()
    else:
        unittest.main()
