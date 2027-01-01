"""Dedicated regression tests for Issue #73 post-#70 server engine JP i18n wiring.

Verifies:
1. `server/inference/regional.py` wiring (`compose_material_prompt`, `build_regional_conditioning_plan`,
   `RegionalConditioningPlan.to_applied_settings`):
   - Japanese material prompts (`花柄のレース`, `木目の彫刻`, `つやのある金属`) translate into
     rich English visual texture/pattern terms for SDXL CLIP with zero residual Japanese.
   - Japanese negation clauses (`無地のピンクの布、装飾なし`) route cleanly into negative prompt
     guidance without leaking positively as floral/lace, and without cross-contaminating
     adjacent patterned regions in multi-material canvases.
   - Blank/whitespace `prompt` falls back cleanly to `name` (Japanese or English).
   - Pure English prompts remain 100% lossless and verbatim unchanged.
   - Japanese `global_prompt` (including negations) and `negative_prompt` translate cleanly.
   - NumPy and stdlib plan builders stay bit-for-bit identical.
2. `server/inference/diffusers_engine.py` & `server/inference/latent_multidiffusion.py` wiring:
   - Fixes the hidden blank-prompt `LatentRegionSpec` bug (`LatentRegionSpec.prompt` is ALWAYS
     non-empty when `name` is set, and `full_prompt` matches `applied_settings`).
   - Mocked-CUDA Latent-Space MultiDiffusion, pixel-compositing regional passes, and single-pass
     paths (both `silhouette_mode="refine"` and `"preserve"`) deliver translated English prompts
     and per-region negative prompts directly into `pipe.encode_prompt` / `pipe.__call__`.
   - CFG disabled (`guidance_scale <= 1.0`) respects `negative_prompt_allowed=False`.
3. Live `StubInferenceEngine` + `AssetInkGpuServer` HTTP `/generate` compatibility & telemetry.
"""

from __future__ import annotations

from contextlib import nullcontext
import json
import threading
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference import regional as regional_mod
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import (
    DiffusersInferenceEngine,
    build_latent_region_specs,
)
from server.inference.prompt_i18n import (
    contains_japanese,
    merge_negative_prompts,
    translate_prompt_to_english,
)
from server.inference.regional import (
    build_regional_conditioning_plan,
    compose_material_prompt,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    GenerateRequest,
    GenerationSettings,
    MaterialSpec,
    parse_generate_response,
)


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode("utf-8")) if raw else None
    except urllib.error.HTTPError as err:
        raw = err.read()
        return err.code, json.loads(raw.decode("utf-8")) if raw else None


def _make_striped_request(
    materials_spec: list[tuple[str, str, str, str]],
    *,
    width: int = 64,
    height: int = 64,
    global_prompt: str = "",
    negative_prompt: str = "",
    mode: str = "finish",
    steps: int = 8,
    strength: float = 0.5,
    guidance_scale: float = 7.5,
    seed: int = 42,
) -> GenerateRequest:
    """Build a deterministic RGBA GenerateRequest with disjoint horizontal material stripes.

    Each tuple in `materials_spec` is `(id, name, prompt, hex_color)`.
    Foreground fills `[8..width-8) x [8..height-8)` so border pixels remain transparent.
    """
    x0, x1 = 8, width - 8
    y0, y1 = 8, height - 8
    n_mats = len(materials_spec)
    pixels = bytearray(width * height * 4)
    masks = [bytearray(width * height) for _ in range(n_mats)]

    if n_mats == 0:
        for y in range(y0, y1):
            for x in range(x0, x1):
                off = (y * width + x) * 4
                pixels[off : off + 4] = bytes((140, 100, 70, 255))
    else:
        band_h = max(1, (y1 - y0) // n_mats)
        for y in range(y0, y1):
            band_idx = min(n_mats - 1, (y - y0) // band_h)
            hex_c = materials_spec[band_idx][3]
            r = int(hex_c[1:3], 16)
            g = int(hex_c[3:5], 16)
            b = int(hex_c[5:7], 16)
            for x in range(x0, x1):
                px = y * width + x
                off = px * 4
                pixels[off : off + 4] = bytes((r, g, b, 255))
                masks[band_idx][px] = 255

    img = RgbaImage(width=width, height=height, pixels=bytes(pixels))
    mats: list[MaterialSpec] = []
    for (mid, mname, mprompt, mcolor), mw in zip(materials_spec, masks):
        mbytes = bytes(mw)
        mats.append(
            MaterialSpec(
                id=mid,
                name=mname,
                prompt=mprompt,
                color=mcolor,
                palette_colors=(mcolor,),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(width, height, mbytes),
                mask_weights=mbytes,
            )
        )

    return GenerateRequest(
        request_id="req-jp-wire",
        layer_id="layer_01",
        edit_revision=1,
        mode=mode,
        image=img,
        global_prompt=global_prompt,
        negative_prompt=negative_prompt,
        materials=tuple(mats),
        region_mask_image=None,
        region_mask_weights=None,
        reference_image=None,
        settings=GenerationSettings(
            steps=steps,
            strength=strength,
            guidance_scale=guidance_scale,
            seed=seed,
        ),
    )


def _zeros_nested(shape: tuple[int, ...], fill: float = 0.0) -> Any:
    if len(shape) == 1:
        return [fill for _ in range(shape[0])]
    return [_zeros_nested(shape[1:], fill) for _ in range(shape[0])]


def _shape_of(nested: Any) -> tuple[int, ...]:
    if isinstance(nested, list):
        return (len(nested),) + (_shape_of(nested[0]) if nested else ())
    return ()


def _map_nested(a: Any, fn: Any) -> Any:
    if isinstance(a, list):
        return [_map_nested(x, fn) for x in a]
    return fn(a)


def _binop_nested(a: Any, b: Any, fn: Any) -> Any:
    if isinstance(a, list) and isinstance(b, list):
        if len(a) == len(b):
            return [_binop_nested(x, y, fn) for x, y in zip(a, b)]
        if len(b) == 1:
            return [_binop_nested(x, b[0], fn) for x in a]
        if len(a) == 1:
            return [_binop_nested(a[0], y, fn) for y in b]
        raise ValueError(f"Broadcast mismatch: {len(a)} vs {len(b)}")
    if isinstance(a, list):
        return [_binop_nested(x, b, fn) for x in a]
    if isinstance(b, list):
        return [_binop_nested(a, y, fn) for y in b]
    return fn(a, b)


class _MiniTensor:
    def __init__(self, data: Any, *, device: str = "cuda", dtype: str = "bf16") -> None:
        self.data = data
        self.device = device
        self.dtype = dtype
        self.shape = _shape_of(data)

    def to(self, device: str | None = None, dtype: str | None = None) -> "_MiniTensor":
        return _MiniTensor(
            _map_nested(self.data, float),
            device=device or self.device,
            dtype=dtype or self.dtype,
        )

    def detach(self) -> "_MiniTensor":
        return self

    def float(self) -> "_MiniTensor":
        return _MiniTensor(self.data, device=self.device, dtype="fp32")

    def chunk(self, chunks: int, dim: int = 0) -> tuple["_MiniTensor", ...]:
        assert dim == 0 and chunks == 2
        half = len(self.data) // 2
        return (
            _MiniTensor(self.data[:half], device=self.device, dtype=self.dtype),
            _MiniTensor(self.data[half:], device=self.device, dtype=self.dtype),
        )

    def __add__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(_binop_nested(self.data, od, lambda x, y: x + y), device=self.device, dtype=self.dtype)

    def __sub__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(_binop_nested(self.data, od, lambda x, y: x - y), device=self.device, dtype=self.dtype)

    def __mul__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(_binop_nested(self.data, od, lambda x, y: x * y), device=self.device, dtype=self.dtype)

    def __rmul__(self, other: Any) -> "_MiniTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(_binop_nested(self.data, od, lambda x, y: x / y), device=self.device, dtype=self.dtype)


def _build_recording_cuda_stack(*, supports_latent_md: bool = True) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build mocked CUDA stack that records every `encode_prompt` and `pipe.__call__` prompt/neg."""
    trace: dict[str, Any] = {
        "encode_prompt_calls": [],
        "pipe_calls": [],
    }

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            pass

        def record(self) -> None:
            pass

        def elapsed_time(self, other: "FakeEvent") -> float:
            return 19.5

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakePil:
        def __init__(self, size: tuple[int, int], data: bytes) -> None:
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePil":
            return self

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(frombytes=lambda mode, size, data: FakePil(size, data))

    class FakeImageProcessor:
        def preprocess(self, pil_img: FakePil) -> _MiniTensor:
            w, h = pil_img.size
            raw = pil_img.tobytes()
            c0 = [[(raw[(y * w + x) * 3] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
            c1 = [[(raw[(y * w + x) * 3 + 1] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
            c2 = [[(raw[(y * w + x) * 3 + 2] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
            return _MiniTensor([[c0, c1, c2]], device="cpu", dtype="fp32")

        def postprocess(self, tensor: _MiniTensor, output_type: str = "pil") -> list[FakePil]:
            _, _, h, w = tensor.shape
            c0, c1, c2 = tensor.data[0][0], tensor.data[0][1], tensor.data[0][2]
            out = bytearray(w * h * 3)
            for y in range(h):
                row_off = y * w * 3
                for x in range(w):
                    for ci, ch in enumerate((c0, c1, c2)):
                        iv = int(round((ch[y][x] * 0.5 + 0.5) * 255.0))
                        out[row_off + x * 3 + ci] = 0 if iv < 0 else (255 if iv > 255 else iv)
            return [FakePil((w, h), bytes(out))]

    class FakeVAE:
        def __init__(self) -> None:
            self.dtype = "bf16"
            self.config = types.SimpleNamespace(scaling_factor=0.13025)

        def encode(self, image_tensor: _MiniTensor) -> Any:
            _, _, h, w = image_tensor.shape
            lh, lw = h // 8, w // 8
            lat = []
            for ch in range(4):
                src = image_tensor.data[0][min(ch, 2)]
                plane = [
                    [
                        sum(src[ly * 8 + dy][lx * 8 + dx] for dy in range(8) for dx in range(8)) / 64.0
                        for lx in range(lw)
                    ]
                    for ly in range(lh)
                ]
                lat.append(plane)
            t = _MiniTensor([lat], device=image_tensor.device, dtype=image_tensor.dtype)
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda generator=None: t))

        def decode(self, latents: _MiniTensor, return_dict: bool = False) -> tuple[_MiniTensor]:
            _, _, lh, lw = latents.shape
            h, w = lh * 8, lw * 8
            rgb = [
                [[latents.data[0][ch][y // 8][x // 8] for x in range(w)] for y in range(h)]
                for ch in range(3)
            ]
            return (_MiniTensor([rgb], device=latents.device, dtype=latents.dtype),)

    class FakeUNet:
        def __init__(self) -> None:
            self.dtype = "bf16"

        def __call__(
            self,
            sample: _MiniTensor,
            timestep: Any,
            *,
            encoder_hidden_states: _MiniTensor,
            added_cond_kwargs: dict[str, Any],
            return_dict: bool = False,
        ) -> tuple[_MiniTensor]:
            batch = sample.shape[0]
            lh, lw = sample.shape[2], sample.shape[3]
            sig = encoder_hidden_states.data[-1][0][0]
            cond = [_zeros_nested((lh, lw), sig) for _ in range(4)]
            if batch == 2:
                uncond = _zeros_nested((4, lh, lw), 0.0)
                return (_MiniTensor([uncond, cond], device=sample.device, dtype=sample.dtype),)
            return (_MiniTensor([cond], device=sample.device, dtype=sample.dtype),)

    class FakeScheduler:
        order = 1
        init_noise_sigma = 1.0

        def __init__(self) -> None:
            self.config = {"num_train_timesteps": 1000}
            self.timesteps: list[int] = []

        @classmethod
        def from_config(cls, cfg: Any, **kwargs: Any) -> "FakeScheduler":
            return cls()

        def set_timesteps(self, num_inference_steps: int, device: str = "cuda") -> None:
            step = max(1, 1000 // num_inference_steps)
            self.timesteps = [1000 - i * step for i in range(num_inference_steps)]

        def set_begin_index(self, begin_index: int) -> None:
            pass

        def scale_model_input(self, sample: _MiniTensor, timestep: Any) -> _MiniTensor:
            return sample

        def add_noise(self, orig: _MiniTensor, noise: _MiniTensor, timestep: Any) -> _MiniTensor:
            return orig + noise * 0.01

        def step(
            self,
            model_output: _MiniTensor,
            timestep: Any,
            sample: _MiniTensor,
            return_dict: bool = False,
            generator: Any = None,
        ) -> tuple[_MiniTensor]:
            return (sample - model_output * 0.01,)

    class FakePipe:
        _commit_hash = "rev-jp-wire-73"
        vae_scale_factor = 8

        def __init__(self) -> None:
            self.scheduler = FakeScheduler()
            self.config = types.SimpleNamespace(requires_aesthetics_score=False)
            self._interrupt = False
            if supports_latent_md:
                self.vae = FakeVAE()
                self.unet = FakeUNet()
                self.image_processor = FakeImageProcessor()

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakePipe":
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "FakePipe":
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
            pass

        def enable_lora(self) -> None:
            pass

        def disable_lora(self) -> None:
            pass

        def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
            pass

        def __call__(
            self,
            *,
            prompt: str | None = None,
            negative_prompt: str | None = None,
            prompt_embeds: Any = None,
            negative_prompt_embeds: Any = None,
            pooled_prompt_embeds: Any = None,
            negative_pooled_prompt_embeds: Any = None,
            image: FakePil,
            strength: float = 0.5,
            num_inference_steps: int = 8,
            guidance_scale: float = 7.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
        ) -> Any:
            trace["pipe_calls"].append(
                {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "used_prompt_embeds": prompt_embeds is not None,
                    "guidance_scale": guidance_scale,
                }
            )
            return types.SimpleNamespace(images=[FakePil(image.size, image.tobytes())])

    if supports_latent_md:
        def _encode_prompt(
            self: FakePipe,
            *,
            prompt: str,
            prompt_2: Any = None,
            device: str = "cuda",
            num_images_per_prompt: int = 1,
            do_classifier_free_guidance: bool = True,
            negative_prompt: str | None = None,
            negative_prompt_2: Any = None,
        ) -> tuple[_MiniTensor, _MiniTensor | None, _MiniTensor, _MiniTensor | None]:
            trace["encode_prompt_calls"].append(
                {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "do_cfg": do_classifier_free_guidance,
                }
            )
            sig = 0.1 if "lace" in prompt.lower() else (-0.1 if "wood" in prompt.lower() else 0.05)
            pos = _MiniTensor([[[sig] * 4]], device=device, dtype="bf16")
            pos_pool = _MiniTensor([[sig] * 4], device=device, dtype="bf16")
            if do_classifier_free_guidance:
                neg = _MiniTensor([[[0.0] * 4]], device=device, dtype="bf16")
                neg_pool = _MiniTensor([[0.0] * 4], device=device, dtype="bf16")
                return pos, neg, pos_pool, neg_pool
            return pos, None, pos_pool, None

        setattr(FakePipe, "encode_prompt", _encode_prompt)

    def _torch_tensor(data: Any, device: str = "cuda", dtype: str = "bf16") -> _MiniTensor:
        return _MiniTensor(data, device=device, dtype=dtype)

    def _torch_cat(tensors: list[_MiniTensor], dim: int = 0) -> _MiniTensor:
        merged: list[Any] = []
        for t in tensors:
            merged.extend(t.data)
        return _MiniTensor(merged, device=tensors[0].device, dtype=tensors[0].dtype)

    def _torch_randn(
        shape: tuple[int, ...],
        *,
        generator: FakeGenerator | None = None,
        device: str = "cuda",
        dtype: str = "bf16",
    ) -> _MiniTensor:
        return _MiniTensor(_zeros_nested(shape, 0.0), device=device, dtype=dtype)

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=RuntimeError,
        Event=FakeEvent,
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 8 * 1024**3,
        memory_reserved=lambda idx=0: 10 * 1024**3,
        max_memory_allocated=lambda idx=0: 12 * 1024**3,
        max_memory_reserved=lambda idx=0: 14 * 1024**3,
        empty_cache=lambda: None,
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
        inference_mode=lambda: nullcontext(),
        tensor=_torch_tensor,
        cat=_torch_cat,
        randn=_torch_randn,
    )
    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakePipe,
        EulerDiscreteScheduler=FakeScheduler,
        EulerAncestralDiscreteScheduler=FakeScheduler,
        DPMSolverMultistepScheduler=FakeScheduler,
        DDIMScheduler=FakeScheduler,
        LCMScheduler=FakeScheduler,
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, trace


class TestJapaneseRegionalPlanWiring(unittest.TestCase):
    def test_japanese_material_prompts_floral_wood_metal_translate_rich_english(self) -> None:
        req = _make_striped_request(
            [
                ("mat_lace", "レース", "花柄のレース", "#FFD4D4"),
                ("mat_wood", "木", "木目の彫刻", "#8B5A2B"),
                ("mat_metal", "金属", "つやのある金属", "#B0B8C1"),
            ],
            global_prompt="",
            negative_prompt="",
        )

        # Direct compose_material_prompt verification
        for mat, expected_keywords in (
            (req.materials[0], ("floral", "lace", "embroidered")),
            (req.materials[1], ("wood grain", "carved", "relief")),
            (req.materials[2], ("glossy", "metal", "polished")),
        ):
            composed = compose_material_prompt("", mat)
            self.assertFalse(contains_japanese(composed), composed)
            lower = composed.lower()
            for kw in expected_keywords:
                self.assertIn(kw, lower, f"Expected '{kw}' in composed prompt: {composed}")

        # Full regional plan + LatentRegionSpec + telemetry verification
        plan = build_regional_conditioning_plan(req)
        self.assertEqual(plan.strategy, "regional_multidiffusion")
        self.assertTrue(plan.any_prompt_translated)
        self.assertEqual(plan.active_material_ids, ("mat_lace", "mat_wood", "mat_metal"))

        by_id = {r.material_id: r for r in plan.regions}
        self.assertIn("floral", by_id["mat_lace"].combined_prompt.lower())
        self.assertIn("lace", by_id["mat_lace"].combined_prompt.lower())
        self.assertIn("wood grain", by_id["mat_wood"].combined_prompt.lower())
        self.assertIn("carved", by_id["mat_wood"].combined_prompt.lower())
        self.assertIn("glossy", by_id["mat_metal"].combined_prompt.lower())
        self.assertIn("metal", by_id["mat_metal"].combined_prompt.lower())

        # Material tokens lead fallback style when global_prompt is blank
        self.assertLess(
            by_id["mat_lace"].combined_prompt.lower().index("lace"),
            by_id["mat_lace"].combined_prompt.lower().index("game asset"),
        )

        for r in plan.regions:
            self.assertTrue(r.prompt_translated)
            self.assertFalse(contains_japanese(r.effective_material_prompt))
            self.assertFalse(contains_japanese(r.combined_prompt))

        specs = build_latent_region_specs(plan, negative_prompt_allowed=True)
        self.assertEqual([s.region_id for s in specs], ["mat_lace", "mat_wood", "mat_metal"])
        applied = plan.to_applied_settings(negative_prompt_allowed=True)
        for spec in specs:
            self.assertTrue(spec.prompt.strip())
            self.assertFalse(contains_japanese(spec.prompt))
            self.assertEqual(spec.full_prompt, applied["material_prompts_applied"][spec.region_id])

        # Telemetry preserves original Japanese alongside English translations
        i18n = applied["prompt_i18n"]
        self.assertTrue(i18n["translated"])
        self.assertEqual(i18n["materials"]["mat_lace"]["original"], "花柄のレース")
        self.assertEqual(i18n["materials"]["mat_wood"]["original"], "木目の彫刻")
        self.assertEqual(i18n["materials"]["mat_metal"]["original"], "つやのある金属")
        self.assertIn("floral", i18n["materials"]["mat_lace"]["english"].lower())
        self.assertIn("wood grain", i18n["materials"]["mat_wood"]["english"].lower())
        self.assertIn("glossy", i18n["materials"]["mat_metal"]["english"].lower())

    def test_japanese_negation_routed_to_negative_prompt_without_positive_leak(self) -> None:
        # 1) Single-material negation request
        neg_prompt_jp = "無地のピンクの布、装飾なし"
        t_res = translate_prompt_to_english(neg_prompt_jp)
        self.assertTrue(t_res.translated)
        self.assertFalse(contains_japanese(t_res.english))
        pos_lower = t_res.english.lower()
        for expected in ("plain", "unpatterned", "pink", "fabric", "unornamented"):
            self.assertIn(expected, pos_lower)
        for forbidden in ("floral", "lace", "embroidery", "ornate"):
            self.assertNotIn(forbidden, pos_lower)
        self.assertIn("patterned", t_res.negative_hints)
        self.assertIn("floral pattern", t_res.negative_hints)
        self.assertIn("lace", t_res.negative_hints)
        self.assertIn("ornate decoration", t_res.negative_hints)

        req_single = _make_striped_request(
            [("mat_cloth", "ピンク布", neg_prompt_jp, "#FFD4D4")],
            global_prompt="",
            negative_prompt="blurry",
        )
        plan_single = build_regional_conditioning_plan(req_single)
        self.assertEqual(plan_single.strategy, "single_pass")
        self.assertIn("blurry", plan_single.single_pass_negative_prompt)
        self.assertIn("patterned", plan_single.single_pass_negative_prompt)
        self.assertIn("floral pattern", plan_single.single_pass_negative_prompt)
        self.assertIn("ornate decoration", plan_single.single_pass_negative_prompt)

        applied_cfg_on = plan_single.to_applied_settings(negative_prompt_allowed=True)
        self.assertIn("ornate decoration", applied_cfg_on["negative_prompt_effective"])
        self.assertIn("patterned", applied_cfg_on["material_negative_prompts_applied"]["mat_cloth"])
        self.assertIn("lace", applied_cfg_on["prompt_i18n"]["negative_prompt"]["hints_applied"])

        applied_cfg_off = plan_single.to_applied_settings(negative_prompt_allowed=False)
        self.assertEqual(applied_cfg_off["negative_prompt_effective"], "")
        self.assertEqual(applied_cfg_off["material_negative_prompts_applied"], {})
        self.assertEqual(applied_cfg_off["prompt_i18n"]["negative_prompt"]["hints_applied"], [])
        self.assertIn("lace", applied_cfg_off["prompt_i18n"]["negative_prompt"]["hints_detected"])

        # 2) Multi-material: plain cloth negation does NOT contaminate adjacent floral lace!
        req_multi = _make_striped_request(
            [
                ("mat_lace", "レース", "花柄のレース", "#FFE0E0"),
                ("mat_cloth", "ピンク布", neg_prompt_jp, "#FFD4D4"),
            ],
            global_prompt="",
            negative_prompt="",
        )
        plan_multi = build_regional_conditioning_plan(req_multi)
        by_id = {r.material_id: r for r in plan_multi.regions}
        lace_neg = plan_multi.negative_prompt_for_region(by_id["mat_lace"])
        cloth_neg = plan_multi.negative_prompt_for_region(by_id["mat_cloth"])
        self.assertEqual(lace_neg, "")
        self.assertIn("patterned", cloth_neg)
        self.assertIn("floral pattern", cloth_neg)
        self.assertIn("ornate decoration", cloth_neg)

        # 3) Mixed self-conflict guard: "無地のレース" should not negate "lace" itself
        mixed_neg = translate_prompt_to_english("無地のレース")
        self.assertIn("lace", mixed_neg.english.lower())
        self.assertNotIn("lace", mixed_neg.negative_hints)

        # 4) merge_negative_prompts deduplicates case-insensitively and preserves base verbatim
        self.assertEqual(merge_negative_prompts("Blurry, Lace", ("patterned", "lace", "LACE")), "Blurry, Lace, patterned")
        self.assertEqual(merge_negative_prompts("exact; untouched.", ()), "exact; untouched.")

    def test_blank_prompt_falls_back_to_japanese_and_english_material_name(self) -> None:
        req = _make_striped_request(
            [
                ("mat_jp_lace", "花柄のレース", "", "#FFD4D4"),
                ("mat_jp_wood", "木目の彫刻", "   \t\n ", "#8B5A2B"),
                ("mat_en_brass", "Brushed Brass", "", "#C5A059"),
            ],
            global_prompt="stylized game prop",
            negative_prompt="",
        )
        plan = build_regional_conditioning_plan(req)
        applied = plan.to_applied_settings(negative_prompt_allowed=True)
        specs = build_latent_region_specs(plan, negative_prompt_allowed=True)

        self.assertEqual(len(specs), 3)
        spec_by_id = {s.region_id: s for s in specs}

        # Every LatentRegionSpec.prompt MUST be non-empty even though material_prompt was blank!
        for mid in ("mat_jp_lace", "mat_jp_wood", "mat_en_brass"):
            self.assertTrue(spec_by_id[mid].prompt.strip(), f"Empty LatentRegionSpec.prompt for {mid}")
            self.assertFalse(contains_japanese(spec_by_id[mid].prompt))
            self.assertEqual(spec_by_id[mid].full_prompt, applied["material_prompts_applied"][mid])
            self.assertTrue(applied["prompt_i18n"]["materials"][mid]["used_name_fallback"])

        self.assertIn("floral", spec_by_id["mat_jp_lace"].prompt.lower())
        self.assertIn("lace", spec_by_id["mat_jp_lace"].prompt.lower())
        self.assertIn("wood grain", spec_by_id["mat_jp_wood"].prompt.lower())
        self.assertIn("carved", spec_by_id["mat_jp_wood"].prompt.lower())
        self.assertEqual(spec_by_id["mat_en_brass"].prompt, "Brushed Brass")
        self.assertEqual(
            applied["material_prompts_applied"]["mat_en_brass"],
            "stylized game prop, Brushed Brass",
        )

    def test_english_only_prompts_remain_lossless_and_unchanged(self) -> None:
        raw_global = "Pop-Dark Illustration (2D); clean vector shading."
        raw_neg = "blurry; lowres, text."
        raw_wood = "warm carved cedar wood (matte); fine fibers."
        raw_metal = "Brushed Silver Steel #B0B8C1; beveled specular rim."
        req = _make_striped_request(
            [
                ("mat_wood", "Wood", raw_wood, "#8B5A2B"),
                ("mat_metal", "Metal", raw_metal, "#B0B8C1"),
            ],
            global_prompt=raw_global,
            negative_prompt=raw_neg,
        )
        plan = build_regional_conditioning_plan(req)
        self.assertFalse(plan.any_prompt_translated)
        self.assertEqual(plan.global_prompt, raw_global)
        self.assertEqual(plan.negative_prompt, raw_neg)
        self.assertEqual(plan.regions[0].effective_material_prompt, raw_wood)
        self.assertEqual(plan.regions[1].effective_material_prompt, raw_metal)
        self.assertEqual(plan.regions[0].combined_prompt, f"{raw_global}, {raw_wood}")
        self.assertEqual(plan.regions[1].combined_prompt, f"{raw_global}, {raw_metal}")
        self.assertEqual(plan.regions[0].negative_prompt_hints, ())
        self.assertEqual(plan.regions[1].negative_prompt_hints, ())

        specs = build_latent_region_specs(plan, negative_prompt_allowed=True)
        self.assertEqual(specs[0].prompt, raw_wood)
        self.assertEqual(specs[1].prompt, raw_metal)
        self.assertEqual(specs[0].negative_prompt, raw_neg)
        self.assertEqual(specs[1].negative_prompt, raw_neg)

        applied = plan.to_applied_settings(negative_prompt_allowed=True)
        self.assertFalse(applied["prompt_i18n"]["translated"])

    def test_japanese_global_and_negative_prompts_translate_and_route_negations(self) -> None:
        req = _make_striped_request(
            [("mat_wood", "木", "木目の彫刻", "#8B5A2B")],
            global_prompt="アニメ風、光沢なし",
            negative_prompt="花柄、レース",
        )
        plan = build_regional_conditioning_plan(req)
        self.assertTrue(plan.global_prompt_translated)
        self.assertTrue(plan.negative_prompt_translated)
        self.assertFalse(contains_japanese(plan.global_prompt))
        self.assertFalse(contains_japanese(plan.negative_prompt))
        self.assertIn("anime", plan.global_prompt.lower())
        self.assertIn("matte", plan.global_prompt.lower())
        # Translated negative prompt + global negation hints ("glossy", etc.)
        self.assertIn("floral", plan.negative_prompt.lower())
        self.assertIn("lace", plan.negative_prompt.lower())
        self.assertIn("glossy", plan.negative_prompt.lower())

        applied = plan.to_applied_settings(negative_prompt_allowed=True)
        self.assertEqual(applied["prompt_i18n"]["global_prompt"]["original"], "アニメ風、光沢なし")
        self.assertEqual(applied["prompt_i18n"]["negative_prompt"]["original"], "花柄、レース")

    def test_numpy_and_stdlib_plan_parity_for_japanese_prompts(self) -> None:
        req = _make_striped_request(
            [
                ("mat_lace", "花柄のレース", "", "#FFD4D4"),
                ("mat_cloth", "布", "無地のピンクの布、装飾なし", "#F5C2C2"),
            ],
            global_prompt="アニメ風",
            negative_prompt="",
        )
        plan_default = build_regional_conditioning_plan(req)
        saved_np = regional_mod._NP
        try:
            regional_mod._NP = None
            plan_stdlib = build_regional_conditioning_plan(req)
        finally:
            regional_mod._NP = saved_np
        self.assertEqual(plan_default, plan_stdlib)


class TestDiffusersEngineJapaneseAndBlankPromptWiring(unittest.TestCase):
    def _make_engine(
        self,
        *,
        silhouette_mode: str = "refine",
        regional_strategy: str = "latent_multidiffusion",
        supports_latent_md: bool = True,
    ) -> tuple[DiffusersInferenceEngine, dict[str, Any]]:
        torch_mod, diffusers_mod, pil_mod, trace = _build_recording_cuda_stack(
            supports_latent_md=supports_latent_md
        )
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode=silhouette_mode,
                regional_strategy=regional_strategy,
                use_prompt_cache=False,
                use_preview_tiny_vae=False,
            ),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        engine.load()
        return engine, trace

    def test_latent_multidiffusion_fixes_blank_prompt_bug_and_translates_japanese(self) -> None:
        for sil_mode in ("refine", "preserve"):
            with self.subTest(silhouette_mode=sil_mode):
                engine, trace = self._make_engine(
                    silhouette_mode=sil_mode,
                    regional_strategy="latent_multidiffusion",
                    supports_latent_md=True,
                )
                req = _make_striped_request(
                    [
                        ("mat_lace", "花柄のレース", "", "#FFD4D4"),
                        ("mat_wood", "木目の彫刻", "   ", "#8B5A2B"),
                        ("mat_brass", "Brushed Brass", "", "#C5A059"),
                    ],
                    global_prompt="",
                    negative_prompt="",
                    mode="finish",
                    steps=6,
                    strength=0.5,
                    guidance_scale=7.5,
                )
                out = engine.generate(req, cancel_event=threading.Event())
                aset = out.applied_settings

                self.assertEqual(aset["regional_conditioning_strategy"], "latent_multidiffusion")
                self.assertEqual(len(trace["encode_prompt_calls"]), 3)

                encoded_prompts = [c["prompt"] for c in trace["encode_prompt_calls"]]
                for p in encoded_prompts:
                    self.assertTrue(p.strip())
                    self.assertFalse(contains_japanese(p), f"Raw JP reached CLIP: {p}")

                # Exact 1:1 parity between prompts sent to pipe.encode_prompt and applied_settings!
                self.assertEqual(encoded_prompts[0], aset["material_prompts_applied"]["mat_lace"])
                self.assertEqual(encoded_prompts[1], aset["material_prompts_applied"]["mat_wood"])
                self.assertEqual(encoded_prompts[2], aset["material_prompts_applied"]["mat_brass"])

                self.assertIn("floral", encoded_prompts[0].lower())
                self.assertIn("lace", encoded_prompts[0].lower())
                self.assertIn("wood grain", encoded_prompts[1].lower())
                self.assertIn("carved", encoded_prompts[1].lower())
                self.assertIn("Brushed Brass", encoded_prompts[2])

                if sil_mode == "refine":
                    # Silhouette cues preserved AND material description prioritized ahead of fallback style
                    self.assertIn("clean refined silhouette", encoded_prompts[0].lower())
                    self.assertLess(
                        encoded_prompts[0].lower().index("lace"),
                        encoded_prompts[0].lower().index("clean refined silhouette"),
                    )

    def test_latent_multidiffusion_routes_per_region_japanese_negation_without_cross_contamination(self) -> None:
        engine, trace = self._make_engine(
            silhouette_mode="preserve",
            regional_strategy="latent_multidiffusion",
            supports_latent_md=True,
        )
        req = _make_striped_request(
            [
                ("mat_lace", "レース", "花柄のレース", "#FFE0E0"),
                ("mat_cloth", "ピンク布", "無地のピンクの布、装飾なし", "#FFD4D4"),
            ],
            global_prompt="",
            negative_prompt="",
            mode="finish",
            steps=6,
            strength=0.5,
            guidance_scale=7.5,
        )
        out = engine.generate(req, cancel_event=threading.Event())
        aset = out.applied_settings

        self.assertEqual(len(trace["encode_prompt_calls"]), 2)
        lace_call, cloth_call = trace["encode_prompt_calls"]

        # Lace region: positive floral lace, NO lace/floral negative contamination
        self.assertIn("floral", lace_call["prompt"].lower())
        self.assertIn("lace", lace_call["prompt"].lower())
        self.assertFalse(lace_call["negative_prompt"])

        # Plain cloth region: positive plain unpatterned pink cloth (no floral/lace), negative carries hints!
        cloth_pos_lower = cloth_call["prompt"].lower()
        self.assertIn("plain", cloth_pos_lower)
        self.assertIn("unpatterned", cloth_pos_lower)
        self.assertNotIn("floral", cloth_pos_lower)
        self.assertNotIn("lace", cloth_pos_lower)
        self.assertIsNotNone(cloth_call["negative_prompt"])
        cloth_neg_lower = str(cloth_call["negative_prompt"]).lower()
        for kw in ("patterned", "floral pattern", "lace", "embroidery", "ornate decoration"):
            self.assertIn(kw, cloth_neg_lower)

        self.assertTrue(aset["negative_prompt_applied"])
        self.assertEqual(aset["material_negative_prompts_applied"]["mat_cloth"], cloth_call["negative_prompt"])
        self.assertNotIn("mat_lace", aset["material_negative_prompts_applied"])

        # With guidance_scale=1.0 (CFG disabled), negative prompts must NOT be passed
        trace["encode_prompt_calls"].clear()
        req_nocfg = _make_striped_request(
            [
                ("mat_lace", "レース", "花柄のレース", "#FFE0E0"),
                ("mat_cloth", "ピンク布", "無地のピンクの布、装飾なし", "#FFD4D4"),
            ],
            global_prompt="",
            negative_prompt="",
            mode="preview",
            steps=4,
            strength=0.5,
            guidance_scale=1.0,
        )
        out_nocfg = engine.generate(req_nocfg, cancel_event=threading.Event())
        self.assertFalse(out_nocfg.applied_settings["negative_prompt_applied"])
        self.assertTrue(any("negative_prompt" in w for w in out_nocfg.warnings))
        for call in trace["encode_prompt_calls"]:
            self.assertIsNone(call["negative_prompt"])

    def test_single_material_and_global_japanese_paths_in_diffusers_engine(self) -> None:
        for sil_mode in ("refine", "preserve"):
            with self.subTest(silhouette_mode=sil_mode):
                engine, trace = self._make_engine(
                    silhouette_mode=sil_mode,
                    regional_strategy="latent_multidiffusion",
                    supports_latent_md=False,
                )

                # 1) Single Japanese material with prompt="つやのある金属"
                req_metal = _make_striped_request(
                    [("mat_metal", "金属", "つやのある金属", "#B0B8C1")],
                    global_prompt="",
                    negative_prompt="",
                )
                out_metal = engine.generate(req_metal, cancel_event=threading.Event())
                c1 = trace["pipe_calls"][-1]
                self.assertFalse(contains_japanese(c1["prompt"]))
                self.assertIn("glossy", c1["prompt"].lower())
                self.assertIn("metal", c1["prompt"].lower())
                self.assertEqual(c1["prompt"], out_metal.applied_settings["material_prompts_applied"]["mat_metal"])

                # 2) Single Japanese material with BLANK prompt + Japanese name="花柄のレース"
                req_name_only = _make_striped_request(
                    [("mat_lace", "花柄のレース", "", "#FFD4D4")],
                    global_prompt="",
                    negative_prompt="",
                )
                out_name = engine.generate(req_name_only, cancel_event=threading.Event())
                c2 = trace["pipe_calls"][-1]
                self.assertFalse(contains_japanese(c2["prompt"]))
                self.assertIn("floral", c2["prompt"].lower())
                self.assertIn("lace", c2["prompt"].lower())
                self.assertEqual(c2["prompt"], out_name.applied_settings["material_prompts_applied"]["mat_lace"])
                self.assertTrue(out_name.applied_settings["prompt_i18n"]["materials"]["mat_lace"]["used_name_fallback"])

                # 3) Single Japanese material with negation ("無地のピンクの布、装飾なし")
                req_neg = _make_striped_request(
                    [("mat_cloth", "布", "無地のピンクの布、装飾なし", "#FFD4D4")],
                    global_prompt="",
                    negative_prompt="",
                )
                out_neg = engine.generate(req_neg, cancel_event=threading.Event())
                c3 = trace["pipe_calls"][-1]
                self.assertNotIn("floral", c3["prompt"].lower())
                self.assertNotIn("lace", c3["prompt"].lower())
                self.assertIsNotNone(c3["negative_prompt"])
                self.assertIn("patterned", c3["negative_prompt"].lower())
                self.assertIn("ornate decoration", c3["negative_prompt"].lower())
                self.assertTrue(out_neg.applied_settings["negative_prompt_applied"])

                # 4) Zero materials + Japanese global_prompt with negation ("アニメ風、光沢なし")
                req_global_jp = _make_striped_request(
                    [],
                    global_prompt="アニメ風、光沢なし",
                    negative_prompt="",
                )
                out_global = engine.generate(req_global_jp, cancel_event=threading.Event())
                c4 = trace["pipe_calls"][-1]
                self.assertFalse(contains_japanese(c4["prompt"]))
                self.assertIn("anime", c4["prompt"].lower())
                self.assertIn("matte", c4["prompt"].lower())
                self.assertIsNotNone(c4["negative_prompt"])
                self.assertIn("glossy", c4["negative_prompt"].lower())
                if sil_mode == "refine":
                    self.assertIn("clean refined silhouette", c4["prompt"].lower())
                    self.assertIn("drop shadow", c4["negative_prompt"].lower())
                self.assertTrue(out_global.applied_settings["prompt_i18n"]["global_prompt"]["translated"])

    def test_pixel_regional_fallback_applies_translation_and_per_region_negation(self) -> None:
        engine, trace = self._make_engine(
            silhouette_mode="preserve",
            regional_strategy="pixel",
            supports_latent_md=False,
        )
        req = _make_striped_request(
            [
                ("mat_wood", "木目の彫刻", "", "#8B5A2B"),
                ("mat_cloth", "布", "無地のピンクの布、装飾なし", "#FFD4D4"),
            ],
            global_prompt="",
            negative_prompt="",
        )
        out = engine.generate(req, cancel_event=threading.Event())
        self.assertEqual(out.applied_settings["regional_conditioning_strategy"], "regional_multidiffusion")
        self.assertEqual(len(trace["pipe_calls"]), 2)
        wood_call, cloth_call = trace["pipe_calls"]

        self.assertIn("wood grain", wood_call["prompt"].lower())
        self.assertIn("carved", wood_call["prompt"].lower())
        self.assertIsNone(wood_call["negative_prompt"])

        self.assertIn("unpatterned", cloth_call["prompt"].lower())
        self.assertIsNotNone(cloth_call["negative_prompt"])
        self.assertIn("ornate decoration", cloth_call["negative_prompt"].lower())

    def test_english_only_diffusers_pipeline_is_lossless(self) -> None:
        engine, trace = self._make_engine(
            silhouette_mode="preserve",
            regional_strategy="latent_multidiffusion",
            supports_latent_md=True,
        )
        req = _make_striped_request(
            [
                ("mat_wood", "Wood", "warm carved cedar wood; crisp fibers.", "#8B5A2B"),
                ("mat_metal", "Metal", "polished silver steel; clean bevel.", "#B0B8C1"),
            ],
            global_prompt="Stylized Game Prop (2D).",
            negative_prompt="blurry, watermark.",
        )
        out = engine.generate(req, cancel_event=threading.Event())
        self.assertFalse(out.applied_settings["prompt_i18n"]["translated"])
        self.assertEqual(
            trace["encode_prompt_calls"][0]["prompt"],
            "Stylized Game Prop (2D)., warm carved cedar wood; crisp fibers.",
        )
        self.assertEqual(
            trace["encode_prompt_calls"][1]["prompt"],
            "Stylized Game Prop (2D)., polished silver steel; clean bevel.",
        )
        self.assertEqual(trace["encode_prompt_calls"][0]["negative_prompt"], "blurry, watermark.")
        self.assertEqual(trace["encode_prompt_calls"][1]["negative_prompt"], "blurry, watermark.")


class TestLiveStubAndGpuServerJapaneseWiring(unittest.TestCase):
    def test_live_http_stub_server_japanese_prompts_blank_fallback_negation_and_english(self) -> None:
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # 1) 3-material Japanese request including blank-prompt name fallback & negation
            req_jp = _make_striped_request(
                [
                    ("mat_lace", "花柄のレース", "", "#FFD4D4"),
                    ("mat_wood", "木", "木目の彫刻", "#8B5A2B"),
                    ("mat_cloth", "布", "無地のピンクの布、装飾なし", "#F5C2C2"),
                ],
                global_prompt="",
                negative_prompt="",
                mode="preview",
                steps=4,
                strength=0.55,
                guidance_scale=1.5,
            )
            payload_jp = {
                "request_id": "http-jp-wire-1",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": req_jp.image.to_base64(),
                "global_prompt": "",
                "negative_prompt": "",
                "materials": [
                    {
                        "id": m.id,
                        "name": m.name,
                        "prompt": m.prompt,
                        "color": m.color,
                        "palette_colors": list(m.palette_colors),
                        "opacity": m.opacity,
                        "mask_png_base64": m.mask_image.to_base64(),
                    }
                    for m in req_jp.materials
                ],
                "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
            }
            st1, body1 = _http_request(base_url, "POST", "/generate", body=payload_jp)
            self.assertEqual(st1, 200, f"Unexpected HTTP error: {body1}")
            resp1 = parse_generate_response(body1)
            aset1 = resp1.applied_settings

            self.assertEqual(aset1["active_material_ids"], ["mat_lace", "mat_wood", "mat_cloth"])
            self.assertEqual(aset1["regional_conditioning_strategy"], "regional_multidiffusion")
            self.assertTrue(aset1["negative_prompt_applied"])
            self.assertTrue(aset1["prompt_i18n"]["translated"])
            self.assertTrue(aset1["prompt_i18n"]["materials"]["mat_lace"]["used_name_fallback"])
            self.assertEqual(aset1["prompt_i18n"]["materials"]["mat_lace"]["original"], "花柄のレース")
            self.assertIn("floral", aset1["material_prompts_applied"]["mat_lace"].lower())
            self.assertIn("wood grain", aset1["material_prompts_applied"]["mat_wood"].lower())
            self.assertIn("unpatterned", aset1["material_prompts_applied"]["mat_cloth"].lower())
            self.assertIn("ornate decoration", aset1["material_negative_prompts_applied"]["mat_cloth"].lower())
            self.assertNotIn("mat_lace", aset1["material_negative_prompts_applied"])
            # Transparent corner & straight alpha preserved
            self.assertEqual(resp1.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(resp1.image.pixels[3::4], req_jp.image.pixels[3::4])

            # 2) Pure English request remains lossless over HTTP
            payload_en = {
                "request_id": "http-en-wire-2",
                "layer_id": "layer_01",
                "edit_revision": 2,
                "mode": "preview",
                "image_png_base64": req_jp.image.to_base64(),
                "global_prompt": "Crisp Stylized Asset.",
                "negative_prompt": "blurry",
                "materials": [
                    {
                        "id": "mat_en",
                        "name": "Metal",
                        "prompt": "brushed chrome trim; specular rim.",
                        "color": "#B0B8C1",
                        "palette_colors": ["#B0B8C1"],
                        "opacity": 1.0,
                        "mask_png_base64": req_jp.materials[0].mask_image.to_base64(),
                    }
                ],
                "settings": {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
            }
            st2, body2 = _http_request(base_url, "POST", "/generate", body=payload_en)
            self.assertEqual(st2, 200, f"Unexpected HTTP error: {body2}")
            resp2 = parse_generate_response(body2)
            self.assertFalse(resp2.applied_settings["prompt_i18n"]["translated"])
            self.assertEqual(
                resp2.applied_settings["material_prompts_applied"]["mat_en"],
                "Crisp Stylized Asset., brushed chrome trim; specular rim.",
            )
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()


class RegionalPlanBboxParityTests(unittest.TestCase):
    def test_single_row_and_disjoint_bbox_extraction_exact(self) -> None:
        w, h = 16, 16
        px = bytearray(w * h * 4)
        m0 = bytearray(w * h)
        m1 = bytearray(w * h)
        # Single-row non-contiguous mask on y=3: x in {2, 11}
        for x in (2, 11):
            idx = 3 * w + x
            px[idx * 4 : idx * 4 + 4] = b"\x80\x40\x20\xff"
            m0[idx] = 255
        # Multi-row diagonal mask: (10, 5) and (4, 9) -> first_x > last_x
        for x, y in ((10, 5), (4, 9)):
            idx = y * w + x
            px[idx * 4 : idx * 4 + 4] = b"\x20\x60\xa0\xff"
            m1[idx] = 255

        img = RgbaImage(width=w, height=h, pixels=bytes(px))
        mats = (
            MaterialSpec(
                id="m0",
                name="Wood",
                prompt="木目",
                color="#804020",
                palette_colors=("#804020",),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(w, h, bytes(m0)),
                mask_weights=bytes(m0),
            ),
            MaterialSpec(
                id="m1",
                name="Metal",
                prompt="金属",
                color="#2060A0",
                palette_colors=("#2060A0",),
                opacity=1.0,
                mask_image=mask_weights_to_rgba_image(w, h, bytes(m1)),
                mask_weights=bytes(m1),
            ),
        )
        req = GenerateRequest(
            request_id="req-bbox-parity",
            layer_id="layer_01",
            edit_revision=1,
            mode="finish",
            image=img,
            global_prompt="",
            negative_prompt="",
            materials=mats,
            region_mask_image=None,
            region_mask_weights=None,
            reference_image=None,
            settings=GenerationSettings(steps=4, strength=0.5, guidance_scale=7.5, seed=1),
        )
        plan = build_regional_conditioning_plan(req)
        self.assertEqual(len(plan.regions), 2)
        self.assertEqual(plan.regions[0].bbox, (2, 3, 12, 4))
        self.assertEqual(plan.regions[0].pixel_count, 2)
        self.assertEqual(plan.regions[1].bbox, (4, 5, 11, 10))
        self.assertEqual(plan.regions[1].pixel_count, 2)
        self.assertEqual(plan.unassigned_pixel_count, 0)


if __name__ == "__main__":
    unittest.main()
