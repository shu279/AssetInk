"""Comprehensive unit & integration tests for SDXL Dual-CLIP `_PromptEmbedsCache`
in `DiffusersInferenceEngine` (Issues #149 / #75 / #108).

Covers:
1. `_PromptEmbedsCache` unit contracts:
   - Strict 8-tuple key `(prompt, negative_prompt, do_classifier_free_guidance,
     clip_skip, lora_signature, device_str, dtype_str, pipe_identity)`.
   - Cache hit skips `encode_prompt` on 2nd+ calls; encoding runs under `torch.inference_mode()`.
   - Cache miss on prompt, negative_prompt, CFG (`do_classifier_free_guidance`),
     `clip_skip`, `lora_signature`, device, dtype, or pipeline identity change.
   - Strict LRU eviction (`maxsize`) and `clear(reset_stats=...)`.
   - Thread safety under concurrent access + non-blocking `stats()` during slow encoding.
   - Transparent fallback on pipelines without `encode_prompt`, `TypeError` inside
     `encode_prompt`, or malformed return tuples.
2. `DiffusersInferenceEngine` end-to-end integration (mocked CUDA A100 stack):
   - Consecutive preview strokes skip redundant `CLIP-L` + `OpenCLIP-bigG` encoding.
   - Strict Diffusers kwarg contract: passes `prompt_embeds` / `pooled_prompt_embeds`
     (+ `negative_*` when `CFG > 1.0`) and never mixes raw `prompt` strings.
   - LoRA/adapter isolation: switching between LCM (`#75` `lcm_default`) and non-LCM
     (`nonlcm_karras_fast` / `nonlcm_karras_detail`) at IDENTICAL `guidance_scale=5.0`
     never serves stale embeddings, and external adapter changes miss cleanly.
   - Multi-material Latent MultiDiffusion and pixel-regional paths reuse cached embeds.
   - Transparent fallback when pipeline lacks `encode_prompt` or raises `TypeError`
     on precomputed embeds.
   - `prompt_embed_cache` summary (`hits`, `misses`, `entries`) exposed cleanly in
     `diagnostics()`, `health_snapshot()`, `prompt_embed_cache_stats()`,
     `metadata.extra`, and `applied_settings`.
   - Cache clearing via `reset_stream_state(clear_prompt_cache=True)` and CUDA OOM.
"""

from __future__ import annotations

import threading
import time
import types
import unittest
from typing import Any

from server.inference.base import GpuOutOfMemoryError, InferenceEngineConfig
from server.inference.diffusers_engine import (
    DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE,
    DiffusersInferenceEngine,
    _PromptEmbedsCache,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec


class _FakeTensor:
    """Lightweight mock tensor supporting `.to(device=..., dtype=...)` and latent ops."""

    def __init__(
        self,
        tag: str,
        *,
        device: str = "cuda",
        dtype: str = "fp32",
        shape: tuple[int, ...] = (1, 4, 8, 8),
    ) -> None:
        self.tag = tag
        self.device = str(device)
        self.dtype = str(dtype)
        self.shape = shape
        self.to_calls = 0

    def to(self, device: Any = None, dtype: Any = None) -> "_FakeTensor":
        self.to_calls += 1
        return _FakeTensor(
            self.tag,
            device=str(device) if device is not None else self.device,
            dtype=str(dtype) if dtype is not None else self.dtype,
            shape=self.shape,
        )

    def detach(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return self

    def __mul__(self, other: Any) -> "_FakeTensor":
        return self

    def __rmul__(self, other: Any) -> "_FakeTensor":
        return self

    def __truediv__(self, other: Any) -> "_FakeTensor":
        return self

    def __add__(self, other: Any) -> "_FakeTensor":
        return self

    def __radd__(self, other: Any) -> "_FakeTensor":
        return self

    def __sub__(self, other: Any) -> "_FakeTensor":
        return self

    def __rsub__(self, other: Any) -> "_FakeTensor":
        return self

    def chunk(self, chunks: int) -> tuple["_FakeTensor", ...]:
        return tuple(self for _ in range(chunks))

    def to_rgb_bytes(self) -> bytes:
        return bytes((128, 128, 128)) * (self.shape[-1] * 8 * self.shape[-2] * 8)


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


def _build_request(
    *,
    prompt: str = "stylized carved oak handle",
    negative_prompt: str = "blurry, lowres",
    mode: str = "preview",
    steps: int = 6,
    strength: float = 0.65,
    guidance_scale: float = 1.5,
    seed: int = 42,
    size: int = 64,
    materials: tuple[MaterialSpec, ...] = (),
    request_id: str = "req-clip-cache",
) -> GenerateRequest:
    px = bytes((160, 110, 70, 255)) * (size * size)
    img = RgbaImage(width=size, height=size, pixels=px)
    return GenerateRequest(
        request_id=request_id,
        layer_id="layer_01",
        edit_revision=1,
        mode=mode,
        image=img,
        global_prompt=prompt,
        negative_prompt=negative_prompt,
        materials=materials,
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


def _build_two_material_request(
    *,
    prompt: str = "stylized rpg weapon",
    negative_prompt: str = "blurry",
    guidance_scale: float = 5.0,
    mode: str = "preview",
    size: int = 64,
) -> GenerateRequest:
    m_wood = _make_rect_mask(size, size, 0, 0, size // 2, size)
    m_metal = _make_rect_mask(size, size, size // 2, 0, size, size)
    mats = (
        MaterialSpec(
            id="mat_wood",
            name="Wood",
            prompt="carved oak wood grain",
            color="#8B5A2B",
            palette_colors=("#8B5A2B",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(size, size, m_wood),
            mask_weights=m_wood,
        ),
        MaterialSpec(
            id="mat_metal",
            name="Metal",
            prompt="brushed silver steel",
            color="#B0B8C1",
            palette_colors=("#B0B8C1",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(size, size, m_metal),
            mask_weights=m_metal,
        ),
    )
    return _build_request(
        prompt=prompt,
        negative_prompt=negative_prompt,
        guidance_scale=guidance_scale,
        mode=mode,
        size=size,
        materials=mats,
    )


def _build_mock_sdxl_stack(
    *,
    has_encode_prompt: bool = True,
    reject_embeds_with_type_error: bool = False,
    encode_raises_type_error: bool = False,
    include_latent_md_components: bool = False,
    oom_on_pipe_call: int | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    state: dict[str, Any] = {
        "inference_mode_depth": 0,
        "encode_calls": [],
        "pipe_calls": [],
        "lora_enabled": False,
        "pipe_ref": None,
        "empty_cache_calls": 0,
    }

    class FakeCudaOomError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _other: "FakeEvent") -> float:
            return 4.25

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakeInferenceMode:
        def __enter__(self) -> None:
            state["inference_mode_depth"] += 1

        def __exit__(self, *args: Any) -> bool:
            state["inference_mode_depth"] -= 1
            return False

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeCudaOomError,
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 4 * 1024**3,
        memory_reserved=lambda idx=0: 5 * 1024**3,
        max_memory_allocated=lambda idx=0: 6 * 1024**3,
        max_memory_reserved=lambda idx=0: 7 * 1024**3,
        empty_cache=lambda: state.__setitem__("empty_cache_calls", state["empty_cache_calls"] + 1),
        Event=FakeEvent,
    )
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        device=lambda d: str(d),
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        Generator=FakeGenerator,
        inference_mode=FakeInferenceMode,
        no_grad=FakeInferenceMode,
        tensor=lambda data, device="cuda", dtype="bf16": _FakeTensor(
            "t", device=str(device), dtype=str(dtype)
        ),
        cat=lambda items, dim=0: _FakeTensor("cat", device="cuda", dtype="bf16"),
        randn=lambda shape, generator=None, device="cuda", dtype="bf16": _FakeTensor(
            "noise", device=str(device), dtype=str(dtype), shape=tuple(shape)
        ),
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

    class FakeScheduler:
        order = 1

        def __init__(self, name: str = "euler") -> None:
            self.config = {"name": name}
            self.timesteps = [500, 400, 300, 200, 100, 50]

        @classmethod
        def from_config(cls, cfg: Any, **kwargs: Any) -> "FakeScheduler":
            return cls(name=cfg.get("name", "euler") if isinstance(cfg, dict) else "euler")

        def set_timesteps(self, num_inference_steps: int, device: str = "cuda") -> None:
            self.timesteps = list(range(num_inference_steps, 0, -1))

        def set_begin_index(self, idx: int) -> None:
            pass

        def add_noise(self, init_latents: Any, noise: Any, timestep: Any) -> Any:
            return init_latents

        def scale_model_input(self, x: Any, t: Any) -> Any:
            return x

        def step(self, noise_pred: Any, t: Any, latents: Any, return_dict: bool = False, **kw: Any) -> tuple[Any]:
            return (latents,)

    class FakeVae:
        dtype = "bf16"
        config = types.SimpleNamespace(scaling_factor=0.13025)

        def encode(self, x: Any) -> Any:
            return types.SimpleNamespace(
                latents=_FakeTensor("lat", device="cuda", dtype="bf16", shape=(1, 4, 8, 8))
            )

        def decode(self, z: Any, return_dict: bool = False) -> tuple[Any]:
            return (_FakeTensor("dec", device="cuda", dtype="bf16", shape=(1, 3, 8, 8)),)

    class FakeUnet:
        dtype = "bf16"

        def __call__(self, *args: Any, **kwargs: Any) -> tuple[Any]:
            return (_FakeTensor("eps", device="cuda", dtype="bf16", shape=(1, 4, 8, 8)),)

    class FakePipe:
        def __init__(self) -> None:
            self.scheduler: Any = FakeScheduler()
            self._interrupt = False
            self._active_adapters: list[str] = []
            self.clip_skip: int | None = None
            if include_latent_md_components:
                self.vae = FakeVae()
                self.unet = FakeUnet()
                self.vae_scale_factor = 8
            state["pipe_ref"] = self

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
            state["lora_enabled"] = True

        def disable_lora(self) -> None:
            state["lora_enabled"] = False

        def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
            self._active_adapters = list(names)

        def get_active_adapters(self) -> list[str]:
            return list(self._active_adapters)

        def __call__(self, **kwargs: Any) -> Any:
            if reject_embeds_with_type_error and "prompt_embeds" in kwargs:
                raise TypeError("Mock pipeline does not accept precomputed prompt_embeds")
            # Enforce exact Diffusers check_inputs contract: never mix prompt & prompt_embeds!
            if "prompt" in kwargs and "prompt_embeds" in kwargs:
                raise ValueError("Cannot forward both `prompt` and `prompt_embeds`")
            if "negative_prompt" in kwargs and "negative_prompt_embeds" in kwargs:
                raise ValueError("Cannot forward both `negative_prompt` and `negative_prompt_embeds`")

            call_num = len(state["pipe_calls"]) + 1
            rec = {
                "call_num": call_num,
                "has_prompt": "prompt" in kwargs,
                "prompt": kwargs.get("prompt"),
                "has_negative_prompt": "negative_prompt" in kwargs,
                "negative_prompt": kwargs.get("negative_prompt"),
                "has_prompt_embeds": "prompt_embeds" in kwargs,
                "prompt_embeds": kwargs.get("prompt_embeds"),
                "has_pooled_prompt_embeds": "pooled_prompt_embeds" in kwargs,
                "pooled_prompt_embeds": kwargs.get("pooled_prompt_embeds"),
                "has_negative_prompt_embeds": "negative_prompt_embeds" in kwargs,
                "negative_prompt_embeds": kwargs.get("negative_prompt_embeds"),
                "has_negative_pooled_prompt_embeds": "negative_pooled_prompt_embeds" in kwargs,
                "negative_pooled_prompt_embeds": kwargs.get("negative_pooled_prompt_embeds"),
                "guidance_scale": kwargs.get("guidance_scale"),
                "lora_enabled": bool(state["lora_enabled"]),
            }
            state["pipe_calls"].append(rec)

            if oom_on_pipe_call is not None and call_num == oom_on_pipe_call:
                raise FakeCudaOomError("Simulated CUDA OOM during denoising")

            img: FakePil = kwargs["image"]
            return types.SimpleNamespace(images=[FakePil("RGB", img.size, img.tobytes())])

    if has_encode_prompt:
        def _encode_prompt(
            self: Any,
            *,
            prompt: str,
            prompt_2: str | None = None,
            device: Any = "cuda",
            num_images_per_prompt: int = 1,
            do_classifier_free_guidance: bool = True,
            negative_prompt: str | None = None,
            negative_prompt_2: str | None = None,
            clip_skip: int | None = None,
        ) -> tuple[Any, Any, Any, Any]:
            if encode_raises_type_error:
                raise TypeError("Incompatible mock encode_prompt signature")
            state["encode_calls"].append(
                {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "do_cfg": do_classifier_free_guidance,
                    "clip_skip": clip_skip,
                    "device": str(device),
                    "in_inference_mode": state["inference_mode_depth"] > 0,
                    "lora_enabled": bool(state["lora_enabled"]),
                    "adapters": list(self._active_adapters),
                }
            )
            tag = (
                f"{prompt}|{negative_prompt}|cfg={int(do_classifier_free_guidance)}|"
                f"skip={clip_skip}|lora={int(state['lora_enabled'])}|ad={tuple(self._active_adapters)}"
            )
            pe = _FakeTensor(f"pe:{tag}", device=str(device), dtype="fp32")
            ppe = _FakeTensor(f"ppe:{tag}", device=str(device), dtype="fp32")
            if do_classifier_free_guidance:
                npe: Any = _FakeTensor(f"npe:{tag}", device=str(device), dtype="fp32")
                nppe: Any = _FakeTensor(f"nppe:{tag}", device=str(device), dtype="fp32")
            else:
                npe = None
                nppe = None
            return (pe, npe, ppe, nppe)

        FakePipe.encode_prompt = _encode_prompt  # type: ignore[attr-defined]

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakePipe,
        EulerDiscreteScheduler=FakeScheduler,
        EulerAncestralDiscreteScheduler=FakeScheduler,
        DPMSolverMultistepScheduler=FakeScheduler,
        DDIMScheduler=FakeScheduler,
        LCMScheduler=FakeScheduler,
    )
    return fake_torch, fake_diffusers, fake_pil, state


# ---------------------------------------------------------------------------
# 1. Standalone `_PromptEmbedsCache` Unit Tests
# ---------------------------------------------------------------------------


class TestPromptEmbedsCacheUnit(unittest.TestCase):
    def _make_torch_and_pipe(self, *, encode_delay_s: float = 0.0) -> tuple[Any, Any, dict[str, Any]]:
        trace: dict[str, Any] = {"inference_depth": 0, "calls": []}

        class _InfMode:
            def __enter__(self) -> None:
                trace["inference_depth"] += 1

            def __exit__(self, *args: Any) -> bool:
                trace["inference_depth"] -= 1
                return False

        fake_torch = types.SimpleNamespace(
            inference_mode=_InfMode,
            device=lambda d: str(d),
        )

        class _Pipe:
            def encode_prompt(
                self,
                *,
                prompt: str,
                negative_prompt: str | None = None,
                do_classifier_free_guidance: bool = True,
                clip_skip: int | None = None,
                device: Any = "cuda",
                **kwargs: Any,
            ) -> tuple[Any, Any, Any, Any]:
                if encode_delay_s > 0:
                    time.sleep(encode_delay_s)
                trace["calls"].append(
                    {
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "do_cfg": do_classifier_free_guidance,
                        "clip_skip": clip_skip,
                        "device": str(device),
                        "in_inference_mode": trace["inference_depth"] > 0,
                    }
                )
                t = f"{prompt}|{negative_prompt}|{do_classifier_free_guidance}|{clip_skip}"
                pe = _FakeTensor(f"pe:{t}", device=str(device), dtype="fp32")
                ppe = _FakeTensor(f"ppe:{t}", device=str(device), dtype="fp32")
                npe = _FakeTensor(f"npe:{t}", device=str(device), dtype="fp32") if do_classifier_free_guidance else None
                nppe = _FakeTensor(f"nppe:{t}", device=str(device), dtype="fp32") if do_classifier_free_guidance else None
                return (pe, npe, ppe, nppe)

        return fake_torch, _Pipe(), trace

    def test_01_hit_skips_encode_prompt_runs_under_inference_mode_and_casts_dtype(self) -> None:
        fake_torch, pipe, trace = self._make_torch_and_pipe()
        cache = _PromptEmbedsCache(maxsize=DEFAULT_PROMPT_EMBED_CACHE_MAXSIZE, torch_module=fake_torch)

        e1 = cache.get_or_encode(
            pipe,
            prompt="carved oak handle",
            negative_prompt="blurry",
            do_classifier_free_guidance=True,
            clip_skip=None,
            lora_signature=("lcm", True),
            device="cuda",
            dtype="bf16",
            torch_dtype="bf16",
        )
        self.assertIsNotNone(e1)
        assert e1 is not None
        self.assertIsInstance(e1, tuple)
        self.assertEqual(len(e1), 4)
        self.assertTrue(trace["calls"][0]["in_inference_mode"])
        self.assertEqual(e1.prompt_embeds.dtype, "bf16")
        self.assertEqual(e1.negative_prompt_embeds.dtype, "bf16")
        self.assertEqual(e1.pooled_prompt_embeds.dtype, "bf16")
        self.assertEqual(e1.negative_pooled_prompt_embeds.dtype, "bf16")

        # 2nd call with canonicalized dtype ("torch.bfloat16" == "bf16") hits and skips encode_prompt
        e2 = cache.get_or_encode(
            pipe,
            prompt="carved oak handle",
            negative_prompt="blurry",
            do_classifier_free_guidance=True,
            clip_skip=None,
            lora_signature=("lcm", True),
            device="CUDA",
            dtype="torch.bfloat16",
            torch_dtype="bf16",
        )
        self.assertIs(e2, e1)
        self.assertEqual(len(trace["calls"]), 1)
        self.assertEqual(
            cache.stats(),
            {
                "hits": 1,
                "misses": 1,
                "entries": 1,
                "maxsize": 32,
                "fallbacks": 0,
                "evictions": 0,
            },
        )

    def test_02_strict_8_tuple_key_misses_on_every_axis_change(self) -> None:
        fake_torch, pipe_a, trace = self._make_torch_and_pipe()
        _, pipe_b, trace_b = self._make_torch_and_pipe()
        cache = _PromptEmbedsCache(maxsize=32, torch_module=fake_torch)

        base = dict(
            prompt="wood grain",
            negative_prompt="blurry",
            do_classifier_free_guidance=True,
            clip_skip=None,
            lora_signature=(True, ("lcm", 1.0)),
            device="cuda:0",
            dtype="bf16",
        )
        # Baseline miss #1
        cache.get_or_encode(pipe_a, **base)
        self.assertEqual(cache.stats()["misses"], 1)

        # Each axis change must miss cleanly:
        mutations: list[tuple[str, Any, dict[str, Any]]] = [
            ("prompt", pipe_a, {**base, "prompt": "brushed steel"}),
            ("negative_prompt", pipe_a, {**base, "negative_prompt": "watermark"}),
            ("do_cfg", pipe_a, {**base, "do_classifier_free_guidance": False}),
            ("clip_skip", pipe_a, {**base, "clip_skip": 2}),
            ("lora_signature", pipe_a, {**base, "lora_signature": (False, ())}),
            ("device_str", pipe_a, {**base, "device": "cuda:1"}),
            ("dtype_str", pipe_a, {**base, "dtype": "fp16"}),
            ("pipe_identity", pipe_b, dict(base)),
        ]
        for idx, (label, target_pipe, kw) in enumerate(mutations, start=2):
            with self.subTest(axis=label):
                out = cache.get_or_encode(target_pipe, **kw)
                self.assertIsNotNone(out)
                self.assertEqual(cache.stats()["misses"], idx)
                self.assertEqual(cache.stats()["hits"], 0)
                self.assertEqual(cache.stats()["entries"], idx)

        # Verify clip_skip=2 was forwarded to encode_prompt
        clip_skip_calls = [c for c in trace["calls"] if c["clip_skip"] == 2]
        self.assertEqual(len(clip_skip_calls), 1)
        self.assertEqual(len(trace_b["calls"]), 1)

        # Re-requesting baseline hits immediately
        cache.get_or_encode(pipe_a, **base)
        self.assertEqual(cache.stats()["hits"], 1)

    def test_03_lru_eviction_bounds_and_validation(self) -> None:
        for bad in (0, -1, True, False, "8"):
            with self.assertRaises(ValueError):
                _PromptEmbedsCache(maxsize=bad)  # type: ignore[arg-type]

        fake_torch, pipe, trace = self._make_torch_and_pipe()
        cache = _PromptEmbedsCache(maxsize=2, torch_module=fake_torch)

        e_a = cache.get_or_encode(pipe, prompt="A")
        e_b = cache.get_or_encode(pipe, prompt="B")
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertEqual(cache.stats()["evictions"], 0)

        # Access A so A becomes MRU and B becomes LRU
        self.assertIs(cache.get_or_encode(pipe, prompt="A"), e_a)
        self.assertEqual(cache.stats()["hits"], 1)

        # Insert C -> must evict B, keeping A and C
        e_c = cache.get_or_encode(pipe, prompt="C")
        self.assertIsNotNone(e_c)
        self.assertEqual(cache.stats()["entries"], 2)
        self.assertEqual(cache.stats()["evictions"], 1)
        self.assertEqual(len(trace["calls"]), 3)

        # A must still be a HIT; B must MISS (and evict C)
        self.assertIs(cache.get_or_encode(pipe, prompt="A"), e_a)
        self.assertEqual(cache.stats()["hits"], 2)
        self.assertEqual(len(trace["calls"]), 3)

        e_b2 = cache.get_or_encode(pipe, prompt="B")
        self.assertIsNot(e_b2, e_b)
        self.assertEqual(len(trace["calls"]), 4)
        self.assertEqual(cache.stats()["evictions"], 2)
        self.assertEqual(cache.stats()["entries"], 2)

        # clear(reset_stats=False) preserves counters; reset_stats=True zeroes counters
        cleared = cache.clear(reset_stats=False)
        self.assertEqual(cleared, 2)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["hits"], 2)
        self.assertEqual(cache.stats()["misses"], 4)

        cache.clear(reset_stats=True)
        self.assertEqual(cache.stats()["hits"], 0)
        self.assertEqual(cache.stats()["misses"], 0)
        self.assertEqual(cache.stats()["evictions"], 0)

    def test_04_thread_safety_and_nonblocking_stats_during_slow_encode(self) -> None:
        fake_torch, pipe, trace = self._make_torch_and_pipe()
        cache = _PromptEmbedsCache(maxsize=4, torch_module=fake_torch)
        prompts = [f"prompt-{i}" for i in range(6)]
        num_threads = 16
        iters_per_thread = 30
        barrier = threading.Barrier(num_threads)
        errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for step in range(iters_per_thread):
                    p = prompts[(tid + step) % len(prompts)]
                    res = cache.get_or_encode(
                        pipe,
                        prompt=p,
                        negative_prompt="blurry",
                        do_classifier_free_guidance=(step % 2 == 0),
                        lora_signature=("lcm", step % 2 == 0),
                    )
                    assert res is not None and len(res) == 4
                    st = cache.stats()
                    assert 0 <= st["entries"] <= 4
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(errors, [])
        stats = cache.stats()
        self.assertEqual(stats["hits"] + stats["misses"], num_threads * iters_per_thread)
        self.assertEqual(stats["misses"], len(trace["calls"]))
        self.assertLessEqual(stats["entries"], 4)
        self.assertGreater(stats["hits"], 0)

        # Non-blocking stats() check while another thread is inside a slow encode_prompt
        slow_torch, slow_pipe, _ = self._make_torch_and_pipe(encode_delay_s=0.35)
        slow_cache = _PromptEmbedsCache(maxsize=4, torch_module=slow_torch)
        started = threading.Event()
        orig_encode = slow_pipe.encode_prompt

        def _signaling_encode(**kw: Any) -> Any:
            started.set()
            return orig_encode(**kw)

        slow_pipe.encode_prompt = _signaling_encode  # type: ignore[method-assign]
        t_slow = threading.Thread(
            target=lambda: slow_cache.get_or_encode(slow_pipe, prompt="heavy-encode"),
            daemon=True,
        )
        t_slow.start()
        self.assertTrue(started.wait(timeout=3.0))

        t0 = time.perf_counter()
        snap = slow_cache.stats()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(elapsed_ms, 50.0, f"stats() blocked for {elapsed_ms:.2f}ms")
        self.assertEqual(snap["entries"], 0)
        t_slow.join(timeout=5.0)
        self.assertEqual(slow_cache.stats()["entries"], 1)

    def test_05_fallback_without_encode_prompt_or_bad_return(self) -> None:
        cache = _PromptEmbedsCache(maxsize=4)

        # 1) Pipeline without encode_prompt
        bare_pipe = types.SimpleNamespace()
        self.assertIsNone(cache.get_or_encode(bare_pipe, prompt="hello"))
        self.assertEqual(cache.stats()["fallbacks"], 1)

        # 2) Pipeline whose encode_prompt raises TypeError
        bad_sig_pipe = types.SimpleNamespace(
            encode_prompt=lambda **kw: (_ for _ in ()).throw(TypeError("bad kwarg"))
        )
        self.assertIsNone(cache.get_or_encode(bad_sig_pipe, prompt="hello"))
        self.assertEqual(cache.stats()["fallbacks"], 2)

        # 3) Pipeline returning non-4-tuple
        short_pipe = types.SimpleNamespace(encode_prompt=lambda **kw: ("only", "two"))
        self.assertIsNone(cache.get_or_encode(short_pipe, prompt="hello"))
        self.assertEqual(cache.stats()["fallbacks"], 3)

        # 4) Pipeline returning None negative embeds when do_cfg=True
        missing_neg_pipe = types.SimpleNamespace(
            encode_prompt=lambda **kw: ("pe", None, "ppe", None)
        )
        self.assertIsNone(
            cache.get_or_encode(missing_neg_pipe, prompt="hello", do_classifier_free_guidance=True)
        )
        self.assertEqual(cache.stats()["fallbacks"], 4)
        self.assertEqual(cache.stats()["entries"], 0)


# ---------------------------------------------------------------------------
# 2. `DiffusersInferenceEngine` End-to-End Integration Tests
# ---------------------------------------------------------------------------


class TestDiffusersEnginePromptEmbedCache(unittest.TestCase):
    def _make_engine(
        self,
        *,
        use_prompt_cache: bool = True,
        prompt_embed_cache_maxsize: int = 32,
        has_encode_prompt: bool = True,
        reject_embeds_with_type_error: bool = False,
        encode_raises_type_error: bool = False,
        include_latent_md_components: bool = False,
        regional_strategy: str = "pixel",
        oom_on_pipe_call: int | None = None,
    ) -> tuple[DiffusersInferenceEngine, dict[str, Any]]:
        ft, fd, fp, state = _build_mock_sdxl_stack(
            has_encode_prompt=has_encode_prompt,
            reject_embeds_with_type_error=reject_embeds_with_type_error,
            encode_raises_type_error=encode_raises_type_error,
            include_latent_md_components=include_latent_md_components,
            oom_on_pipe_call=oom_on_pipe_call,
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                regional_strategy=regional_strategy,
                use_prompt_cache=use_prompt_cache,
                use_preview_tiny_vae=False,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            prompt_embed_cache_maxsize=prompt_embed_cache_maxsize,
        )
        eng.load()
        return eng, state

    def test_01_repeated_preview_strokes_hit_cache_and_pass_embeds_only(self) -> None:
        eng, state = self._make_engine()
        req = _build_request(prompt="painted oak shield", negative_prompt="blurry", guidance_scale=1.5)

        for i in range(6):
            out = eng.generate(req, cancel_event=threading.Event())
            pe_cache = out.applied_settings["prompt_embed_cache"]
            self.assertTrue(pe_cache["enabled"])
            self.assertEqual(pe_cache["misses"], 1)
            self.assertEqual(pe_cache["hits"], i)
            self.assertEqual(pe_cache["entries"], 1)

        # Dual-CLIP encode_prompt ran strictly ONCE across 6 strokes, under inference_mode!
        self.assertEqual(len(state["encode_calls"]), 1)
        self.assertTrue(state["encode_calls"][0]["in_inference_mode"])

        # Every pipe(...) call received precomputed embeds + negative embeds and NO raw prompt strings
        self.assertEqual(len(state["pipe_calls"]), 6)
        first_pe = state["pipe_calls"][0]["prompt_embeds"]
        for call in state["pipe_calls"]:
            self.assertFalse(call["has_prompt"])
            self.assertFalse(call["has_negative_prompt"])
            self.assertTrue(call["has_prompt_embeds"])
            self.assertTrue(call["has_pooled_prompt_embeds"])
            self.assertTrue(call["has_negative_prompt_embeds"])
            self.assertTrue(call["has_negative_pooled_prompt_embeds"])
            self.assertIs(call["prompt_embeds"], first_pe)

        # Diagnostics & health_snapshot expose identical live stats cleanly
        for snap in (eng.diagnostics(), eng.health_snapshot()):
            self.assertIn("prompt_embed_cache", snap)
            summary = snap["prompt_embed_cache"]
            self.assertEqual(summary["hits"], 5)
            self.assertEqual(summary["misses"], 1)
            self.assertEqual(summary["entries"], 1)
            self.assertEqual(summary["maxsize"], 32)
            self.assertTrue(summary["enabled"])

    def test_02_miss_on_prompt_neg_prompt_cfg_and_lora_preset_switch_at_same_cfg(self) -> None:
        eng, state = self._make_engine()

        # 1) LCM preview at CFG=5.0 (LoRA ON) -> miss #1
        r_lcm_cfg5 = _build_request(prompt="carved oak", negative_prompt="blurry", guidance_scale=5.0)
        eng.generate(r_lcm_cfg5, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(len(state["encode_calls"]), 1)
        self.assertTrue(state["encode_calls"][0]["lora_enabled"])

        # 2) Non-LCM Karras fast at EXACT SAME CFG=5.0 (LoRA OFF) -> MUST MISS #2!
        eng.generate(r_lcm_cfg5, cancel_event=threading.Event(), preview_preset="nonlcm_karras_fast")
        self.assertEqual(len(state["encode_calls"]), 2)
        self.assertFalse(state["encode_calls"][1]["lora_enabled"])
        self.assertIsNot(
            state["pipe_calls"][0]["prompt_embeds"],
            state["pipe_calls"][1]["prompt_embeds"],
        )

        # 3) Non-LCM Karras detail (also LoRA OFF, CFG=5.0) -> HIT #1!
        eng.generate(r_lcm_cfg5, cancel_event=threading.Event(), preview_preset="nonlcm_karras_detail")
        self.assertEqual(len(state["encode_calls"]), 2)
        self.assertIs(
            state["pipe_calls"][1]["prompt_embeds"],
            state["pipe_calls"][2]["prompt_embeds"],
        )

        # 4) Back to LCM preview at CFG=5.0 -> HIT #2!
        eng.generate(r_lcm_cfg5, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(len(state["encode_calls"]), 2)
        self.assertIs(
            state["pipe_calls"][0]["prompt_embeds"],
            state["pipe_calls"][3]["prompt_embeds"],
        )

        # 5) Prompt change -> MISS #3
        r_new_prompt = _build_request(prompt="polished silver", negative_prompt="blurry", guidance_scale=5.0)
        eng.generate(r_new_prompt, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(len(state["encode_calls"]), 3)

        # 6) Negative prompt change -> MISS #4
        r_new_neg = _build_request(prompt="polished silver", negative_prompt="watermark", guidance_scale=5.0)
        eng.generate(r_new_neg, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(len(state["encode_calls"]), 4)

        # 7) CFG disabled (guidance_scale=1.0 -> do_cfg=False) -> MISS #5, no negative_* embeds passed!
        r_nocfg = _build_request(prompt="polished silver", negative_prompt="watermark", guidance_scale=1.0)
        eng.generate(r_nocfg, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(len(state["encode_calls"]), 5)
        last_call = state["pipe_calls"][-1]
        self.assertTrue(last_call["has_prompt_embeds"])
        self.assertTrue(last_call["has_pooled_prompt_embeds"])
        self.assertFalse(last_call["has_negative_prompt_embeds"])
        self.assertFalse(last_call["has_negative_pooled_prompt_embeds"])

        # 8) External adapter change on pipe -> MISS #6
        pipe = state["pipe_ref"]
        assert pipe is not None
        pipe._active_adapters = ["custom_style_lora"]
        eng.generate(r_nocfg, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(len(state["encode_calls"]), 6)

        stats = eng.prompt_embed_cache_stats()
        self.assertEqual(stats["misses"], 6)
        self.assertEqual(stats["hits"], 2)
        self.assertEqual(stats["entries"], 6)

    def test_03_latent_multidiffusion_and_pixel_regional_share_prompt_cache(self) -> None:
        # A) Latent MultiDiffusion: 2 materials -> 2 misses on stroke 1, 2 hits on stroke 2
        eng_md, state_md = self._make_engine(
            include_latent_md_components=True,
            regional_strategy="latent_multidiffusion",
        )
        req_md = _build_two_material_request(guidance_scale=5.0)
        out1 = eng_md.generate(req_md, cancel_event=threading.Event())
        self.assertEqual(out1.applied_settings["regional_conditioning_strategy"], "latent_multidiffusion")
        self.assertEqual(len(state_md["encode_calls"]), 2)
        self.assertEqual(out1.applied_settings["prompt_embed_cache"]["misses"], 2)
        self.assertEqual(out1.applied_settings["prompt_embed_cache"]["hits"], 0)

        out2 = eng_md.generate(req_md, cancel_event=threading.Event())
        self.assertEqual(len(state_md["encode_calls"]), 2)
        self.assertEqual(out2.applied_settings["prompt_embed_cache"]["misses"], 2)
        self.assertEqual(out2.applied_settings["prompt_embed_cache"]["hits"], 2)

        # B) Pixel regional: 2 materials -> 2 misses on stroke 1, 2 hits on stroke 2
        eng_px, state_px = self._make_engine(regional_strategy="pixel")
        out_px1 = eng_px.generate(req_md, cancel_event=threading.Event())
        self.assertEqual(len(state_px["encode_calls"]), 2)
        self.assertEqual(out_px1.applied_settings["prompt_embed_cache"]["misses"], 2)
        out_px2 = eng_px.generate(req_md, cancel_event=threading.Event())
        self.assertEqual(len(state_px["encode_calls"]), 2)
        self.assertEqual(out_px2.applied_settings["prompt_embed_cache"]["hits"], 2)

    def test_04_transparent_fallback_without_encode_prompt_and_on_type_error(self) -> None:
        # 1) Pipeline without encode_prompt -> raw string invocation succeeds cleanly
        eng_no_enc, state_no_enc = self._make_engine(has_encode_prompt=False)
        req = _build_request(prompt="wooden shield", negative_prompt="blurry", guidance_scale=5.0)
        out = eng_no_enc.generate(req, cancel_event=threading.Event())
        self.assertEqual(out.image.width, 64)
        self.assertEqual(len(state_no_enc["pipe_calls"]), 1)
        self.assertTrue(state_no_enc["pipe_calls"][0]["has_prompt"])
        self.assertFalse(state_no_enc["pipe_calls"][0]["has_prompt_embeds"])
        self.assertEqual(state_no_enc["pipe_calls"][0]["prompt"], "wooden shield")
        self.assertEqual(state_no_enc["pipe_calls"][0]["negative_prompt"], "blurry")
        self.assertEqual(eng_no_enc.prompt_embed_cache_stats()["entries"], 0)
        self.assertEqual(eng_no_enc.prompt_embed_cache_stats()["fallbacks"], 1)

        # 2) Pipeline whose __call__ raises TypeError on precomputed embeds -> transparent retry!
        eng_te, state_te = self._make_engine(
            has_encode_prompt=True,
            reject_embeds_with_type_error=True,
        )
        out_te1 = eng_te.generate(req, cancel_event=threading.Event())
        self.assertEqual(out_te1.image.width, 64)
        self.assertEqual(len(state_te["encode_calls"]), 1)
        self.assertEqual(len(state_te["pipe_calls"]), 1)
        self.assertTrue(state_te["pipe_calls"][0]["has_prompt"])
        self.assertFalse(state_te["pipe_calls"][0]["has_prompt_embeds"])
        self.assertGreaterEqual(eng_te.prompt_embed_cache_stats()["fallbacks"], 1)

        # 2nd call skips encode_prompt directly because pipe was marked embeds-unsupported
        out_te2 = eng_te.generate(req, cancel_event=threading.Event())
        self.assertEqual(out_te2.image.width, 64)
        self.assertEqual(len(state_te["encode_calls"]), 1)
        self.assertEqual(len(state_te["pipe_calls"]), 2)
        self.assertTrue(state_te["pipe_calls"][1]["has_prompt"])

        # 3) Pipeline whose encode_prompt itself raises TypeError -> transparent string fallback!
        eng_enc_te, state_enc_te = self._make_engine(
            has_encode_prompt=True,
            encode_raises_type_error=True,
        )
        out_enc_te = eng_enc_te.generate(req, cancel_event=threading.Event())
        self.assertEqual(out_enc_te.image.width, 64)
        self.assertTrue(state_enc_te["pipe_calls"][0]["has_prompt"])
        self.assertFalse(state_enc_te["pipe_calls"][0]["has_prompt_embeds"])
        self.assertEqual(eng_enc_te.prompt_embed_cache_stats()["fallbacks"], 1)

    def test_05_reset_stream_state_oom_cleanup_and_disabled_config(self) -> None:
        eng, state = self._make_engine(oom_on_pipe_call=3)
        req = _build_request(prompt="crystal orb", negative_prompt="blurry", guidance_scale=5.0)

        eng.generate(req, cancel_event=threading.Event())
        self.assertEqual(eng.prompt_embed_cache_stats()["entries"], 1)

        # reset_stream_state(clear_prompt_cache=False) preserves cache
        eng.reset_stream_state(reason="pen_up_final", clear_prompt_cache=False)
        self.assertEqual(eng.prompt_embed_cache_stats()["entries"], 1)

        # reset_stream_state(clear_prompt_cache=True) clears entries cleanly
        res_reset = eng.reset_stream_state(reason="project_switch", clear_prompt_cache=True)
        self.assertTrue(res_reset["cleared_prompt_cache"])
        self.assertEqual(res_reset["cleared_prompt_cache_entries"], 1)
        self.assertEqual(eng.prompt_embed_cache_stats()["entries"], 0)

        # Re-populate on call #2, then hit CUDA OOM on call #3 -> cache cleared automatically!
        eng.generate(req, cancel_event=threading.Event())
        self.assertEqual(eng.prompt_embed_cache_stats()["entries"], 1)
        with self.assertRaises(GpuOutOfMemoryError):
            eng.generate(req, cancel_event=threading.Event())
        self.assertEqual(eng.prompt_embed_cache_stats()["entries"], 0)
        self.assertGreaterEqual(state["empty_cache_calls"], 1)

        # Disabled prompt cache via config
        eng_off, state_off = self._make_engine(use_prompt_cache=False)
        self.assertIsNone(eng_off.prompt_embed_cache)
        out_off = eng_off.generate(req, cancel_event=threading.Event())
        self.assertFalse(out_off.applied_settings["prompt_cache_enabled"])
        self.assertIsNone(out_off.applied_settings["prompt_cache_stats"])
        self.assertFalse(out_off.applied_settings["prompt_embed_cache"]["enabled"])
        self.assertEqual(len(state_off["encode_calls"]), 0)
        self.assertTrue(state_off["pipe_calls"][0]["has_prompt"])
        self.assertFalse(eng_off.diagnostics()["prompt_embed_cache"]["enabled"])
        self.assertFalse(eng_off.metadata.extra["prompt_embed_cache"]["enabled"])  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
