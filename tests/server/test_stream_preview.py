"""Unit tests for Issue #108 SDXL StreamDiffusion adapter & A/B/C replay harness.

Zero third-party dependencies required (runs with Python 3.12 stdlib):
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests/server/test_stream_preview.py -v
"""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any

from experiments.compare_streamdiffusion_live import (
    StreamLiveBenchmarkConfig,
    main as stream_live_cli_main,
    run_streamdiffusion_live_benchmark,
)
from experiments.png_utils import read_png_file
from experiments.sdxl_baseline import EXIT_OK, EXIT_VALIDATION_ERROR
from server.inference.base import GpuPolicyError
from server.inference.latent_multidiffusion import LatentRegionSpec
from server.inference.stream_preview import (
    CONDITION_A_POLL_5S,
    CONDITION_B_LOW_LATENCY_SDXL,
    CONDITION_C_STREAM_BATCH,
    LatestFrameReplayRunner,
    ReplaySchedulerConfig,
    SdxlAddedCondCache,
    SdxlStreamBatchConfig,
    SdxlStreamBatchEngine,
    StreamConditioningRequest,
    StreamFrameInput,
    build_sdxl_added_cond_kwargs,
    build_stroke_history,
    check_stream_conditioning_support,
    compute_rgb_region_diff,
    compute_stream_t_index_list,
    cosine_similarity_rgb,
    probe_external_streamdiffusion,
    _Canvas,
    _NP,
    _snapshot_canvas_rgba,
)


# ---------------------------------------------------------------------------
# Lightweight pure-Python FakeTensor & mocked CUDA Diffusers SDXL environment
# ---------------------------------------------------------------------------


def _shape_of(nested: Any) -> tuple[int, ...]:
    if isinstance(nested, list):
        if not nested:
            return (0,)
        return (len(nested),) + _shape_of(nested[0])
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


def _zeros_nested(shape: tuple[int, ...], fill: float = 0.0) -> Any:
    if len(shape) == 1:
        return [fill for _ in range(shape[0])]
    return [_zeros_nested(shape[1:], fill) for _ in range(shape[0])]


class FakeTensor:
    """Minimal recursive-list tensor tracking exact device, dtype, shape, and math."""

    def __init__(self, data: Any, *, device: str = "cuda", dtype: str = "bf16") -> None:
        self.data = data
        self.device = str(device)
        self.dtype = str(dtype)
        self.shape = _shape_of(data)

    def to(self, device: Any = None, dtype: Any = None) -> "FakeTensor":
        return FakeTensor(
            _map_nested(self.data, lambda x: float(x)),
            device=str(device) if device is not None else self.device,
            dtype=str(dtype) if dtype is not None else self.dtype,
        )

    def detach(self) -> "FakeTensor":
        return self

    def float(self) -> "FakeTensor":
        return FakeTensor(self.data, device=self.device, dtype="fp32")

    def cpu(self) -> "FakeTensor":
        return FakeTensor(self.data, device="cpu", dtype=self.dtype)

    def item(self) -> float:
        cur = self.data
        while isinstance(cur, list):
            cur = cur[0]
        return float(cur)

    def mean(self, dim: Any = None, keepdim: bool = False) -> "FakeTensor":
        # Channel-wise mean across (2, 3) for (B, C, H, W)
        if dim == (2, 3) and len(self.shape) == 4:
            out = []
            for b in self.data:
                ch_list = []
                for c in b:
                    vals = [v for row in c for v in row]
                    m = sum(vals) / max(1, len(vals))
                    ch_list.append([[m]] if keepdim else m)
                out.append(ch_list)
            return FakeTensor(out, device=self.device, dtype=self.dtype)
        return self

    def chunk(self, chunks: int, dim: int = 0) -> tuple["FakeTensor", ...]:
        assert dim == 0 and chunks == 2
        half = len(self.data) // 2
        return (
            FakeTensor(self.data[:half], device=self.device, dtype=self.dtype),
            FakeTensor(self.data[half:], device=self.device, dtype=self.dtype),
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: Any) -> Any:
        sub = self.data[idx]
        if isinstance(sub, list):
            return FakeTensor(sub, device=self.device, dtype=self.dtype)
        return sub

    def __add__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x + y),
            device=self.device,
            dtype=self.dtype,
        )

    def __radd__(self, other: Any) -> "FakeTensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x - y),
            device=self.device,
            dtype=self.dtype,
        )

    def __mul__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x * y),
            device=self.device,
            dtype=self.dtype,
        )

    def __rmul__(self, other: Any) -> "FakeTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x / y),
            device=self.device,
            dtype=self.dtype,
        )


def _build_fake_cuda_stream_env(
    *,
    device_name: str = "NVIDIA A100-SXM4-40GB",
    cuda_available: bool = True,
) -> tuple[types.SimpleNamespace, types.SimpleNamespace, Any, dict[str, Any]]:
    """Build mocked torch/diffusers/PIL modules that enforce SDXL added_cond_kwargs strictly."""
    trace: dict[str, Any] = {
        "encode_prompt_calls": [],
        "unet_calls": [],
        "vae_encode_vaes": [],
        "vae_decode_vaes": [],
        "pipe_calls": [],
        "taesdxl_load_count": 0,
        "lora_load_count": 0,
    }

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = int(seed)
            return self

    class FakeCudaEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, end_ev: "FakeCudaEvent") -> float:
            return 12.5

    def fake_tensor(data: Any, device: Any = "cuda", dtype: Any = "bf16") -> FakeTensor:
        return FakeTensor(data, device=str(device), dtype=str(dtype))

    def fake_cat(tensors: list[FakeTensor], dim: int = 0) -> FakeTensor:
        assert dim == 0
        merged: list[Any] = []
        for t in tensors:
            merged.extend(t.data)
        return FakeTensor(merged, device=tensors[0].device, dtype=tensors[0].dtype)

    def fake_randn(
        shape: tuple[int, ...],
        *,
        generator: Any = None,
        device: Any = "cuda",
        dtype: Any = "bf16",
    ) -> FakeTensor:
        return FakeTensor(_zeros_nested(shape, 0.05), device=str(device), dtype=str(dtype))

    torch_mod = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        long="int64",
        int64="int64",
        tensor=fake_tensor,
        cat=fake_cat,
        randn=fake_randn,
        Generator=FakeGenerator,
        device=lambda d: str(d),
        no_grad=lambda: nullcontext(),
        inference_mode=lambda: nullcontext(),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        cuda=types.SimpleNamespace(
            is_available=lambda: cuda_available,
            get_device_name=lambda idx=0: device_name,
            get_device_properties=lambda idx=0: types.SimpleNamespace(
                total_memory=40 * 1024 * 1024 * 1024
            ),
            synchronize=lambda idx=0: None,
            reset_peak_memory_stats=lambda idx=0: None,
            max_memory_allocated=lambda idx=0: 7500 * 1024 * 1024,
            max_memory_reserved=lambda idx=0: 8100 * 1024 * 1024,
            memory_allocated=lambda idx=0: 7200 * 1024 * 1024,
            empty_cache=lambda: None,
            Event=FakeCudaEvent,
        ),
    )

    class FakePilImage:
        def __init__(self, size: tuple[int, int], data: bytes) -> None:
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePilImage":
            return self

        def tobytes(self) -> bytes:
            return self._data

    pil_mod = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePilImage(size, bytes(data))
    )

    class FakeScheduler:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(timestep_scaling=10.0)
            self.timesteps = FakeTensor([999 - i * 20 for i in range(50)], device="cuda", dtype="int64")
            self.alphas_cumprod = FakeTensor(
                [max(0.01, 1.0 - (t / 1050.0)) for t in range(1000)],
                device="cpu",
                dtype="fp32",
            )
            self.order = 1

        @classmethod
        def from_config(cls, cfg: Any) -> "FakeScheduler":
            return cls()

        def set_timesteps(self, num_steps: int, device: str = "cuda") -> None:
            step = max(1, 1000 // max(1, num_steps))
            self.timesteps = FakeTensor(
                [max(1, 999 - i * step) for i in range(num_steps)],
                device=device,
                dtype="int64",
            )

        def set_begin_index(self, idx: int) -> None:
            pass

        def scale_model_input(self, sample: FakeTensor, t: Any) -> FakeTensor:
            return sample

        def add_noise(self, init_lat: FakeTensor, noise: FakeTensor, t: Any) -> FakeTensor:
            return init_lat + 0.1 * noise

        def step(self, model_out: FakeTensor, t: Any, latents: FakeTensor, return_dict: bool = False, **kw: Any) -> tuple[FakeTensor]:
            return (latents - 0.05 * model_out,)

    class FakeImageProcessor:
        def preprocess(self, pil_img: FakePilImage) -> FakeTensor:
            w, h = pil_img.size
            # Store compact deterministic summary + full size metadata on tensor
            t = FakeTensor(_zeros_nested((1, 3, h // 8, w // 8), 0.25), device="cpu", dtype="fp32")
            t._src_rgb = pil_img.tobytes()  # type: ignore[attr-defined]
            t._src_size = (w, h)  # type: ignore[attr-defined]
            return t

        def postprocess(self, decoded: FakeTensor, output_type: str = "pil") -> list[FakePilImage]:
            rgb = getattr(decoded, "_rgb_bytes", None)
            size = getattr(decoded, "_rgb_size", (64, 64))
            if rgb is None:
                w, h = size
                rgb = bytes([140, 150, 160] * (w * h))
            return [FakePilImage(size, rgb)]

    class FakeVae:
        def __init__(self, kind: str, *, dtype: str = "bf16", device: str = "cuda") -> None:
            self.kind = kind
            self.dtype = dtype
            self.device = device
            self.config = types.SimpleNamespace(scaling_factor=0.13025, shift_factor=None)

        def to(self, device: Any = None, dtype: Any = None) -> "FakeVae":
            if device is not None:
                self.device = str(device)
            if dtype is not None:
                self.dtype = str(dtype)
            return self

        def eval(self) -> "FakeVae":
            return self

        def encode(self, img_tensor: FakeTensor) -> Any:
            trace["vae_encode_vaes"].append(self.kind)
            # Compute deterministic latent keyed to input image mean
            src_rgb = getattr(img_tensor, "_src_rgb", b"\x80" * (64 * 64 * 3))
            w, h = getattr(img_tensor, "_src_size", (64, 64))
            mean_val = (sum(src_rgb[:96]) / max(1, len(src_rgb[:96]))) / 255.0
            lat = FakeTensor(_zeros_nested((1, 4, max(2, h // 8), max(2, w // 8)), mean_val), device=self.device, dtype=self.dtype)
            lat._src_rgb = src_rgb  # type: ignore[attr-defined]
            lat._src_size = (w, h)  # type: ignore[attr-defined]
            if self.kind == "taesdxl":
                return types.SimpleNamespace(latents=lat)
            return types.SimpleNamespace(
                latent_dist=types.SimpleNamespace(sample=lambda generator=None: lat)
            )

        def decode(self, latents: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            trace["vae_decode_vaes"].append(self.kind)
            b, c, lh, lw = latents.shape
            w, h = lw * 8, lh * 8
            val = int(max(0, min(255, round(latents.item() * 20.0 + 120.0))))
            out_t = FakeTensor(_zeros_nested((1, 3, lh, lw), 0.1), device=self.device, dtype=self.dtype)
            out_t._rgb_bytes = bytes([val, (val + 17) % 256, (val + 33) % 256] * (w * h))  # type: ignore[attr-defined]
            out_t._rgb_size = (w, h)  # type: ignore[attr-defined]
            return (out_t,)

    class FakeUnet:
        def __init__(self) -> None:
            self.dtype = "bf16"
            self.device = "cuda"

        def __call__(
            self,
            sample: FakeTensor,
            timestep: FakeTensor,
            *,
            encoder_hidden_states: FakeTensor,
            added_cond_kwargs: dict[str, Any] | None = None,
            return_dict: bool = False,
        ) -> tuple[FakeTensor]:
            # Strictly replicate Diffusers UNet2DConditionModel.get_aug_embed check!
            if added_cond_kwargs is None:
                raise TypeError("argument of type 'NoneType' is not iterable")
            if "text_embeds" not in added_cond_kwargs or "time_ids" not in added_cond_kwargs:
                raise ValueError("SDXL UNet requires text_embeds and time_ids in added_cond_kwargs")

            te = added_cond_kwargs["text_embeds"]
            ti = added_cond_kwargs["time_ids"]
            assert sample.shape[0] == encoder_hidden_states.shape[0] == te.shape[0] == ti.shape[0], (
                f"Batch mismatch: sample={sample.shape}, enc={encoder_hidden_states.shape}, "
                f"text_embeds={te.shape}, time_ids={ti.shape}"
            )
            trace["unet_calls"].append(
                {
                    "sample_shape": sample.shape,
                    "sample_device": sample.device,
                    "sample_dtype": sample.dtype,
                    "timestep_len": len(timestep) if isinstance(timestep, FakeTensor) else 1,
                    "enc_shape": encoder_hidden_states.shape,
                    "enc_device": encoder_hidden_states.device,
                    "enc_dtype": encoder_hidden_states.dtype,
                    "added_cond_keys": sorted(added_cond_kwargs.keys()),
                    "text_embeds_shape": te.shape,
                    "text_embeds_device": te.device,
                    "text_embeds_dtype": te.dtype,
                    "time_ids_shape": ti.shape,
                    "time_ids_device": ti.device,
                    "time_ids_dtype": ti.dtype,
                    "time_ids_first_row": list(ti.data[0]),
                }
            )
            return (sample * 0.15,)

    class FakeSdxlPipeline:
        def __init__(self) -> None:
            self.unet = FakeUnet()
            self.vae = FakeVae("full")
            self.scheduler = FakeScheduler()
            self.image_processor = FakeImageProcessor()
            self.config = types.SimpleNamespace(requires_aesthetics_score=False)
            self.vae_scale_factor = 8
            self.dtype = "bf16"
            self.device = "cuda"

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeSdxlPipeline":
            return cls()

        def to(self, device: Any = None, dtype: Any = None) -> "FakeSdxlPipeline":
            if device is not None:
                self.device = str(device)
                self.unet.device = str(device)
            if dtype is not None:
                self.dtype = str(dtype)
                self.unet.dtype = str(dtype)
            self.vae.to(device=device, dtype=dtype)
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
            trace["lora_load_count"] += 1

        def enable_lora(self) -> None:
            pass

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            pass

        def encode_prompt(
            self,
            *,
            prompt: str,
            prompt_2: Any = None,
            device: Any = "cuda",
            num_images_per_prompt: int = 1,
            do_classifier_free_guidance: bool = True,
            negative_prompt: str | None = None,
            negative_prompt_2: Any = None,
        ) -> tuple[FakeTensor, FakeTensor | None, FakeTensor, FakeTensor | None]:
            trace["encode_prompt_calls"].append(
                {"prompt": prompt, "negative_prompt": negative_prompt, "do_cfg": do_classifier_free_guidance}
            )
            # Start intentionally in fp16 to verify explicit cast to bf16!
            pe = FakeTensor(_zeros_nested((1, 4, 8), 0.2), device="cuda", dtype="fp16")
            ppe = FakeTensor(_zeros_nested((1, 8), 0.3), device="cuda", dtype="fp16")
            if do_classifier_free_guidance:
                npe = FakeTensor(_zeros_nested((1, 4, 8), -0.1), device="cuda", dtype="fp16")
                nppe = FakeTensor(_zeros_nested((1, 8), -0.2), device="cuda", dtype="fp16")
            else:
                npe = None
                nppe = None
            return (pe, npe, ppe, nppe)

        def __call__(self, **kwargs: Any) -> Any:
            trace["pipe_calls"].append(
                {
                    "vae_kind": self.vae.kind,
                    "steps": kwargs.get("num_inference_steps"),
                    "guidance_scale": kwargs.get("guidance_scale"),
                    "has_prompt_embeds": "prompt_embeds" in kwargs,
                }
            )
            img = kwargs["image"]
            return types.SimpleNamespace(images=[img])

    class FakeAutoencoderTiny:
        @classmethod
        def from_pretrained(cls, repo: str, **kwargs: Any) -> FakeVae:
            trace["taesdxl_load_count"] += 1
            return FakeVae("taesdxl", dtype=str(kwargs.get("torch_dtype", "bf16")), device="cpu")

    diffusers_mod = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakeSdxlPipeline,
        LCMScheduler=FakeScheduler,
        AutoencoderTiny=FakeAutoencoderTiny,
    )
    return torch_mod, diffusers_mod, pil_mod, trace


# ---------------------------------------------------------------------------
# 1. Tests for build_sdxl_added_cond_kwargs & SdxlAddedCondCache
# ---------------------------------------------------------------------------


class TestSdxlAddedCondKwargs(unittest.TestCase):
    def test_shapes_values_device_and_bf16_dtype(self) -> None:
        torch_mod, _, _, _ = _build_fake_cuda_stream_env()
        pos_pooled = FakeTensor([[0.5, 0.25, 0.75, 1.0]], device="cpu", dtype="fp16")
        neg_pooled = FakeTensor([[-0.5, -0.25, -0.75, -1.0]], device="cpu", dtype="fp16")

        # Non-CFG batched (L=3)
        cond_no_cfg = build_sdxl_added_cond_kwargs(
            pooled_prompt_embeds=pos_pooled,
            original_size=(1024, 1024),
            crops_coords_top_left=(16, 32),
            target_size=(512, 768),
            batch_size=3,
            do_cfg=False,
            device="cuda",
            dtype="bf16",
            torch_module=torch_mod,
        )
        self.assertEqual(sorted(cond_no_cfg.keys()), ["text_embeds", "time_ids"])
        self.assertEqual(cond_no_cfg["text_embeds"].shape, (3, 4))
        self.assertEqual(cond_no_cfg["time_ids"].shape, (3, 6))
        self.assertEqual(cond_no_cfg["text_embeds"].device, "cuda")
        self.assertEqual(cond_no_cfg["text_embeds"].dtype, "bf16")
        self.assertEqual(cond_no_cfg["time_ids"].device, "cuda")
        self.assertEqual(cond_no_cfg["time_ids"].dtype, "bf16")
        self.assertEqual(
            cond_no_cfg["time_ids"].data[0],
            [1024.0, 1024.0, 16.0, 32.0, 512.0, 768.0],
        )

        # Full CFG batched (2 * L = 6: [neg_L, pos_L])
        cond_cfg = build_sdxl_added_cond_kwargs(
            pooled_prompt_embeds=pos_pooled,
            negative_pooled_prompt_embeds=neg_pooled,
            original_size=(512, 512),
            crops_coords_top_left=(0, 0),
            target_size=(512, 512),
            batch_size=3,
            do_cfg=True,
            device="cuda",
            dtype="bf16",
            torch_module=torch_mod,
        )
        self.assertEqual(cond_cfg["text_embeds"].shape, (6, 4))
        self.assertEqual(cond_cfg["time_ids"].shape, (6, 6))
        self.assertEqual(cond_cfg["text_embeds"].data[0], [-0.5, -0.25, -0.75, -1.0])
        self.assertEqual(cond_cfg["text_embeds"].data[3], [0.5, 0.25, 0.75, 1.0])
        self.assertEqual(cond_cfg["time_ids"].data[0], [512.0, 512.0, 0.0, 0.0, 512.0, 512.0])

    def test_refiner_aesthetic_score_time_ids_and_validation(self) -> None:
        torch_mod, _, _, _ = _build_fake_cuda_stream_env()
        pos_pooled = FakeTensor([[1.0, 2.0]], device="cuda", dtype="bf16")
        neg_pooled = FakeTensor([[-1.0, -2.0]], device="cuda", dtype="bf16")
        cond = build_sdxl_added_cond_kwargs(
            pooled_prompt_embeds=pos_pooled,
            negative_pooled_prompt_embeds=neg_pooled,
            original_size=(1024, 1024),
            batch_size=2,
            do_cfg=True,
            requires_aesthetics_score=True,
            device="cuda",
            dtype="bf16",
            torch_module=torch_mod,
        )
        self.assertEqual(cond["time_ids"].shape, (4, 5))
        self.assertEqual(cond["time_ids"].data[0], [1024.0, 1024.0, 0.0, 0.0, 2.5])
        self.assertEqual(cond["time_ids"].data[2], [1024.0, 1024.0, 0.0, 0.0, 6.0])

        with self.assertRaises(ValueError):
            build_sdxl_added_cond_kwargs(
                pooled_prompt_embeds=pos_pooled,
                negative_pooled_prompt_embeds=None,
                original_size=(512, 512),
                do_cfg=True,
                torch_module=torch_mod,
            )
        with self.assertRaises(ValueError):
            build_sdxl_added_cond_kwargs(
                pooled_prompt_embeds=None,
                original_size=(512, 512),
                do_cfg=False,
                torch_module=torch_mod,
            )

    def test_added_cond_cache_avoids_repeated_clip_encoding(self) -> None:
        torch_mod, diffusers_mod, _, trace = _build_fake_cuda_stream_env()
        pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline()
        cache = SdxlAddedCondCache(maxsize=8, torch_module=torch_mod)

        c1 = cache.get_or_build(
            pipe,
            prompt="carved wood handle",
            negative_prompt="blurry",
            original_size=(512, 512),
            batch_size=3,
            guidance_scale=1.5,
            cfg_type="full",
            device="cuda",
            dtype="bf16",
            torch_dtype="bf16",
        )
        c2 = cache.get_or_build(
            pipe,
            prompt="carved wood handle",
            negative_prompt="blurry",
            original_size=(512, 512),
            batch_size=3,
            guidance_scale=1.5,
            cfg_type="full",
            device="cuda",
            dtype="bf16",
            torch_dtype="bf16",
        )
        self.assertIs(c1, c2)
        self.assertEqual(len(trace["encode_prompt_calls"]), 1)
        self.assertEqual(cache.stats()["hits"], 1)
        self.assertEqual(cache.stats()["misses"], 1)

        # Prompt change triggers a fresh encode
        c3 = cache.get_or_build(
            pipe,
            prompt="glass potion bottle",
            negative_prompt="blurry",
            original_size=(512, 512),
            batch_size=3,
            guidance_scale=1.5,
            cfg_type="full",
            device="cuda",
            dtype="bf16",
            torch_dtype="bf16",
        )
        self.assertIsNot(c3, c1)
        self.assertEqual(len(trace["encode_prompt_calls"]), 2)

        cache.clear()
        self.assertEqual(cache.stats()["entries"], 0)

    def test_external_streamdiffusion_probe_diagnoses_issue8_failure(self) -> None:
        # Case 1: absent package (default environment)
        absent = probe_external_streamdiffusion(pipe=None, attempt_sdxl_call=False)
        self.assertFalse(absent["compatible_with_sdxl"])
        self.assertEqual(absent["fallback_engine"], "native_sdxl_stream_batch")

        # Case 2: upstream b623251-style module omitting added_cond_kwargs
        class BrokenUpstreamStreamDiffusion:
            def __init__(self, pipe: Any, **kwargs: Any) -> None:
                self.pipe = pipe

            def prepare(self, prompt: str = "") -> None:
                pass

            def __call__(self, img: Any) -> Any:
                # Replicates exact Issue #8 failure: calling SDXL UNet with added_cond_kwargs=None
                return self.pipe.unet(
                    FakeTensor(_zeros_nested((1, 4, 2, 2), 0.1)),
                    FakeTensor([500]),
                    encoder_hidden_states=FakeTensor(_zeros_nested((1, 4, 8), 0.1)),
                    added_cond_kwargs=None,
                )

        _, diffusers_mod, _, _ = _build_fake_cuda_stream_env()
        pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline()
        fake_mod = types.SimpleNamespace(
            __version__="0.1.1-b623251",
            StreamDiffusion=BrokenUpstreamStreamDiffusion,
        )
        diag = probe_external_streamdiffusion(
            pipe=pipe,
            streamdiffusion_module=fake_mod,
            attempt_sdxl_call=True,
            sample_image="dummy",
        )
        self.assertTrue(diag["package_installed"])
        self.assertFalse(diag["compatible_with_sdxl"])
        self.assertEqual(
            diag["error_code"], "UPSTREAM_STREAMDIFFUSION_MISSING_SDXL_ADDED_COND_KWARGS"
        )
        self.assertEqual(diag["error_type"], "TypeError")
        self.assertIsNotNone(diag["failure_location"])
        self.assertIn("lineno", diag["failure_location"])


# ---------------------------------------------------------------------------
# 2. Mocked-CUDA SdxlStreamBatchEngine UNet, VAE, caching, & GPU policy tests
# ---------------------------------------------------------------------------


class TestSdxlStreamBatchEngineMockedCuda(unittest.TestCase):
    def test_unet_always_receives_added_cond_kwargs_cuda_bf16_and_caches_prompt(self) -> None:
        for cfg_type, expected_batch in (("full", 6), ("initialize", 3), ("none", 3)):
            with self.subTest(cfg_type=cfg_type):
                torch_mod, diffusers_mod, pil_mod, trace = _build_fake_cuda_stream_env()
                cfg = SdxlStreamBatchConfig(
                    backend="diffusers",
                    device="cuda",
                    dtype="bf16",
                    t_index_list=(23, 34, 45),
                    cfg_type=cfg_type,
                    guidance_scale=1.5 if cfg_type != "none" else 1.0,
                    use_taesdxl=True,
                )
                engine = SdxlStreamBatchEngine(
                    cfg,
                    torch_module=torch_mod,
                    diffusers_module=diffusers_mod,
                    pil_image_module=pil_mod,
                )
                load_info = engine.load()
                self.assertTrue(load_info["real_gpu_verified"])
                self.assertTrue(load_info["taesdxl_loaded"])
                self.assertEqual(trace["taesdxl_load_count"], 1)

                rgb = bytes([120, 140, 160] * (64 * 64))
                for rev in range(1, 5):
                    out = engine.process_frame(
                        StreamFrameInput(
                            rgb_bytes=rgb,
                            width=64,
                            height=64,
                            prompt="glass potion bottle",
                            negative_prompt="blurry",
                            project_id="proj_1",
                            layer_id="layer_01",
                            edit_revision=rev,
                        )
                    )
                    self.assertFalse(out.skipped)
                    self.assertEqual(out.vae_kind, "taesdxl")
                    self.assertEqual(out.unet_batch_size, expected_batch)
                    if rev > 1:
                        self.assertTrue(out.prompt_cache_hit)

                # Prompt encoded ONLY ONCE across all 4 frames!
                self.assertEqual(len(trace["encode_prompt_calls"]), 1)

                # Every single UNet call passed added_cond_kwargs on cuda & bf16!
                self.assertGreaterEqual(len(trace["unet_calls"]), 4)
                for call in trace["unet_calls"]:
                    self.assertEqual(call["added_cond_keys"], ["text_embeds", "time_ids"])
                    self.assertEqual(call["text_embeds_device"], "cuda")
                    self.assertEqual(call["text_embeds_dtype"], "bf16")
                    self.assertEqual(call["time_ids_device"], "cuda")
                    self.assertEqual(call["time_ids_dtype"], "bf16")
                    self.assertEqual(call["sample_device"], "cuda")
                    self.assertEqual(call["sample_dtype"], "bf16")
                    self.assertEqual(
                        call["time_ids_first_row"], [64.0, 64.0, 0.0, 0.0, 64.0, 64.0]
                    )

                # pen_up_final switches cleanly to FULL SDXL VAE & higher steps with 0 reload!
                fin = engine.run_pen_up_final(
                    StreamFrameInput(
                        rgb_bytes=rgb,
                        width=64,
                        height=64,
                        prompt="glass potion bottle",
                        negative_prompt="blurry",
                        project_id="proj_1",
                        layer_id="layer_01",
                        edit_revision=5,
                        is_pen_up=True,
                    )
                )
                self.assertEqual(fin.phase, "pen_up_final")
                self.assertEqual(fin.vae_kind, "full")
                self.assertEqual(fin.emitted_edit_revision, 5)
                self.assertEqual(trace["pipe_calls"][-1]["vae_kind"], "full")
                self.assertEqual(trace["pipe_calls"][-1]["steps"], cfg.pen_up_steps)
                self.assertEqual(trace["taesdxl_load_count"], 1)

    def test_pen_up_final_supports_multi_material_latent_multidiffusion(self) -> None:
        torch_mod, diffusers_mod, pil_mod, trace = _build_fake_cuda_stream_env()
        cfg = SdxlStreamBatchConfig(
            backend="diffusers",
            device="cuda",
            dtype="bf16",
            use_taesdxl=True,
            pen_up_steps=4,
        )
        engine = SdxlStreamBatchEngine(
            cfg,
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        engine.load()
        rgb = bytes([130, 95, 55] * (64 * 64))
        half = 64 * 32
        mask_wood = b"\xff" * half + b"\x00" * half
        mask_metal = b"\x00" * half + b"\xff" * half
        regions = (
            LatentRegionSpec(region_id="wood", prompt="oak wood grain", mask_weights=mask_wood),
            LatentRegionSpec(region_id="metal", prompt="brushed steel", mask_weights=mask_metal),
        )
        fin = engine.run_pen_up_final(
            StreamFrameInput(
                rgb_bytes=rgb,
                width=64,
                height=64,
                prompt="stylized prop",
                negative_prompt="blurry",
                project_id="proj_1",
                layer_id="layer_01",
                edit_revision=9,
                material_count=2,
                has_material_masks=True,
                latent_regions=regions,
                is_pen_up=True,
            )
        )
        self.assertEqual(fin.phase, "pen_up_final")
        self.assertEqual(fin.vae_kind, "full")
        self.assertEqual(fin.emitted_edit_revision, 9)
        self.assertEqual(trace["vae_encode_vaes"][-1], "full")
        self.assertEqual(trace["vae_decode_vaes"][-1], "full")
        self.assertGreaterEqual(len(trace["unet_calls"]), 2)

    def test_gpu_policy_rejects_non_a100_h100_gpu(self) -> None:
        torch_mod, diffusers_mod, pil_mod, _ = _build_fake_cuda_stream_env(
            device_name="NVIDIA L4"
        )
        engine = SdxlStreamBatchEngine(
            SdxlStreamBatchConfig(backend="diffusers", device="cuda"),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        with self.assertRaises(GpuPolicyError):
            engine.load()


# ---------------------------------------------------------------------------
# 3. similarity_skip=False, thin-stroke/eraser retention, dedup, reset, & C->B
# ---------------------------------------------------------------------------


class TestStreamPreviewSafetyAndInvariants(unittest.TestCase):
    def test_similarity_skip_false_preserves_thin_6th_7th_and_eraser_8th_strokes(self) -> None:
        cfg_default = SdxlStreamBatchConfig(backend="stub", device="cpu")
        self.assertFalse(cfg_default.similarity_skip)

        hist = build_stroke_history("wood_metal", size=128)
        self.assertEqual(len(hist.frames), 9)
        # Frames 6 & 7 (thin strokes) and frame 8 (eraser) have very high cosine similarity > 0.98
        f5, f6, f7, f8, f9 = hist.frames[4], hist.frames[5], hist.frames[6], hist.frames[7], hist.frames[8]
        self.assertGreater(cosine_similarity_rgb(f5.rgb_bytes, f6.rgb_bytes), 0.98)
        self.assertGreater(cosine_similarity_rgb(f6.rgb_bytes, f7.rgb_bytes), 0.98)
        self.assertGreater(cosine_similarity_rgb(f7.rgb_bytes, f8.rgb_bytes), 0.98)
        self.assertTrue(f8.is_eraser_stroke)

        # Default similarity_skip=False MUST process and reflect EVERY thin & eraser stroke!
        eng_safe = SdxlStreamBatchEngine(cfg_default)
        eng_safe.load()
        prev_in = None
        prev_out = None
        for fr in (f5, f6, f7, f8, f9):
            out = eng_safe.flush_latest_frame(
                StreamFrameInput(
                    rgb_bytes=fr.rgb_bytes,
                    width=128,
                    height=128,
                    prompt=hist.prompt,
                    negative_prompt=hist.negative_prompt,
                    project_id=hist.project_id,
                    layer_id=hist.layer_id,
                    edit_revision=fr.edit_revision,
                    stroke_kind=fr.stroke_kind,
                )
            )
            self.assertFalse(out.skipped, f"Frame {fr.frame_index} must NOT be skipped")
            self.assertEqual(out.emitted_edit_revision, fr.edit_revision)
            assert out.rgb_bytes is not None
            if prev_in is not None and prev_out is not None:
                diff = compute_rgb_region_diff(prev_in, fr.rgb_bytes, prev_out, out.rgb_bytes)
                self.assertGreater(diff["input_changed_pixels"], 0)
                self.assertTrue(
                    diff["output_retained_change"],
                    f"Output failed to reflect frame {fr.frame_index} ({fr.stroke_kind})",
                )
            prev_in = fr.rgb_bytes
            prev_out = out.rgb_bytes

        # Control check: if similarity_skip=True is forced on, frame 6 IS skipped!
        eng_skip = SdxlStreamBatchEngine(
            SdxlStreamBatchConfig(
                backend="stub",
                device="cpu",
                similarity_skip=True,
                similarity_threshold=0.98,
            )
        )
        eng_skip.load()
        out5 = eng_skip.process_frame(
            StreamFrameInput(
                rgb_bytes=f5.rgb_bytes,
                width=128,
                height=128,
                prompt=hist.prompt,
                edit_revision=5,
            )
        )
        out6 = eng_skip.process_frame(
            StreamFrameInput(
                rgb_bytes=f6.rgb_bytes,
                width=128,
                height=128,
                prompt=hist.prompt,
                edit_revision=6,
            )
        )
        self.assertFalse(out5.skipped)
        self.assertTrue(out6.skipped)
        self.assertTrue((out6.skipped_reason or "").startswith("similarity_skip:"))

    def test_edit_revision_deduplication_skips_identical_revision_only(self) -> None:
        eng = SdxlStreamBatchEngine(SdxlStreamBatchConfig(backend="stub", device="cpu"))
        eng.load()
        rgb = bytes([100, 110, 120] * (64 * 64))
        inp = StreamFrameInput(
            rgb_bytes=rgb,
            width=64,
            height=64,
            prompt="carved wood",
            project_id="p1",
            layer_id="layer_01",
            edit_revision=10,
            settings_version=1,
        )
        o1 = eng.process_frame(inp)
        o2 = eng.process_frame(inp)
        self.assertFalse(o1.skipped)
        self.assertTrue(o2.skipped)
        self.assertEqual(o2.skipped_reason, "duplicate_edit_revision")
        self.assertEqual(o2.unet_calls, 0)

        # Incrementing edit_revision MUST run even for tiny/identical bytes!
        inp_next = StreamFrameInput(
            rgb_bytes=rgb,
            width=64,
            height=64,
            prompt="carved wood",
            project_id="p1",
            layer_id="layer_01",
            edit_revision=11,
            settings_version=1,
        )
        o3 = eng.process_frame(inp_next)
        self.assertFalse(o3.skipped)
        self.assertEqual(o3.unet_calls, 1)

    def test_reset_stream_state_zero_bleed_across_project_layer_and_lifecycle(self) -> None:
        eng = SdxlStreamBatchEngine(
            SdxlStreamBatchConfig(backend="stub", device="cpu", t_index_list=(23, 34, 45))
        )
        eng.load()
        rgb_a = bytes([200, 40, 40] * (64 * 64))
        rgb_b = bytes([40, 200, 80] * (64 * 64))
        rgb_c = bytes([40, 80, 220] * (64 * 64))

        # Populate Stream Batch queue with project_alpha / layer_01
        o_a1 = eng.process_frame(
            StreamFrameInput(
                rgb_bytes=rgb_a,
                width=64,
                height=64,
                prompt="red wood",
                project_id="project_alpha",
                layer_id="layer_01",
                edit_revision=1,
            )
        )
        self.assertEqual(o_a1.project_id, "project_alpha")
        self.assertEqual(o_a1.layer_id, "layer_01")

        # Switch layer within same project -> auto-reset, zero bleed from layer_01!
        o_l2 = eng.process_frame(
            StreamFrameInput(
                rgb_bytes=rgb_b,
                width=64,
                height=64,
                prompt="green lace",
                project_id="project_alpha",
                layer_id="layer_02",
                edit_revision=1,
            )
        )
        self.assertEqual(o_l2.project_id, "project_alpha")
        self.assertEqual(o_l2.layer_id, "layer_02")
        self.assertGreater(o_l2.stream_epoch, o_a1.stream_epoch)

        # Switch to DIFFERENT project with IDENTICAL layer_01 (#93!) -> auto-reset, zero bleed!
        o_p2 = eng.process_frame(
            StreamFrameInput(
                rgb_bytes=rgb_c,
                width=64,
                height=64,
                prompt="blue glass potion",
                project_id="project_beta",
                layer_id="layer_01",
                edit_revision=1,
            )
        )
        self.assertEqual(o_p2.project_id, "project_beta")
        self.assertEqual(o_p2.layer_id, "layer_01")
        self.assertGreater(o_p2.stream_epoch, o_l2.stream_epoch)

        # Explicit lifecycle resets: stop, disconnect, manual_finish
        rec_stop = eng.reset_stream_state(reason="stop")
        self.assertEqual(rec_stop.cleared_slots, 2)
        rec_disc = eng.reset_stream_state(reason="disconnect", clear_prompt_cache=True)
        self.assertTrue(rec_disc.cleared_prompt_cache)
        rec_fin = eng.reset_stream_state(reason="manual_finish")
        self.assertEqual(rec_fin.reason, "manual_finish")

    def test_unsupported_conditioning_triggers_fallback_c_to_b(self) -> None:
        # Matrix checks
        ok = check_stream_conditioning_support(
            StreamConditioningRequest(material_count=1, guidance_scale=1.5, cfg_type="full")
        )
        self.assertTrue(ok.supported_in_condition_c)
        self.assertEqual(ok.recommended_condition, CONDITION_C_STREAM_BATCH)
        self.assertFalse(ok.fallback_triggered)

        unsupported_cases = [
            ("multi_material", StreamConditioningRequest(material_count=2, has_material_masks=True)),
            ("global_ref", StreamConditioningRequest(has_global_reference_image=True)),
            ("per_mat_ref", StreamConditioningRequest(has_per_material_reference_image=True)),
            ("lasso_mask", StreamConditioningRequest(has_region_mask=True)),
            ("controlnet", StreamConditioningRequest(has_controlnet=True)),
        ]
        for label, req in unsupported_cases:
            with self.subTest(case=label):
                rep = check_stream_conditioning_support(req)
                self.assertFalse(rep.supported_in_condition_c)
                self.assertTrue(rep.fallback_triggered)
                self.assertEqual(rep.recommended_condition, CONDITION_B_LOW_LATENCY_SDXL)
                self.assertTrue(len(rep.unsupported_reasons) >= 1)

        # Live engine automatic C -> B fallback
        eng = SdxlStreamBatchEngine(SdxlStreamBatchConfig(backend="stub", device="cpu"))
        eng.load()
        rgb = bytes([150, 120, 90] * (64 * 64))
        out = eng.process_frame(
            StreamFrameInput(
                rgb_bytes=rgb,
                width=64,
                height=64,
                prompt="wood and steel",
                material_count=2,
                has_material_masks=True,
                has_per_material_reference_image=True,
                edit_revision=3,
            )
        )
        self.assertEqual(out.phase, "condition_b_fallback")
        self.assertTrue(out.used_fallback_to_b)
        self.assertIn("UNSUPPORTED_MULTI_MATERIAL_IN_STREAM_BATCH", out.fallback_reasons)
        self.assertIn(
            "UNSUPPORTED_PER_MATERIAL_REFERENCE_IMAGE_IN_STREAM_BATCH",
            out.fallback_reasons,
        )


# ---------------------------------------------------------------------------
# 4. A vs B vs C LatestFrameReplayRunner invariants & CLI --dry-run tests
# ---------------------------------------------------------------------------


class TestReplayRunnerAndCliDryRun(unittest.TestCase):
    def test_a_vs_b_vs_c_replay_invariants_across_all_three_histories(self) -> None:
        eng = SdxlStreamBatchEngine(
            SdxlStreamBatchConfig(backend="stub", device="cpu", t_index_list=(23, 34, 45))
        )
        eng.load()
        sched = ReplaySchedulerConfig(
            poll_interval_ms=5000.0,
            first_poll_at_ms=5000.0,
            transport_overhead_ms=40.0,
            simulated_gpu_ms_by_condition={
                CONDITION_A_POLL_5S: 360.0,
                CONDITION_B_LOW_LATENCY_SDXL: 360.0,
                CONDITION_C_STREAM_BATCH: 130.0,
            },
            simulated_pen_up_gpu_ms=420.0,
        )
        runner = LatestFrameReplayRunner(eng, sched)

        for hist_id in ("wood_metal", "floral_lace", "potion_bottle"):
            hist = build_stroke_history(hist_id, size=64, stroke_interval_ms=180.0)
            res_a = runner.replay_trial(hist, condition=CONDITION_A_POLL_5S, trial_index=1)
            res_b = runner.replay_trial(hist, condition=CONDITION_B_LOW_LATENCY_SDXL, trial_index=1)
            res_c = runner.replay_trial(hist, condition=CONDITION_C_STREAM_BATCH, trial_index=1)

            for m in (res_a, res_b, res_c):
                self.assertEqual(m.final_frame_missing_count, 0)
                self.assertEqual(m.cross_layer_leak_count, 0)
                self.assertEqual(m.stale_rollback_count, 0)
                self.assertIsNotNone(m.final_output_rgb)

            # B drastically lowers edit_to_send, edit_to_display, and pen_up_to_final vs A (5s poll)
            a_sum = res_a.to_summary_dict()
            b_sum = res_b.to_summary_dict()
            c_sum = res_c.to_summary_dict()
            self.assertLess(b_sum["edit_to_send_ms"]["median"], a_sum["edit_to_send_ms"]["median"])
            self.assertLess(
                b_sum["edit_to_display_ms"]["median"], a_sum["edit_to_display_ms"]["median"]
            )
            self.assertLess(b_sum["pen_up_to_final_ms"], a_sum["pen_up_to_final_ms"])

            # C lowers GPU time & send_to_display and raises displayed FPS vs B
            self.assertLess(c_sum["gpu_ms"]["median"], b_sum["gpu_ms"]["median"])
            self.assertLess(
                c_sum["send_to_display_ms"]["median"], b_sum["send_to_display_ms"]["median"]
            )
            self.assertGreater(c_sum["displayed_fps"], b_sum["displayed_fps"])

        # Verify aggregate_trials cold vs warm split
        hist = build_stroke_history("potion_bottle", size=64)
        trials = [
            runner.replay_trial(hist, condition=CONDITION_C_STREAM_BATCH, trial_index=0, is_cold_trial=True),
            runner.replay_trial(hist, condition=CONDITION_C_STREAM_BATCH, trial_index=1, is_cold_trial=False),
            runner.replay_trial(hist, condition=CONDITION_C_STREAM_BATCH, trial_index=2, is_cold_trial=False),
            runner.replay_trial(hist, condition=CONDITION_C_STREAM_BATCH, trial_index=3, is_cold_trial=False),
        ]
        agg = runner.aggregate_trials(trials)
        self.assertEqual(agg["cold_trials"]["trial_count"], 1)
        self.assertEqual(agg["warm_trials"]["trial_count"], 3)
        self.assertEqual(agg["all_trials"]["trial_count"], 4)
        self.assertEqual(len(agg["per_trial"]), 4)
        self.assertIn("p95", agg["warm_trials"]["edit_to_display_ms"])
        self.assertIn("median", agg["warm_trials"]["edit_to_display_ms"])

    def test_t_index_list_helper(self) -> None:
        t2 = compute_stream_t_index_list(strength=0.55, num_steps=2)
        t3 = compute_stream_t_index_list(strength=0.55, num_steps=3)
        t4 = compute_stream_t_index_list(strength=0.55, num_steps=4)
        self.assertEqual(len(t2), 2)
        self.assertEqual(len(t3), 3)
        self.assertEqual(len(t4), 4)
        for seq in (t2, t3, t4):
            self.assertEqual(list(seq), sorted(set(seq)))
            self.assertGreaterEqual(seq[0], 0)
            self.assertLess(seq[-1], 50)

    def test_cli_dry_run_in_process_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "stream_live_run"
            cfg = StreamLiveBenchmarkConfig(
                output_dir=out_dir,
                backend="dry-run",
                device="cpu",
                sizes=(64, 128),
                histories=("wood_metal", "floral_lace", "potion_bottle"),
                repeats=3,
                warmup=True,
            )
            code, manifest, manifest_path = run_streamdiffusion_live_benchmark(cfg)
            self.assertEqual(code, EXIT_OK)
            self.assertIsNotNone(manifest_path)
            assert manifest_path is not None and manifest_path.is_file()

            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["status"], "completed")
            self.assertFalse(parsed["real_gpu_verified"])
            self.assertEqual(parsed["execution_mode"], "dry_run")
            self.assertIn("64", parsed["resolutions"])
            self.assertIn("128", parsed["resolutions"])
            self.assertTrue(parsed["invariants"]["all_invariants_passed"])
            self.assertEqual(parsed["invariants"]["final_frame_missing_count"], 0)
            self.assertEqual(parsed["invariants"]["cross_layer_leak_count"], 0)
            self.assertEqual(parsed["invariants"]["stale_rollback_count"], 0)
            self.assertEqual(parsed["invariants"]["thin_or_eraser_frames_skipped"], 0)
            self.assertGreater(parsed["invariants"]["thin_or_eraser_frames_checked"], 0)
            self.assertEqual(
                parsed["invariants"]["thin_or_eraser_frames_retained"],
                parsed["invariants"]["thin_or_eraser_frames_checked"],
            )

            # Verify valid PNG contact sheets & summary markdown exist
            summary_path = Path(parsed["artifacts"]["summary_md"])
            self.assertTrue(summary_path.is_file())
            summary_txt = summary_path.read_text(encoding="utf-8")
            self.assertIn("Resolution `64x64`", summary_txt)
            self.assertIn("Resolution `128x128`", summary_txt)
            self.assertIn("Thin-Stroke & Eraser Retention", summary_txt)

            for sheet_p in (
                out_dir / "contact_sheet.png",
                out_dir / "contact_sheet_64.png",
                out_dir / "contact_sheet_128.png",
            ):
                self.assertTrue(sheet_p.is_file())
                png = read_png_file(sheet_p)
                self.assertGreater(png.width, 0)
                self.assertGreater(png.height, 0)

    def test_cli_subprocess_dry_run_and_validation_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "cli_sub"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "experiments/compare_streamdiffusion_live.py",
                    "--dry-run",
                    "--sizes",
                    "64",
                    "--histories",
                    "potion_bottle",
                    "--repeats",
                    "3",
                    "--output-dir",
                    str(out_dir),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, EXIT_OK, proc.stderr)
            self.assertTrue((out_dir / "manifest.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            self.assertTrue((out_dir / "contact_sheet.png").is_file())

            # --backend stub works identically on CPU with real_gpu_verified=False
            stub_dir = Path(tmp) / "cli_stub"
            stub_code = stream_live_cli_main(
                [
                    "--backend",
                    "stub",
                    "--size",
                    "64",
                    "--histories",
                    "wood_metal",
                    "--repeats",
                    "3",
                    "--output-dir",
                    str(stub_dir),
                ]
            )
            self.assertEqual(stub_code, EXIT_OK)
            stub_manifest = json.loads((stub_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(stub_manifest["real_gpu_verified"])
            self.assertTrue(stub_manifest["invariants"]["all_invariants_passed"])

            # Invalid non-increasing t-index-list returns EXIT_VALIDATION_ERROR
            bad = stream_live_cli_main(
                [
                    "--dry-run",
                    "--size",
                    "64",
                    "--t-index-list",
                    "40,20",
                    "--output-dir",
                    str(Path(tmp) / "bad_run"),
                ]
            )
            self.assertEqual(bad, EXIT_VALIDATION_ERROR)

    def test_numpy_stdlib_zero_lsb_parity(self) -> None:
        rgb_a = bytes((i * 17) % 256 for i in range(64 * 64 * 3))
        rgb_b = bytes((i * 17 + (3 if i % 19 == 0 else 0)) % 256 for i in range(64 * 64 * 3))
        out_a = bytes((i * 29) % 256 for i in range(64 * 64 * 3))
        out_b = bytes((i * 29 + (7 if i % 19 == 0 else 1)) % 256 for i in range(64 * 64 * 3))

        sim_np = cosine_similarity_rgb(rgb_a, rgb_b, sample_stride_px=2, use_numpy=True)
        sim_std = cosine_similarity_rgb(rgb_a, rgb_b, sample_stride_px=2, use_numpy=False)
        self.assertEqual(sim_np, sim_std)

        diff_np = compute_rgb_region_diff(
            rgb_a, rgb_b, out_a, out_b, input_change_threshold=6, use_numpy=True
        )
        diff_std = compute_rgb_region_diff(
            rgb_a, rgb_b, out_a, out_b, input_change_threshold=6, use_numpy=False
        )
        self.assertEqual(diff_np, diff_std)

        canvas = _Canvas.create(16)
        canvas.fill_capsule(2.0, 2.0, 12.0, 12.0, 2.5, (200, 120, 40))
        # Inject non-zero RGB under alpha==0 to test zeroing parity
        canvas.buf[0] = 99
        canvas.buf[1] = 88
        canvas.buf[2] = 77
        canvas.buf[3] = 0
        snap_np = _snapshot_canvas_rgba(canvas, use_numpy=True)
        snap_std = _snapshot_canvas_rgba(canvas, use_numpy=False)
        self.assertEqual(snap_np, snap_std)
        self.assertEqual(snap_std[:4], b"\x00\x00\x00\x00")
        # Confirm _NP flag is boolean/module
        self.assertTrue(_NP is None or hasattr(_NP, "frombuffer"))

    def test_stream_telemetry_and_pen_up_never_dropped(self) -> None:
        eng = SdxlStreamBatchEngine(SdxlStreamBatchConfig(backend="stub", device="cpu"))
        eng.load()
        rgb = bytes([90, 130, 170] * (32 * 32))
        f1 = StreamFrameInput(
            rgb_bytes=rgb,
            width=32,
            height=32,
            prompt="carved oak",
            project_id="p_tel",
            layer_id="layer_01",
            edit_revision=5,
            settings_version=1,
            is_pen_up=False,
        )
        o1 = eng.process_frame(f1)
        self.assertFalse(o1.skipped)
        # Duplicate mid-stroke revision is coalesced/skipped
        o_dup = eng.process_frame(f1)
        self.assertTrue(o_dup.skipped)
        self.assertEqual(o_dup.skipped_reason, "duplicate_edit_revision")
        # Stale mid-stroke revision is skipped
        f_stale = StreamFrameInput(
            rgb_bytes=rgb,
            width=32,
            height=32,
            prompt="carved oak",
            project_id="p_tel",
            layer_id="layer_01",
            edit_revision=4,
            settings_version=1,
            is_pen_up=False,
        )
        o_stale = eng.process_frame(f_stale)
        self.assertTrue(o_stale.skipped)
        self.assertEqual(o_stale.skipped_reason, "stale_edit_revision")

        # Final commit frame (is_pen_up=True) MUST NEVER be dropped even with matching edit_revision
        f_commit = StreamFrameInput(
            rgb_bytes=rgb,
            width=32,
            height=32,
            prompt="carved oak",
            project_id="p_tel",
            layer_id="layer_01",
            edit_revision=5,
            settings_version=1,
            is_pen_up=True,
        )
        o_commit = eng.process_frame(f_commit)
        self.assertFalse(o_commit.skipped)
        self.assertEqual(o_commit.unet_calls, 1)

        o_pen = eng.run_pen_up_final(f_commit)
        self.assertEqual(o_pen.phase, "pen_up_final")

        tel = eng.stream_telemetry()
        self.assertEqual(tel["frames_skipped_duplicate_revision"], 1)
        self.assertEqual(tel["frames_skipped_stale_revision"], 1)
        self.assertEqual(tel["coalesced_frames"], 2)
        self.assertEqual(tel["pen_up_final_count"], 1)
        self.assertEqual(tel["resets_count"], 1)
        self.assertEqual(tel["frames_processed"], 3)
        self.assertIn("stream_telemetry", eng.cache_stats())


if __name__ == "__main__":
    unittest.main()
