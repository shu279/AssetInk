"""Unit tests for Issue #48 (Latent-Space MultiDiffusion) & Issue #49 (Finish Quality Benchmark).

Zero third-party dependencies required (runs with Python 3.12 stdlib):
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest tests.experiments.test_quality_multidiffusion -v
"""

from __future__ import annotations

from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from typing import Any

from experiments.benchmark_quality_multidiffusion import (
    DiffusersQualityBenchmarkBackend,
    QualityBenchmarkConfig,
    build_finish_quality_conditions,
    main as benchmark_cli_main,
    run_quality_benchmark,
)
from experiments.generate_test_assets import (
    generate_baseline_asset,
    generate_reference_style_asset,
)
from experiments.png_utils import read_png_file
from experiments.sdxl_baseline import (
    EXIT_ENV_POLICY_ERROR,
    EXIT_OK,
    EXIT_VALIDATION_ERROR,
)
from server.inference.base import JobCancelledError
from server.inference.latent_multidiffusion import (
    LatentRegionSpec,
    build_normalized_latent_masks,
    compute_seam_discontinuity_metrics,
    downsample_mask_to_latent,
    evaluate_wood_metal_outputs,
    pad_mask_to_multiple,
    render_adjacent_wood_metal_1024,
    run_latent_multidiffusion_img2img,
    run_latent_multidiffusion_rgba,
)


# ---------------------------------------------------------------------------
# Minimal pure-Python tensor / Diffusers CUDA mock for exact dtype & math checks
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
    """Lightweight recursive-list tensor supporting SDXL MultiDiffusion math & dtype tracking."""

    def __init__(self, data: Any, *, device: str = "cuda", dtype: str = "bf16") -> None:
        self.data = data
        self.device = device
        self.dtype = dtype
        self.shape = _shape_of(data)

    def to(self, device: str | None = None, dtype: str | None = None) -> "FakeTensor":
        return FakeTensor(
            _map_nested(self.data, lambda x: float(x)),
            device=device or self.device,
            dtype=dtype or self.dtype,
        )

    def clone(self) -> "FakeTensor":
        return FakeTensor(_map_nested(self.data, lambda x: float(x)), device=self.device, dtype=self.dtype)

    def detach(self) -> "FakeTensor":
        return self

    def float(self) -> "FakeTensor":
        return FakeTensor(self.data, device=self.device, dtype="fp32")

    def unsqueeze(self, dim: int) -> "FakeTensor":
        if dim == 1 and len(self.shape) == 2:
            return FakeTensor([[row] for row in self.data], device=self.device, dtype=self.dtype)
        raise NotImplementedError(f"unsqueeze(dim={dim}) for shape {self.shape}")

    def chunk(self, chunks: int, dim: int = 0) -> tuple["FakeTensor", ...]:
        assert dim == 0 and chunks == 2
        half = len(self.data) // 2
        return (
            FakeTensor(self.data[:half], device=self.device, dtype=self.dtype),
            FakeTensor(self.data[half:], device=self.device, dtype=self.dtype),
        )

    def __getitem__(self, idx: Any) -> Any:
        sub = self.data[idx]
        if isinstance(sub, list):
            return FakeTensor(sub, device=self.device, dtype=self.dtype)
        return sub

    def __setitem__(self, idx: Any, val: Any) -> None:
        self.data[idx] = val.data if isinstance(val, FakeTensor) else val

    def __add__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(_binop_nested(self.data, odata, lambda x, y: x + y), device=self.device, dtype=self.dtype)

    def __sub__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(_binop_nested(self.data, odata, lambda x, y: x - y), device=self.device, dtype=self.dtype)

    def __mul__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(_binop_nested(self.data, odata, lambda x, y: x * y), device=self.device, dtype=self.dtype)

    def __rmul__(self, other: Any) -> "FakeTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "FakeTensor":
        odata = other.data if isinstance(other, FakeTensor) else other
        return FakeTensor(_binop_nested(self.data, odata, lambda x, y: x / y), device=self.device, dtype=self.dtype)


def _build_fake_multidiffusion_env(
    *,
    device_name: str = "NVIDIA A100-SXM4-40GB",
    cancel_on_step: int | None = None,
    cancel_event: threading.Event | None = None,
    embed_initial_dtype: str = "fp16",
) -> tuple[types.SimpleNamespace, types.SimpleNamespace, Any, dict[str, Any]]:
    """Build mocked torch/diffusers/PIL modules that exercise real Latent MultiDiffusion math."""
    trace: dict[str, Any] = {
        "pipe_to_calls": [],
        "vae_encode_calls": 0,
        "vae_decode_calls": 0,
        "encode_prompt_calls": [],
        "unet_calls": 0,
        "unet_dtypes": [],
        "unet_added_cond_keys": [],
        "scheduler_set_timesteps": [],
        "scheduler_set_begin_index": [],
        "scheduler_step_calls": 0,
        "scheduler_step_inputs": [],
        "scheduler_classes_built": [],
        "loaded_ip_adapters": 0,
        "unloaded_ip_adapters": 0,
        "scales_set": [],
        "controlnet_loaded": 0,
        "content_sub_embed_dtypes": [],
        "call_kwargs": [],
        "empty_cache": 0,
    }

    class FakeOomError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: "FakeEvent") -> float:
            assert self.recorded and other.recorded
            return 142.5

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = seed
            return self

    class FakePilImage:
        def __init__(self, size: tuple[int, int], raw: bytes) -> None:
            self.size = size
            self._raw = raw

        def convert(self, mode: str) -> "FakePilImage":
            return self

        def tobytes(self) -> bytes:
            return self._raw

    class FakePilModule:
        @staticmethod
        def frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakePilImage:
            return FakePilImage(size, data)

    class FakeImageProcessor:
        def preprocess(self, pil_img: FakePilImage) -> FakeTensor:
            w, h = pil_img.size
            raw = pil_img.tobytes()
            # Encode compact (1, 3, h, w) normalized to [-1, 1]
            c0 = [[(raw[(y * w + x) * 3] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
            c1 = [[(raw[(y * w + x) * 3 + 1] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
            c2 = [[(raw[(y * w + x) * 3 + 2] / 127.5) - 1.0 for x in range(w)] for y in range(h)]
            return FakeTensor([[c0, c1, c2]], device="cpu", dtype="fp32")

        def postprocess(self, tensor: FakeTensor, output_type: str = "pil") -> list[FakePilImage]:
            assert output_type == "pil"
            _, _, h, w = tensor.shape
            c0, c1, c2 = tensor.data[0][0], tensor.data[0][1], tensor.data[0][2]
            out = bytearray(w * h * 3)
            for y in range(h):
                row_off = y * w * 3
                for x in range(w):
                    for ch_idx, ch in enumerate((c0, c1, c2)):
                        val = (ch[y][x] * 0.5 + 0.5) * 255.0
                        iv = int(round(val))
                        out[row_off + x * 3 + ch_idx] = 0 if iv < 0 else (255 if iv > 255 else iv)
            return [FakePilImage((w, h), bytes(out))]

    class FakeLatentDist:
        def __init__(self, latents: FakeTensor) -> None:
            self._latents = latents

        def sample(self, generator: Any = None) -> FakeTensor:
            return self._latents

    class FakeVAE:
        def __init__(self) -> None:
            self.dtype = "bf16"
            self.config = types.SimpleNamespace(scaling_factor=0.13025, force_upcast=False)

        def encode(self, image_tensor: FakeTensor) -> types.SimpleNamespace:
            trace["vae_encode_calls"] += 1
            _, _, h, w = image_tensor.shape
            lh, lw = h // 8, w // 8
            # Downsample RGB channels + neutral 4th channel into (1, 4, lh, lw)
            lat = []
            for ch in range(4):
                src_ch = image_tensor.data[0][min(ch, 2)]
                plane = []
                for ly in range(lh):
                    row = []
                    for lx in range(lw):
                        acc = 0.0
                        for dy in range(8):
                            for dx in range(8):
                                acc += src_ch[ly * 8 + dy][lx * 8 + dx]
                        row.append(acc / 64.0)
                    plane.append(row)
                lat.append(plane)
            t = FakeTensor([lat], device=image_tensor.device, dtype=image_tensor.dtype)
            return types.SimpleNamespace(latent_dist=FakeLatentDist(t))

        def decode(self, latents: FakeTensor, return_dict: bool = False) -> tuple[FakeTensor]:
            trace["vae_decode_calls"] += 1
            _, _, lh, lw = latents.shape
            h, w = lh * 8, lw * 8
            # Upsample 3 latent channels back to RGB (1, 3, h, w)
            rgb_planes = []
            for ch in range(3):
                src = latents.data[0][ch]
                plane = [[src[y // 8][x // 8] for x in range(w)] for y in range(h)]
                rgb_planes.append(plane)
            out = FakeTensor([rgb_planes], device=latents.device, dtype=latents.dtype)
            return (out,)

    class FakeUNet:
        def __init__(self) -> None:
            self.dtype = "bf16"

        def __call__(
            self,
            sample: FakeTensor,
            timestep: Any,
            *,
            encoder_hidden_states: FakeTensor,
            added_cond_kwargs: dict[str, Any],
            return_dict: bool = False,
        ) -> tuple[FakeTensor]:
            trace["unet_calls"] += 1
            trace["unet_dtypes"].append(
                (
                    sample.dtype,
                    encoder_hidden_states.dtype,
                    added_cond_kwargs["text_embeds"].dtype,
                    added_cond_kwargs["time_ids"].dtype,
                )
            )
            trace["unet_added_cond_keys"].append(sorted(added_cond_kwargs.keys()))
            # Use positive prompt signature (second batch entry if CFG) to produce distinct per-region noise
            batch = sample.shape[0]
            cond_signal = encoder_hidden_states.data[-1][0][0]
            lh, lw = sample.shape[2], sample.shape[3]
            if batch == 2:
                # uncond predicts 0.0; cond predicts cond_signal on channel 0 & -cond_signal on channel 2
                uncond_p = _zeros_nested((4, lh, lw), 0.0)
                cond_p = [
                    _zeros_nested((lh, lw), cond_signal),
                    _zeros_nested((lh, lw), cond_signal * 0.25),
                    _zeros_nested((lh, lw), -cond_signal),
                    _zeros_nested((lh, lw), 0.0),
                ]
                out = FakeTensor([uncond_p, cond_p], device=sample.device, dtype=sample.dtype)
            else:
                cond_p = [
                    _zeros_nested((lh, lw), cond_signal),
                    _zeros_nested((lh, lw), cond_signal * 0.25),
                    _zeros_nested((lh, lw), -cond_signal),
                    _zeros_nested((lh, lw), 0.0),
                ]
                out = FakeTensor([cond_p], device=sample.device, dtype=sample.dtype)
            return (out,)

    class FakeScheduler:
        order = 1
        init_noise_sigma = 1.0

        def __init__(self, name: str = "EulerDiscreteScheduler", use_karras_sigmas: bool = False) -> None:
            self.name = name
            self.use_karras_sigmas = use_karras_sigmas
            self.config = {"num_train_timesteps": 1000}
            self.timesteps: list[int] = []
            self._begin_index: int | None = None

        @classmethod
        def from_config(cls, cfg: dict[str, Any], **kwargs: Any) -> "FakeScheduler":
            inst = cls(name=cls.__name__, use_karras_sigmas=bool(kwargs.get("use_karras_sigmas", False)))
            trace["scheduler_classes_built"].append((cls.__name__, bool(kwargs.get("use_karras_sigmas", False))))
            return inst

        def set_timesteps(self, num_inference_steps: int, device: str = "cuda") -> None:
            trace["scheduler_set_timesteps"].append((num_inference_steps, device))
            step = max(1, 1000 // num_inference_steps)
            self.timesteps = [1000 - i * step for i in range(num_inference_steps)]

        def set_begin_index(self, begin_index: int) -> None:
            self._begin_index = begin_index
            trace["scheduler_set_begin_index"].append(begin_index)

        def scale_model_input(self, sample: FakeTensor, timestep: Any) -> FakeTensor:
            return sample

        def add_noise(self, orig: FakeTensor, noise: FakeTensor, timestep: Any) -> FakeTensor:
            return orig + noise * 0.02

        def step(
            self,
            model_output: FakeTensor,
            timestep: Any,
            sample: FakeTensor,
            return_dict: bool = False,
            generator: Any = None,
        ) -> tuple[FakeTensor]:
            trace["scheduler_step_calls"] += 1
            trace["scheduler_step_inputs"].append(model_output.clone())
            if cancel_on_step is not None and cancel_event is not None:
                if trace["scheduler_step_calls"] == cancel_on_step:
                    cancel_event.set()
            # Deterministic denoising update subtracting small fraction of predicted noise
            prev = sample - model_output * 0.015
            return (prev,)

    class EulerDiscreteScheduler(FakeScheduler):
        pass

    class EulerAncestralDiscreteScheduler(FakeScheduler):
        pass

    class DPMSolverMultistepScheduler(FakeScheduler):
        pass

    class DDIMScheduler(FakeScheduler):
        pass

    class LCMScheduler(FakeScheduler):
        pass

    class FakeTokenizer2:
        model_max_length = 77

        def __call__(self, text: str, **kwargs: Any) -> Any:
            class _TokDict(dict):
                def to(self, device: str) -> "_TokDict":
                    return self

            return _TokDict(input_ids=[1, 2, 3])

    class FakeTextEncoder2:
        def __call__(self, **kwargs: Any) -> types.SimpleNamespace:
            # Deliberately return fp16 to verify benchmark explicitly casts to target bf16!
            vec = FakeTensor([[0.25] * 16], device="cuda", dtype=embed_initial_dtype)
            return types.SimpleNamespace(text_embeds=vec)

    class FakeControlNet:
        _commit_hash = "cn-rev-49"

        def __init__(self) -> None:
            self.dtype = "fp16"

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeControlNet":
            trace["controlnet_loaded"] += 1
            return cls()

        def to(self, device: str | None = None, dtype: str | None = None) -> "FakeControlNet":
            if dtype is not None:
                self.dtype = dtype
            trace["pipe_to_calls"].append(("controlnet", device, dtype))
            return self

    class FakeSDXLPipeline:
        _commit_hash = "sdxl-rev-48"
        vae_scale_factor = 8

        def __init__(self) -> None:
            self.scheduler: FakeScheduler = EulerDiscreteScheduler()
            self.vae = FakeVAE()
            self.unet = FakeUNet()
            self.image_processor = FakeImageProcessor()
            self.tokenizer_2 = FakeTokenizer2()
            self.text_encoder_2 = FakeTextEncoder2()
            self.config = types.SimpleNamespace(requires_aesthetics_score=False)
            self.dtype = "fp16"

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeSDXLPipeline":
            return cls()

        @classmethod
        def from_pipe(cls, base_pipe: "FakeSDXLPipeline", controlnet: Any = None) -> "FakeSDXLPipeline":
            cn_pipe = cls()
            cn_pipe.unet = base_pipe.unet
            cn_pipe.vae = base_pipe.vae
            cn_pipe.scheduler = base_pipe.scheduler
            cn_pipe.controlnet = controlnet
            return cn_pipe

        def to(self, device: str | None = None, dtype: str | None = None) -> "FakeSDXLPipeline":
            if dtype is not None:
                self.dtype = dtype
                self.vae.dtype = dtype
                self.unet.dtype = dtype
            trace["pipe_to_calls"].append((type(self).__name__, device, dtype))
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            return None

        def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
            trace["loaded_ip_adapters"] += 1
            # Simulate fp16 weights loaded by IP-Adapter prior to explicit .to(device, dtype)
            self.dtype = "fp16"

        def unload_ip_adapter(self) -> None:
            trace["unloaded_ip_adapters"] += 1

        def set_ip_adapter_scale(self, scale: Any) -> None:
            trace["scales_set"].append(scale)

        def prepare_ip_adapter_image_embeds(
            self,
            *,
            ip_adapter_image: Any,
            ip_adapter_image_embeds: Any,
            device: str,
            num_images_per_prompt: int,
            do_classifier_free_guidance: bool,
        ) -> list[FakeTensor]:
            # Return fp16 to verify explicit cast to bf16 in _build_content_subtracted_embeds!
            rows = [[[0.0] * 16], [[1.0] * 16]] if do_classifier_free_guidance else [[[1.0] * 16]]
            return [FakeTensor(rows, device=device, dtype=embed_initial_dtype)]

        def encode_prompt(
            self,
            *,
            prompt: str,
            prompt_2: Any = None,
            device: str = "cuda",
            num_images_per_prompt: int = 1,
            do_classifier_free_guidance: bool = True,
            negative_prompt: str | None = None,
            negative_prompt_2: Any = None,
        ) -> tuple[FakeTensor, FakeTensor | None, FakeTensor, FakeTensor | None]:
            trace["encode_prompt_calls"].append(prompt)
            pl = prompt.lower()
            # Wood gives +0.25 signal; Metal gives -0.25 signal (strong distinct directional push)
            signal = 0.25 if "wood" in pl else (-0.25 if ("metal" in pl or "steel" in pl) else 0.05)
            pos = FakeTensor([[[signal] * 4]], device=device, dtype=self.unet.dtype)
            pos_pool = FakeTensor([[signal] * 4], device=device, dtype=self.unet.dtype)
            if do_classifier_free_guidance:
                neg = FakeTensor([[[0.0] * 4]], device=device, dtype=self.unet.dtype)
                neg_pool = FakeTensor([[0.0] * 4], device=device, dtype=self.unet.dtype)
                return pos, neg, pos_pool, neg_pool
            return pos, None, pos_pool, None

        def __call__(self, **kwargs: Any) -> types.SimpleNamespace:
            if "ip_adapter_image_embeds" in kwargs:
                emb = kwargs["ip_adapter_image_embeds"][0]
                trace["content_sub_embed_dtypes"].append((emb.device, emb.dtype))
            trace["call_kwargs"].append(
                {
                    "scheduler": self.scheduler.name,
                    "use_karras": self.scheduler.use_karras_sigmas,
                    "steps": kwargs.get("num_inference_steps"),
                    "has_ip_image": "ip_adapter_image" in kwargs,
                    "has_ip_embeds": "ip_adapter_image_embeds" in kwargs,
                    "has_control_image": "control_image" in kwargs,
                    "controlnet_scale": kwargs.get("controlnet_conditioning_scale"),
                    "pipe_dtype": self.dtype,
                }
            )
            img: FakePilImage = kwargs["image"]
            raw = bytearray(img.tobytes())
            # Slight deterministic tint based on prompt so pixel_compositing swap produces non-zero L1
            pl = str(kwargs.get("prompt", "")).lower()
            delta_r = 20 if "wood" in pl else (-15 if ("metal" in pl or "steel" in pl) else 5)
            delta_b = -18 if "wood" in pl else (22 if ("metal" in pl or "steel" in pl) else 5)
            for i in range(0, len(raw), 3):
                raw[i] = max(0, min(255, raw[i] + delta_r))
                raw[i + 2] = max(0, min(255, raw[i + 2] + delta_b))
            return types.SimpleNamespace(images=[FakePilImage(img.size, bytes(raw))])

    def _torch_tensor(data: Any, device: str = "cuda", dtype: str = "bf16") -> FakeTensor:
        return FakeTensor(data, device=device, dtype=dtype)

    def _torch_cat(tensors: list[FakeTensor], dim: int = 0) -> FakeTensor:
        assert dim == 0
        merged: list[Any] = []
        for t in tensors:
            merged.extend(t.data)
        return FakeTensor(merged, device=tensors[0].device, dtype=tensors[0].dtype)

    def _torch_randn(
        shape: tuple[int, ...],
        *,
        generator: FakeGenerator | None = None,
        device: str = "cuda",
        dtype: str = "bf16",
    ) -> FakeTensor:
        seed_val = ((generator.seed % 10) - 5) * 0.01 if generator is not None else 0.0
        return FakeTensor(_zeros_nested(shape, seed_val), device=device, dtype=dtype)

    cuda_ns = types.SimpleNamespace(
        OutOfMemoryError=FakeOomError,
        Event=FakeEvent,
        is_available=lambda: True,
        get_device_name=lambda idx: device_name,
        get_device_properties=lambda idx: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        empty_cache=lambda: trace.__setitem__("empty_cache", int(trace["empty_cache"]) + 1),
        memory_allocated=lambda idx=0: 14 * 1024**3,
        memory_reserved=lambda idx=0: 16 * 1024**3,
        max_memory_allocated=lambda idx=0: 19 * 1024**3,
        max_memory_reserved=lambda idx=0: 21 * 1024**3,
    )
    torch_ns = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=cuda_ns,
        version=types.SimpleNamespace(cuda="12.4"),
        backends=types.SimpleNamespace(
            cudnn=types.SimpleNamespace(version=lambda: 90100),
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
        ),
        Generator=FakeGenerator,
        inference_mode=lambda: nullcontext(),
        tensor=_torch_tensor,
        cat=_torch_cat,
        randn=_torch_randn,
    )
    diffusers_ns = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakeSDXLPipeline,
        StableDiffusionXLControlNetImg2ImgPipeline=FakeSDXLPipeline,
        ControlNetModel=FakeControlNet,
        AutoencoderKL=FakeSDXLPipeline,
        EulerDiscreteScheduler=EulerDiscreteScheduler,
        EulerAncestralDiscreteScheduler=EulerAncestralDiscreteScheduler,
        DPMSolverMultistepScheduler=DPMSolverMultistepScheduler,
        DDIMScheduler=DDIMScheduler,
        LCMScheduler=LCMScheduler,
    )
    return torch_ns, diffusers_ns, FakePilModule, trace


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


class TestLatentMaskDownsamplingAndNormalization(unittest.TestCase):
    def test_pad_and_downsample_non_multiple_of_8_mask(self) -> None:
        # 10x9 mask -> padded to 16x16 -> latent grid 2x2
        mask = bytearray(10 * 9)
        for y in range(9):
            for x in range(8):
                mask[y * 10 + x] = 255
        padded, pw, ph = pad_mask_to_multiple(bytes(mask), 10, 9, multiple=8)
        self.assertEqual((pw, ph), (16, 16))
        down, lw, lh = downsample_mask_to_latent(bytes(mask), 10, 9, vae_scale_factor=8)
        self.assertEqual((lw, lh), (2, 2))
        # Left column cells (lx=0) are fully 255 -> 1.0; right column cells (lx=1) are all 0 -> 0.0
        self.assertAlmostEqual(down[0], 1.0, places=6)
        self.assertAlmostEqual(down[2], 1.0, places=6)
        self.assertAlmostEqual(down[1], 0.0, places=6)
        self.assertAlmostEqual(down[3], 0.0, places=6)

    def test_normalized_latent_masks_sum_to_one_with_feathering_and_fallback(self) -> None:
        w, h = 64, 64  # latent 8x8
        wood = bytearray(w * h)
        metal = bytearray(w * h)
        # Foreground only in middle rows y in [16, 48); wood x in [8, 32), metal x in [32, 56)
        for y in range(16, 48):
            for x in range(8, 32):
                wood[y * w + x] = 255
            for x in range(32, 56):
                metal[y * w + x] = 255

        regions = [
            LatentRegionSpec("mat_wood", "wood handle", bytes(wood)),
            LatentRegionSpec("mat_metal", "metal guard", bytes(metal)),
        ]

        # feather=0: exact hard split in foreground, 0.5/0.5 uniform in completely uncovered cells
        g0 = build_normalized_latent_masks(regions, w, h, latent_feather_px=0)
        self.assertEqual((g0.latent_width, g0.latent_height), (8, 8))
        for cell in range(64):
            self.assertAlmostEqual(g0.weights[0][cell] + g0.weights[1][cell], 1.0, places=12)
        # Cell (lx=2, ly=3) is wood interior; cell (lx=5, ly=3) is metal interior
        self.assertAlmostEqual(g0.weights[0][3 * 8 + 2], 1.0, places=6)
        self.assertAlmostEqual(g0.weights[1][3 * 8 + 5], 1.0, places=6)
        # Top-left corner (lx=0, ly=0) is uncovered -> uniform 0.5/0.5
        self.assertAlmostEqual(g0.weights[0][0], 0.5, places=6)

        # feather=1: smooth transition right at seam cells lx=3 and lx=4, sum still == 1.0 everywhere
        g1 = build_normalized_latent_masks(regions, w, h, latent_feather_px=1)
        for cell in range(64):
            self.assertAlmostEqual(g1.weights[0][cell] + g1.weights[1][cell], 1.0, places=12)
        seam_left_w = g1.weights[0][3 * 8 + 3]
        seam_right_w = g1.weights[0][3 * 8 + 4]
        self.assertGreater(seam_left_w, 0.5)
        self.assertLess(seam_left_w, 1.0)
        self.assertGreater(seam_right_w, 0.0)
        self.assertLess(seam_right_w, 0.5)

        # Optional unassigned fallback region receives 1.0 on completely uncovered cells
        unassigned = bytes(0 if (wood[i] or metal[i]) else 255 for i in range(w * h))
        g_fb = build_normalized_latent_masks(
            [*regions, LatentRegionSpec("unassigned", "global bg", unassigned, is_fallback=True)],
            w,
            h,
            latent_feather_px=0,
        )
        for cell in range(64):
            s = g_fb.weights[0][cell] + g_fb.weights[1][cell] + g_fb.weights[2][cell]
            self.assertAlmostEqual(s, 1.0, places=12)
        self.assertAlmostEqual(g_fb.weights[2][0], 1.0, places=6)


class TestRenderAdjacentWoodMetalFixture(unittest.TestCase):
    def test_1024_distinct_and_same_color_fixtures_and_masks(self) -> None:
        fx_dist = render_adjacent_wood_metal_1024(same_color=False)
        fx_same = render_adjacent_wood_metal_1024(same_color=True)

        self.assertEqual((fx_dist.width, fx_dist.height), (1024, 1024))
        self.assertEqual((fx_same.width, fx_same.height), (1024, 1024))
        self.assertEqual(fx_dist.seam_x, 512)
        self.assertGreater(fx_dist.seam_y_range[1] - fx_dist.seam_y_range[0], 100)

        # Check straight alpha composition: transparent bg, semi-transparent AA edge, opaque interior
        alphas = fx_dist.image.pixels[3::4]
        transp = sum(1 for a in alphas if a == 0)
        semi = sum(1 for a in alphas if 0 < a < 255)
        opaque = sum(1 for a in alphas if a == 255)
        self.assertGreater(transp, 500_000)
        self.assertGreater(semi, 1_000)
        self.assertGreater(opaque, 100_000)

        # Verify transparent pixels are canonical (0, 0, 0, 0) and masks match foreground cleanly
        px = fx_dist.image.pixels
        wm = fx_dist.mat_wood_mask
        mm = fx_dist.mat_metal_mask
        lm = fx_dist.lasso_metal_only_mask
        self.assertEqual(px[0:4], b"\x00\x00\x00\x00")
        self.assertEqual(wm[0], 0)
        self.assertEqual(mm[0], 0)
        # Left half lasso is 0; right half lasso is 255
        self.assertEqual(lm[512 * 1024 + 511], 0)
        self.assertEqual(lm[512 * 1024 + 512], 255)
        # Non-overlapping wood & metal masks covering foreground at center row
        center_row = 512 * 1024
        self.assertEqual(wm[center_row + 511], 255)
        self.assertEqual(mm[center_row + 511], 0)
        self.assertEqual(wm[center_row + 512], 0)
        self.assertEqual(mm[center_row + 512], 255)

        # Distinct color has big cross-seam RGB jump; same_color is smooth across the seam
        seam_dist = compute_seam_discontinuity_metrics(
            fx_dist.image,
            seam_x=fx_dist.seam_x,
            seam_y_range=fx_dist.seam_y_range,
            mat_wood_mask=wm,
            mat_metal_mask=mm,
        )
        seam_same = compute_seam_discontinuity_metrics(
            fx_same.image,
            seam_x=fx_same.seam_x,
            seam_y_range=fx_same.seam_y_range,
            mat_wood_mask=fx_same.mat_wood_mask,
            mat_metal_mask=fx_same.mat_metal_mask,
        )
        self.assertGreater(seam_dist["cross_seam_mean_l1_rgb"], 150.0)
        self.assertLess(seam_same["cross_seam_mean_l1_rgb"], 5.0)

    def test_determinism_at_small_size(self) -> None:
        a = render_adjacent_wood_metal_1024(same_color=False, size=64)
        b = render_adjacent_wood_metal_1024(same_color=False, size=64)
        self.assertEqual(a.image.pixels, b.image.pixels)
        self.assertEqual(a.mat_wood_mask, b.mat_wood_mask)
        self.assertEqual(a.mat_metal_mask, b.mat_metal_mask)
        self.assertEqual(a.lasso_metal_only_mask, b.lasso_metal_only_mask)


class TestFusedNoiseLatentMultiDiffusionMockedCuda(unittest.TestCase):
    def test_single_vae_fused_noise_swap_bf16_and_exact_alpha_lasso(self) -> None:
        fx = render_adjacent_wood_metal_1024(same_color=True, size=64)
        torch_ns, diffusers_ns, pil_mod, trace = _build_fake_multidiffusion_env()
        pipe = diffusers_ns.StableDiffusionXLImg2ImgPipeline.from_pretrained("sdxl").to(
            device="cuda", dtype="bf16"
        )

        # 1. Normal run (wood on left, metal on right)
        out_normal, res_normal = run_latent_multidiffusion_rgba(
            pipe,
            image=fx.image,
            regions=[
                LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
                LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
            ],
            global_prompt=fx.global_prompt,
            negative_prompt=fx.negative_prompt,
            region_mask_weights=None,
            strength=0.55,
            num_inference_steps=30,
            guidance_scale=7.5,
            seed=42,
            latent_feather_px=1,
            device="cuda",
            torch_dtype="bf16",
            cancel_event=threading.Event(),
            torch_module=torch_ns,
            pil_image_module=pil_mod,
        )

        # Verify single VAE encode/decode, per-region prompt encoding once, 16 unified scheduler steps
        self.assertEqual(res_normal.vae_encode_count, 1)
        self.assertEqual(res_normal.vae_decode_count, 1)
        self.assertEqual(trace["vae_encode_calls"], 1)
        self.assertEqual(trace["vae_decode_calls"], 1)
        self.assertEqual(len(trace["encode_prompt_calls"]), 2)
        self.assertEqual(res_normal.steps_executed, 16)
        self.assertEqual(res_normal.scheduler_step_count, 16)
        self.assertEqual(res_normal.unet_forward_count, 32)
        self.assertEqual(trace["scheduler_set_begin_index"], [14])
        self.assertEqual(res_normal.timing_method, "cuda_event")
        self.assertEqual(res_normal.gpu_ms, 142.5)
        self.assertTrue(all(d == ("bf16", "bf16", "bf16", "bf16") for d in trace["unet_dtypes"]))
        self.assertTrue(all(k == ["text_embeds", "time_ids"] for k in trace["unet_added_cond_keys"]))

        # Verify fused noise prediction passed to scheduler.step has opposite signs on left vs right
        first_fused = trace["scheduler_step_inputs"][0]
        # Channel 0, center latent row ly=4: wood interior lx=2 is positive (+0.25*7.5), metal lx=5 is negative (-0.25*7.5)
        self.assertGreater(first_fused.data[0][0][4][2], 1.0)
        self.assertLess(first_fused.data[0][0][4][5], -1.0)

        # 2. Swapped prompts (metal on left, wood on right)
        out_swapped, _ = run_latent_multidiffusion_rgba(
            pipe,
            image=fx.image,
            regions=[
                LatentRegionSpec("mat_wood", fx.metal_prompt, fx.mat_wood_mask),
                LatentRegionSpec("mat_metal", fx.wood_prompt, fx.mat_metal_mask),
            ],
            global_prompt=fx.global_prompt,
            negative_prompt=fx.negative_prompt,
            region_mask_weights=None,
            strength=0.55,
            num_inference_steps=30,
            guidance_scale=7.5,
            seed=42,
            latent_feather_px=1,
            device="cuda",
            torch_dtype="bf16",
            cancel_event=threading.Event(),
            torch_module=torch_ns,
            pil_image_module=pil_mod,
        )

        # 3. Lasso metal-only run -> strictly 0 changed pixels outside lasso + exact straight alpha
        out_lasso, _ = run_latent_multidiffusion_rgba(
            pipe,
            image=fx.image,
            regions=[
                LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
                LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
            ],
            global_prompt=fx.global_prompt,
            negative_prompt=fx.negative_prompt,
            region_mask_weights=fx.lasso_metal_only_mask,
            strength=0.55,
            num_inference_steps=30,
            guidance_scale=7.5,
            seed=42,
            latent_feather_px=1,
            device="cuda",
            torch_dtype="bf16",
            cancel_event=threading.Event(),
            torch_module=torch_ns,
            pil_image_module=pil_mod,
        )

        ev = evaluate_wood_metal_outputs(
            fx, out_normal=out_normal, out_swapped=out_swapped, out_lasso=out_lasso
        )
        self.assertGreater(ev["wood_interior_mean_l1_rgb_diff"], 20.0)
        self.assertGreater(ev["metal_interior_mean_l1_rgb_diff"], 20.0)
        self.assertEqual(ev["alpha_mismatched_pixels"], 0)
        self.assertEqual(ev["transparent_bg_changed_pixels"], 0)
        self.assertEqual(ev["outside_lasso_changed_pixels"], 0)
        self.assertGreater(ev["inside_lasso_changed_pixels"], 0)

    def test_mid_flight_and_pre_start_cancellation_and_non_mult8_crop(self) -> None:
        fx = render_adjacent_wood_metal_1024(same_color=False, size=64)
        cancel_ev = threading.Event()
        torch_ns, diffusers_ns, pil_mod, trace = _build_fake_multidiffusion_env(
            cancel_on_step=3, cancel_event=cancel_ev
        )
        pipe = diffusers_ns.StableDiffusionXLImg2ImgPipeline.from_pretrained("sdxl").to(
            device="cuda", dtype="bf16"
        )

        with self.assertRaises(JobCancelledError):
            run_latent_multidiffusion_rgba(
                pipe,
                image=fx.image,
                regions=[
                    LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask),
                    LatentRegionSpec("mat_metal", fx.metal_prompt, fx.mat_metal_mask),
                ],
                global_prompt=fx.global_prompt,
                strength=0.55,
                num_inference_steps=30,
                guidance_scale=7.5,
                seed=42,
                device="cuda",
                torch_dtype="bf16",
                cancel_event=cancel_ev,
                torch_module=torch_ns,
                pil_image_module=pil_mod,
            )
        # Stopped right at step 3 and never decoded
        self.assertEqual(trace["scheduler_step_calls"], 3)
        self.assertEqual(trace["vae_decode_calls"], 0)

        # Pre-start cancellation raises before even calling VAE encode
        pre_cancel = threading.Event()
        pre_cancel.set()
        torch_ns2, diffusers_ns2, pil_mod2, trace2 = _build_fake_multidiffusion_env()
        pipe2 = diffusers_ns2.StableDiffusionXLImg2ImgPipeline.from_pretrained("sdxl").to(
            device="cuda", dtype="bf16"
        )
        with self.assertRaises(JobCancelledError):
            run_latent_multidiffusion_rgba(
                pipe2,
                image=fx.image,
                regions=[LatentRegionSpec("mat_wood", fx.wood_prompt, fx.mat_wood_mask)],
                global_prompt=fx.global_prompt,
                cancel_event=pre_cancel,
                torch_module=torch_ns2,
                pil_image_module=pil_mod2,
            )
        self.assertEqual(trace2["vae_encode_calls"], 0)

        # Non-multiple-of-8 dimensions (37x29) pad cleanly to 40x32 and crop back to exact 37x29
        w, h = 37, 29
        rgb_in = bytes([120, 130, 140] * (w * h))
        mask_all = bytes([255] * (w * h))
        res_odd = run_latent_multidiffusion_img2img(
            pipe2,
            rgb_bytes=rgb_in,
            width=w,
            height=h,
            regions=[LatentRegionSpec("mat_wood", fx.wood_prompt, mask_all)],
            global_prompt=fx.global_prompt,
            strength=0.5,
            num_inference_steps=4,
            guidance_scale=1.0,  # also exercises no-CFG path
            device="cuda",
            torch_dtype="bf16",
            torch_module=torch_ns2,
            pil_image_module=pil_mod2,
        )
        self.assertEqual((res_odd.width, res_odd.height), (37, 29))
        self.assertEqual((res_odd.padded_width, res_odd.padded_height), (40, 32))
        self.assertEqual((res_odd.latent_width, res_odd.latent_height), (5, 4))
        self.assertEqual(len(res_odd.rgb_bytes), 37 * 29 * 3)


class TestQualityBenchmarkDryRunCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.sketch_path = self.tmp_dir / "sketch.png"
        self.ref_path = self.tmp_dir / "reference.png"
        generate_baseline_asset(self.sketch_path, size=64)
        generate_reference_style_asset(self.ref_path, size=64)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_dry_run_track_multidiffusion(self) -> None:
        rc = benchmark_cli_main(
            [
                "--dry-run",
                "--track",
                "multidiffusion",
                "--multidiffusion-size",
                "64",
                "--repeats",
                "2",
                "--no-warmup",
                "--output-dir",
                str(self.tmp_dir / "md_out"),
                "--run-id",
                "md-dry",
            ]
        )
        self.assertEqual(rc, EXIT_OK)
        run_dir = self.tmp_dir / "md_out" / "md-dry"
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "ok")
        self.assertEqual(manifest["execution_mode"], "dry_run")
        self.assertFalse(manifest["real_gpu_verified"])
        self.assertIn("multidiffusion", manifest["tracks"])
        self.assertNotIn("finish_quality", manifest["tracks"])

        md = manifest["tracks"]["multidiffusion"]
        self.assertTrue(md["comparison"]["all_invariants_passed"])
        for method in ("pixel_compositing", "latent_multidiffusion"):
            mrec = md["methods"][method]
            self.assertEqual(mrec["invariants"]["outside_lasso_changed_pixels"], 0)
            self.assertEqual(mrec["invariants"]["alpha_mismatched_pixels"], 0)
            self.assertEqual(mrec["invariants"]["transparent_bg_changed_pixels"], 0)
            self.assertGreater(mrec["distinct_color_evaluation"]["wood_interior_mean_l1_rgb_diff"], 0.0)
            self.assertGreater(mrec["same_color_evaluation"]["wood_interior_mean_l1_rgb_diff"], 0.0)
            self.assertIn("seam_discontinuity_ratio", mrec["same_color_evaluation"]["seam_discontinuity_normal"])
            self.assertEqual(mrec["stats"]["count"], 2)

        self.assertEqual(md["methods"]["latent_multidiffusion"]["execution_details"]["vae_encode_count"], 1)
        self.assertEqual(md["methods"]["latent_multidiffusion"]["execution_details"]["vae_decode_count"], 1)

        sheet = read_png_file(run_dir / "contact_sheet_multidiffusion.png")
        self.assertGreater(sheet.width, 1000)
        self.assertTrue((run_dir / "summary.md").is_file())

    def test_dry_run_track_finish_quality_with_controlnet_sweep(self) -> None:
        rc = benchmark_cli_main(
            [
                "--dry-run",
                "--track",
                "finish-quality",
                "--input",
                str(self.sketch_path),
                "--reference-image",
                str(self.ref_path),
                "--with-controlnet-sweep",
                "--repeats",
                "2",
                "--no-warmup",
                "--output-dir",
                str(self.tmp_dir / "fq_out"),
                "--run-id",
                "fq-dry",
            ]
        )
        self.assertEqual(rc, EXIT_OK)
        run_dir = self.tmp_dir / "fq_out" / "fq-dry"
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "ok")
        self.assertIn("finish_quality", manifest["tracks"])
        self.assertNotIn("multidiffusion", manifest["tracks"])

        fq = manifest["tracks"]["finish_quality"]
        names = [r["condition"] for r in fq["results"]]
        expected_names = [
            "euler_30step",
            "dpmpp_2m_karras_20step",
            "dpmpp_2m_karras_25step",
            "dpmpp_2m_karras_30step",
            "euler_a_25step",
            "instantstyle_style_only",
            "instantstyle_style_and_layout",
            "instantstyle_content_sub",
            "cn_0p25",
            "cn_0p50",
        ]
        self.assertEqual(names, expected_names)
        hashes = [r["output_sha256"] for r in fq["results"]]
        self.assertEqual(len(set(hashes)), len(expected_names))
        self.assertTrue((run_dir / "contact_sheet_finish_quality.png").is_file())
        self.assertTrue((run_dir / "summary.md").is_file())

    def test_dry_run_track_all_produces_both_contact_sheets(self) -> None:
        rc = benchmark_cli_main(
            [
                "--dry-run",
                "--track",
                "all",
                "--input",
                str(self.sketch_path),
                "--reference-image",
                str(self.ref_path),
                "--multidiffusion-size",
                "64",
                "--repeats",
                "1",
                "--no-warmup",
                "--output-dir",
                str(self.tmp_dir / "all_out"),
                "--run-id",
                "all-dry",
            ]
        )
        self.assertEqual(rc, EXIT_OK)
        run_dir = self.tmp_dir / "all_out" / "all-dry"
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn("multidiffusion", manifest["tracks"])
        self.assertIn("finish_quality", manifest["tracks"])
        self.assertTrue((run_dir / "contact_sheet_multidiffusion.png").is_file())
        self.assertTrue((run_dir / "contact_sheet_finish_quality.png").is_file())

    def test_validation_error_on_bad_strength(self) -> None:
        code, manifest, _ = run_quality_benchmark(
            QualityBenchmarkConfig(
                track="multidiffusion",
                output_dir=self.tmp_dir / "bad_cfg",
                run_id="bad",
                strength=0.0,
                backend="dry-run",
            )
        )
        self.assertEqual(code, EXIT_VALIDATION_ERROR)
        self.assertEqual(manifest["error"]["error_code"], "VALIDATION_ERROR")


class TestMockedCudaBenchmarkAndGpuPolicy(unittest.TestCase):
    def test_a100_bf16_casts_all_tracks_and_content_sub_embeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sketch = tmp_dir / "sketch.png"
            ref = tmp_dir / "ref.png"
            generate_baseline_asset(sketch, size=64)
            generate_reference_style_asset(ref, size=64)

            torch_ns, diffusers_ns, pil_mod, trace = _build_fake_multidiffusion_env(
                device_name="NVIDIA A100-SXM4-40GB",
                embed_initial_dtype="fp16",
            )
            backend = DiffusersQualityBenchmarkBackend(
                torch_module=torch_ns,
                diffusers_module=diffusers_ns,
                pil_image_module=pil_mod,
            )
            cfg = QualityBenchmarkConfig(
                track="all",
                output_dir=tmp_dir / "a100_run",
                run_id="a100-all",
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                variant="fp16",
                multidiffusion_size=64,
                input_path=sketch,
                reference_image_path=ref,
                with_controlnet_sweep=True,
                repeats=2,
                warmup=False,
            )
            code, manifest, _ = run_quality_benchmark(cfg, backend=backend)
            self.assertEqual(code, EXIT_OK)
            self.assertTrue(manifest["real_gpu_verified"])
            self.assertEqual(manifest["gpu"]["gpu_policy_matched"], "A100")
            self.assertEqual(manifest["overall"]["overall_peak_gpu_memory_bytes"], 19 * 1024**3)

            # Verify pipe.to(device="cuda", dtype="bf16") was called after base load,
            # after load_ip_adapter(), and on ControlNet + cn_pipe!
            bf16_casts = [c for c in trace["pipe_to_calls"] if c[1] == "cuda" and c[2] == "bf16"]
            self.assertGreaterEqual(len(bf16_casts), 4)
            self.assertTrue(all(c["pipe_dtype"] == "bf16" for c in trace["call_kwargs"]))

            # Verify instantstyle_content_sub explicitly cast embeds from fp16 -> (cuda, bf16)
            self.assertEqual(len(trace["content_sub_embed_dtypes"]), 2)
            self.assertTrue(all(dt == ("cuda", "bf16") for dt in trace["content_sub_embed_dtypes"]))

            # Verify Karras DPM++ and Euler A schedulers were constructed
            sched_set = set(trace["scheduler_classes_built"])
            self.assertIn(("EulerDiscreteScheduler", False), sched_set)
            self.assertIn(("DPMSolverMultistepScheduler", True), sched_set)
            self.assertIn(("EulerAncestralDiscreteScheduler", False), sched_set)

            # Verify ControlNet sweep loaded ControlNet and passed scales 0.25 and 0.50
            self.assertEqual(trace["controlnet_loaded"], 1)
            cn_scales = [c["controlnet_scale"] for c in trace["call_kwargs"] if c["has_control_image"]]
            self.assertEqual(cn_scales, [0.25, 0.25, 0.5, 0.5])

            # Verify IP-Adapter cleaned up at end of finish-quality track
            self.assertGreaterEqual(trace["unloaded_ip_adapters"], 1)

    def test_non_a100_h100_gpus_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for bad_gpu in ("Tesla T4", "NVIDIA L4", "NVIDIA GeForce RTX 4090"):
                torch_ns, diffusers_ns, pil_mod, _ = _build_fake_multidiffusion_env(
                    device_name=bad_gpu
                )
                backend = DiffusersQualityBenchmarkBackend(
                    torch_module=torch_ns,
                    diffusers_module=diffusers_ns,
                    pil_image_module=pil_mod,
                )
                code, manifest, _ = run_quality_benchmark(
                    QualityBenchmarkConfig(
                        track="multidiffusion",
                        output_dir=Path(tmp) / bad_gpu.replace(" ", "_"),
                        run_id="reject",
                        backend="diffusers",
                        device="cuda",
                        multidiffusion_size=64,
                    ),
                    backend=backend,
                )
                self.assertEqual(code, EXIT_ENV_POLICY_ERROR)
                self.assertEqual(manifest["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

    def test_cli_subprocess_rejects_diffusers_without_gpu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    "experiments/benchmark_quality_multidiffusion.py",
                    "--backend",
                    "diffusers",
                    "--device",
                    "cuda",
                    "--track",
                    "multidiffusion",
                    "--output-dir",
                    str(Path(tmp) / "nogpu"),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, EXIT_ENV_POLICY_ERROR)
            err = json.loads(proc.stderr)
            self.assertEqual(err["error"]["error_code"], "ENVIRONMENT_OR_GPU_POLICY_ERROR")

    def test_condition_builder_matches_issue49_matrix(self) -> None:
        base_conds = build_finish_quality_conditions(with_controlnet_sweep=False)
        self.assertEqual(len(base_conds), 8)
        cn_conds = build_finish_quality_conditions(with_controlnet_sweep=True)
        self.assertEqual(len(cn_conds), 10)
        self.assertEqual([c.name for c in cn_conds[-2:]], ["cn_0p25", "cn_0p50"])


if __name__ == "__main__":
    unittest.main()
