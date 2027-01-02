"""Unit and live HTTP integration tests for Issue #108 StreamDiffusion server API wiring.

Covers:
- Default-off (`--enable-stream-preview` False) backward compatibility:
  * `GET /capabilities` reports `features.stream_diffusion: False` and omits `stream_preview` mode.
  * `POST /generate` with `mode="stream_preview"` returns HTTP 422 `UNSUPPORTED_MODE`.
  * `POST /generate` with `phase` / `stream_mode` tags returns HTTP 422 `UNSUPPORTED_SETTING`.
- Opt-in `--enable-stream-preview` `/capabilities` parity with frontend
  (`web/src/editor/streamPreviewController.js:evaluateStreamDiffusionCompatibility` and
  `web/src/editor/generationSettingsStore.js:GenerationSettingsStore.supportsStreamDiffusion()`).
- Protocol validation & round-trip for `mode="stream_preview"`, `phase`, and `stream_mode`.
- Live HTTP `POST /generate` in `stream_preview` mode AND `StreamPreviewController`
  (`mode="preview"`, `phase="stroke_stream"`, `stream_mode="stream_diffusion"`) + `POST /stream/reset`:
  * Deterministic stream steps with `stream_preview_applied=True`, `stream_fallback_reason=None`,
    `similarity_skip_enabled=False`, straight-alpha preservation, and layer-switch auto-reset.
  * `phase="pen_up_final"` resetting stream state cleanly for high-detail handoff.
  * Mode switch (`stream_preview` <-> `finish` <-> `preview`) auto-resetting stream state.
- Live HTTP Condition C -> B fallback on multi-material, global reference image,
  per-material reference image, and lasso `region_mask_png_base64` (0px outside-lasso drift).
- Live HTTP mid-flight cancellation resetting stream state cleanly and recovering.
- Fake-pipe `DiffusersInferenceEngine` verification (single resident SDXL pipe
  `model_load_count == 1`, strict SDXL `added_cond_kwargs` validation, TAESDXL preview VAE vs
  full SDXL VAE on `pen_up_final`, C -> B fallback, mode-switch reset, cancellation reset,
  CUDA OOM cleanup + reset + recovery, and `POST /stream/reset`).
"""

from __future__ import annotations

from contextlib import nullcontext
import copy
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server import API_VERSION
from server.gpu_server import AssetInkGpuServer, GpuServerRuntime, build_arg_parser
from server.inference.base import InferenceEngineConfig, JobCancelledError
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, extract_mask_weights, mask_weights_to_rgba_image
from server.protocol import (
    ApiError,
    default_mock_capabilities,
    parse_generate_request,
    parse_generate_response,
    serialize_generate_request,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + path
    req_headers = dict(headers or {})
    data: bytes | None = None
    if isinstance(body, dict):
        data = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif isinstance(body, bytes):
        data = body
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return (
                resp.status,
                {k.lower(): v for k, v in resp.headers.items()},
                json.loads(raw.decode("utf-8")) if raw else None,
            )
    except urllib.error.HTTPError as err:
        raw = err.read()
        return (
            err.code,
            {k.lower(): v for k, v in err.headers.items()},
            json.loads(raw.decode("utf-8")) if raw else None,
        )


def _make_sketch_rgba(
    width: int = 64,
    height: int = 64,
    *,
    fill_rgb: tuple[int, int, int] = (139, 90, 43),
    extra_pixel: tuple[int, int, tuple[int, int, int, int]] | None = None,
) -> RgbaImage:
    buf = bytearray(width * height * 4)
    for y in range(12, min(height - 12, 52)):
        for x in range(12, min(width - 12, 52)):
            idx = (y * width + x) * 4
            alpha = 128 if x == 12 else 255
            buf[idx : idx + 4] = bytes((fill_rgb[0], fill_rgb[1], fill_rgb[2], alpha))
    if extra_pixel is not None:
        ex, ey, rgba = extra_pixel
        idx = (ey * width + ex) * 4
        buf[idx : idx + 4] = bytes(rgba)
    return RgbaImage(width=width, height=height, pixels=bytes(buf))


def _make_rect_mask(width: int, height: int, x0: int, y0: int, x1: int, y1: int) -> bytes:
    buf = bytearray(width * height)
    row = b"\xff" * (x1 - x0)
    for y in range(y0, y1):
        off = y * width + x0
        buf[off : off + len(row)] = row
    return bytes(buf)


def _make_single_material_payload(
    *,
    request_id: str,
    layer_id: str = "layer_01",
    edit_revision: int = 1,
    mode: str = "stream_preview",
    img: RgbaImage | None = None,
    include_single_material: bool = False,
    global_prompt: str = "stylized cedar wood prop",
    negative_prompt: str = "",
    phase: str | None = None,
    stream_mode: str | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    image = img or _make_sketch_rgba()
    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": layer_id,
        "edit_revision": edit_revision,
        "mode": mode,
        "image_png_base64": image.to_base64(),
        "global_prompt": global_prompt,
        "negative_prompt": negative_prompt,
        "settings": settings
        or {"steps": 4, "strength": 0.55, "guidance_scale": 1.5, "seed": 42},
    }
    if phase is not None:
        payload["phase"] = phase
    if stream_mode is not None:
        payload["stream_mode"] = stream_mode
    if include_single_material:
        # Cover every painted pixel with one material so plan.strategy == "single_pass"
        mask = bytes(255 if image.pixels[i * 4 + 3] > 0 else 0 for i in range(image.width * image.height))
        payload["materials"] = [
            {
                "id": "mat_wood",
                "name": "Wood",
                "prompt": "warm carved cedar wood",
                "color": "#8B5A2B",
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(
                    image.width, image.height, mask
                ).to_base64(),
            }
        ]
    return payload


def _start_server(
    engine: Any,
    *,
    load_sync: bool = True,
) -> tuple[AssetInkGpuServer, GpuServerRuntime, str, threading.Thread]:
    runtime = GpuServerRuntime(engine, quiet=True)
    runtime.start(load_sync=load_sync)
    srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
    host, port = srv.server_address[:2]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, runtime, f"http://{host}:{port}", thread


def _stop_server(srv: AssetInkGpuServer, runtime: GpuServerRuntime) -> None:
    srv.shutdown()
    srv.server_close()
    runtime.shutdown()


# ---------------------------------------------------------------------------
# Lightweight pure-Python FakeTensor & mocked CUDA SDXL stack for Diffusers tests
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


class _FakeTensor:
    def __init__(self, data: Any, *, device: str = "cuda", dtype: str = "bf16") -> None:
        self.data = data
        self.device = str(device)
        self.dtype = str(dtype)
        self.shape = _shape_of(data)

    def to(self, device: Any = None, dtype: Any = None) -> "_FakeTensor":
        out = _FakeTensor(
            _map_nested(self.data, lambda x: float(x)),
            device=str(device) if device is not None else self.device,
            dtype=str(dtype) if dtype is not None else self.dtype,
        )
        for attr in ("_src_rgb", "_src_size", "_rgb_bytes", "_rgb_size"):
            if hasattr(self, attr):
                setattr(out, attr, getattr(self, attr))
        return out

    def detach(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        out = _FakeTensor(self.data, device=self.device, dtype="fp32")
        for attr in ("_src_rgb", "_src_size", "_rgb_bytes", "_rgb_size"):
            if hasattr(self, attr):
                setattr(out, attr, getattr(self, attr))
        return out

    def cpu(self) -> "_FakeTensor":
        return _FakeTensor(self.data, device="cpu", dtype=self.dtype)

    def item(self) -> float:
        cur = self.data
        while isinstance(cur, list):
            cur = cur[0]
        return float(cur)

    def mean(self, dim: Any = None, keepdim: bool = False) -> "_FakeTensor":
        if dim == (2, 3) and len(self.shape) == 4:
            out = []
            for b in self.data:
                ch_list = []
                for c in b:
                    vals = [v for row in c for v in row]
                    m = sum(vals) / max(1, len(vals))
                    ch_list.append([[m]] if keepdim else m)
                out.append(ch_list)
            return _FakeTensor(out, device=self.device, dtype=self.dtype)
        return self

    def chunk(self, chunks: int, dim: int = 0) -> tuple["_FakeTensor", ...]:
        assert dim == 0 and chunks == 2
        half = len(self.data) // 2
        return (
            _FakeTensor(self.data[:half], device=self.device, dtype=self.dtype),
            _FakeTensor(self.data[half:], device=self.device, dtype=self.dtype),
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: Any) -> Any:
        sub = self.data[idx]
        if isinstance(sub, list):
            return _FakeTensor(sub, device=self.device, dtype=self.dtype)
        return sub

    def __add__(self, other: Any) -> "_FakeTensor":
        odata = other.data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x + y),
            device=self.device,
            dtype=self.dtype,
        )

    def __radd__(self, other: Any) -> "_FakeTensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "_FakeTensor":
        odata = other.data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x - y),
            device=self.device,
            dtype=self.dtype,
        )

    def __mul__(self, other: Any) -> "_FakeTensor":
        odata = other.data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x * y),
            device=self.device,
            dtype=self.dtype,
        )

    def __rmul__(self, other: Any) -> "_FakeTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_FakeTensor":
        odata = other.data if isinstance(other, _FakeTensor) else other
        return _FakeTensor(
            _binop_nested(self.data, odata, lambda x, y: x / y),
            device=self.device,
            dtype=self.dtype,
        )


def _build_fake_diffusers_stream_stack(
    *,
    gpu_name: str = "NVIDIA A100-SXM4-40GB",
    oom_on_unet_call: int | None = None,
    unet_hook: Any | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build mocked CUDA torch/diffusers/PIL stack enforcing SDXL added_cond_kwargs strictly."""
    trace: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "lora_load_calls": 0,
        "lora_enabled": False,
        "taesdxl_load_calls": 0,
        "encode_prompt_calls": [],
        "unet_calls": [],
        "pipe_calls": [],
        "vae_encode_kinds": [],
        "vae_decode_kinds": [],
        "empty_cache_calls": 0,
    }

    class FakeOutOfMemoryError(RuntimeError):
        pass

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
            self.seed = 0

        def manual_seed(self, seed: int) -> "FakeGenerator":
            self.seed = int(seed)
            return self

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.enable_timing = enable_timing
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: "FakeEvent") -> float:
            assert self.recorded and other.recorded
            return 14.25

    def fake_tensor(data: Any, device: Any = "cuda", dtype: Any = "bf16") -> _FakeTensor:
        return _FakeTensor(data, device=str(device), dtype=str(dtype))

    def fake_cat(tensors: list[_FakeTensor], dim: int = 0) -> _FakeTensor:
        assert dim == 0
        merged: list[Any] = []
        for t in tensors:
            merged.extend(t.data)
        return _FakeTensor(merged, device=tensors[0].device, dtype=tensors[0].dtype)

    def fake_randn(
        shape: tuple[int, ...],
        *,
        generator: Any = None,
        device: Any = "cuda",
        dtype: Any = "bf16",
    ) -> _FakeTensor:
        return _FakeTensor(_zeros_nested(shape, 0.05), device=str(device), dtype=str(dtype))

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeOutOfMemoryError,
        is_available=lambda: True,
        get_device_name=lambda idx=0: gpu_name,
        get_device_properties=lambda idx=0: types.SimpleNamespace(
            total_memory=40 * 1024 * 1024 * 1024
        ),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 7200 * 1024 * 1024,
        memory_reserved=lambda idx=0: 8100 * 1024 * 1024,
        max_memory_allocated=lambda idx=0: 7600 * 1024 * 1024,
        max_memory_reserved=lambda idx=0: 8400 * 1024 * 1024,
        empty_cache=lambda: trace.__setitem__(
            "empty_cache_calls", trace["empty_cache_calls"] + 1
        ),
        Event=FakeEvent,
    )
    fake_torch = types.SimpleNamespace(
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
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
    )

    class FakePilImage:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePilImage":
            return self

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePilImage(mode, size, bytes(data))
    )

    class FakeScheduler:
        def __init__(self, name: str = "lcm") -> None:
            self.name = name
            self.config = types.SimpleNamespace(name=name, timestep_scaling=10.0)
            self.timesteps = _FakeTensor(
                [999 - i * 20 for i in range(50)], device="cuda", dtype="int64"
            )
            self.alphas_cumprod = _FakeTensor(
                [max(0.01, 1.0 - (t / 1050.0)) for t in range(1000)],
                device="cpu",
                dtype="fp32",
            )
            self.order = 1

        @classmethod
        def from_config(cls, cfg: Any, **kwargs: Any) -> "FakeScheduler":
            return cls(name=getattr(cfg, "name", "lcm"))

        def set_timesteps(self, num_steps: int, device: str = "cuda") -> None:
            step = max(1, 1000 // max(1, num_steps))
            self.timesteps = _FakeTensor(
                [max(1, 999 - i * step) for i in range(num_steps)],
                device=device,
                dtype="int64",
            )

        def set_begin_index(self, idx: int) -> None:
            pass

        def scale_model_input(self, sample: _FakeTensor, t: Any) -> _FakeTensor:
            return sample

        def add_noise(
            self, init_lat: _FakeTensor, noise: _FakeTensor, t: Any
        ) -> _FakeTensor:
            return init_lat + 0.1 * noise

        def step(
            self,
            model_out: _FakeTensor,
            t: Any,
            latents: _FakeTensor,
            return_dict: bool = False,
            **kw: Any,
        ) -> tuple[_FakeTensor]:
            return (latents - 0.05 * model_out,)

    class FakeImageProcessor:
        def preprocess(self, pil_img: FakePilImage) -> _FakeTensor:
            w, h = pil_img.size
            t = _FakeTensor(
                _zeros_nested((1, 3, max(2, h // 8), max(2, w // 8)), 0.25),
                device="cpu",
                dtype="fp32",
            )
            t._src_rgb = pil_img.tobytes()  # type: ignore[attr-defined]
            t._src_size = (w, h)  # type: ignore[attr-defined]
            return t

        def postprocess(
            self, decoded: _FakeTensor, output_type: str = "pil"
        ) -> list[FakePilImage]:
            rgb = getattr(decoded, "_rgb_bytes", None)
            size = getattr(decoded, "_rgb_size", (64, 64))
            if rgb is None:
                w, h = size
                rgb = bytes([140, 150, 160] * (w * h))
            return [FakePilImage("RGB", size, rgb)]

    class FakeVae:
        def __init__(self, kind: str) -> None:
            self.kind = kind
            self.dtype = "bf16"
            self.device = "cuda"
            self.config = types.SimpleNamespace(scaling_factor=0.13025, shift_factor=None)

        def to(self, device: Any = None, dtype: Any = None) -> "FakeVae":
            if device is not None:
                self.device = str(device)
            if dtype is not None:
                self.dtype = str(dtype)
            return self

        def eval(self) -> "FakeVae":
            return self

        def encode(self, img_tensor: _FakeTensor) -> Any:
            trace["vae_encode_kinds"].append(self.kind)
            src_rgb = getattr(img_tensor, "_src_rgb", b"\x80" * (64 * 64 * 3))
            w, h = getattr(img_tensor, "_src_size", (64, 64))
            mean_val = (sum(src_rgb[:96]) / max(1, len(src_rgb[:96]))) / 255.0
            lat = _FakeTensor(
                _zeros_nested((1, 4, max(2, h // 8), max(2, w // 8)), mean_val),
                device=self.device,
                dtype=self.dtype,
            )
            if self.kind == "taesdxl":
                return types.SimpleNamespace(latents=lat)
            return types.SimpleNamespace(
                latent_dist=types.SimpleNamespace(sample=lambda generator=None: lat)
            )

        def decode(
            self, latents: _FakeTensor, return_dict: bool = False
        ) -> tuple[_FakeTensor]:
            trace["vae_decode_kinds"].append(self.kind)
            _, _, lh, lw = latents.shape
            w, h = lw * 8, lh * 8
            val = int(max(0, min(255, round(latents.item() * 20.0 + 115.0))))
            out_t = _FakeTensor(
                _zeros_nested((1, 3, lh, lw), 0.1), device=self.device, dtype=self.dtype
            )
            out_t._rgb_bytes = bytes([val, (val + 19) % 256, (val + 37) % 256] * (w * h))  # type: ignore[attr-defined]
            out_t._rgb_size = (w, h)  # type: ignore[attr-defined]
            return (out_t,)

    class FakeAutoencoderTiny:
        @classmethod
        def from_pretrained(cls, repo: str, **kwargs: Any) -> FakeVae:
            trace["taesdxl_load_calls"] += 1
            return FakeVae("taesdxl")

    class FakeUnet:
        def __init__(self) -> None:
            self.dtype = "bf16"
            self.device = "cuda"

        def __call__(
            self,
            sample: _FakeTensor,
            timestep: _FakeTensor,
            *,
            encoder_hidden_states: _FakeTensor,
            added_cond_kwargs: dict[str, Any] | None = None,
            return_dict: bool = False,
        ) -> tuple[_FakeTensor]:
            if added_cond_kwargs is None:
                raise TypeError("argument of type 'NoneType' is not iterable")
            if "text_embeds" not in added_cond_kwargs or "time_ids" not in added_cond_kwargs:
                raise ValueError("SDXL UNet requires text_embeds and time_ids")
            te = added_cond_kwargs["text_embeds"]
            ti = added_cond_kwargs["time_ids"]
            assert (
                sample.shape[0]
                == encoder_hidden_states.shape[0]
                == te.shape[0]
                == ti.shape[0]
            )
            call_num = len(trace["unet_calls"]) + 1
            trace["unet_calls"].append(
                {
                    "call_num": call_num,
                    "sample_shape": sample.shape,
                    "sample_device": sample.device,
                    "sample_dtype": sample.dtype,
                    "text_embeds_shape": te.shape,
                    "text_embeds_device": te.device,
                    "text_embeds_dtype": te.dtype,
                    "time_ids_shape": ti.shape,
                    "time_ids_device": ti.device,
                    "time_ids_dtype": ti.dtype,
                    "time_ids_first_row": list(ti.data[0]),
                    "lora_enabled": trace["lora_enabled"],
                }
            )
            if oom_on_unet_call is not None and call_num == oom_on_unet_call:
                raise FakeOutOfMemoryError("CUDA out of memory in stream UNet")
            if unet_hook is not None:
                unet_hook(call_num)
            return (sample * 0.15,)

    class FakeSdxlPipeline:
        def __init__(self) -> None:
            self.unet = FakeUnet()
            self.vae = FakeVae("full")
            self.scheduler = FakeScheduler("euler")
            self.image_processor = FakeImageProcessor()
            self.config = types.SimpleNamespace(requires_aesthetics_score=False)
            self.vae_scale_factor = 8
            self.dtype = "bf16"
            self.device = "cuda"
            self._commit_hash = "fake-sdxl-stream-rev"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeSdxlPipeline":
            trace["from_pretrained_calls"] += 1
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
            trace["lora_load_calls"] += 1

        def enable_lora(self) -> None:
            trace["lora_enabled"] = True

        def disable_lora(self) -> None:
            trace["lora_enabled"] = False

        def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
            pass

        def encode_prompt(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            device: Any = "cuda",
            do_classifier_free_guidance: bool = True,
            **kwargs: Any,
        ) -> tuple[_FakeTensor, _FakeTensor | None, _FakeTensor, _FakeTensor | None]:
            trace["encode_prompt_calls"].append(
                {"prompt": prompt, "negative_prompt": negative_prompt, "do_cfg": do_classifier_free_guidance}
            )
            pe = _FakeTensor(_zeros_nested((1, 4, 8), 0.3), device=str(device), dtype="bf16")
            pp = _FakeTensor(_zeros_nested((1, 16), 0.4), device=str(device), dtype="bf16")
            if do_classifier_free_guidance:
                npe = _FakeTensor(_zeros_nested((1, 4, 8), 0.1), device=str(device), dtype="bf16")
                npp = _FakeTensor(_zeros_nested((1, 16), 0.15), device=str(device), dtype="bf16")
            else:
                npe = None
                npp = None
            return (pe, npe, pp, npp)

        def __call__(
            self,
            *,
            image: FakePilImage,
            strength: float = 0.55,
            num_inference_steps: int = 4,
            guidance_scale: float = 1.5,
            generator: Any = None,
            prompt: str | None = None,
            negative_prompt: str | None = None,
            prompt_embeds: Any = None,
            pooled_prompt_embeds: Any = None,
            negative_prompt_embeds: Any = None,
            negative_pooled_prompt_embeds: Any = None,
            callback_on_step_end: Any = None,
            **kwargs: Any,
        ) -> Any:
            trace["pipe_calls"].append(
                {
                    "vae_kind": getattr(self.vae, "kind", "unknown"),
                    "lora_enabled": trace["lora_enabled"],
                    "steps": num_inference_steps,
                    "strength": strength,
                    "size": image.size,
                }
            )
            eff_steps = max(1, int(num_inference_steps * strength))
            for step_idx in range(eff_steps):
                if callback_on_step_end is not None:
                    callback_on_step_end(self, step_idx, step_idx, {})
            seed_off = ((generator.seed if generator else 0) + len(trace["pipe_calls"]) * 5) & 0x3F
            out_bytes = bytes((b ^ (0x12 + (seed_off & 0x0F))) for b in image.tobytes())
            return types.SimpleNamespace(
                images=[FakePilImage("RGB", image.size, out_bytes)]
            )

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakeSdxlPipeline,
        EulerDiscreteScheduler=FakeScheduler,
        EulerAncestralDiscreteScheduler=FakeScheduler,
        DPMSolverMultistepScheduler=FakeScheduler,
        DDIMScheduler=FakeScheduler,
        LCMScheduler=FakeScheduler,
        AutoencoderTiny=FakeAutoencoderTiny,
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeVae("full")),
    )
    return fake_torch, fake_diffusers, fake_pil, trace


# ---------------------------------------------------------------------------
# 1. CLI Flags, Protocol Validation & Default-Off Backward Compatibility
# ---------------------------------------------------------------------------


class TestStreamPreviewProtocolAndDefaults(unittest.TestCase):
    def test_cli_flag_defaults_to_false_and_opts_in(self) -> None:
        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertFalse(default_args.enable_stream_preview)

        enabled_args = parser.parse_args(["--enable-stream-preview"])
        self.assertTrue(enabled_args.enable_stream_preview)

    def test_default_off_capabilities_and_422_rejection(self) -> None:
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            st, _, caps = _http_request(base_url, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertFalse(caps["features"]["stream_diffusion"])
            self.assertNotIn("stream_preview", caps)
            self.assertNotIn("stream_preview", caps["modes"])

            # Direct mode="stream_preview" -> 422 UNSUPPORTED_MODE
            p_mode = _make_single_material_payload(
                request_id="sp-off-mode", mode="stream_preview"
            )
            st_m, _, body_m = _http_request(base_url, "POST", "/generate", body=p_mode)
            self.assertEqual(st_m, 422)
            self.assertEqual(body_m["error_code"], "UNSUPPORTED_MODE")

            # Stream tags on mode="preview" when disabled -> 422 UNSUPPORTED_SETTING
            p_tags = _make_single_material_payload(
                request_id="sp-off-tags",
                mode="preview",
                phase="stroke_stream",
                stream_mode="stream_diffusion",
            )
            st_t, _, body_t = _http_request(base_url, "POST", "/generate", body=p_tags)
            self.assertEqual(st_t, 422)
            self.assertEqual(body_t["error_code"], "UNSUPPORTED_SETTING")

            # Standard preview remains 100% functional
            p_ok = _make_single_material_payload(request_id="sp-off-ok", mode="preview")
            st_ok, _, body_ok = _http_request(base_url, "POST", "/generate", body=p_ok)
            self.assertEqual(st_ok, 200)
            resp = parse_generate_response(body_ok)
            self.assertFalse(resp.applied_settings["stream_preview_applied"])
            self.assertIsNone(resp.applied_settings["stream_fallback_reason"])
            self.assertFalse(resp.applied_settings["similarity_skip_enabled"])
        finally:
            _stop_server(srv, runtime)

    def test_protocol_roundtrip_and_invalid_stream_fields(self) -> None:
        caps_on = default_mock_capabilities(enable_stream_preview=True)
        caps_off = default_mock_capabilities(enable_stream_preview=False)

        raw_sp = _make_single_material_payload(request_id="proto-sp-1", mode="stream_preview")
        req_sp = parse_generate_request(raw_sp, caps_on)
        self.assertEqual(req_sp.mode, "stream_preview")
        self.assertTrue(req_sp.wants_stream_preview)
        self.assertFalse(req_sp.is_pen_up_final)

        with self.assertRaises(ApiError) as ctx_off:
            parse_generate_request(raw_sp, caps_off)
        self.assertEqual(ctx_off.exception.http_status, 422)
        self.assertEqual(ctx_off.exception.error_code, "UNSUPPORTED_MODE")

        raw_ctrl = _make_single_material_payload(
            request_id="proto-ctrl-1",
            mode="preview",
            phase="stroke_stream",
            stream_mode="stream_diffusion",
        )
        req_ctrl = parse_generate_request(raw_ctrl, caps_on)
        self.assertTrue(req_ctrl.wants_stream_preview)
        self.assertFalse(req_ctrl.is_pen_up_final)
        reserialized = serialize_generate_request(req_ctrl)
        self.assertEqual(reserialized["phase"], "stroke_stream")
        self.assertEqual(reserialized["stream_mode"], "stream_diffusion")

        raw_final = _make_single_material_payload(
            request_id="proto-final-1",
            mode="preview",
            phase="pen_up_final",
        )
        req_final = parse_generate_request(raw_final, caps_on)
        self.assertFalse(req_final.wants_stream_preview)
        self.assertTrue(req_final.is_pen_up_final)

        # Invalid phase / stream_mode / finish + stream_diffusion rejected with 422
        for bad_overrides in (
            {"mode": "preview", "phase": "bogus_phase"},
            {"mode": "preview", "stream_mode": "turbo_magic"},
            {"mode": "finish", "stream_mode": "stream_diffusion"},
        ):
            bad = _make_single_material_payload(request_id="proto-bad", **bad_overrides)
            with self.assertRaises(ApiError) as ctx_bad:
                parse_generate_request(bad, caps_on)
            self.assertEqual(ctx_bad.exception.http_status, 422)
            self.assertEqual(ctx_bad.exception.error_code, "UNSUPPORTED_SETTING")


# ---------------------------------------------------------------------------
# 2. Capabilities Parity with Frontend (`streamPreviewController.js` & `generationSettingsStore.js`)
# ---------------------------------------------------------------------------


class TestCapabilitiesFrontendParity(unittest.TestCase):
    def test_enabled_capabilities_shape_and_js_parity(self) -> None:
        eng_off = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=False)
        )
        eng_on = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=True)
        )
        eng_nocfg = StubInferenceEngine(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                enable_stream_preview=True,
                preview_no_cfg=True,
            )
        )
        s_off, r_off, url_off, _ = _start_server(eng_off)
        s_on, r_on, url_on, _ = _start_server(eng_on)
        s_nc, r_nc, url_nc, _ = _start_server(eng_nocfg)
        try:
            _, _, caps_off = _http_request(url_off, "GET", "/capabilities")
            _, _, caps_on = _http_request(url_on, "GET", "/capabilities")
            _, _, caps_nc = _http_request(url_nc, "GET", "/capabilities")

            self.assertFalse(caps_off["features"]["stream_diffusion"])
            self.assertTrue(caps_on["features"]["stream_diffusion"])
            self.assertTrue(caps_on["stream_preview"]["supported"])
            self.assertTrue(caps_on["stream_preview"]["supports_reset"])
            self.assertFalse(caps_on["stream_preview"]["similarity_skip_enabled"])
            self.assertEqual(caps_on["stream_preview"]["reset_endpoint"], "/stream/reset")

            sp_mode = caps_on["modes"]["stream_preview"]
            self.assertTrue(sp_mode["supported"])
            self.assertTrue(sp_mode["accepts_stream_tags"])
            self.assertFalse(sp_mode["supports_multi_material"])
            self.assertFalse(sp_mode["supports_reference_image"])
            self.assertFalse(sp_mode["supports_per_material_reference"])
            self.assertFalse(sp_mode["supports_region_mask"])
            self.assertFalse(sp_mode["similarity_skip_enabled"])
            self.assertTrue(sp_mode["supports_negative_prompt"])
            self.assertFalse(caps_nc["modes"]["stream_preview"]["supports_negative_prompt"])

            # Verify EXACT runtime parity with real frontend ESM modules when Node.js is available
            node_bin = shutil.which("node")
            if node_bin:
                js_script = """
import { evaluateStreamDiffusionCompatibility } from './web/src/editor/streamPreviewController.js';
import { GenerationSettingsStore } from './web/src/editor/generationSettingsStore.js';

const { capsOff, capsOn, capsNoCfg } = JSON.parse(process.argv[1]);

const storeOff = new GenerationSettingsStore({ capabilities: capsOff });
const storeOn = new GenerationSettingsStore({ capabilities: capsOn });

const out = {
  storeOffSupports: storeOff.supportsStreamDiffusion(),
  storeOnSupports: storeOn.supportsStreamDiffusion(),
  offSingle: evaluateStreamDiffusionCompatibility(capsOff, { materialCount: 1 }),
  onSingle: evaluateStreamDiffusionCompatibility(capsOn, { materialCount: 1 }),
  onMulti: evaluateStreamDiffusionCompatibility(capsOn, { materialCount: 2 }),
  onGlobalRef: evaluateStreamDiffusionCompatibility(capsOn, { materialCount: 1, hasReferenceImage: true }),
  onMatRef: evaluateStreamDiffusionCompatibility(capsOn, { materialCount: 1, hasPerMaterialReference: true }),
  onLasso: evaluateStreamDiffusionCompatibility(capsOn, { materialCount: 1, hasRegionMask: true }),
  onNegWithCfg: evaluateStreamDiffusionCompatibility(capsOn, { materialCount: 1, hasNegativePrompt: true }),
  onNegNoCfg: evaluateStreamDiffusionCompatibility(capsNoCfg, { materialCount: 1, hasNegativePrompt: true }),
};
console.log(JSON.stringify(out));
"""
                proc = subprocess.run(
                    [
                        node_bin,
                        "--input-type=module",
                        "-e",
                        js_script,
                        json.dumps({"capsOff": caps_off, "capsOn": caps_on, "capsNoCfg": caps_nc}),
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                js_res = json.loads(proc.stdout)
                self.assertFalse(js_res["storeOffSupports"])
                self.assertTrue(js_res["storeOnSupports"])
                self.assertFalse(js_res["offSingle"]["supported"])
                self.assertEqual(js_res["offSingle"]["fallbackReason"], "capability_unsupported")
                self.assertTrue(js_res["onSingle"]["supported"])
                self.assertEqual(js_res["onSingle"]["effectiveMode"], "stream_diffusion")
                self.assertTrue(js_res["onSingle"]["acceptsStreamTags"])
                self.assertFalse(js_res["onMulti"]["supported"])
                self.assertEqual(js_res["onMulti"]["fallbackReason"], "multi_material_unsupported")
                self.assertFalse(js_res["onGlobalRef"]["supported"])
                self.assertEqual(js_res["onGlobalRef"]["fallbackReason"], "reference_image_unsupported")
                # Issue #156 (PR #179): client-side per-material references are retired and never
                # sent over HTTP, so legacy saved `material.reference` keeps Condition C compatible
                # (while server-side raw `materials[].reference` still cleanly falls back).
                self.assertTrue(js_res["onMatRef"]["supported"])
                self.assertEqual(js_res["onMatRef"]["effectiveMode"], "stream_diffusion")
                self.assertIsNone(js_res["onMatRef"]["fallbackReason"])
                self.assertFalse(js_res["onLasso"]["supported"])
                self.assertEqual(js_res["onLasso"]["fallbackReason"], "region_mask_unsupported")
                self.assertTrue(js_res["onNegWithCfg"]["supported"])
                self.assertFalse(js_res["onNegNoCfg"]["supported"])
                self.assertEqual(
                    js_res["onNegNoCfg"]["fallbackReason"], "negative_prompt_unsupported"
                )
        finally:
            _stop_server(s_off, r_off)
            _stop_server(s_on, r_on)
            _stop_server(s_nc, r_nc)

    def test_live_stream_preview_controller_condition_c_against_enabled_server(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("Node.js not available in test environment")

        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=True)
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            js_script = """
import { LayerStore } from './web/src/canvas/layerStore.js';
import { PaletteStore } from './web/src/canvas/paletteStore.js';
import { ConnectionManager } from './web/src/editor/connectionManager.js';
import { GenerationSettingsStore } from './web/src/editor/generationSettingsStore.js';
import {
  StreamPreviewController,
  STREAM_PREVIEW_MODES,
  STREAM_PHASES,
} from './web/src/editor/streamPreviewController.js';

const baseUrl = process.argv[1];
const samplePngDataUrl = 'data:image/png;base64,' + process.argv[2];

if (typeof globalThis.ImageData === 'undefined') {
  globalThis.ImageData = class ImageData {
    constructor(dataOrWidth, widthOrHeight, maybeHeight) {
      if (dataOrWidth instanceof Uint8ClampedArray) {
        this.data = dataOrWidth;
        this.width = widthOrHeight;
        this.height = maybeHeight;
      } else {
        this.width = dataOrWidth;
        this.height = widthOrHeight;
        this.data = new Uint8ClampedArray(this.width * this.height * 4);
      }
    }
  };
}

function makeMockCanvas(w, h) {
  const rgba = new Uint8ClampedArray(w * h * 4);
  const ctx = {
    fillStyle: '#000000',
    globalAlpha: 1,
    globalCompositeOperation: 'source-over',
    fillRect(x, y, rw, rh) {
      const hex = String(this.fillStyle || '#000000').replace('#', '');
      const r = parseInt(hex.slice(0, 2), 16) || 0;
      const g = parseInt(hex.slice(2, 4), 16) || 0;
      const b = parseInt(hex.slice(4, 6), 16) || 0;
      for (let py = Math.max(0, y); py < Math.min(h, y + rh); py += 1) {
        for (let px = Math.max(0, x); px < Math.min(w, x + rw); px += 1) {
          const idx = (py * w + px) * 4;
          rgba[idx] = r;
          rgba[idx + 1] = g;
          rgba[idx + 2] = b;
          rgba[idx + 3] = 255;
        }
      }
    },
    clearRect(x, y, rw, rh) {
      for (let py = Math.max(0, y); py < Math.min(h, y + rh); py += 1) {
        for (let px = Math.max(0, x); px < Math.min(w, x + rw); px += 1) {
          const idx = (py * w + px) * 4;
          rgba[idx] = rgba[idx + 1] = rgba[idx + 2] = rgba[idx + 3] = 0;
        }
      }
    },
    drawImage() {},
    getImageData(x, y, rw, rh) {
      return { width: rw, height: rh, data: new Uint8ClampedArray(rgba) };
    },
    putImageData(imgData) {
      rgba.set(imgData.data.subarray(0, rgba.length));
    },
    save() {},
    restore() {},
    setTransform() {},
  };
  return {
    width: w,
    height: h,
    _rgba: rgba,
    getContext() { return ctx; },
    toDataURL() { return samplePngDataUrl; },
  };
}

const calls = [];
const wrappedFetch = async (url, init) => {
  const res = await fetch(url, init);
  if (String(url).endsWith('/generate')) {
    const reqBody = JSON.parse(init.body);
    const text = await res.clone().text();
    calls.push({ status: res.status, req: reqBody, res: JSON.parse(text) });
  }
  return res;
};

const layerStore = new LayerStore({ width: 64, height: 64, createCanvas: makeMockCanvas });
const paletteStore = new PaletteStore();
layerStore.setPaletteStore(paletteStore);

const engine = {
  layerStore,
  paletteStore,
  applyLayerPreview(layerId, rev, source, meta) {
    return layerStore.applyPreview(layerId, rev, source, meta);
  },
  setLayerAutoPreview(layerId, enabled) {
    return layerStore.setLayerAutoPreview(layerId, enabled);
  },
  clearAllPreviews() { return layerStore.clearAllPreviews(); },
  setOverlayRenderer() {},
  scheduleRender() {},
  render() {},
  getState() { return { isDrawing: false }; },
  on() { return () => {}; },
};

const generationSettings = new GenerationSettingsStore();
const conn = new ConnectionManager({
  engine,
  layerStore,
  paletteStore,
  generationSettings,
  fetchImpl: wrappedFetch,
  storage: null,
  decodePngToCanvas: async () => makeMockCanvas(64, 64),
});

const ctrl = new StreamPreviewController({
  engine,
  layerStore,
  paletteStore,
  connectionManager: conn,
  generationSettings,
  mode: STREAM_PREVIEW_MODES.STREAM_DIFFUSION,
  decodePng: async () => makeMockCanvas(64, 64),
  autoStart: true,
});

try {
  const srv = conn.registerServer({ name: 'Stream Stub', url: baseUrl, kindHint: 'gpu', select: true });
  await conn.selectServer(srv.id);
  const cRes = await conn.connect();
  if (!cRes.ok) throw new Error('connect failed');

  const layer = layerStore.getActiveLayer();
  engine.setLayerAutoPreview(layer.id, true);
  paletteStore.setGlobalPrompt('stylized carved cedar wood prop');

  // Condition C during-stroke frame + pen-up final against live enabled server
  ctrl.notifyStrokeStart({ layerId: layer.id, tool: 'brush' });
  layer.drawingCtx.fillStyle = '#8B5A2B';
  layer.drawingCtx.fillRect(12, 12, 24, 24);
  layerStore.incrementEditRevision(layer.id);
  await ctrl.waitForIdle();

  ctrl.commitStrokeEnd({
    layerId: layer.id,
    tool: 'brush',
    draw: () => {
      layer.drawingCtx.fillStyle = '#D97706';
      layer.drawingCtx.fillRect(36, 16, 4, 12);
      layerStore.incrementEditRevision(layer.id);
    },
  });
  await ctrl.waitForIdle();

  const snap = ctrl.getMetricsSnapshot();
  console.log(JSON.stringify({
    supportsStreamDiffusion: generationSettings.supportsStreamDiffusion(),
    calls: calls.map((c) => ({
      status: c.status,
      reqMode: c.req.mode,
      reqPhase: c.req.phase || null,
      reqStreamMode: c.req.stream_mode || null,
      streamPreviewApplied: c.res.applied_settings?.stream_preview_applied,
      streamPhase: c.res.applied_settings?.stream_phase,
      fallbackReason: c.res.applied_settings?.stream_fallback_reason,
      similaritySkipEnabled: c.res.applied_settings?.similarity_skip_enabled,
    })),
    finalFrameMissing: snap.summary.final_frame_missing_count,
    fallbackCount: snap.counters.fallback_to_b,
  }));
} finally {
  ctrl.destroy();
  conn.destroy();
  generationSettings.destroy();
}
"""
            sample_b64 = _make_sketch_rgba(64, 64).to_base64()
            proc = subprocess.run(
                [node_bin, "--input-type=module", "-e", js_script, base_url, sample_b64],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                self.fail(f"Node StreamPreviewController test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            res = json.loads(proc.stdout)
            self.assertTrue(res["supportsStreamDiffusion"])
            self.assertEqual(res["finalFrameMissing"], 0)
            self.assertEqual(res["fallbackCount"], 0)
            self.assertGreaterEqual(len(res["calls"]), 2)
            # First call during stroke ran Condition C end-to-end with zero HTTP 422!
            first = res["calls"][0]
            self.assertEqual(first["status"], 200)
            self.assertEqual(first["reqMode"], "preview")
            self.assertEqual(first["reqPhase"], "stroke_stream")
            self.assertEqual(first["reqStreamMode"], "stream_diffusion")
            self.assertTrue(first["streamPreviewApplied"])
            self.assertIsNone(first["fallbackReason"])
            self.assertFalse(first["similaritySkipEnabled"])
            # Final call on pen-up ran pen_up_final handoff cleanly!
            last = res["calls"][-1]
            self.assertEqual(last["status"], 200)
            self.assertEqual(last["reqPhase"], "pen_up_final")
            self.assertFalse(last["streamPreviewApplied"])
            self.assertEqual(last["streamPhase"], "pen_up_final")
        finally:
            _stop_server(srv, runtime)


# ---------------------------------------------------------------------------
# 3. Live HTTP Stub Engine: Stream Mode, Controller Tags, Fallback, Reset, Cancel
# ---------------------------------------------------------------------------


class TestLiveStubStreamPreviewApi(unittest.TestCase):
    def test_stream_preview_mode_controller_tags_reset_and_pen_up_final(self) -> None:
        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=True)
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            # 1) Direct mode="stream_preview" with single material -> Condition C runs
            img1 = _make_sketch_rgba()
            p1 = _make_single_material_payload(
                request_id="live-sp-1",
                layer_id="layer_01",
                edit_revision=1,
                mode="stream_preview",
                img=img1,
                include_single_material=True,
            )
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p1)
            self.assertEqual(s1, 200, f"Unexpected response: {b1}")
            r1 = parse_generate_response(b1)
            self.assertEqual(r1.mode, "stream_preview")
            self.assertEqual((r1.image.width, r1.image.height), (64, 64))
            self.assertEqual(r1.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(r1.image.get_pixel(12, 20)[3], 128)
            self.assertTrue(r1.applied_settings["stream_preview_applied"])
            self.assertIsNone(r1.applied_settings["stream_fallback_reason"])
            self.assertFalse(r1.applied_settings["similarity_skip_enabled"])
            self.assertEqual(r1.applied_settings["stream_unet_calls"], 1)
            self.assertFalse(r1.applied_settings["stream_skipped"])
            epoch1 = r1.applied_settings["stream_epoch"]

            # 2) Thin 1px stroke on same layer via StreamPreviewController tags -> NOT skipped, same epoch
            img2 = _make_sketch_rgba(extra_pixel=(30, 30, (255, 255, 255, 255)))
            p2 = _make_single_material_payload(
                request_id="live-sp-2",
                layer_id="layer_01",
                edit_revision=2,
                mode="preview",
                phase="stroke_stream",
                stream_mode="stream_diffusion",
                img=img2,
                include_single_material=True,
            )
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=p2)
            self.assertEqual(s2, 200)
            r2 = parse_generate_response(b2)
            self.assertEqual(r2.mode, "preview")
            self.assertTrue(r2.applied_settings["stream_preview_applied"])
            self.assertIsNone(r2.applied_settings["stream_fallback_reason"])
            self.assertFalse(r2.applied_settings["similarity_skip_enabled"])
            self.assertFalse(r2.applied_settings["stream_skipped"])
            self.assertEqual(r2.applied_settings["stream_epoch"], epoch1)

            # 3) Layer switch auto-resets stream state (0 cross-layer contamination)
            p3 = _make_single_material_payload(
                request_id="live-sp-3",
                layer_id="layer_02",
                edit_revision=1,
                mode="stream_preview",
                img=img2,
            )
            s3, _, b3 = _http_request(base_url, "POST", "/generate", body=p3)
            self.assertEqual(s3, 200)
            r3 = parse_generate_response(b3)
            self.assertTrue(r3.applied_settings["stream_preview_applied"])
            self.assertGreater(r3.applied_settings["stream_epoch"], epoch1)
            epoch_after_layer = r3.applied_settings["stream_epoch"]

            # 4) Explicit POST /stream/reset (empty body & JSON body)
            sr_empty, _, br_empty = _http_request(base_url, "POST", "/stream/reset", body=b"")
            self.assertEqual(sr_empty, 200)
            self.assertEqual(br_empty["api_version"], API_VERSION)
            self.assertEqual(br_empty["status"], "reset")
            self.assertGreater(br_empty["stream_epoch"], epoch_after_layer)
            self.assertGreaterEqual(br_empty["cleared_slots"], 1)

            sr_json, _, br_json = _http_request(
                base_url,
                "POST",
                "/stream/reset",
                body={"reason": "project_switch", "clear_prompt_cache": True},
            )
            self.assertEqual(sr_json, 200)
            self.assertEqual(br_json["status"], "reset")
            self.assertEqual(br_json["reason"], "project_switch")
            self.assertGreater(br_json["stream_epoch"], br_empty["stream_epoch"])

            # Invalid /stream/reset body -> 400
            sr_bad, _, br_bad = _http_request(
                base_url,
                "POST",
                "/stream/reset",
                body={"reason": "", "clear_prompt_cache": "yes"},
            )
            self.assertEqual(sr_bad, 400)
            self.assertEqual(br_bad["error_code"], "INVALID_FIELD_TYPE")

            # 5) pen_up_final resets stream state and runs high-detail preview
            epoch_before_final = br_json["stream_epoch"]
            p_final = _make_single_material_payload(
                request_id="live-sp-final",
                layer_id="layer_02",
                edit_revision=2,
                mode="preview",
                phase="pen_up_final",
                img=img2,
            )
            sf, _, bf = _http_request(base_url, "POST", "/generate", body=p_final)
            self.assertEqual(sf, 200)
            rf = parse_generate_response(bf)
            self.assertFalse(rf.applied_settings["stream_preview_applied"])
            self.assertEqual(rf.applied_settings["stream_phase"], "pen_up_final")
            self.assertGreater(rf.applied_settings["stream_epoch"], epoch_before_final)

            # 6) Mode switch stream_preview -> finish resets stream state automatically
            p4 = _make_single_material_payload(
                request_id="live-sp-4", layer_id="layer_02", edit_revision=3, mode="stream_preview"
            )
            s4, _, b4 = _http_request(base_url, "POST", "/generate", body=p4)
            self.assertEqual(s4, 200)
            epoch_in_stream = b4["applied_settings"]["stream_epoch"]

            p_fin = _make_single_material_payload(
                request_id="live-sp-finish", layer_id="layer_02", edit_revision=3, mode="finish"
            )
            sfin, _, bfin = _http_request(base_url, "POST", "/generate", body=p_fin)
            self.assertEqual(sfin, 200)
            self.assertFalse(bfin["applied_settings"]["stream_preview_applied"])
            self.assertGreater(bfin["applied_settings"]["stream_epoch"], epoch_in_stream)
        finally:
            _stop_server(srv, runtime)

    def test_condition_c_to_b_fallback_multi_material_reference_and_lasso(self) -> None:
        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", enable_stream_preview=True)
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            # A) Multi-material fixture in mode="stream_preview" -> Condition C -> B fallback
            multi = _load_fixture("request_whole_no_ref.json")
            multi["request_id"] = "fb-multi-1"
            multi["mode"] = "stream_preview"
            s_m, _, b_m = _http_request(base_url, "POST", "/generate", body=multi)
            self.assertEqual(s_m, 200, f"Unexpected multi-material response: {b_m}")
            r_m = parse_generate_response(b_m)
            self.assertFalse(r_m.applied_settings["stream_preview_applied"])
            self.assertEqual(
                r_m.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_MULTI_MATERIAL_IN_STREAM_BATCH",
            )
            self.assertFalse(r_m.applied_settings["similarity_skip_enabled"])
            self.assertEqual(r_m.applied_settings["stream_phase"], "condition_b_fallback")
            self.assertEqual(
                r_m.applied_settings["regional_conditioning_strategy"],
                "regional_multidiffusion",
            )

            # B) Global reference image -> Condition C -> B fallback (reference applied!)
            ref_img = RgbaImage.blank(64, 64, (200, 120, 40, 255))
            p_ref = _make_single_material_payload(
                request_id="fb-gref-1", mode="stream_preview"
            )
            p_ref["reference_image"] = {
                "image_png_base64": ref_img.to_base64(),
                "mode": "style",
                "weight": 0.65,
            }
            s_r, _, b_r = _http_request(base_url, "POST", "/generate", body=p_ref)
            self.assertEqual(s_r, 200, f"Unexpected global-ref response: {b_r}")
            r_r = parse_generate_response(b_r)
            self.assertFalse(r_r.applied_settings["stream_preview_applied"])
            self.assertEqual(
                r_r.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_GLOBAL_REFERENCE_IMAGE_IN_STREAM_BATCH",
            )
            self.assertTrue(r_r.applied_settings["reference_image_applied"])
            self.assertFalse(r_r.applied_settings["similarity_skip_enabled"])

            # C) Per-material reference image via StreamPreviewController tags -> fallback
            p_mref = _make_single_material_payload(
                request_id="fb-mref-1",
                mode="preview",
                phase="stroke_stream",
                stream_mode="stream_diffusion",
                include_single_material=True,
            )
            p_mref["materials"][0]["reference"] = {
                "image_png_base64": ref_img.to_base64(),
                "mode": "texture",
                "weight": 0.7,
            }
            s_mr, _, b_mr = _http_request(base_url, "POST", "/generate", body=p_mref)
            self.assertEqual(s_mr, 200, f"Unexpected mat-ref response: {b_mr}")
            r_mr = parse_generate_response(b_mr)
            self.assertFalse(r_mr.applied_settings["stream_preview_applied"])
            self.assertEqual(
                r_mr.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_PER_MATERIAL_REFERENCE_IMAGE_IN_STREAM_BATCH",
            )
            self.assertTrue(r_mr.applied_settings["reference_image_applied"])

            # D) Lasso region_mask_png_base64 -> fallback AND 0px modified outside lasso
            sketch = _make_sketch_rgba()
            lasso_w = _make_rect_mask(64, 64, 24, 24, 44, 44)
            p_lasso = _make_single_material_payload(
                request_id="fb-lasso-1", mode="stream_preview", img=sketch
            )
            p_lasso["region_mask_png_base64"] = mask_weights_to_rgba_image(
                64, 64, lasso_w
            ).to_base64()
            s_l, _, b_l = _http_request(base_url, "POST", "/generate", body=p_lasso)
            self.assertEqual(s_l, 200, f"Unexpected lasso response: {b_l}")
            r_l = parse_generate_response(b_l)
            self.assertFalse(r_l.applied_settings["stream_preview_applied"])
            self.assertEqual(
                r_l.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_REGION_MASK_IN_STREAM_BATCH",
            )
            self.assertTrue(r_l.applied_settings["region_mask_applied"])
            outside_changed = 0
            for idx, mw in enumerate(lasso_w):
                if mw == 0:
                    o = idx * 4
                    if r_l.image.pixels[o : o + 4] != sketch.pixels[o : o + 4]:
                        outside_changed += 1
            self.assertEqual(outside_changed, 0)
        finally:
            _stop_server(srv, runtime)

    def test_mid_flight_cancellation_resets_stream_state_and_recovers(self) -> None:
        engine = StubInferenceEngine(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                enable_stream_preview=True,
                stub_step_delay_ms=60,
            )
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            # Frame 1 warms up stream queue
            p1 = _make_single_material_payload(
                request_id="sp-cancel-warm", edit_revision=1, mode="stream_preview"
            )
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p1)
            self.assertEqual(s1, 200)
            epoch_warm = b1["applied_settings"]["stream_epoch"]

            # Frame 2 starts and is cancelled mid-flight
            p2 = _make_single_material_payload(
                request_id="sp-cancel-mid", edit_revision=2, mode="stream_preview"
            )
            box: dict[str, Any] = {}
            t = threading.Thread(
                target=lambda: box.update(
                    zip(
                        ("status", "headers", "body"),
                        _http_request(base_url, "POST", "/generate", body=p2),
                    )
                )
            )
            t.start()

            busy = False
            for _ in range(50):
                st_h, _, h = _http_request(base_url, "GET", "/health")
                if st_h == 200 and h["status"] == "busy":
                    busy = True
                    break
                time.sleep(0.01)
            self.assertTrue(busy, "Expected server to enter busy state during stream step")

            cst, _, cbody = _http_request(
                base_url, "POST", "/jobs/sp-cancel-mid/cancel", body={}
            )
            self.assertEqual(cst, 200)
            self.assertEqual(cbody["previous_state"], "running")

            t.join(timeout=5.0)
            self.assertEqual(box["status"], 409)
            self.assertEqual(box["body"]["error_code"], "JOB_CANCELLED")
            # Cancellation MUST have reset stream state automatically
            self.assertGreater(engine.stream_epoch, epoch_warm)

            # Frame 3 recovers cleanly with fresh stream state
            p3 = _make_single_material_payload(
                request_id="sp-cancel-recover", edit_revision=3, mode="stream_preview"
            )
            s3, _, b3 = _http_request(base_url, "POST", "/generate", body=p3)
            self.assertEqual(s3, 200)
            self.assertTrue(b3["applied_settings"]["stream_preview_applied"])
            self.assertEqual(b3["applied_settings"]["stream_epoch"], engine.stream_epoch)
        finally:
            _stop_server(srv, runtime)


# ---------------------------------------------------------------------------
# 4. Fake-Pipe DiffusersInferenceEngine Stream Preview Verification
# ---------------------------------------------------------------------------


class TestDiffusersStreamPreviewApi(unittest.TestCase):
    def test_resident_single_pipe_stream_added_cond_pen_up_fallback_and_mode_switch(self) -> None:
        fake_torch, fake_diffusers, fake_pil, trace = _build_fake_diffusers_stream_stack()
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                silhouette_mode="preserve",
                enable_stream_preview=True,
                use_preview_tiny_vae=True,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            # Verify single model & LoRA & TAESDXL load
            self.assertEqual(engine.load_count, 1)
            self.assertEqual(trace["from_pretrained_calls"], 1)
            self.assertEqual(trace["lora_load_calls"], 1)
            self.assertEqual(trace["taesdxl_load_calls"], 1)

            # 1) Non-multiple-of-8 (70x66) Condition C frame 1 -> added_cond_kwargs strictly checked
            img_70 = _make_sketch_rgba(70, 66)
            p1 = _make_single_material_payload(
                request_id="diff-sp-1",
                layer_id="layer_01",
                edit_revision=1,
                mode="stream_preview",
                img=img_70,
            )
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p1)
            self.assertEqual(s1, 200, f"Unexpected response: {b1}")
            r1 = parse_generate_response(b1)
            self.assertEqual((r1.image.width, r1.image.height), (70, 66))
            self.assertEqual(r1.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(r1.image.get_pixel(12, 20)[3], 128)
            self.assertTrue(r1.applied_settings["stream_preview_applied"])
            self.assertIsNone(r1.applied_settings["stream_fallback_reason"])
            self.assertFalse(r1.applied_settings["similarity_skip_enabled"])
            self.assertEqual(r1.applied_settings["model_load_count"], 1)
            self.assertEqual(r1.applied_settings["active_vae"], "tiny")
            self.assertTrue(r1.applied_settings["preview_tiny_vae_active"])
            self.assertEqual(r1.applied_settings["timing_method"], "cuda_event")
            self.assertGreater(r1.applied_settings["peak_vram_allocated_mb"], 0)
            self.assertEqual(trace["vae_encode_kinds"][-1], "taesdxl")
            self.assertEqual(trace["vae_decode_kinds"][-1], "taesdxl")
            # Verify batched UNet call received SDXL added_cond_kwargs on cuda/bf16 with padded 72x72
            last_unet = trace["unet_calls"][-1]
            self.assertEqual(last_unet["sample_shape"][0], 3)
            self.assertEqual(last_unet["text_embeds_shape"][0], 3)
            self.assertEqual(last_unet["time_ids_device"], "cuda")
            self.assertEqual(last_unet["time_ids_dtype"], "bf16")
            self.assertEqual(last_unet["time_ids_first_row"], [72.0, 72.0, 0.0, 0.0, 72.0, 72.0])
            self.assertTrue(last_unet["lora_enabled"])
            epoch_stream = r1.applied_settings["stream_epoch"]

            # 2) Consecutive frame 2 via StreamPreviewController tags -> cache hit, same epoch
            encode_count_after_1 = len(trace["encode_prompt_calls"])
            img_70_b = _make_sketch_rgba(70, 66, extra_pixel=(25, 25, (250, 240, 230, 255)))
            p2 = _make_single_material_payload(
                request_id="diff-sp-2",
                layer_id="layer_01",
                edit_revision=2,
                mode="preview",
                phase="stroke_stream",
                stream_mode="stream_diffusion",
                img=img_70_b,
            )
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=p2)
            self.assertEqual(s2, 200)
            r2 = parse_generate_response(b2)
            self.assertTrue(r2.applied_settings["stream_preview_applied"])
            self.assertTrue(r2.applied_settings["stream_prompt_cache_hit"])
            self.assertEqual(len(trace["encode_prompt_calls"]), encode_count_after_1)
            self.assertEqual(r2.applied_settings["stream_epoch"], epoch_stream)

            # 3) pen_up_final -> resets stream state & swaps to full SDXL AutoencoderKL VAE
            p_final = _make_single_material_payload(
                request_id="diff-sp-final",
                layer_id="layer_01",
                edit_revision=2,
                mode="preview",
                phase="pen_up_final",
                img=img_70_b,
            )
            sf, _, bf = _http_request(base_url, "POST", "/generate", body=p_final)
            self.assertEqual(sf, 200)
            rf = parse_generate_response(bf)
            self.assertFalse(rf.applied_settings["stream_preview_applied"])
            self.assertEqual(rf.applied_settings["stream_phase"], "pen_up_final")
            self.assertEqual(rf.applied_settings["active_vae"], "full")
            self.assertFalse(rf.applied_settings["preview_tiny_vae_active"])
            self.assertEqual(trace["pipe_calls"][-1]["vae_kind"], "full")
            self.assertGreater(rf.applied_settings["stream_epoch"], epoch_stream)

            # 4) Condition C -> B fallback on lasso mask on Diffusers engine
            sketch64 = _make_sketch_rgba(64, 64)
            lasso_w = _make_rect_mask(64, 64, 20, 20, 44, 44)
            p_lasso = _make_single_material_payload(
                request_id="diff-sp-lasso", mode="stream_preview", img=sketch64
            )
            p_lasso["region_mask_png_base64"] = mask_weights_to_rgba_image(
                64, 64, lasso_w
            ).to_base64()
            sl, _, bl = _http_request(base_url, "POST", "/generate", body=p_lasso)
            self.assertEqual(sl, 200)
            rl = parse_generate_response(bl)
            self.assertFalse(rl.applied_settings["stream_preview_applied"])
            self.assertEqual(
                rl.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_REGION_MASK_IN_STREAM_BATCH",
            )
            self.assertTrue(rl.applied_settings["region_mask_applied"])
            for idx, mw in enumerate(lasso_w):
                if mw == 0:
                    o = idx * 4
                    self.assertEqual(rl.image.pixels[o : o + 4], sketch64.pixels[o : o + 4])

            # 5) Mode switch stream_preview -> finish resets stream state & disables LoRA
            p_s3 = _make_single_material_payload(
                request_id="diff-sp-3", layer_id="layer_01", edit_revision=3, mode="stream_preview"
            )
            s3, _, b3 = _http_request(base_url, "POST", "/generate", body=p_s3)
            self.assertEqual(s3, 200)
            epoch_before_finish = b3["applied_settings"]["stream_epoch"]

            p_fin = _make_single_material_payload(
                request_id="diff-fin-1", layer_id="layer_01", edit_revision=3, mode="finish"
            )
            sfin, _, bfin = _http_request(base_url, "POST", "/generate", body=p_fin)
            self.assertEqual(sfin, 200)
            self.assertGreater(bfin["applied_settings"]["stream_epoch"], epoch_before_finish)
            self.assertFalse(trace["lora_enabled"])
            self.assertEqual(trace["pipe_calls"][-1]["vae_kind"], "full")

            # 6) POST /stream/reset works cleanly and model_load_count stays strictly 1
            sr, _, br = _http_request(base_url, "POST", "/stream/reset", body={})
            self.assertEqual(sr, 200)
            self.assertEqual(br["status"], "reset")
            self.assertEqual(trace["from_pretrained_calls"], 1)
            self.assertEqual(engine.load_count, 1)
        finally:
            _stop_server(srv, runtime)

    def test_diffusers_stream_oom_and_cancellation_reset_and_recover(self) -> None:
        # Part A: CUDA OOM on 2nd UNet call -> resets stream state, clears cache, HTTP 503, recovers!
        fake_torch, fake_diffusers, fake_pil, trace = _build_fake_diffusers_stream_stack(
            oom_on_unet_call=2
        )
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                silhouette_mode="preserve",
                enable_stream_preview=True,
                use_preview_tiny_vae=True,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            # First frame triggers one-time init-neg UNet call (#1) + batched UNet call (#2 -> OOM)!
            epoch_before = engine.stream_epoch
            p1 = _make_single_material_payload(
                request_id="diff-oom-1", edit_revision=1, mode="stream_preview"
            )
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p1)
            self.assertEqual(s1, 503)
            self.assertEqual(b1["error_code"], "GPU_OUT_OF_MEMORY")
            self.assertTrue(b1["retryable"])
            self.assertGreaterEqual(trace["empty_cache_calls"], 1)
            self.assertGreater(engine.stream_epoch, epoch_before)

            # Follow-up frame succeeds cleanly with zero model reload
            p2 = _make_single_material_payload(
                request_id="diff-oom-recover", edit_revision=2, mode="stream_preview"
            )
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=p2)
            self.assertEqual(s2, 200)
            self.assertTrue(b2["applied_settings"]["stream_preview_applied"])
            self.assertEqual(trace["from_pretrained_calls"], 1)
            self.assertEqual(engine.load_count, 1)
        finally:
            _stop_server(srv, runtime)

        # Part B: cancel_event triggered during stream UNet resets stream state & raises JobCancelledError
        cancel_ev = threading.Event()
        ft2, fd2, fp2, tr2 = _build_fake_diffusers_stream_stack(
            unet_hook=lambda call_num: cancel_ev.set() if call_num >= 1 else None
        )
        eng2 = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                silhouette_mode="preserve",
                enable_stream_preview=True,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft2,
            diffusers_module=fd2,
            pil_image_module=fp2,
        )
        eng2.load()
        caps_on = default_mock_capabilities(enable_stream_preview=True)
        req = parse_generate_request(
            _make_single_material_payload(request_id="diff-cancel-ev", mode="stream_preview"),
            caps_on,
        )
        epoch_before_cancel = eng2.stream_epoch
        with self.assertRaises(JobCancelledError):
            eng2.generate(req, cancel_event=cancel_ev)
        self.assertGreater(eng2.stream_epoch, epoch_before_cancel)
        self.assertGreaterEqual(tr2["empty_cache_calls"], 1)
        self.assertEqual(eng2.load_count, 1)

    def test_diffusers_silhouette_refine_and_multimat_ref_fallback(self) -> None:
        fake_torch, fake_diffusers, fake_pil, trace = _build_fake_diffusers_stream_stack()
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                dtype="bf16",
                silhouette_mode="refine",
                enable_stream_preview=True,
                use_preview_tiny_vae=True,
            ),
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        srv, runtime, base_url, _ = _start_server(engine)
        try:
            # 1) Default silhouette_mode="refine" runs Condition C cleanly
            p1 = _make_single_material_payload(
                request_id="diff-ref-sp-1", edit_revision=1, mode="stream_preview"
            )
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p1)
            self.assertEqual(s1, 200, f"Unexpected refine response: {b1}")
            r1 = parse_generate_response(b1)
            self.assertTrue(r1.applied_settings["stream_preview_applied"])
            self.assertEqual(r1.applied_settings["silhouette_mode"], "refine")
            self.assertEqual(r1.applied_settings["model_load_count"], 1)

            # 2) Multi-material fallback on Diffusers engine (uses Latent MultiDiffusion Condition B)
            multi = _load_fixture("request_whole_no_ref.json")
            multi["request_id"] = "diff-fb-multi"
            multi["mode"] = "stream_preview"
            sm, _, bm = _http_request(base_url, "POST", "/generate", body=multi)
            self.assertEqual(sm, 200, f"Unexpected diffusers multi response: {bm}")
            rm = parse_generate_response(bm)
            self.assertFalse(rm.applied_settings["stream_preview_applied"])
            self.assertEqual(
                rm.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_MULTI_MATERIAL_IN_STREAM_BATCH",
            )
            self.assertEqual(rm.applied_settings["model_load_count"], 1)

            # 3) Global reference image fallback on Diffusers engine
            ref_img = RgbaImage.blank(64, 64, (190, 110, 50, 255))
            p_ref = _make_single_material_payload(
                request_id="diff-fb-gref", edit_revision=2, mode="stream_preview"
            )
            p_ref["reference_image"] = {
                "image_png_base64": ref_img.to_base64(),
                "mode": "style",
                "weight": 0.6,
            }
            sr, _, br = _http_request(base_url, "POST", "/generate", body=p_ref)
            self.assertEqual(sr, 200, f"Unexpected diffusers ref response: {br}")
            rr = parse_generate_response(br)
            self.assertFalse(rr.applied_settings["stream_preview_applied"])
            self.assertEqual(
                rr.applied_settings["stream_fallback_reason"],
                "UNSUPPORTED_GLOBAL_REFERENCE_IMAGE_IN_STREAM_BATCH",
            )
            self.assertTrue(rr.applied_settings["reference_image_applied"])
            self.assertEqual(trace["from_pretrained_calls"], 1)
        finally:
            _stop_server(srv, runtime)


if __name__ == "__main__":
    unittest.main()
