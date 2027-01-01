"""End-to-end API, protocol, StubInferenceEngine, and fake-pipe DiffusersInferenceEngine
tests for Issue #76 (`crop_detail_mode`) and Issue #86 (`synthesis_mode`).

Covers:
- `/capabilities` fields (`crop_detail_mode`, `crop_detail_modes`, `synthesis_mode`,
  `synthesis_modes`, `features.crop_detail_refinement`, `features.layout_guided_synthesis`)
  and CLI `--crop-detail-mode` / `--synthesis-mode` flag defaults and choices.
- Protocol validation & round-trip for `settings.crop_detail_mode` and
  `settings.synthesis_mode`, including HTTP 422 `UNSUPPORTED_SETTING` on invalid values
  and 100% backward compatibility when omitted.
- Default zero-overhead byte-for-byte equivalence (`"off"` + `"standard"`).
- Live HTTP `AssetInkGpuServer` + `StubInferenceEngine` execution for:
  * `crop_detail_mode` (`"off"`, `"auto"`, `"force"`): small vs large ROI gating,
    exact straight-alpha preservation, 0px bleed outside material & lasso masks,
    per-request override of server defaults, and mid-flight cancellation.
  * `synthesis_mode="layout_guided"`: same-color distinct `material.id` separation,
    Japanese prompt + blank-prompt-to-name fallback, protruding cork/neck preservation,
    per-material reference isolation (0px bleed onto sibling), preview/finish fingerprint
    identity, 0px outside-lasso invariance, precedence over `crop_detail_mode`, and
    empty-materials fallback.
- Mocked CUDA `DiffusersInferenceEngine` tests (no real GPU required) verifying:
  * Both `crop_detail_mode` (`"auto"` / `"force"`, `preserve` / `refine`) and
    `synthesis_mode="layout_guided"` on the single resident pipeline (`model_load_count == 1`).
  * Per-material IP-Adapter `try/finally` isolation (`load_ip_adapter` / `unload_ip_adapter`).
  * Early-step latent coarse guidance hook execution and late/terminal step skip.
  * 0px outside-lasso invariance, straight-alpha integrity, mid-flight cancellation
    (`pipe._interrupt = True`), CUDA OOM recovery (`empty_cache()`), and disabled-reference guard.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime, build_arg_parser
from server.inference.base import (
    EngineLoadError,
    GpuOutOfMemoryError,
    InferenceEngineConfig,
    JobCancelledError,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
    VALID_CROP_DETAIL_MODES,
    VALID_SYNTHESIS_MODES,
    ApiError,
    default_mock_capabilities,
    parse_generate_request,
    parse_generate_response,
    serialize_generate_request,
)


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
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


def _make_circle_blob(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int],
) -> tuple[RgbaImage, bytes]:
    px = bytearray(width * height * 4)
    mask = bytearray(width * height)
    r, g, b = rgb
    for y in range(height):
        dy = (y + 0.5) - cy
        row = y * width
        for x in range(width):
            dx = (x + 0.5) - cx
            if math.hypot(dx, dy) <= radius:
                idx = row + x
                o = idx * 4
                px[o : o + 4] = bytes((r, g, b, 255))
                mask[idx] = 255
    return RgbaImage(width=width, height=height, pixels=bytes(px)), bytes(mask)


def _merge_rgba(width: int, height: int, layers: tuple[RgbaImage, ...]) -> RgbaImage:
    out = bytearray(width * height * 4)
    for layer in layers:
        lp = layer.pixels
        for off in range(0, len(lp), 4):
            if lp[off + 3] > 0:
                out[off : off + 4] = lp[off : off + 4]
    return RgbaImage(width=width, height=height, pixels=bytes(out))


def _make_pattern_ref_b64(pattern: str, size: int = 32) -> str:
    px = bytearray(size * size * 4)
    for y in range(size):
        for x in range(size):
            o = (y * size + x) * 4
            if pattern == "vertical_stripes":
                v = 240 if (x // 4) % 2 == 0 else 45
                px[o : o + 4] = bytes((v, v, min(255, v + 10), 255))
            elif pattern == "floral":
                ang = math.atan2(y - size * 0.5, x - size * 0.5)
                rad = math.hypot(x - size * 0.5, y - size * 0.5)
                petal = math.cos(5.0 * ang) * math.sin(rad * 0.45)
                if petal > 0.25:
                    px[o : o + 4] = bytes((245, 210, 85, 255))
                else:
                    px[o : o + 4] = bytes((70, 125, 195, 255))
            else:
                px[o : o + 4] = bytes((225, 45, 45, 255))
    return RgbaImage(width=size, height=size, pixels=bytes(px)).to_base64()


def _diff_pixels_in_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    for idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        o = idx * 4
        if img_a.pixels[o : o + 4] != img_b.pixels[o : o + 4]:
            changed += 1
    return changed


def _diff_pixels_outside_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    for idx, mw in enumerate(mask_weights):
        if mw != 0:
            continue
        o = idx * 4
        if img_a.pixels[o : o + 4] != img_b.pixels[o : o + 4]:
            changed += 1
    return changed


def _count_invalid_transparent_pixels(img: RgbaImage) -> int:
    bad = 0
    px = img.pixels
    for o in range(0, len(px), 4):
        if px[o + 3] == 0 and px[o : o + 4] != b"\x00\x00\x00\x00":
            bad += 1
    return bad


def _build_small_and_large_material_canvas(
    width: int = 128,
    height: int = 128,
) -> tuple[RgbaImage, dict[str, bytes], bytes]:
    """128x128 canvas with one large material (>35% area) + one small badge (~2.4% area).

    - `mat_large`:  x in [8..88),  y in [20..108)  (80*88 = 7040 px -> 43.0% > 20% auto cap)
    - `mat_small`:  x in [94..114), y in [44..64)  (20*20 = 400 px -> 2.4% <= 20% auto cap)
      with semi-transparent straight-alpha left edge (A=144) on x=94.
    - `unassigned`: x in [94..114), y in [80..96)  (opaque pixels outside all material masks)
    - border:       transparent (0, 0, 0, 0)
    """
    px = bytearray(width * height * 4)
    for y in range(20, 108):
        for x in range(8, 88):
            o = (y * width + x) * 4
            alpha = 180 if x == 8 else 255
            px[o : o + 4] = bytes((135, 92, 52, alpha))

    for y in range(44, 64):
        for x in range(94, 114):
            o = (y * width + x) * 4
            alpha = 144 if x == 94 else 255
            px[o : o + 4] = bytes((228, 192, 92, alpha))

    for y in range(80, 96):
        for x in range(94, 114):
            o = (y * width + x) * 4
            px[o : o + 4] = bytes((95, 130, 175, 255))

    img = RgbaImage(width=width, height=height, pixels=bytes(px))
    masks = {
        "mat_large": _make_rect_mask(width, height, 8, 20, 88, 108),
        "mat_small": _make_rect_mask(width, height, 94, 44, 114, 64),
    }
    unassigned = _make_rect_mask(width, height, 94, 80, 114, 96)
    return img, masks, unassigned


def _build_crop_payload(
    *,
    request_id: str,
    image: RgbaImage,
    masks: dict[str, bytes],
    crop_detail_mode: str | None = None,
    synthesis_mode: str | None = None,
    region_mask_weights: bytes | None = None,
    small_ref: dict[str, Any] | None = None,
    mode: str = "finish",
) -> dict[str, Any]:
    w, h = image.width, image.height
    mat_large: dict[str, Any] = {
        "id": "mat_large",
        "name": "Wooden Body",
        "prompt": "warm carved cedar wood panel",
        "color": "#875C34",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_large"]).to_base64(),
    }
    mat_small: dict[str, Any] = {
        "id": "mat_small",
        "name": "Gold Emblem",
        "prompt": "ornate engraved gold metal badge fitting",
        "color": "#E4C05C",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_small"]).to_base64(),
    }
    if small_ref is not None:
        mat_small["reference"] = small_ref

    settings: dict[str, Any] = {
        "steps": 6,
        "strength": 0.6,
        "guidance_scale": 7.0,
        "seed": 42,
    }
    if crop_detail_mode is not None:
        settings["crop_detail_mode"] = crop_detail_mode
    if synthesis_mode is not None:
        settings["synthesis_mode"] = synthesis_mode

    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": "layer_01",
        "edit_revision": 1,
        "mode": mode,
        "image_png_base64": image.to_base64(),
        "global_prompt": "clean stylized game asset illustration",
        "negative_prompt": "blurry, watermark",
        "materials": [mat_large, mat_small],
        "settings": settings,
    }
    if region_mask_weights is not None:
        payload["region_mask_png_base64"] = mask_weights_to_rgba_image(
            w, h, region_mask_weights
        ).to_base64()
    return payload


def _build_two_same_color_objects_canvas(
    width: int = 160,
    height: int = 160,
) -> tuple[RgbaImage, dict[str, bytes]]:
    """Two distinct objects painted with identical light-blue RGB (#66CCEE)."""
    light_blue = (102, 204, 238)
    img_l, mask_l = _make_circle_blob(width, height, 46.0, 98.0, 20.0, light_blue)
    img_r, mask_r = _make_circle_blob(width, height, 114.0, 98.0, 20.0, light_blue)
    canvas = _merge_rgba(width, height, (img_l, img_r))
    return canvas, {"mat_potion": mask_l, "mat_crystal": mask_r}


def _build_layout_payload(
    *,
    request_id: str,
    image: RgbaImage,
    masks: dict[str, bytes],
    synthesis_mode: str | None = "layout_guided",
    crop_detail_mode: str | None = None,
    potion_ref: dict[str, Any] | None = None,
    crystal_ref: dict[str, Any] | None = None,
    region_mask_weights: bytes | None = None,
    mode: str = "finish",
) -> dict[str, Any]:
    w, h = image.width, image.height
    mat_potion: dict[str, Any] = {
        "id": "mat_potion",
        "name": "薬瓶",
        "prompt": "コルク栓のある丸いガラスの薬瓶",
        "color": "#66CCEE",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_potion"]).to_base64(),
    }
    if potion_ref is not None:
        mat_potion["reference"] = potion_ref

    # Blank prompt intentionally tests Issue #86 fallback to Japanese material name!
    mat_crystal: dict[str, Any] = {
        "id": "mat_crystal",
        "name": "六角柱の水晶",
        "prompt": "",
        "color": "#66CCEE",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_crystal"]).to_base64(),
    }
    if crystal_ref is not None:
        mat_crystal["reference"] = crystal_ref

    settings: dict[str, Any] = {
        "steps": 6,
        "strength": 0.65,
        "guidance_scale": 7.0 if mode == "finish" else 1.5,
        "seed": 42,
    }
    if synthesis_mode is not None:
        settings["synthesis_mode"] = synthesis_mode
    if crop_detail_mode is not None:
        settings["crop_detail_mode"] = crop_detail_mode

    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": "layer_layout",
        "edit_revision": 1,
        "mode": mode,
        "image_png_base64": image.to_base64(),
        "global_prompt": "stylized fantasy game prop",
        "negative_prompt": "blurry, watermark",
        "materials": [mat_potion, mat_crystal],
        "settings": settings,
    }
    if region_mask_weights is not None:
        payload["region_mask_png_base64"] = mask_weights_to_rgba_image(
            w, h, region_mask_weights
        ).to_base64()
    return payload


def _build_fake_diffusers_stack(
    *,
    oom_on_call: int | None = None,
    cancel_after_call: int | None = None,
    cancel_event: threading.Event | None = None,
    with_latent_guidance: bool = False,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Fake CUDA + Diffusers + PIL stack recording calls, sizes, IP-Adapter & latent guidance."""
    state: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "pipe_calls": [],
        "ip_adapter_loaded": False,
        "load_ip_count": 0,
        "unload_ip_count": 0,
        "empty_cache_calls": 0,
        "interrupt_seen": False,
        "latent_add_noise_steps": [],
    }

    class FakeOutOfMemoryError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: "FakeEvent") -> float:
            return 11.25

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

    class FakeTensor:
        def __init__(
            self, val: float = 1.0, shape: tuple[int, ...] = (1, 4, 8, 8), dtype: str = "bf16"
        ) -> None:
            self.val = float(val)
            self.shape = shape
            self.dtype = dtype
            self.device = "cuda"
            self.ndim = len(shape)

        def reshape(self, *s: int) -> "FakeTensor":
            return FakeTensor(self.val, s, self.dtype)

        def permute(self, *dims: int) -> "FakeTensor":
            return self

        def to(self, *, device: str = "cuda", dtype: str = "bf16") -> "FakeTensor":
            return FakeTensor(self.val, self.shape, dtype)

        def __mul__(self, other: Any) -> "FakeTensor":
            ov = other.val if isinstance(other, FakeTensor) else float(other)
            return FakeTensor(self.val * ov, self.shape, self.dtype)

        def __rmul__(self, other: Any) -> "FakeTensor":
            return self.__mul__(other)

        def __add__(self, other: Any) -> "FakeTensor":
            ov = other.val if isinstance(other, FakeTensor) else float(other)
            return FakeTensor(self.val + ov, self.shape, self.dtype)

        def __rsub__(self, other: Any) -> "FakeTensor":
            ov = other.val if isinstance(other, FakeTensor) else float(other)
            return FakeTensor(ov - self.val, self.shape, self.dtype)

    fake_cuda = types.SimpleNamespace(
        OutOfMemoryError=FakeOutOfMemoryError,
        is_available=lambda: True,
        get_device_name=lambda idx=0: "NVIDIA A100-SXM4-40GB",
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 8 * 1024**3,
        memory_reserved=lambda idx=0: 10 * 1024**3,
        max_memory_allocated=lambda idx=0: 12 * 1024**3,
        max_memory_reserved=lambda idx=0: 14 * 1024**3,
        empty_cache=lambda: state.__setitem__("empty_cache_calls", state["empty_cache_calls"] + 1),
        Event=FakeEvent,
    )
    torch_ns: dict[str, Any] = {
        "bfloat16": "bf16",
        "float16": "fp16",
        "float32": "fp32",
        "cuda": fake_cuda,
        "backends": types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        "Generator": FakeGenerator,
        "inference_mode": FakeInferenceMode,
    }
    if with_latent_guidance:
        torch_ns["tensor"] = lambda data, device="cuda", dtype="bf16": FakeTensor(
            0.5, (len(data),), dtype
        )
        torch_ns["randn"] = lambda shape, generator=None, device="cuda", dtype="bf16": FakeTensor(
            0.1, shape, dtype
        )
    fake_torch = types.SimpleNamespace(**torch_ns)

    class FakePilImage:
        def __init__(self, mode: str, size: tuple[int, int], data: bytes) -> None:
            self.mode = mode
            self.size = size
            self._data = data

        def convert(self, mode: str) -> "FakePilImage":
            return self

        def resize(self, new_size: tuple[int, int], resample: Any = None) -> "FakePilImage":
            nw, nh = new_size
            ch = 3 if self.mode == "RGB" else 1
            sample = self._data[:ch] if len(self._data) >= ch else b"\x80" * ch
            return FakePilImage(self.mode, (nw, nh), sample * (nw * nh))

        def tobytes(self) -> bytes:
            return self._data

    fake_pil = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePilImage(mode, size, data),
        BILINEAR=2,
        LANCZOS=1,
    )

    def _sched_cls(name: str) -> Any:
        class _S:
            def __init__(self) -> None:
                self.config = {"scheduler_name": name}
                self.timesteps = [900, 700, 500, 300, 100]

            @classmethod
            def from_config(cls, cfg: Any, **kwargs: Any) -> "_S":
                return cls()

            def add_noise(self, lat: Any, eps: Any, t: Any) -> Any:
                state["latent_add_noise_steps"].append(t)
                return lat + eps

        return _S

    class FakePipe:
        def __init__(self) -> None:
            self.scheduler = _sched_cls("euler")()
            self._commit_hash = "fake-76-86-rev"
            self._interrupt = False
            if with_latent_guidance:
                self.vae = types.SimpleNamespace(
                    dtype="bf16",
                    config=types.SimpleNamespace(scaling_factor=0.13025),
                    encode=lambda t: types.SimpleNamespace(
                        latent_dist=types.SimpleNamespace(mean=FakeTensor(2.0, (1, 4, 8, 8), "bf16"))
                    ),
                )
                self.unet = types.SimpleNamespace(dtype="bf16")

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakePipe":
            state["from_pretrained_calls"] += 1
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

        def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
            state["ip_adapter_loaded"] = True
            state["load_ip_count"] += 1

        def set_ip_adapter_scale(self, scale: Any) -> None:
            pass

        def unload_ip_adapter(self) -> None:
            state["ip_adapter_loaded"] = False
            state["unload_ip_count"] += 1

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePilImage,
            strength: float = 0.6,
            num_inference_steps: int = 6,
            guidance_scale: float = 7.0,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
            callback_on_step_end_tensor_inputs: list[str] | None = None,
            ip_adapter_image: FakePilImage | None = None,
        ) -> Any:
            call_num = len(state["pipe_calls"]) + 1
            ref_digest = (
                hashlib.sha256(ip_adapter_image.tobytes()).hexdigest()[:12]
                if ip_adapter_image is not None
                else None
            )
            state["pipe_calls"].append(
                {
                    "call_num": call_num,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "image_size": image.size,
                    "strength": strength,
                    "ip_adapter_loaded": state["ip_adapter_loaded"],
                    "ref_digest": ref_digest,
                    "tensor_inputs": callback_on_step_end_tensor_inputs,
                }
            )

            if oom_on_call is not None and call_num == oom_on_call:
                raise FakeOutOfMemoryError("Simulated CUDA OOM")

            eff_steps = max(1, int(num_inference_steps * strength))
            total_cb_steps = len(self.scheduler.timesteps) if with_latent_guidance else eff_steps
            for step_idx in range(total_cb_steps):
                if (
                    cancel_after_call is not None
                    and cancel_event is not None
                    and call_num == cancel_after_call
                    and step_idx == 1
                ):
                    cancel_event.set()
                if callback_on_step_end is not None:
                    cb_kwargs: dict[str, Any] = (
                        {"latents": FakeTensor(0.0, (1, 4, 8, 8), "bf16")}
                        if callback_on_step_end_tensor_inputs
                        else {}
                    )
                    try:
                        callback_on_step_end(self, step_idx, step_idx, cb_kwargs)
                    except Exception:
                        if self._interrupt:
                            state["interrupt_seen"] = True
                        raise

            # Fast deterministic LUT shift preserving border backdrop while distinguishing prompt/ref/seed
            sig = hashlib.sha256(
                f"{prompt}|{ref_digest}|{generator.seed if generator else 0}".encode("utf-8")
            ).digest()
            shifts = [((sig[c] % 31) - 15) for c in range(3)]
            src = image.tobytes()
            w, h = image.size
            # Preserve exact border pixel color (studio backdrop) so layout foreground extraction stays crisp
            bg = (src[0], src[1], src[2]) if len(src) >= 3 else (255, 255, 255)
            luts = [
                bytes(
                    v if v == bg[c] else max(0, min(255, v + shifts[c]))
                    for v in range(256)
                )
                for c in range(3)
            ]
            out = bytearray(len(src))
            out[0::3] = src[0::3].translate(luts[0])
            out[1::3] = src[1::3].translate(luts[1])
            out[2::3] = src[2::3].translate(luts[2])
            return types.SimpleNamespace(images=[FakePilImage("RGB", (w, h), bytes(out))])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakePipe,
        EulerDiscreteScheduler=_sched_cls("euler"),
        EulerAncestralDiscreteScheduler=_sched_cls("euler_a"),
        DPMSolverMultistepScheduler=_sched_cls("dpmpp_2m"),
        DDIMScheduler=_sched_cls("ddim"),
        LCMScheduler=_sched_cls("lcm"),
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, state


class TestCapabilitiesCliAndProtocol(unittest.TestCase):
    def _start_stub_server(
        self, cfg: InferenceEngineConfig
    ) -> tuple[AssetInkGpuServer, GpuServerRuntime, str]:
        engine = StubInferenceEngine(cfg)
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, runtime, f"http://{host}:{port}"

    def test_capabilities_expose_crop_detail_and_synthesis_modes(self) -> None:
        # 1) Mock capabilities helper defaults
        mock_caps = default_mock_capabilities()
        self.assertEqual(mock_caps["crop_detail_mode"], "off")
        self.assertEqual(mock_caps["crop_detail_modes"], ["off", "auto", "force"])
        self.assertEqual(mock_caps["synthesis_mode"], "standard")
        self.assertEqual(mock_caps["synthesis_modes"], ["standard", "layout_guided"])
        self.assertTrue(mock_caps["features"]["crop_detail_refinement"])
        self.assertTrue(mock_caps["features"]["layout_guided_synthesis"])

        # 2) Live GPU stub server with defaults
        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            st, _, caps = _http_request(url, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertEqual(caps["crop_detail_mode"], "off")
            self.assertEqual(caps["crop_detail_modes"], list(VALID_CROP_DETAIL_MODES))
            self.assertEqual(caps["synthesis_mode"], "standard")
            self.assertEqual(caps["synthesis_modes"], list(VALID_SYNTHESIS_MODES))
            self.assertTrue(caps["features"]["crop_detail_refinement"])
            self.assertTrue(caps["features"]["layout_guided_synthesis"])
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

        # 3) Live GPU stub server with non-default CLI/config modes
        srv2, rt2, url2 = self._start_stub_server(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                crop_detail_mode="auto",
                synthesis_mode="layout_guided",
            )
        )
        try:
            st, _, caps = _http_request(url2, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertEqual(caps["crop_detail_mode"], "auto")
            self.assertEqual(caps["crop_detail_modes"], ["off", "auto", "force"])
            self.assertEqual(caps["synthesis_mode"], "layout_guided")
            self.assertEqual(caps["synthesis_modes"], ["standard", "layout_guided"])
            self.assertTrue(caps["features"]["crop_detail_refinement"])
            self.assertTrue(caps["features"]["layout_guided_synthesis"])
        finally:
            srv2.shutdown()
            srv2.server_close()
            rt2.shutdown()

    def test_cli_flags_and_engine_config_validation(self) -> None:
        parser = build_arg_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.crop_detail_mode, "off")
        self.assertEqual(defaults.synthesis_mode, "standard")

        for cdm in VALID_CROP_DETAIL_MODES:
            args = parser.parse_args(["--crop-detail-mode", cdm])
            self.assertEqual(args.crop_detail_mode, cdm)
        for sm in VALID_SYNTHESIS_MODES:
            args = parser.parse_args(["--synthesis-mode", sm])
            self.assertEqual(args.synthesis_mode, sm)

        with self.assertRaises(EngineLoadError):
            StubInferenceEngine(
                InferenceEngineConfig(backend="stub", device="cpu", crop_detail_mode="ultra")
            )
        with self.assertRaises(EngineLoadError):
            StubInferenceEngine(
                InferenceEngineConfig(backend="stub", device="cpu", synthesis_mode="magic")
            )
        with self.assertRaises(EngineLoadError):
            DiffusersInferenceEngine(
                InferenceEngineConfig(backend="diffusers", device="cuda", crop_detail_mode="bad")
            )
        with self.assertRaises(EngineLoadError):
            DiffusersInferenceEngine(
                InferenceEngineConfig(backend="diffusers", device="cuda", synthesis_mode="bad")
            )

    def test_protocol_validation_and_roundtrip_for_crop_and_synthesis_settings(self) -> None:
        caps = default_mock_capabilities()
        img, masks, _ = _build_small_and_large_material_canvas()

        # Omitted settings stay None and omitted from serialized dict (100% backward compatible)
        p_default = _build_crop_payload(request_id="proto-def", image=img, masks=masks)
        req_def = parse_generate_request(p_default, caps)
        self.assertIsNone(req_def.settings.crop_detail_mode)
        self.assertIsNone(req_def.settings.synthesis_mode)
        self.assertNotIn("crop_detail_mode", req_def.settings.to_dict())
        self.assertNotIn("synthesis_mode", req_def.settings.to_dict())

        # Valid values parse and round-trip cleanly
        for cdm in VALID_CROP_DETAIL_MODES:
            for sm in VALID_SYNTHESIS_MODES:
                payload = _build_crop_payload(
                    request_id=f"proto-{cdm}-{sm}",
                    image=img,
                    masks=masks,
                    crop_detail_mode=cdm,
                    synthesis_mode=sm,
                )
                req = parse_generate_request(payload, caps)
                self.assertEqual(req.settings.crop_detail_mode, cdm)
                self.assertEqual(req.settings.synthesis_mode, sm)
                reparsed = parse_generate_request(serialize_generate_request(req), caps)
                self.assertEqual(reparsed.settings.crop_detail_mode, cdm)
                self.assertEqual(reparsed.settings.synthesis_mode, sm)

        # Invalid settings.crop_detail_mode -> 422 UNSUPPORTED_SETTING
        for bad_cdm in ("on", "", "AUTO", "high", 1, True):
            bad_p = copy.deepcopy(p_default)
            bad_p["settings"]["crop_detail_mode"] = bad_cdm
            with self.assertRaises(ApiError) as ctx:
                parse_generate_request(bad_p, caps)
            self.assertEqual(ctx.exception.http_status, 422)
            self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")
            self.assertEqual(ctx.exception.details["field"], "settings.crop_detail_mode")
            self.assertEqual(ctx.exception.details["supported_modes"], ["off", "auto", "force"])

        # Invalid settings.synthesis_mode -> 422 UNSUPPORTED_SETTING
        for bad_sm in ("layout", "", "STANDARD", "per_object", 0, False):
            bad_p = copy.deepcopy(p_default)
            bad_p["settings"]["synthesis_mode"] = bad_sm
            with self.assertRaises(ApiError) as ctx:
                parse_generate_request(bad_p, caps)
            self.assertEqual(ctx.exception.http_status, 422)
            self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")
            self.assertEqual(ctx.exception.details["field"], "settings.synthesis_mode")
            self.assertEqual(ctx.exception.details["supported_modes"], ["standard", "layout_guided"])


class TestLiveHttpCropDetailAndLayoutStub(unittest.TestCase):
    def _start_stub_server(
        self, cfg: InferenceEngineConfig
    ) -> tuple[AssetInkGpuServer, GpuServerRuntime, str]:
        engine = StubInferenceEngine(cfg)
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, runtime, f"http://{host}:{port}"

    def test_crop_detail_off_auto_force_lasso_and_422_over_live_http(self) -> None:
        img, masks, unassigned = _build_small_and_large_material_canvas()
        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            # 1) Invalid crop_detail_mode / synthesis_mode via live HTTP -> 422 UNSUPPORTED_SETTING
            bad_c = _build_crop_payload(
                request_id="http-bad-cdm", image=img, masks=masks, crop_detail_mode="invalid"
            )
            st_bc, _, b_bc = _http_request(url, "POST", "/generate", body=bad_c)
            self.assertEqual(st_bc, 422)
            self.assertEqual(b_bc["error_code"], "UNSUPPORTED_SETTING")

            bad_s = _build_crop_payload(
                request_id="http-bad-sm", image=img, masks=masks, synthesis_mode="invalid"
            )
            st_bs, _, b_bs = _http_request(url, "POST", "/generate", body=bad_s)
            self.assertEqual(st_bs, 422)
            self.assertEqual(b_bs["error_code"], "UNSUPPORTED_SETTING")

            # 2) Omitted defaults == explicit off/standard byte-for-byte
            st_om, _, b_om = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(request_id="http-omitted", image=img, masks=masks),
            )
            st_ex, _, b_ex = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(
                    request_id="http-explicit-off",
                    image=img,
                    masks=masks,
                    crop_detail_mode="off",
                    synthesis_mode="standard",
                ),
            )
            self.assertEqual(st_om, 200)
            self.assertEqual(st_ex, 200)
            resp_off = parse_generate_response(b_om)
            resp_ex = parse_generate_response(b_ex)
            self.assertEqual(resp_off.image.pixels, resp_ex.image.pixels)
            self.assertEqual(resp_off.applied_settings["crop_detail_mode"], "off")
            self.assertFalse(resp_off.applied_settings["crop_detail_applied"])
            self.assertEqual(resp_off.applied_settings["crop_detail_rois_processed"], 0)
            self.assertEqual(resp_off.applied_settings["synthesis_mode"], "standard")
            self.assertFalse(resp_off.applied_settings["layout_guided_applied"])
            self.assertEqual(resp_off.applied_settings["layout_object_count"], 0)
            self.assertEqual(resp_off.applied_settings["layout_fingerprints"], {})

            # 3) crop_detail_mode="auto": refines ONLY mat_small, 0px bleed onto mat_large/unassigned
            st_auto, _, b_auto = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(
                    request_id="http-cd-auto",
                    image=img,
                    masks=masks,
                    crop_detail_mode="auto",
                ),
            )
            self.assertEqual(st_auto, 200, f"Unexpected response: {b_auto}")
            resp_auto = parse_generate_response(b_auto)
            aset_a = resp_auto.applied_settings
            self.assertEqual(aset_a["crop_detail_mode"], "auto")
            self.assertTrue(aset_a["crop_detail_applied"])
            self.assertEqual(aset_a["crop_detail_rois_processed"], 1)
            self.assertGreater(
                _diff_pixels_in_mask(resp_off.image, resp_auto.image, masks["mat_small"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_off.image, resp_auto.image, masks["mat_large"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_off.image, resp_auto.image, unassigned), 0
            )
            # Exact straight-alpha preservation across every pixel (including A==0 and A==144/180)
            self.assertEqual(resp_auto.image.pixels[3::4], img.pixels[3::4])
            self.assertEqual(_count_invalid_transparent_pixels(resp_auto.image), 0)

            # 4) crop_detail_mode="force": refines BOTH mat_large and mat_small, 0px bleed onto unassigned
            st_force, _, b_force = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(
                    request_id="http-cd-force",
                    image=img,
                    masks=masks,
                    crop_detail_mode="force",
                ),
            )
            self.assertEqual(st_force, 200)
            resp_force = parse_generate_response(b_force)
            aset_f = resp_force.applied_settings
            self.assertEqual(aset_f["crop_detail_mode"], "force")
            self.assertTrue(aset_f["crop_detail_applied"])
            self.assertEqual(aset_f["crop_detail_rois_processed"], 2)
            self.assertGreater(
                _diff_pixels_in_mask(resp_off.image, resp_force.image, masks["mat_small"]), 0
            )
            self.assertGreater(
                _diff_pixels_in_mask(resp_off.image, resp_force.image, masks["mat_large"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_off.image, resp_force.image, unassigned), 0
            )
            self.assertEqual(resp_force.image.pixels[3::4], img.pixels[3::4])
            self.assertEqual(_count_invalid_transparent_pixels(resp_force.image), 0)

            # 5) Lasso region_mask_png_base64: strictly 0px changed outside lasso in auto & force
            lasso = _make_rect_mask(128, 128, 90, 40, 120, 70)
            for cdm in ("auto", "force"):
                st_l, _, b_l = _http_request(
                    url,
                    "POST",
                    "/generate",
                    body=_build_crop_payload(
                        request_id=f"http-cd-lasso-{cdm}",
                        image=img,
                        masks=masks,
                        crop_detail_mode=cdm,
                        region_mask_weights=lasso,
                    ),
                )
                self.assertEqual(st_l, 200)
                resp_l = parse_generate_response(b_l)
                self.assertEqual(_diff_pixels_outside_mask(img, resp_l.image, lasso), 0)
                self.assertEqual(resp_l.image.pixels[3::4], img.pixels[3::4])
                self.assertTrue(resp_l.applied_settings["crop_detail_applied"])
                self.assertEqual(resp_l.applied_settings["crop_detail_rois_processed"], 1)

            # 6) Only large material (>20%) under auto -> 0 qualifying ROIs, crop_detail_applied=False
            only_large_payload = _build_crop_payload(
                request_id="http-cd-only-large",
                image=img,
                masks=masks,
                crop_detail_mode="auto",
            )
            only_large_payload["materials"] = [only_large_payload["materials"][0]]
            st_ol, _, b_ol = _http_request(url, "POST", "/generate", body=only_large_payload)
            self.assertEqual(st_ol, 200)
            resp_ol = parse_generate_response(b_ol)
            self.assertEqual(resp_ol.applied_settings["crop_detail_mode"], "auto")
            self.assertFalse(resp_ol.applied_settings["crop_detail_applied"])
            self.assertEqual(resp_ol.applied_settings["crop_detail_rois_processed"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

    def test_layout_guided_same_color_isolation_ref_swap_lasso_and_precedence(self) -> None:
        canvas, masks = _build_two_same_color_objects_canvas()
        ref_floral = {
            "image_png_base64": _make_pattern_ref_b64("floral"),
            "mode": "pattern",
            "weight": 0.8,
        }
        ref_stripes = {
            "image_png_base64": _make_pattern_ref_b64("vertical_stripes"),
            "mode": "pattern",
            "weight": 0.8,
        }

        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            # 1) Layout-guided finish with floral reference on mat_potion ONLY
            st1, _, b1 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_layout_payload(
                    request_id="http-lg-floral",
                    image=canvas,
                    masks=masks,
                    synthesis_mode="layout_guided",
                    crop_detail_mode="force",  # must be suppressed while synthesis_mode=="layout_guided"
                    potion_ref=ref_floral,
                    mode="finish",
                ),
            )
            self.assertEqual(st1, 200, f"Unexpected error: {b1}")
            resp_f = parse_generate_response(b1)
            aset_f = resp_f.applied_settings
            self.assertEqual(aset_f["synthesis_mode"], "layout_guided")
            self.assertTrue(aset_f["layout_guided_applied"])
            self.assertEqual(aset_f["layout_object_count"], 2)
            self.assertEqual(sorted(aset_f["layout_fingerprints"].keys()), ["mat_crystal", "mat_potion"])
            for fp in aset_f["layout_fingerprints"].values():
                self.assertEqual(len(fp), 64)
            # Crop detail must not execute when synthesis_mode == "layout_guided"
            self.assertFalse(aset_f["crop_detail_applied"])
            self.assertEqual(aset_f["crop_detail_rois_processed"], 0)
            # Base64 hygiene: reference PNG must never appear in applied_settings
            self.assertNotIn(ref_floral["image_png_base64"][:24], json.dumps(aset_f))
            # Blank-prompt fallback to Japanese name ("六角柱の水晶") translated cleanly
            self.assertIn("hexagonal", aset_f["material_prompts_applied"]["mat_crystal"].lower())
            self.assertIn("bottle", aset_f["material_prompts_applied"]["mat_potion"].lower())
            # Protruding cork above mat_potion rough circle (cy=98, r=20 -> top at y=78; y=70 outside rough circle)
            self.assertEqual(canvas.get_pixel(46, 70)[3], 0)
            self.assertEqual(resp_f.image.get_pixel(46, 70)[3], 255)
            self.assertEqual(_count_invalid_transparent_pixels(resp_f.image), 0)

            # 2) Swap ONLY mat_potion's reference to vertical_stripes -> 0px bleed onto mat_crystal!
            st2, _, b2 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_layout_payload(
                    request_id="http-lg-stripes",
                    image=canvas,
                    masks=masks,
                    synthesis_mode="layout_guided",
                    potion_ref=ref_stripes,
                    mode="finish",
                ),
            )
            self.assertEqual(st2, 200)
            resp_s = parse_generate_response(b2)
            self.assertNotEqual(
                resp_f.applied_settings["layout_fingerprints"]["mat_potion"],
                resp_s.applied_settings["layout_fingerprints"]["mat_potion"],
            )
            self.assertEqual(
                resp_f.applied_settings["layout_fingerprints"]["mat_crystal"],
                resp_s.applied_settings["layout_fingerprints"]["mat_crystal"],
            )
            self.assertGreater(
                _diff_pixels_in_mask(resp_f.image, resp_s.image, masks["mat_potion"]), 50
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_f.image, resp_s.image, masks["mat_crystal"]), 0
            )

            # 3) Preview mode shares identical layout_fingerprints with finish mode
            st3, _, b3 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_layout_payload(
                    request_id="http-lg-preview",
                    image=canvas,
                    masks=masks,
                    synthesis_mode="layout_guided",
                    potion_ref=ref_floral,
                    mode="preview",
                ),
            )
            self.assertEqual(st3, 200)
            resp_prev = parse_generate_response(b3)
            self.assertEqual(
                resp_prev.applied_settings["layout_fingerprints"],
                resp_f.applied_settings["layout_fingerprints"],
            )

            # 4) Active lasso region_mask covering only left half -> 0px outside lasso & only 1 object
            lasso = _make_rect_mask(160, 160, 0, 0, 82, 160)
            st4, _, b4 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_layout_payload(
                    request_id="http-lg-lasso",
                    image=canvas,
                    masks=masks,
                    synthesis_mode="layout_guided",
                    region_mask_weights=lasso,
                ),
            )
            self.assertEqual(st4, 200)
            resp_l = parse_generate_response(b4)
            self.assertTrue(resp_l.applied_settings["layout_guided_applied"])
            self.assertEqual(resp_l.applied_settings["layout_object_count"], 1)
            self.assertEqual(list(resp_l.applied_settings["layout_fingerprints"].keys()), ["mat_potion"])
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp_l.image, lasso), 0)
            self.assertEqual(_count_invalid_transparent_pixels(resp_l.image), 0)

            # 5) Empty materials fallback in layout_guided mode
            empty_mat_payload = _build_layout_payload(
                request_id="http-lg-empty-mat",
                image=canvas,
                masks=masks,
                synthesis_mode="layout_guided",
            )
            empty_mat_payload["materials"] = []
            st5, _, b5 = _http_request(url, "POST", "/generate", body=empty_mat_payload)
            self.assertEqual(st5, 200)
            resp_em = parse_generate_response(b5)
            self.assertEqual(resp_em.applied_settings["synthesis_mode"], "layout_guided")
            self.assertFalse(resp_em.applied_settings["layout_guided_applied"])
            self.assertEqual(resp_em.applied_settings["layout_object_count"], 0)
            self.assertEqual(resp_em.applied_settings["layout_fingerprints"], {})
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

    def test_server_default_flags_overridden_per_request_and_cancellation(self) -> None:
        img, masks, _ = _build_small_and_large_material_canvas()
        srv, rt, url = self._start_stub_server(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                crop_detail_mode="auto",
                synthesis_mode="layout_guided",
                stub_step_delay_ms=25,
            )
        )
        try:
            # Server default synthesis_mode="layout_guided" applies when settings omit it
            st1, _, b1 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(request_id="srv-def-lg", image=img, masks=masks),
            )
            self.assertEqual(st1, 200)
            r1 = parse_generate_response(b1)
            self.assertTrue(r1.applied_settings["layout_guided_applied"])
            self.assertEqual(r1.applied_settings["layout_object_count"], 2)

            # Per-request override to synthesis_mode="standard" activates server default crop_detail_mode="auto"
            st2, _, b2 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(
                    request_id="srv-override-std",
                    image=img,
                    masks=masks,
                    synthesis_mode="standard",
                ),
            )
            self.assertEqual(st2, 200)
            r2 = parse_generate_response(b2)
            self.assertFalse(r2.applied_settings["layout_guided_applied"])
            self.assertTrue(r2.applied_settings["crop_detail_applied"])
            self.assertEqual(r2.applied_settings["crop_detail_rois_processed"], 1)

            # Live HTTP cancel during running job returns 409 JOB_CANCELLED and keeps server healthy
            cancel_id = "srv-cancel-lg"
            box: dict[str, Any] = {}
            slow_p = _build_crop_payload(request_id=cancel_id, image=img, masks=masks)
            slow_p["settings"]["steps"] = 20
            slow_p["settings"]["strength"] = 1.0

            def _run() -> None:
                st, _, body = _http_request(url, "POST", "/generate", body=slow_p)
                box["status"] = st
                box["body"] = body

            th = threading.Thread(target=_run)
            th.start()
            time.sleep(0.06)
            cst, _, cbody = _http_request(url, "POST", f"/jobs/{cancel_id}/cancel", body={})
            self.assertEqual(cst, 200)
            self.assertTrue(cbody["cancelled"])
            th.join(timeout=5.0)
            self.assertEqual(box["status"], 409)
            self.assertEqual(box["body"]["error_code"], "JOB_CANCELLED")

            # Follow-up request succeeds cleanly
            st_ok, _, _ = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_crop_payload(
                    request_id="srv-after-cancel",
                    image=img,
                    masks=masks,
                    synthesis_mode="standard",
                    crop_detail_mode="off",
                ),
            )
            self.assertEqual(st_ok, 200)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()


class TestFakePipeDiffusersCropAndLayout(unittest.TestCase):
    def _make_engine(
        self,
        *,
        silhouette_mode: str = "preserve",
        crop_detail_mode: str = "off",
        synthesis_mode: str = "standard",
        reference_image_mode: str | None = None,
        oom_on_call: int | None = None,
        cancel_after_call: int | None = None,
        cancel_event: threading.Event | None = None,
        with_latent_guidance: bool = False,
    ) -> tuple[DiffusersInferenceEngine, dict[str, Any]]:
        fake_torch, fake_diffusers, fake_pil, state = _build_fake_diffusers_stack(
            oom_on_call=oom_on_call,
            cancel_after_call=cancel_after_call,
            cancel_event=cancel_event,
            with_latent_guidance=with_latent_guidance,
        )
        cfg = InferenceEngineConfig(
            backend="diffusers",
            device="cuda",
            silhouette_mode=silhouette_mode,
            crop_detail_mode=crop_detail_mode,
            synthesis_mode=synthesis_mode,
            reference_image_mode=reference_image_mode,
            regional_strategy="pixel",
            use_prompt_cache=False,
            use_preview_tiny_vae=False,
        )
        engine = DiffusersInferenceEngine(
            cfg,
            torch_module=fake_torch,
            diffusers_module=fake_diffusers,
            pil_image_module=fake_pil,
        )
        engine.load()
        return engine, state

    def test_diffusers_crop_detail_off_auto_force_preserve_and_refine_with_ref_isolation(self) -> None:
        img, masks, unassigned = _build_small_and_large_material_canvas()
        small_ref = {
            "image_png_base64": _make_pattern_ref_b64("floral"),
            "mode": "texture",
            "weight": 0.75,
        }
        caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)

        for sil_mode in ("preserve", "refine"):
            engine, state = self._make_engine(silhouette_mode=sil_mode)

            # 1) off -> baseline 3 regional passes (mat_large, mat_small, unassigned), 0 crop passes
            state["pipe_calls"].clear()
            req_off = parse_generate_request(
                _build_crop_payload(
                    request_id=f"diff-off-{sil_mode}",
                    image=img,
                    masks=masks,
                    crop_detail_mode="off",
                    small_ref=small_ref,
                ),
                caps,
            )
            out_off = engine.generate(req_off, cancel_event=threading.Event())
            base_call_count = len(state["pipe_calls"])
            self.assertEqual(base_call_count, 3)
            self.assertFalse(out_off.applied_settings["crop_detail_applied"])
            self.assertEqual(out_off.applied_settings["crop_detail_rois_processed"], 0)
            self.assertFalse(state["ip_adapter_loaded"])

            # 2) auto -> base_call_count + 1 upscaled crop pass strictly for mat_small!
            state["pipe_calls"].clear()
            req_auto = parse_generate_request(
                _build_crop_payload(
                    request_id=f"diff-auto-{sil_mode}",
                    image=img,
                    masks=masks,
                    crop_detail_mode="auto",
                    small_ref=small_ref,
                ),
                caps,
            )
            out_auto = engine.generate(req_auto, cancel_event=threading.Event())
            self.assertEqual(len(state["pipe_calls"]), base_call_count + 1)
            crop_call = state["pipe_calls"][-1]
            self.assertIn("crisp fine detail", crop_call["prompt"])
            self.assertGreaterEqual(crop_call["image_size"][0], 128)
            self.assertTrue(crop_call["ip_adapter_loaded"])
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["load_ip_count"], state["unload_ip_count"])
            self.assertTrue(out_auto.applied_settings["crop_detail_applied"])
            self.assertEqual(out_auto.applied_settings["crop_detail_rois_processed"], 1)
            # 0px bleed outside mat_small mask compared to base output!
            self.assertEqual(
                _diff_pixels_in_mask(out_off.image, out_auto.image, masks["mat_large"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(out_off.image, out_auto.image, unassigned), 0
            )
            self.assertEqual(out_auto.image.pixels[3::4], out_off.image.pixels[3::4])
            self.assertEqual(_count_invalid_transparent_pixels(out_auto.image), 0)

            # 3) force -> base_call_count + 2 crop passes (mat_large + mat_small)
            state["pipe_calls"].clear()
            lasso = _make_rect_mask(128, 128, 8, 20, 120, 110)
            req_force = parse_generate_request(
                _build_crop_payload(
                    request_id=f"diff-force-{sil_mode}",
                    image=img,
                    masks=masks,
                    crop_detail_mode="force",
                    region_mask_weights=lasso,
                ),
                caps,
            )
            out_force = engine.generate(req_force, cancel_event=threading.Event())
            self.assertEqual(len(state["pipe_calls"]), base_call_count + 2)
            self.assertTrue(out_force.applied_settings["crop_detail_applied"])
            self.assertEqual(out_force.applied_settings["crop_detail_rois_processed"], 2)
            self.assertEqual(_diff_pixels_outside_mask(img, out_force.image, lasso), 0)
            self.assertEqual(engine.load_count, 1)

    def test_diffusers_crop_detail_cancel_and_oom_cleanup(self) -> None:
        img, masks, _ = _build_small_and_large_material_canvas()
        caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)

        # Mid-flight cancel on 4th call (the crop-detail ROI pass!)
        cancel_ev = threading.Event()
        engine_c, state_c = self._make_engine(cancel_after_call=4, cancel_event=cancel_ev)
        req_c = parse_generate_request(
            _build_crop_payload(
                request_id="diff-cd-cancel", image=img, masks=masks, crop_detail_mode="auto"
            ),
            caps,
        )
        with self.assertRaises(JobCancelledError):
            engine_c.generate(req_c, cancel_event=cancel_ev)
        self.assertTrue(state_c["interrupt_seen"])
        self.assertGreaterEqual(state_c["empty_cache_calls"], 1)

        # Simulated CUDA OOM on 4th call (crop-detail pass) -> GpuOutOfMemoryError + empty_cache()
        engine_o, state_o = self._make_engine(oom_on_call=4)
        req_o = parse_generate_request(
            _build_crop_payload(
                request_id="diff-cd-oom", image=img, masks=masks, crop_detail_mode="auto"
            ),
            caps,
        )
        with self.assertRaises(GpuOutOfMemoryError):
            engine_o.generate(req_o, cancel_event=threading.Event())
        self.assertGreaterEqual(state_o["empty_cache_calls"], 1)
        self.assertFalse(state_o["ip_adapter_loaded"])

    def test_diffusers_layout_guided_resident_pipe_ip_isolation_latent_guidance_and_lasso(self) -> None:
        canvas, masks = _build_two_same_color_objects_canvas()
        ref_red = {
            "image_png_base64": _make_pattern_ref_b64("red_conflict"),
            "mode": "texture",
            "weight": 0.85,
        }
        caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)

        engine, state = self._make_engine(with_latent_guidance=True)
        req = parse_generate_request(
            _build_layout_payload(
                request_id="diff-lg-1",
                image=canvas,
                masks=masks,
                synthesis_mode="layout_guided",
                potion_ref=ref_red,
                crystal_ref=None,
            ),
            caps,
        )
        out = engine.generate(req, cancel_event=threading.Event())

        # Single resident pipeline reused (ZERO second model load!)
        self.assertEqual(engine.load_count, 1)
        self.assertEqual(state["from_pretrained_calls"], 1)
        self.assertEqual(len(state["pipe_calls"]), 2)

        call_potion, call_crystal = state["pipe_calls"]
        self.assertIn("bottle", call_potion["prompt"].lower())
        self.assertTrue(call_potion["ip_adapter_loaded"])
        self.assertIsNotNone(call_potion["ref_digest"])

        # Sibling object gets its own translated name-fallback prompt and ZERO leaked IP-Adapter!
        self.assertIn("hexagonal", call_crystal["prompt"].lower())
        self.assertFalse(call_crystal["ip_adapter_loaded"])
        self.assertIsNone(call_crystal["ref_digest"])
        self.assertFalse(state["ip_adapter_loaded"])
        self.assertEqual(state["load_ip_count"], 1)
        self.assertEqual(state["unload_ip_count"], 1)

        # Early-step latent coarse guidance invoked only on early steps (0, 1, 2 out of 5 -> <= 0.40)
        # and NEVER on late/terminal steps!
        self.assertGreater(len(state["latent_add_noise_steps"]), 0)
        self.assertNotIn(100, state["latent_add_noise_steps"])  # terminal timestep skipped

        aset = out.applied_settings
        self.assertEqual(aset["synthesis_mode"], "layout_guided")
        self.assertTrue(aset["layout_guided_applied"])
        self.assertEqual(aset["layout_object_count"], 2)
        self.assertEqual(sorted(aset["layout_fingerprints"].keys()), ["mat_crystal", "mat_potion"])
        self.assertFalse(aset["crop_detail_applied"])
        self.assertEqual(aset["crop_detail_rois_processed"], 0)
        self.assertEqual((out.image.width, out.image.height), (canvas.width, canvas.height))
        self.assertEqual(_count_invalid_transparent_pixels(out.image), 0)

        # Active lasso -> strictly 0px changed outside lasso & only 1 pipe call
        state["pipe_calls"].clear()
        lasso = _make_rect_mask(160, 160, 0, 0, 82, 160)
        req_lasso = parse_generate_request(
            _build_layout_payload(
                request_id="diff-lg-lasso",
                image=canvas,
                masks=masks,
                synthesis_mode="layout_guided",
                region_mask_weights=lasso,
            ),
            caps,
        )
        out_lasso = engine.generate(req_lasso, cancel_event=threading.Event())
        self.assertEqual(len(state["pipe_calls"]), 1)
        self.assertEqual(out_lasso.applied_settings["layout_object_count"], 1)
        self.assertEqual(_diff_pixels_outside_mask(canvas, out_lasso.image, lasso), 0)

    def test_diffusers_layout_guided_cancel_oom_and_disabled_ref_guard(self) -> None:
        canvas, masks = _build_two_same_color_objects_canvas()
        ref_floral = {
            "image_png_base64": _make_pattern_ref_b64("floral"),
            "mode": "pattern",
            "weight": 0.8,
        }
        caps = default_mock_capabilities(server_kind="gpu", mock_fault_injection=False)

        # 1) Mid-flight cancel on 1st object unloads IP-Adapter and cleans CUDA
        cancel_ev = threading.Event()
        engine_c, state_c = self._make_engine(cancel_after_call=1, cancel_event=cancel_ev)
        req_c = parse_generate_request(
            _build_layout_payload(
                request_id="diff-lg-cancel",
                image=canvas,
                masks=masks,
                synthesis_mode="layout_guided",
                potion_ref=ref_floral,
            ),
            caps,
        )
        with self.assertRaises(JobCancelledError):
            engine_c.generate(req_c, cancel_event=cancel_ev)
        self.assertTrue(state_c["interrupt_seen"])
        self.assertFalse(state_c["ip_adapter_loaded"])
        self.assertEqual(state_c["load_ip_count"], state_c["unload_ip_count"])
        self.assertGreaterEqual(state_c["empty_cache_calls"], 1)

        # 2) Simulated CUDA OOM on 1st object unloads IP-Adapter and calls empty_cache()
        engine_o, state_o = self._make_engine(oom_on_call=1)
        with self.assertRaises(GpuOutOfMemoryError):
            engine_o.generate(req_c, cancel_event=threading.Event())
        self.assertFalse(state_o["ip_adapter_loaded"])
        self.assertEqual(state_o["load_ip_count"], state_o["unload_ip_count"])
        self.assertGreaterEqual(state_o["empty_cache_calls"], 1)

        # 3) Disabled reference server: never loads IP-Adapter and records warning
        engine_dis, state_dis = self._make_engine(reference_image_mode="disabled")
        out_dis = engine_dis.generate(req_c, cancel_event=threading.Event())
        self.assertEqual(state_dis["load_ip_count"], 0)
        self.assertFalse(out_dis.applied_settings["reference_image_applied"])
        self.assertTrue(any("mat_potion" in w or "reference" in w.lower() for w in out_dis.warnings))


if __name__ == "__main__":
    unittest.main()
