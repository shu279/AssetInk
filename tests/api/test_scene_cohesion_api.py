"""Live-HTTP + mocked-Diffusers integration tests for Issue #156 scene cohesion wiring.

Verifies end-to-end wiring of `server/inference/scene_cohesion.py` into both
`StubInferenceEngine` and `DiffusersInferenceEngine` via live `AssetInkGpuServer` HTTP:

1. Apothecary 3-layer scene (`夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景` vs
   `右から冷たい光が差し込む`) with NO global reference image:
   - Shared directional lighting & temperature across both glass bottles and wooden shelf.
   - Cross-layer glass cohesion without shape copying (`round` vs `slender`) + distinct
     wood diffuse grain response.
   - Measurable left-warm vs right-cool directional luminance & warmth shift on all 3
     objects in live HTTP `StubInferenceEngine` output pixels.
2. Single-bottle `すりガラス` (frosted glass) override:
   - Applies frosted diffused scatter + anti-clear negative guard strictly to `bottle_tall`.
   - Leaves `bottle_round` (clear glass) & `wood_shelf` 100% unchanged (0 px diff, identical
     prompts & negative prompts) under the exact same shared light direction.
3. Lasso `finish` (`region_mask_png_base64`):
   - Strictly `0 px` outside-lasso change and exact straight-alpha preservation while
     preserving shared scene lighting & glass category cohesion telemetry.
4. Global Style Reference attach -> replace -> clear:
   - Non-leaking style cues & negative leak guards (`reference image background`) active
     while attached, cleanly updated on replace, and `0` residual pixel/prompt/IP-Adapter
     leak after clear (byte-for-byte identical to pre-reference text-only baseline).
   - Zero Base64 leakage inside `applied_settings.scene_cohesion` or server logs.
5. CLIP 77-token budget compliance (`<= 77` tokens on every positive & negative prompt),
   `parse_generate_response` compatibility, NumPy <-> stdlib parity, `layout_guided`
   wiring, and `#73` Japanese material prompt non-regression.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
import threading
import types
import unittest
import urllib.error
import urllib.request
from typing import Any, Iterator

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference import stub_engine as stub_engine_mod
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.prompt_i18n import contains_japanese
from server.inference.scene_cohesion import (
    CLIP_MAX_TOKENS,
    estimate_clip_token_count,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import parse_generate_response


APOTHECARY_LEFT_WARM_PROMPT = (
    "夕暮れの薬屋。左の窓から暖かい光が差し込む。手描き風のゲーム背景"
)
APOTHECARY_RIGHT_COOL_PROMPT = "右から冷たい光が差し込む"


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


@contextmanager
def _live_gpu_server(engine: Any) -> Iterator[tuple[str, GpuServerRuntime, list[str]]]:
    logs: list[str] = []
    runtime = GpuServerRuntime(engine, log_sink=logs.append, quiet=True)
    runtime.start(load_sync=True)
    srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
    host, port = srv.server_address[:2]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", runtime, logs
    finally:
        srv.shutdown()
        srv.server_close()
        runtime.shutdown()


def _build_apothecary_three_object_scene(
    size: int = 128,
) -> dict[str, Any]:
    """Build a deterministic 128x128 RGBA apothecary scene with 3 disjoint objects + lasso.

    Objects:
    - `bottle_round`: teal circle on upper-left (`#3FA9A6`)
    - `bottle_tall`: violet tall bottle rectangle on upper-right (`#7E6BC4`)
    - `wood_shelf`: warm brown horizontal shelf across lower band (`#9C6B3F`)
    - `lasso_tall`: lasso region covering strictly `bottle_tall` (disjoint from siblings)
    """
    w = h = size
    pixels = bytearray(w * h * 4)
    m_round = bytearray(w * h)
    m_tall = bytearray(w * h)
    m_shelf = bytearray(w * h)
    lasso_tall = bytearray(w * h)

    def _sc(val: int) -> int:
        return max(1, min(size - 1, int(round(val * size / 128.0))))

    # 1. Round glass potion bottle (upper-left) with 1px semi-transparent anti-aliased rim
    cx1, cy1, r1 = _sc(36), _sc(46), max(4, int(round(18 * size / 128.0)))
    r1_outer = r1 + 1
    for y in range(h):
        for x in range(w):
            dx = x - cx1
            dy = y - cy1
            d2 = dx * dx + dy * dy
            if d2 <= r1 * r1:
                idx = y * w + x
                off = idx * 4
                pixels[off : off + 4] = bytes((63, 169, 166, 255))
                m_round[idx] = 255
            elif d2 <= r1_outer * r1_outer:
                idx = y * w + x
                off = idx * 4
                pixels[off : off + 4] = bytes((63, 169, 166, 128))
                m_round[idx] = 128

    # 2. Slender elongated glass potion bottle (upper-right)
    tx0, ty0, tx1, ty1 = _sc(78), _sc(18), _sc(100), _sc(70)
    for y in range(ty0, ty1):
        for x in range(tx0, tx1):
            idx = y * w + x
            off = idx * 4
            pixels[off : off + 4] = bytes((126, 107, 196, 255))
            m_tall[idx] = 255

    # 3. Wooden shelf underneath
    sx0, sy0, sx1, sy1 = _sc(12), _sc(84), _sc(116), _sc(112)
    for y in range(sy0, sy1):
        for x in range(sx0, sx1):
            idx = y * w + x
            off = idx * 4
            pixels[off : off + 4] = bytes((156, 107, 63, 255))
            m_shelf[idx] = 255

    # 4. Lasso covering strictly `bottle_tall` with padding (never overlapping round or shelf)
    lx0, ly0, lx1, ly1 = _sc(72), _sc(12), _sc(106), _sc(76)
    for y in range(ly0, ly1):
        for x in range(lx0, lx1):
            lasso_tall[y * w + x] = 255

    image = RgbaImage(width=w, height=h, pixels=bytes(pixels))
    masks = {
        "bottle_round": bytes(m_round),
        "bottle_tall": bytes(m_tall),
        "wood_shelf": bytes(m_shelf),
    }
    bboxes = {
        "bottle_round": (max(0, cx1 - r1), max(0, cy1 - r1), min(w, cx1 + r1 + 1), min(h, cy1 + r1 + 1)),
        "bottle_tall": (tx0, ty0, tx1, ty1),
        "wood_shelf": (sx0, sy0, sx1, sy1),
    }
    return {
        "image": image,
        "masks": masks,
        "bboxes": bboxes,
        "lasso_tall": bytes(lasso_tall),
    }


def _make_apothecary_payload(
    scene: dict[str, Any],
    *,
    request_id: str,
    global_prompt: str,
    negative_prompt: str = "",
    bottle_round_prompt: str = "",
    bottle_tall_prompt: str = "",
    wood_shelf_prompt: str = "",
    mode: str = "finish",
    steps: int = 8,
    strength: float = 0.65,
    guidance_scale: float = 7.0,
    seed: int = 42,
    region_mask_weights: bytes | None = None,
    reference_image: dict[str, Any] | None = None,
    synthesis_mode: str | None = None,
    interior_alpha_mode: str | None = None,
) -> dict[str, Any]:
    img: RgbaImage = scene["image"]
    masks: dict[str, bytes] = scene["masks"]
    w, h = img.width, img.height
    settings: dict[str, Any] = {
        "steps": steps,
        "strength": strength,
        "guidance_scale": guidance_scale,
        "seed": seed,
    }
    if synthesis_mode is not None:
        settings["synthesis_mode"] = synthesis_mode
    if interior_alpha_mode is not None:
        settings["interior_alpha_mode"] = interior_alpha_mode

    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": "layer_apothecary",
        "edit_revision": 1,
        "mode": mode,
        "image_png_base64": img.to_base64(),
        "global_prompt": global_prompt,
        "negative_prompt": negative_prompt,
        "materials": [
            {
                "id": "bottle_round",
                "name": "丸いガラスの薬瓶",
                "prompt": bottle_round_prompt,
                "color": "#3FA9A6",
                "palette_colors": ["#3FA9A6"],
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(
                    w, h, masks["bottle_round"]
                ).to_base64(),
            },
            {
                "id": "bottle_tall",
                "name": "細長いガラスの薬瓶",
                "prompt": bottle_tall_prompt,
                "color": "#7E6BC4",
                "palette_colors": ["#7E6BC4"],
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(
                    w, h, masks["bottle_tall"]
                ).to_base64(),
            },
            {
                "id": "wood_shelf",
                "name": "木の棚",
                "prompt": wood_shelf_prompt,
                "color": "#9C6B3F",
                "palette_colors": ["#9C6B3F"],
                "opacity": 1.0,
                "mask_png_base64": mask_weights_to_rgba_image(
                    w, h, masks["wood_shelf"]
                ).to_base64(),
            },
        ],
        "region_mask_png_base64": (
            mask_weights_to_rgba_image(w, h, region_mask_weights).to_base64()
            if region_mask_weights is not None
            else None
        ),
        "reference_image": reference_image,
        "settings": settings,
    }
    return payload


def _make_framed_style_ref_b64(
    size: int,
    interior_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    *,
    stripe_amp: int = 36,
) -> str:
    buf = bytearray(size * size * 4)
    border = max(4, size // 6)
    for y in range(size):
        for x in range(size):
            off = (y * size + x) * 4
            if x < border or x >= size - border or y < border or y >= size - border:
                r, g, b = border_rgb
            else:
                delta = stripe_amp if ((x // 4) % 2 == 0) else -stripe_amp
                r = max(0, min(255, interior_rgb[0] + delta))
                g = max(0, min(255, interior_rgb[1] + delta))
                b = max(0, min(255, interior_rgb[2] + delta))
            buf[off : off + 4] = bytes((r, g, b, 255))
    return RgbaImage(width=size, height=size, pixels=bytes(buf)).to_base64()


def _diff_pixels_in_mask(a: RgbaImage, b: RgbaImage, mask: bytes) -> int:
    changed = 0
    pa, pb = a.pixels, b.pixels
    for idx, mw in enumerate(mask):
        if mw == 0:
            continue
        off = idx * 4
        if pa[off : off + 4] != pb[off : off + 4]:
            changed += 1
    return changed


def _diff_pixels_outside_mask(a: RgbaImage, b: RgbaImage, mask: bytes) -> int:
    changed = 0
    pa, pb = a.pixels, b.pixels
    for idx, mw in enumerate(mask):
        if mw > 0:
            continue
        off = idx * 4
        if pa[off : off + 4] != pb[off : off + 4]:
            changed += 1
    return changed


def _measure_region_lighting_stats(
    img: RgbaImage,
    mask: bytes,
    bbox: tuple[int, int, int, int],
) -> dict[str, float]:
    """Measure directional left-vs-right luminance, warm/cool (R - B), and contrast inside `mask`."""
    x0, y0, x1, y1 = bbox
    mid_x = 0.5 * (x0 + x1 - 1)
    w = img.width
    px = img.pixels

    left_lumas: list[float] = []
    right_lumas: list[float] = []
    all_lumas: list[float] = []
    warmth_vals: list[float] = []

    for y in range(y0, y1):
        row = y * w
        for x in range(x0, x1):
            idx = row + x
            if mask[idx] == 0:
                continue
            off = idx * 4
            if px[off + 3] == 0:
                continue
            r, g, b = float(px[off]), float(px[off + 1]), float(px[off + 2])
            luma = 0.299 * r + 0.587 * g + 0.114 * b
            all_lumas.append(luma)
            warmth_vals.append(r - b)
            if x < mid_x:
                left_lumas.append(luma)
            elif x > mid_x:
                right_lumas.append(luma)

    mean_left = sum(left_lumas) / max(1, len(left_lumas))
    mean_right = sum(right_lumas) / max(1, len(right_lumas))
    mean_warmth = sum(warmth_vals) / max(1, len(warmth_vals))
    all_lumas.sort()
    p95 = all_lumas[int(0.95 * (len(all_lumas) - 1))] if all_lumas else 0.0
    p05 = all_lumas[int(0.05 * (len(all_lumas) - 1))] if all_lumas else 0.0
    return {
        "mean_left_luma": mean_left,
        "mean_right_luma": mean_right,
        "left_minus_right_luma": mean_left - mean_right,
        "mean_r_minus_b": mean_warmth,
        "luma_p95_minus_p05": p95 - p05,
    }


# ---------------------------------------------------------------------------
# Lightweight mocked-CUDA stack for DiffusersInferenceEngine integration tests
# ---------------------------------------------------------------------------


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
        return _MiniTensor(
            _binop_nested(self.data, od, lambda x, y: x + y),
            device=self.device,
            dtype=self.dtype,
        )

    def __sub__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(
            _binop_nested(self.data, od, lambda x, y: x - y),
            device=self.device,
            dtype=self.dtype,
        )

    def __mul__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(
            _binop_nested(self.data, od, lambda x, y: x * y),
            device=self.device,
            dtype=self.dtype,
        )

    def __rmul__(self, other: Any) -> "_MiniTensor":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_MiniTensor":
        od = other.data if isinstance(other, _MiniTensor) else other
        return _MiniTensor(
            _binop_nested(self.data, od, lambda x, y: x / y),
            device=self.device,
            dtype=self.dtype,
        )


def _build_recording_diffusers_stack(
    *,
    supports_latent_md: bool = True,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build mocked CUDA stack recording every `encode_prompt`, `pipe.__call__`, and IP-Adapter event."""
    state: dict[str, Any] = {
        "encode_prompt_calls": [],
        "pipe_calls": [],
        "load_ip_adapter_calls": 0,
        "unload_ip_adapter_calls": 0,
        "ip_adapter_loaded": False,
        "set_ip_adapter_scales": [],
    }

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            pass

        def record(self) -> None:
            pass

        def elapsed_time(self, other: "FakeEvent") -> float:
            return 14.2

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
                        sum(
                            src[ly * 8 + dy][lx * 8 + dx]
                            for dy in range(8)
                            for dx in range(8)
                        )
                        / 64.0
                        for lx in range(lw)
                    ]
                    for ly in range(lh)
                ]
                lat.append(plane)
            t = _MiniTensor([lat], device=image_tensor.device, dtype=image_tensor.dtype)
            return types.SimpleNamespace(
                latent_dist=types.SimpleNamespace(sample=lambda generator=None: t)
            )

        def decode(self, latents: _MiniTensor, return_dict: bool = False) -> tuple[_MiniTensor]:
            _, _, lh, lw = latents.shape
            h, w = lh * 8, lw * 8
            rgb = [
                [
                    [latents.data[0][ch][y // 8][x // 8] for x in range(w)]
                    for y in range(h)
                ]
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
            step = max(1, 1000 // max(1, num_inference_steps))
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
        _commit_hash = "rev-156-cohesion"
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

        def set_adapters(
            self, names: list[str], adapter_weights: list[float] | None = None
        ) -> None:
            pass

        def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
            state["load_ip_adapter_calls"] += 1
            state["ip_adapter_loaded"] = True

        def set_ip_adapter_scale(self, scale: Any) -> None:
            state["set_ip_adapter_scales"].append(scale)

        def unload_ip_adapter(self) -> None:
            state["unload_ip_adapter_calls"] += 1
            state["ip_adapter_loaded"] = False

        def __call__(
            self,
            *,
            prompt: str | None = None,
            negative_prompt: str | None = None,
            image: FakePil,
            strength: float = 0.6,
            num_inference_steps: int = 8,
            guidance_scale: float = 7.0,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
            ip_adapter_image: FakePil | None = None,
        ) -> Any:
            ref_digest = (
                hashlib.sha256(ip_adapter_image.tobytes()).hexdigest()[:12]
                if ip_adapter_image is not None
                else None
            )
            state["pipe_calls"].append(
                {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "guidance_scale": guidance_scale,
                    "ip_adapter_loaded": state["ip_adapter_loaded"],
                    "ip_adapter_ref_digest": ref_digest,
                }
            )
            sig = hashlib.sha256(
                f"{prompt}|{negative_prompt}|{ref_digest}|{generator.seed if generator else 0}".encode(
                    "utf-8"
                )
            ).digest()
            sr, sg, sb = (sig[0] % 41) - 20, (sig[1] % 41) - 20, (sig[2] % 41) - 20
            src = image.tobytes()
            out = bytearray(len(src))
            for i in range(0, len(src), 3):
                out[i] = max(0, min(255, src[i] + sr))
                out[i + 1] = max(0, min(255, src[i + 1] + sg))
                out[i + 2] = max(0, min(255, src[i + 2] + sb))
            return types.SimpleNamespace(images=[FakePil(image.size, bytes(out))])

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
            state["encode_prompt_calls"].append(
                {
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "do_cfg": do_classifier_free_guidance,
                }
            )
            digest = hashlib.sha256(f"{prompt}|{negative_prompt}".encode("utf-8")).digest()
            sig = ((digest[0] / 255.0) - 0.5) * 0.2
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
    return fake_torch, fake_diffusers, fake_pil, state


# ---------------------------------------------------------------------------
# 1. Live-HTTP StubInferenceEngine E2E tests
# ---------------------------------------------------------------------------


class TestLiveHttpSceneCohesionStub(unittest.TestCase):
    """End-to-end live-HTTP tests of Issue #156 scene cohesion on `StubInferenceEngine`."""

    def test_apothecary_left_warm_vs_right_cool_text_only_no_reference(self) -> None:
        scene = _build_apothecary_three_object_scene()
        canvas: RgbaImage = scene["image"]
        masks: dict[str, bytes] = scene["masks"]
        bboxes: dict[str, tuple[int, int, int, int]] = scene["bboxes"]

        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", regional_feather_radius_px=1)
        )
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # 1) Left-warm dusk apothecary (text-only, ZERO reference image!)
            st_w, body_w = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-stub-left-warm",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    reference_image=None,
                ),
            )
            self.assertEqual(st_w, 200, f"Unexpected HTTP error: {body_w}")
            resp_w = parse_generate_response(body_w)
            aset_w = resp_w.applied_settings

            self.assertFalse(aset_w["reference_image_applied"])
            self.assertTrue(aset_w["scene_cohesion_applied"])
            sc_w = aset_w["scene_cohesion"]
            self.assertTrue(sc_w["enrichment_applied"])
            self.assertTrue(sc_w["all_within_clip_budget"])
            self.assertEqual(sc_w["lighting"]["light_direction"], "left")
            self.assertEqual(sc_w["lighting"]["light_temperature"], "warm")
            self.assertEqual(sc_w["lighting"]["light_source"], "window")
            self.assertFalse(sc_w["lighting"]["has_global_reference"])
            self.assertLess(sc_w["lighting"]["light_vector_2d"][0], 0.0)

            # Shared category cohesion active for the 2 glass bottles, NOT for singleton wood shelf
            self.assertIn("glass", sc_w["shared_categories"])
            self.assertNotIn("wood", sc_w["shared_categories"])
            self.assertEqual(
                sc_w["shared_categories"]["glass"]["member_object_ids"],
                ["bottle_round", "bottle_tall"],
            )

            # Check CLIP 77-token budget, zero Japanese, shape isolation, & glass-vs-wood response
            for mid in ("bottle_round", "bottle_tall", "wood_shelf"):
                pos = aset_w["material_prompts_applied"][mid]
                neg = aset_w["material_negative_prompts_applied"][mid]
                self.assertFalse(contains_japanese(pos), pos)
                self.assertFalse(contains_japanese(neg), neg)
                self.assertLessEqual(estimate_clip_token_count(pos), CLIP_MAX_TOKENS)
                self.assertLessEqual(estimate_clip_token_count(neg), CLIP_MAX_TOKENS)
                self.assertIn("left", pos.lower())
                self.assertIn("warm", pos.lower())

            p_b1 = aset_w["material_prompts_applied"]["bottle_round"].lower()
            p_b2 = aset_w["material_prompts_applied"]["bottle_tall"].lower()
            p_sh = aset_w["material_prompts_applied"]["wood_shelf"].lower()
            self.assertRegex(p_b1, r"\bround\b")
            self.assertNotIn("slender", p_b1)
            self.assertIn("slender", p_b2)
            self.assertNotRegex(p_b2, r"\bround\b")
            self.assertIn("consistent glass thickness", p_b1)
            self.assertIn("consistent glass thickness", p_b2)
            self.assertIn("specular highlight", p_b1)
            self.assertIn("specular highlight", p_b2)
            self.assertIn("natural wood grain", p_sh)
            self.assertIn("soft diffuse", p_sh)
            self.assertNotIn("specular highlight", p_sh)
            self.assertIn(
                "glassy mirror reflection",
                aset_w["material_negative_prompts_applied"]["wood_shelf"].lower(),
            )

            # JSON-safe, zero Base64 leakage in scene_cohesion
            sc_json = json.dumps(sc_w, ensure_ascii=False)
            self.assertNotIn("image_png_base64", sc_json)
            self.assertNotIn("iVBOR", sc_json)

            # 2) Right-cool lighting reversal (text-only, ZERO reference image!)
            st_c, body_c = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-stub-right-cool",
                    global_prompt=APOTHECARY_RIGHT_COOL_PROMPT,
                    reference_image=None,
                ),
            )
            self.assertEqual(st_c, 200, f"Unexpected HTTP error: {body_c}")
            resp_c = parse_generate_response(body_c)
            aset_c = resp_c.applied_settings
            sc_c = aset_c["scene_cohesion"]
            self.assertEqual(sc_c["lighting"]["light_direction"], "right")
            self.assertEqual(sc_c["lighting"]["light_temperature"], "cool")
            self.assertGreater(sc_c["lighting"]["light_vector_2d"][0], 0.0)

            for mid in ("bottle_round", "bottle_tall", "wood_shelf"):
                pos_c = aset_c["material_prompts_applied"][mid].lower()
                self.assertIn("right", pos_c)
                self.assertIn("cool", pos_c)
                self.assertLessEqual(
                    estimate_clip_token_count(aset_c["material_prompts_applied"][mid]),
                    CLIP_MAX_TOKENS,
                )

            # Verify pixel-level directional luminance flip AND warm-vs-cool chromatic shift on ALL 3 objects!
            for mid in ("bottle_round", "bottle_tall", "wood_shelf"):
                warm_stats = _measure_region_lighting_stats(resp_w.image, masks[mid], bboxes[mid])
                cool_stats = _measure_region_lighting_stats(resp_c.image, masks[mid], bboxes[mid])
                self.assertGreater(
                    warm_stats["left_minus_right_luma"],
                    2.0,
                    f"Expected left side brighter under left light for {mid}: {warm_stats}",
                )
                self.assertLess(
                    cool_stats["left_minus_right_luma"],
                    -2.0,
                    f"Expected right side brighter under right light for {mid}: {cool_stats}",
                )
                self.assertGreater(
                    warm_stats["mean_r_minus_b"],
                    cool_stats["mean_r_minus_b"] + 4.0,
                    f"Expected warmer R-B under warm light vs cool light for {mid}: {warm_stats} vs {cool_stats}",
                )

            # Straight alpha & transparent background strictly preserved (0 mismatches)
            self.assertEqual(resp_w.image.pixels[3::4], canvas.pixels[3::4])
            self.assertEqual(resp_c.image.pixels[3::4], canvas.pixels[3::4])
            self.assertEqual(resp_w.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(resp_c.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertNotIn(APOTHECARY_LEFT_WARM_PROMPT, "\n".join(logs))

    def test_single_bottle_frosted_glass_override_isolated_from_clear_sibling(self) -> None:
        scene = _build_apothecary_three_object_scene()
        masks: dict[str, bytes] = scene["masks"]
        bboxes: dict[str, tuple[int, int, int, int]] = scene["bboxes"]

        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", regional_feather_radius_px=1)
        )
        with _live_gpu_server(engine) as (base_url, _runtime, _logs):
            # Baseline: both bottles clear glass
            st0, b0 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-clear-both",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                ),
            )
            self.assertEqual(st0, 200)
            resp_clear = parse_generate_response(b0)

            # Override ONLY bottle_tall to `すりガラス` (frosted glass)
            st1, b1 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-frosted-b2",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                ),
            )
            self.assertEqual(st1, 200)
            resp_frost = parse_generate_response(b1)
            aset_clear = resp_clear.applied_settings
            aset_frost = resp_frost.applied_settings

            # Shared scene lighting remains strictly identical
            self.assertEqual(
                aset_frost["scene_cohesion"]["lighting"]["light_direction"],
                aset_clear["scene_cohesion"]["lighting"]["light_direction"],
            )
            self.assertEqual(
                aset_frost["scene_cohesion"]["lighting"]["light_temperature"],
                aset_clear["scene_cohesion"]["lighting"]["light_temperature"],
            )
            self.assertEqual(
                aset_frost["scene_cohesion"]["lighting"]["light_vector_2d"],
                aset_clear["scene_cohesion"]["lighting"]["light_vector_2d"],
            )

            # Bottle #1 (round clear glass) & wood shelf: 100% IDENTICAL prompts, negatives & 0px diff!
            self.assertEqual(
                aset_frost["material_prompts_applied"]["bottle_round"],
                aset_clear["material_prompts_applied"]["bottle_round"],
            )
            self.assertEqual(
                aset_frost["material_negative_prompts_applied"]["bottle_round"],
                aset_clear["material_negative_prompts_applied"]["bottle_round"],
            )
            self.assertNotIn(
                "frosted",
                aset_frost["material_prompts_applied"]["bottle_round"].lower(),
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_frost.image, resp_clear.image, masks["bottle_round"]),
                0,
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_frost.image, resp_clear.image, masks["wood_shelf"]),
                0,
            )

            # Bottle #2 (frosted tall glass): frosted positive cues + anti-clear negative guard + pixel change
            b2_pos = aset_frost["material_prompts_applied"]["bottle_tall"].lower()
            b2_neg = aset_frost["material_negative_prompts_applied"]["bottle_tall"].lower()
            self.assertIn("frosted", b2_pos)
            self.assertIn("diffused", b2_pos)
            self.assertIn("left", b2_pos)
            self.assertIn("warm", b2_pos)
            self.assertNotIn("clear transparent glass", b2_pos)
            self.assertIn("clear transparent glass", b2_neg)
            self.assertIn("sharp glossy reflection", b2_neg)
            self.assertNotIn(
                "clear transparent glass",
                aset_frost["material_negative_prompts_applied"]["bottle_round"].lower(),
            )
            self.assertLessEqual(
                estimate_clip_token_count(aset_frost["material_prompts_applied"]["bottle_tall"]),
                CLIP_MAX_TOKENS,
            )
            self.assertLessEqual(
                estimate_clip_token_count(
                    aset_frost["material_negative_prompts_applied"]["bottle_tall"]
                ),
                CLIP_MAX_TOKENS,
            )

            # Measurable frosted differentiation on bottle_tall WHILE keeping left > right light direction!
            self.assertGreater(
                _diff_pixels_in_mask(resp_frost.image, resp_clear.image, masks["bottle_tall"]),
                0,
            )
            clear_b2_stats = _measure_region_lighting_stats(
                resp_clear.image, masks["bottle_tall"], bboxes["bottle_tall"]
            )
            frost_b2_stats = _measure_region_lighting_stats(
                resp_frost.image, masks["bottle_tall"], bboxes["bottle_tall"]
            )
            self.assertGreater(frost_b2_stats["left_minus_right_luma"], 1.5)
            # Frosted glass scatters specular glare -> softer contrast than crisp clear glass!
            self.assertLess(
                frost_b2_stats["luma_p95_minus_p05"],
                clear_b2_stats["luma_p95_minus_p05"],
            )

    def test_lasso_finish_zero_outside_change_and_shared_cohesion_preserved(self) -> None:
        scene = _build_apothecary_three_object_scene()
        canvas: RgbaImage = scene["image"]
        masks: dict[str, bytes] = scene["masks"]
        bboxes: dict[str, tuple[int, int, int, int]] = scene["bboxes"]
        lasso_tall: bytes = scene["lasso_tall"]

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, _logs):
            st, body = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-lasso-finish",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    mode="finish",
                    region_mask_weights=lasso_tall,
                ),
            )
            self.assertEqual(st, 200, f"Unexpected error: {body}")
            resp = parse_generate_response(body)
            aset = resp.applied_settings

            self.assertTrue(aset["region_mask_applied"])
            self.assertEqual(aset["active_material_ids"], ["bottle_tall"])
            self.assertTrue(aset["scene_cohesion_applied"])
            # Shared glass cohesion across full scene still known during single-bottle lasso finish
            self.assertIn("glass", aset["scene_cohesion"]["shared_categories"])
            self.assertTrue(
                aset["scene_cohesion"]["objects"]["bottle_tall"]["shared_category_applied"]
            )
            self.assertEqual(
                aset["scene_cohesion"]["objects"]["bottle_tall"]["shared_category_peers"],
                ["bottle_round"],
            )

            # Strictly 0 px changed outside lasso mask (bottle_round, wood_shelf, transparent bg!)
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp.image, lasso_tall), 0)
            self.assertEqual(_diff_pixels_in_mask(canvas, resp.image, masks["bottle_round"]), 0)
            self.assertEqual(_diff_pixels_in_mask(canvas, resp.image, masks["wood_shelf"]), 0)
            self.assertEqual(resp.image.pixels[3::4], canvas.pixels[3::4])

            # Inside lasso (`bottle_tall`): stylized AND respects left-lit direction
            self.assertGreater(_diff_pixels_in_mask(canvas, resp.image, masks["bottle_tall"]), 0)
            stats = _measure_region_lighting_stats(
                resp.image, masks["bottle_tall"], bboxes["bottle_tall"]
            )
            self.assertGreater(stats["left_minus_right_luma"], 1.5)

    def test_global_style_reference_attach_replace_clear_zero_residual_leak(self) -> None:
        scene = _build_apothecary_three_object_scene()
        ref_a_b64 = _make_framed_style_ref_b64(64, (220, 150, 80), (15, 195, 45), stripe_amp=42)
        ref_b_b64 = _make_framed_style_ref_b64(64, (75, 130, 230), (235, 25, 210), stripe_amp=14)

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # 1) Pre-reference text-only baseline
            st0, b0 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-ref-before",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    reference_image=None,
                ),
            )
            self.assertEqual(st0, 200)
            resp_before = parse_generate_response(b0)
            self.assertFalse(resp_before.applied_settings["reference_image_applied"])
            self.assertFalse(
                resp_before.applied_settings["scene_cohesion"]["lighting"]["has_global_reference"]
            )

            # 2) Attach Global Style Reference A
            st1, b1 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-ref-a",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    reference_image={
                        "image_png_base64": ref_a_b64,
                        "mode": "style",
                        "weight": 0.6,
                    },
                ),
            )
            self.assertEqual(st1, 200)
            resp_a = parse_generate_response(b1)
            sc_a = resp_a.applied_settings["scene_cohesion"]
            self.assertTrue(resp_a.applied_settings["reference_image_applied"])
            self.assertTrue(sc_a["lighting"]["has_global_reference"])
            self.assertIsNotNone(sc_a["lighting"]["global_reference_cue"])
            self.assertIn(
                "reference image background",
                resp_a.applied_settings["negative_prompt_effective"].lower(),
            )
            self.assertNotEqual(resp_a.image.pixels, resp_before.image.pixels)

            # 3) Replace with Global Style Reference B
            st2, b2 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-ref-b",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    reference_image={
                        "image_png_base64": ref_b_b64,
                        "mode": "style",
                        "weight": 0.7,
                    },
                ),
            )
            self.assertEqual(st2, 200)
            resp_b = parse_generate_response(b2)
            sc_b = resp_b.applied_settings["scene_cohesion"]
            self.assertTrue(sc_b["lighting"]["has_global_reference"])
            self.assertNotEqual(
                sc_b["lighting"]["global_reference_cue"]["digest"],
                sc_a["lighting"]["global_reference_cue"]["digest"],
            )
            self.assertNotEqual(resp_b.image.pixels, resp_a.image.pixels)

            # Zero Base64 payloads leaked into applied_settings or server logs
            blob_a = json.dumps(resp_a.applied_settings)
            blob_b = json.dumps(resp_b.applied_settings)
            self.assertNotIn(ref_a_b64[:24], blob_a)
            self.assertNotIn(ref_b_b64[:24], blob_b)
            self.assertNotIn(ref_a_b64[:24], "\n".join(logs))
            self.assertNotIn(ref_b_b64[:24], "\n".join(logs))

            # 4) Clear reference -> MUST match pre-reference text-only run BYTE-FOR-BYTE (0 leak!)
            st3, b3 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-ref-cleared",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    reference_image=None,
                ),
            )
            self.assertEqual(st3, 200)
            resp_after = parse_generate_response(b3)
            self.assertFalse(resp_after.applied_settings["reference_image_applied"])
            self.assertFalse(
                resp_after.applied_settings["scene_cohesion"]["lighting"]["has_global_reference"]
            )
            self.assertIsNone(
                resp_after.applied_settings["scene_cohesion"]["lighting"]["global_reference_cue"]
            )
            self.assertEqual(
                resp_after.applied_settings["material_prompts_applied"],
                resp_before.applied_settings["material_prompts_applied"],
            )
            self.assertEqual(
                resp_after.applied_settings["material_negative_prompts_applied"],
                resp_before.applied_settings["material_negative_prompts_applied"],
            )
            self.assertEqual(resp_after.image.pixels, resp_before.image.pixels)

    def test_numpy_and_stdlib_stub_directional_shading_parity(self) -> None:
        scene = _build_apothecary_three_object_scene(size=64)
        payload = _make_apothecary_payload(
            scene,
            request_id="sc156-parity",
            global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
            bottle_tall_prompt="すりガラス",
        )
        engine_np = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine_np) as (url_np, _, _):
            st1, b1 = _http_request(url_np, "POST", "/generate", body=payload)
            self.assertEqual(st1, 200)
            img_np = parse_generate_response(b1).image

        saved_np = stub_engine_mod._NP
        try:
            stub_engine_mod._NP = None
            engine_py = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
            with _live_gpu_server(engine_py) as (url_py, _, _):
                st2, b2 = _http_request(url_py, "POST", "/generate", body=payload)
                self.assertEqual(st2, 200)
                img_py = parse_generate_response(b2).image
        finally:
            stub_engine_mod._NP = saved_np

        max_channel_diff = max(abs(a - b) for a, b in zip(img_np.pixels, img_py.pixels))
        self.assertLessEqual(max_channel_diff, 1)

    def test_three_separate_layers_and_clip_77_token_stress_cap(self) -> None:
        scene = _build_apothecary_three_object_scene(size=64)
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, _logs):
            # 1) Three separate layer calls under identical global_prompt share exact lighting vector & cue
            layer_specs = (
                ("layer_bottle_1", "bottle_round", "丸いガラスの薬瓶", "", "#3FA9A6"),
                ("layer_bottle_2", "bottle_tall", "細長いガラスの薬瓶", "すりガラス", "#7E6BC4"),
                ("layer_shelf_3", "wood_shelf", "木の棚", "", "#9C6B3F"),
            )
            lighting_snapshots: list[dict[str, Any]] = []
            for lid, mid, mname, mprompt, mcolor in layer_specs:
                payload = {
                    "request_id": f"sc156-{lid}",
                    "layer_id": lid,
                    "edit_revision": 1,
                    "mode": "finish",
                    "image_png_base64": scene["image"].to_base64(),
                    "global_prompt": APOTHECARY_LEFT_WARM_PROMPT,
                    "negative_prompt": "",
                    "materials": [
                        {
                            "id": mid,
                            "name": mname,
                            "prompt": mprompt,
                            "color": mcolor,
                            "opacity": 1.0,
                            "mask_png_base64": mask_weights_to_rgba_image(
                                64, 64, scene["masks"][mid]
                            ).to_base64(),
                        }
                    ],
                    "settings": {"steps": 6, "strength": 0.6, "guidance_scale": 7.0, "seed": 42},
                }
                st, body = _http_request(base_url, "POST", "/generate", body=payload)
                self.assertEqual(st, 200, f"Layer {lid} failed: {body}")
                resp = parse_generate_response(body)
                sc = resp.applied_settings["scene_cohesion"]
                self.assertTrue(resp.applied_settings["scene_cohesion_applied"])
                self.assertEqual(sc["objects"][mid]["layer_id"], lid)
                lighting_snapshots.append(
                    {
                        "direction": sc["lighting"]["light_direction"],
                        "temperature": sc["lighting"]["light_temperature"],
                        "vector": sc["lighting"]["light_vector_2d"],
                        "cue": sc["lighting"]["lighting_cue_prompt"],
                    }
                )
            self.assertEqual(lighting_snapshots[0], lighting_snapshots[1])
            self.assertEqual(lighting_snapshots[1], lighting_snapshots[2])
            self.assertEqual(lighting_snapshots[0]["direction"], "left")
            self.assertEqual(lighting_snapshots[0]["temperature"], "warm")

            # 2) Oversized prompt & negative prompt stay strictly <= 77 CLIP tokens over HTTP
            huge_desc = ", ".join(f"ornate_apothecary_flourish_{i}" for i in range(45))
            huge_neg = ", ".join(f"unwanted_artifact_{i}" for i in range(45))
            st_cap, b_cap = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-clip-cap",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    negative_prompt=huge_neg,
                    bottle_tall_prompt=f"すりガラス, {huge_desc}",
                ),
            )
            self.assertEqual(st_cap, 200, f"CLIP cap test failed: {b_cap}")
            aset_cap = parse_generate_response(b_cap).applied_settings
            self.assertTrue(aset_cap["scene_cohesion"]["all_within_clip_budget"])
            self.assertLessEqual(
                estimate_clip_token_count(aset_cap["global_prompt_applied"]), CLIP_MAX_TOKENS
            )
            for mid in ("bottle_round", "bottle_tall", "wood_shelf"):
                self.assertLessEqual(
                    estimate_clip_token_count(aset_cap["material_prompts_applied"][mid]),
                    CLIP_MAX_TOKENS,
                )
                self.assertLessEqual(
                    estimate_clip_token_count(aset_cap["material_negative_prompts_applied"][mid]),
                    CLIP_MAX_TOKENS,
                )

    def test_opaque_wood_zero_translucent_holes_under_warm_amber_auto_interior_alpha(
        self,
    ) -> None:
        """Issue #77 + #156 interop (#335/#336): `'warm amber light'` must NOT misclassify opaque wood as tinted_glass."""
        scene = _build_apothecary_three_object_scene(size=64)
        canvas: RgbaImage = scene["image"]
        shelf_mask: bytes = scene["masks"]["wood_shelf"]

        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        with _live_gpu_server(engine) as (base_url, _runtime, _logs):
            st, body = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="sc156-stub-wood-auto-alpha",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    interior_alpha_mode="auto",
                ),
            )
            self.assertEqual(st, 200, f"Unexpected error: {body}")
            resp = parse_generate_response(body)
            aset = resp.applied_settings

            # Confirm the hazard condition is actually present: compiled prompt contains "warm amber"
            self.assertIn("warm amber", aset["material_prompts_applied"]["wood_shelf"].lower())
            # Raw MaterialSpec prompt routing keeps wood strictly opaque ("preserve"), while glass bottles get tinted_glass
            self.assertEqual(aset["material_interior_alpha_modes"]["wood_shelf"], "preserve")
            self.assertEqual(aset["material_interior_alpha_modes"]["bottle_round"], "tinted_glass")
            self.assertEqual(aset["material_interior_alpha_modes"]["bottle_tall"], "tinted_glass")

            # Strictly 0 translucent holes / 0 alpha drop anywhere inside opaque wood_shelf!
            wood_translucent_pixels = 0
            out_px = resp.image.pixels
            in_px = canvas.pixels
            for idx, mw in enumerate(shelf_mask):
                if mw == 0:
                    continue
                off = idx * 4
                if in_px[off + 3] == 255 and out_px[off + 3] != 255:
                    wood_translucent_pixels += 1
            self.assertEqual(wood_translucent_pixels, 0)


# ---------------------------------------------------------------------------
# 2. Live-HTTP mocked-CUDA DiffusersInferenceEngine integration tests
# ---------------------------------------------------------------------------


class TestLiveHttpSceneCohesionDiffusersMock(unittest.TestCase):
    """Live-HTTP + mocked-CUDA integration tests of Issue #156 in `DiffusersInferenceEngine`."""

    def _make_engine(
        self,
        *,
        silhouette_mode: str = "preserve",
        regional_strategy: str = "latent_multidiffusion",
        supports_latent_md: bool = True,
    ) -> tuple[DiffusersInferenceEngine, dict[str, Any]]:
        torch_mod, diffusers_mod, pil_mod, state = _build_recording_diffusers_stack(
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
        return engine, state

    def test_diffusers_latent_multidiffusion_apothecary_lighting_flip_and_frosted_isolation(
        self,
    ) -> None:
        scene = _build_apothecary_three_object_scene(size=64)

        for sil_mode in ("preserve", "refine"):
            with self.subTest(silhouette_mode=sil_mode):
                engine, state = self._make_engine(
                    silhouette_mode=sil_mode,
                    regional_strategy="latent_multidiffusion",
                    supports_latent_md=True,
                )
                with _live_gpu_server(engine) as (base_url, _runtime, _logs):
                    # 1) Left-warm dusk apothecary (NO reference image)
                    state["encode_prompt_calls"].clear()
                    st_w, body_w = _http_request(
                        base_url,
                        "POST",
                        "/generate",
                        body=_make_apothecary_payload(
                            scene,
                            request_id=f"diff-warm-{sil_mode}",
                            global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                            reference_image=None,
                        ),
                    )
                    self.assertEqual(st_w, 200, f"Unexpected error: {body_w}")
                    resp_w = parse_generate_response(body_w)
                    aset_w = resp_w.applied_settings

                    self.assertEqual(
                        aset_w["regional_conditioning_strategy"], "latent_multidiffusion"
                    )
                    self.assertTrue(aset_w["scene_cohesion_applied"])
                    self.assertFalse(aset_w["reference_image_applied"])
                    # 3 semantic regions + optional anti-aliased rim fallback region
                    self.assertGreaterEqual(len(state["encode_prompt_calls"]), 3)

                    c_b1_w, c_b2_w, c_sh_w = state["encode_prompt_calls"][:3]
                    for call, mid in (
                        (c_b1_w, "bottle_round"),
                        (c_b2_w, "bottle_tall"),
                        (c_sh_w, "wood_shelf"),
                    ):
                        self.assertFalse(contains_japanese(call["prompt"]))
                        self.assertEqual(
                            call["prompt"], aset_w["material_prompts_applied"][mid]
                        )
                        self.assertLessEqual(
                            estimate_clip_token_count(call["prompt"]), CLIP_MAX_TOKENS
                        )
                        self.assertIn("left", call["prompt"].lower())
                        self.assertIn("warm", call["prompt"].lower())
                        if call["negative_prompt"]:
                            self.assertLessEqual(
                                estimate_clip_token_count(call["negative_prompt"]),
                                CLIP_MAX_TOKENS,
                            )
                    # Any fallback region also carries shared scene lighting within CLIP 77 tokens
                    for fb_call in state["encode_prompt_calls"][3:]:
                        self.assertIn("left", fb_call["prompt"].lower())
                        self.assertIn("warm", fb_call["prompt"].lower())
                        self.assertLessEqual(
                            estimate_clip_token_count(fb_call["prompt"]), CLIP_MAX_TOKENS
                        )

                    self.assertIn("consistent glass thickness", c_b1_w["prompt"].lower())
                    self.assertIn("consistent glass thickness", c_b2_w["prompt"].lower())
                    self.assertIn("specular highlight", c_b1_w["prompt"].lower())
                    self.assertIn("soft diffuse", c_sh_w["prompt"].lower())
                    self.assertIn("natural wood grain", c_sh_w["prompt"].lower())
                    self.assertIn(
                        "glassy mirror reflection", (c_sh_w["negative_prompt"] or "").lower()
                    )

                    # 2) Right-cool lighting reversal (NO reference image)
                    state["encode_prompt_calls"].clear()
                    st_c, body_c = _http_request(
                        base_url,
                        "POST",
                        "/generate",
                        body=_make_apothecary_payload(
                            scene,
                            request_id=f"diff-cool-{sil_mode}",
                            global_prompt=APOTHECARY_RIGHT_COOL_PROMPT,
                            reference_image=None,
                        ),
                    )
                    self.assertEqual(st_c, 200)
                    self.assertGreaterEqual(len(state["encode_prompt_calls"]), 3)
                    for call, expected_hue in zip(
                        state["encode_prompt_calls"][:3],
                        ("teal cyan", "violet purple", "warm brown"),
                    ):
                        low = call["prompt"].lower()
                        self.assertIn("right", low)
                        self.assertIn("cool", low)
                        self.assertIn(expected_hue, low)
                        self.assertLessEqual(
                            estimate_clip_token_count(call["prompt"]), CLIP_MAX_TOKENS
                        )

                    # 3) Single-bottle `すりガラス` override on bottle_tall ONLY
                    state["encode_prompt_calls"].clear()
                    st_f, body_f = _http_request(
                        base_url,
                        "POST",
                        "/generate",
                        body=_make_apothecary_payload(
                            scene,
                            request_id=f"diff-frosted-{sil_mode}",
                            global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                            bottle_tall_prompt="すりガラス",
                            reference_image=None,
                        ),
                    )
                    self.assertEqual(st_f, 200)
                    self.assertGreaterEqual(len(state["encode_prompt_calls"]), 3)
                    c_b1_f, c_b2_f, c_sh_f = state["encode_prompt_calls"][:3]

                    # Bottle #1 & wood shelf prompts/negatives are 100% IDENTICAL to baseline!
                    self.assertEqual(c_b1_f["prompt"], c_b1_w["prompt"])
                    self.assertEqual(c_b1_f["negative_prompt"], c_b1_w["negative_prompt"])
                    self.assertEqual(c_sh_f["prompt"], c_sh_w["prompt"])
                    self.assertEqual(c_sh_f["negative_prompt"], c_sh_w["negative_prompt"])

                    # Bottle #2 gets frosted translucent diffused cues + isolated anti-clear negative guard
                    self.assertIn("frosted", c_b2_f["prompt"].lower())
                    self.assertIn("diffused", c_b2_f["prompt"].lower())
                    self.assertNotIn("clear transparent glass", c_b2_f["prompt"].lower())
                    self.assertIn(
                        "clear transparent glass", (c_b2_f["negative_prompt"] or "").lower()
                    )
                    self.assertNotIn(
                        "clear transparent glass", (c_b1_f["negative_prompt"] or "").lower()
                    )
                    self.assertLessEqual(
                        estimate_clip_token_count(c_b2_f["prompt"]), CLIP_MAX_TOKENS
                    )
                    self.assertLessEqual(
                        estimate_clip_token_count(c_b2_f["negative_prompt"] or ""),
                        CLIP_MAX_TOKENS,
                    )

                    # 4) Preview with CFG disabled (guidance_scale=1.0) suppresses negative prompts cleanly
                    state["encode_prompt_calls"].clear()
                    st_nc, body_nc = _http_request(
                        base_url,
                        "POST",
                        "/generate",
                        body=_make_apothecary_payload(
                            scene,
                            request_id=f"diff-nocfg-{sil_mode}",
                            global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                            bottle_tall_prompt="すりガラス",
                            mode="preview",
                            steps=4,
                            strength=0.55,
                            guidance_scale=1.0,
                        ),
                    )
                    self.assertEqual(st_nc, 200)
                    self.assertFalse(body_nc["applied_settings"]["negative_prompt_applied"])
                    self.assertEqual(
                        body_nc["applied_settings"]["material_negative_prompts_applied"], {}
                    )
                    self.assertTrue(any("negative_prompt" in w for w in body_nc["warnings"]))
                    for call in state["encode_prompt_calls"]:
                        self.assertIsNone(call["negative_prompt"])

    def test_diffusers_lasso_and_global_style_reference_replace_clear_zero_leak(self) -> None:
        scene = _build_apothecary_three_object_scene(size=64)
        canvas: RgbaImage = scene["image"]
        lasso_tall: bytes = scene["lasso_tall"]
        ref_a_b64 = _make_framed_style_ref_b64(64, (220, 150, 80), (15, 195, 45), stripe_amp=42)
        ref_b_b64 = _make_framed_style_ref_b64(64, (75, 130, 230), (235, 25, 210), stripe_amp=14)

        engine, state = self._make_engine(
            silhouette_mode="preserve",
            regional_strategy="pixel",
            supports_latent_md=False,
        )
        with _live_gpu_server(engine) as (base_url, _runtime, logs):
            # 1) Lasso finish on bottle_tall ONLY (text-only baseline)
            state["pipe_calls"].clear()
            st0, b0 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-lasso-before",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=lasso_tall,
                    reference_image=None,
                ),
            )
            self.assertEqual(st0, 200, f"Unexpected error: {b0}")
            resp_before = parse_generate_response(b0)
            self.assertEqual(len(state["pipe_calls"]), 1)
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp_before.image, lasso_tall), 0)
            self.assertEqual(resp_before.image.pixels[3::4], canvas.pixels[3::4])
            self.assertFalse(resp_before.applied_settings["reference_image_applied"])
            self.assertIsNone(state["pipe_calls"][0]["ip_adapter_ref_digest"])
            self.assertEqual(state["load_ip_adapter_calls"], 0)

            # 2) Attach Global Style Reference A
            state["pipe_calls"].clear()
            st1, b1 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-lasso-ref-a",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=lasso_tall,
                    reference_image={
                        "image_png_base64": ref_a_b64,
                        "mode": "style",
                        "weight": 0.6,
                    },
                ),
            )
            self.assertEqual(st1, 200)
            resp_a = parse_generate_response(b1)
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp_a.image, lasso_tall), 0)
            self.assertTrue(resp_a.applied_settings["reference_image_applied"])
            self.assertEqual(resp_a.applied_settings["reference_image_method"], "instantstyle")
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["load_ip_adapter_calls"], 1)
            self.assertEqual(state["unload_ip_adapter_calls"], 1)
            self.assertIsNotNone(state["pipe_calls"][0]["ip_adapter_ref_digest"])
            self.assertIn(
                "reference image background",
                (state["pipe_calls"][0]["negative_prompt"] or "").lower(),
            )
            ref_a_digest = state["pipe_calls"][0]["ip_adapter_ref_digest"]
            self.assertNotEqual(resp_a.image.pixels, resp_before.image.pixels)

            # 3) Replace with Global Style Reference B
            state["pipe_calls"].clear()
            st2, b2 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-lasso-ref-b",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=lasso_tall,
                    reference_image={
                        "image_png_base64": ref_b_b64,
                        "mode": "style",
                        "weight": 0.65,
                    },
                ),
            )
            self.assertEqual(st2, 200)
            resp_b = parse_generate_response(b2)
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp_b.image, lasso_tall), 0)
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["load_ip_adapter_calls"], 2)
            self.assertEqual(state["unload_ip_adapter_calls"], 2)
            self.assertNotEqual(state["pipe_calls"][0]["ip_adapter_ref_digest"], ref_a_digest)
            self.assertNotEqual(resp_b.image.pixels, resp_a.image.pixels)

            # Zero Base64 leakage
            self.assertNotIn(ref_a_b64[:24], json.dumps(resp_a.applied_settings))
            self.assertNotIn(ref_b_b64[:24], json.dumps(resp_b.applied_settings))
            self.assertNotIn(ref_a_b64[:24], "\n".join(logs))
            self.assertNotIn(ref_b_b64[:24], "\n".join(logs))

            # 4) Clear reference -> MUST match pre-reference text-only run BYTE-FOR-BYTE!
            state["pipe_calls"].clear()
            st3, b3 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-lasso-cleared",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=lasso_tall,
                    reference_image=None,
                ),
            )
            self.assertEqual(st3, 200)
            resp_after = parse_generate_response(b3)
            self.assertFalse(resp_after.applied_settings["reference_image_applied"])
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertIsNone(state["pipe_calls"][0]["ip_adapter_ref_digest"])
            self.assertNotIn(
                "reference image background",
                (state["pipe_calls"][0]["negative_prompt"] or "").lower(),
            )
            self.assertEqual(resp_after.image.pixels, resp_before.image.pixels)

            # 5) Whole-canvas 3-material Apothecary with Global Style Ref attach -> clear (0 leak!)
            state["pipe_calls"].clear()
            st_w0, bw0 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-whole-before",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=None,
                    reference_image=None,
                ),
            )
            self.assertEqual(st_w0, 200)
            whole_before = parse_generate_response(bw0)
            self.assertEqual(len(state["pipe_calls"]), 3)

            state["pipe_calls"].clear()
            st_w1, bw1 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-whole-ref-a",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=None,
                    reference_image={
                        "image_png_base64": ref_a_b64,
                        "mode": "style",
                        "weight": 0.6,
                    },
                ),
            )
            self.assertEqual(st_w1, 200)
            whole_ref = parse_generate_response(bw1)
            self.assertEqual(len(state["pipe_calls"]), 3)
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertNotEqual(whole_ref.image.pixels, whole_before.image.pixels)
            for call in state["pipe_calls"]:
                self.assertEqual(call["ip_adapter_ref_digest"], ref_a_digest)
                self.assertIn("reference image background", (call["negative_prompt"] or "").lower())

            state["pipe_calls"].clear()
            st_w2, bw2 = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-whole-cleared",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=None,
                    reference_image=None,
                ),
            )
            self.assertEqual(st_w2, 200)
            whole_after = parse_generate_response(bw2)
            self.assertFalse(whole_after.applied_settings["reference_image_applied"])
            self.assertFalse(state["ip_adapter_loaded"])
            for call in state["pipe_calls"]:
                self.assertIsNone(call["ip_adapter_ref_digest"])
            self.assertEqual(whole_after.image.pixels, whole_before.image.pixels)

    def test_diffusers_layout_guided_cohesion_and_jp_73_blank_global_non_regression(self) -> None:
        scene = _build_apothecary_three_object_scene(size=64)
        canvas: RgbaImage = scene["image"]
        lasso_tall: bytes = scene["lasso_tall"]

        engine, state = self._make_engine(
            silhouette_mode="preserve",
            regional_strategy="pixel",
            supports_latent_md=False,
        )
        with _live_gpu_server(engine) as (base_url, _runtime, _logs):
            # 1) layout_guided mode with Apothecary scene lighting + lasso
            state["pipe_calls"].clear()
            st_lg, b_lg = _http_request(
                base_url,
                "POST",
                "/generate",
                body=_make_apothecary_payload(
                    scene,
                    request_id="diff-lg-cohesion",
                    global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                    bottle_tall_prompt="すりガラス",
                    region_mask_weights=lasso_tall,
                    synthesis_mode="layout_guided",
                ),
            )
            self.assertEqual(st_lg, 200, f"Unexpected error: {b_lg}")
            resp_lg = parse_generate_response(b_lg)
            self.assertTrue(resp_lg.applied_settings["layout_guided_applied"])
            self.assertTrue(resp_lg.applied_settings["scene_cohesion_applied"])
            self.assertEqual(_diff_pixels_outside_mask(canvas, resp_lg.image, lasso_tall), 0)
            self.assertEqual(len(state["pipe_calls"]), 1)
            lg_prompt = state["pipe_calls"][0]["prompt"]
            self.assertIn("frosted", lg_prompt.lower())
            self.assertIn("left", lg_prompt.lower())
            self.assertIn("warm", lg_prompt.lower())
            self.assertLessEqual(estimate_clip_token_count(lg_prompt), CLIP_MAX_TOKENS)

            # 2) #73 blank global_prompt JP materials keep scene_cohesion_applied=False & exact #73 prompts
            state["pipe_calls"].clear()
            jp73_payload = {
                "request_id": "diff-jp73-nonreg",
                "layer_id": "layer_jp73",
                "edit_revision": 2,
                "mode": "finish",
                "image_png_base64": canvas.to_base64(),
                "global_prompt": "",
                "negative_prompt": "",
                "materials": [
                    {
                        "id": "mat_lace",
                        "name": "レース",
                        "prompt": "花柄のレース",
                        "color": "#FFD4D4",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(
                            64, 64, scene["masks"]["bottle_round"]
                        ).to_base64(),
                    },
                    {
                        "id": "mat_cloth",
                        "name": "ピンク布",
                        "prompt": "無地のピンクの布、装飾なし",
                        "color": "#F5C2C2",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(
                            64, 64, scene["masks"]["bottle_tall"]
                        ).to_base64(),
                    },
                ],
                "settings": {"steps": 6, "strength": 0.55, "guidance_scale": 7.0, "seed": 42},
            }
            st_73, b_73 = _http_request(base_url, "POST", "/generate", body=jp73_payload)
            self.assertEqual(st_73, 200, f"Unexpected error: {b_73}")
            aset_73 = b_73["applied_settings"]
            self.assertFalse(aset_73["scene_cohesion_applied"])
            self.assertIn("floral", aset_73["material_prompts_applied"]["mat_lace"].lower())
            self.assertIn("lace", aset_73["material_prompts_applied"]["mat_lace"].lower())
            self.assertNotIn("mat_lace", aset_73["material_negative_prompts_applied"])
            self.assertIn(
                "ornate decoration",
                aset_73["material_negative_prompts_applied"]["mat_cloth"].lower(),
            )

    def test_diffusers_opaque_wood_zero_translucent_holes_under_warm_amber_auto_interior_alpha(
        self,
    ) -> None:
        """Issue #77 + #156 interop (#335/#336) on mocked-CUDA DiffusersInferenceEngine (`preserve` & `refine`)."""
        scene = _build_apothecary_three_object_scene(size=64)
        canvas: RgbaImage = scene["image"]
        shelf_mask: bytes = scene["masks"]["wood_shelf"]

        for sil_mode in ("preserve", "refine"):
            with self.subTest(silhouette_mode=sil_mode):
                engine, _state = self._make_engine(
                    silhouette_mode=sil_mode,
                    regional_strategy="latent_multidiffusion",
                    supports_latent_md=True,
                )
                with _live_gpu_server(engine) as (base_url, _runtime, _logs):
                    st, body = _http_request(
                        base_url,
                        "POST",
                        "/generate",
                        body=_make_apothecary_payload(
                            scene,
                            request_id=f"sc156-diff-wood-auto-alpha-{sil_mode}",
                            global_prompt=APOTHECARY_LEFT_WARM_PROMPT,
                            interior_alpha_mode="auto",
                        ),
                    )
                    self.assertEqual(st, 200, f"Unexpected error: {body}")
                    resp = parse_generate_response(body)
                    aset = resp.applied_settings

                    self.assertIn(
                        "warm amber", aset["material_prompts_applied"]["wood_shelf"].lower()
                    )
                    self.assertEqual(
                        aset["material_interior_alpha_modes"]["wood_shelf"], "preserve"
                    )
                    self.assertEqual(
                        aset["material_interior_alpha_modes"]["bottle_round"], "tinted_glass"
                    )
                    self.assertEqual(
                        aset["material_interior_alpha_modes"]["bottle_tall"], "tinted_glass"
                    )

                    # Interior of opaque wood shelf (excluding 2px outer silhouette rim in refine mode)
                    # must have strictly 0 translucent holes / 0 alpha reduction!
                    w = canvas.width
                    sx0, sy0, sx1, sy1 = scene["bboxes"]["wood_shelf"]
                    margin = 2 if sil_mode == "refine" else 0
                    wood_translucent_pixels = 0
                    out_px = resp.image.pixels
                    in_px = canvas.pixels
                    for y in range(sy0 + margin, sy1 - margin):
                        row = y * w
                        for x in range(sx0 + margin, sx1 - margin):
                            idx = row + x
                            if shelf_mask[idx] == 0:
                                continue
                            off = idx * 4
                            if in_px[off + 3] == 255 and out_px[off + 3] != 255:
                                wood_translucent_pixels += 1
                    self.assertEqual(wood_translucent_pixels, 0)


if __name__ == "__main__":
    unittest.main()
