"""End-to-end HTTP + engine integration tests for Issue #79 (per-material references)
and Issue #77 (optional interior material translucency).

Covers:
- `/capabilities` flags (`supports_per_material_reference`, `interior_alpha_modes`,
  `interior_alpha_mode`) and CLI `--interior-alpha-mode` parsing.
- Protocol parsing for optional per-material `reference` / `reference_image` and
  `settings.interior_alpha_mode` with strict backward compatibility when omitted/null.
- Live HTTP `AssetInkGpuServer` + `StubInferenceEngine` with 3 adjacent materials
  (`mat_wood`, `mat_metal`, `mat_lace`) + unassigned pixels:
  * Independent per-material references (`texture`, `style`, `pattern`).
  * Replacing or clearing 1 material affects ONLY that material (0px bleed onto
    sibling materials, unassigned pixels, transparent pixels, or outside `region_mask`).
  * Combined global + per-material priority and clean fallback to global/none.
  * Base64-free `applied_settings`, `warnings`, and `ApiError` responses.
  * Strict rejection of corrupted PNG, non-RGBA PNG, data URI prefix, invalid weights,
    invalid modes, and unknown fields (with 0 Base64 leakage).
  * Unsupported-server guard (`reference_image_mode="disabled"`): 0 global fallback +
    structured warnings + bit-for-bit parity with text-only output.
- Mocked CUDA `DiffusersInferenceEngine` verifying `try/finally` IP-Adapter isolation
  across multi-material passes, zero overhead when no references are sent, and strict
  cleanup on RuntimeError, CUDA OOM, and mid-flight HTTP cancellation.
- Live HTTP `StubInferenceEngine` + mocked `DiffusersInferenceEngine` (`silhouette_mode="refine"`
  and `"preserve"`) tests for `settings.interior_alpha_mode`: `"preserve"` (bit-for-bit
  input alpha) vs `"auto"` / `"lace_mesh"` / `"tinted_glass"`, verifying 0px outside-lasso
  changes, opaque wood/metal protection, non-double-attenuation with #70 exterior refinement,
  and multi-background fringe cleanliness.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import struct
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
import zlib
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime, build_arg_parser
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.interior_alpha import (
    VALID_INTERIOR_ALPHA_MODES,
    check_multi_background_fringe,
)
from server.inference.material_reference import (
    MaterialReferenceSpec,
    build_ip_adapter_scale,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import PNG_SIGNATURE, RgbaImage, mask_weights_to_rgba_image
from server.protocol import (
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


def _pack_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(data, zlib.crc32(chunk_type)) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_rgb_png_base64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Create a valid 8-bit RGB (color_type=2, NOT RGBA) PNG for strict RGBA rejection."""
    row = b"\x00" + bytes(rgb) * width
    idat = zlib.compress(row * height)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        PNG_SIGNATURE
        + _pack_chunk(b"IHDR", ihdr)
        + _pack_chunk(b"IDAT", idat)
        + _pack_chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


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


def _make_swatch_b64(
    rgba: tuple[int, int, int, int],
    *,
    width: int = 16,
    height: int = 16,
    accent: tuple[int, int, int, int] | None = None,
) -> str:
    buf = bytearray(bytes(rgba) * (width * height))
    if accent is not None:
        buf[0:4] = bytes(accent)
    return RgbaImage(width=width, height=height, pixels=bytes(buf)).to_base64()


def _diff_pixels_in_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    for px_idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        off = px_idx * 4
        if img_a.pixels[off : off + 4] != img_b.pixels[off : off + 4]:
            changed += 1
    return changed


def _diff_pixels_outside_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    for px_idx, mw in enumerate(mask_weights):
        if mw != 0:
            continue
        off = px_idx * 4
        if img_a.pixels[off : off + 4] != img_b.pixels[off : off + 4]:
            changed += 1
    return changed


def _build_three_material_canvas(
    width: int = 64,
    height: int = 64,
) -> tuple[RgbaImage, dict[str, bytes], bytes]:
    """Build 64x64 canvas with 3 adjacent materials + unassigned strip + transparent border.

    - `mat_wood`:   x in [4..22),  y in [8..56)  (with semi-transparent left edge at x=4)
    - `mat_metal`:  x in [22..40), y in [8..56)  (directly adjacent to wood & lace)
    - `mat_lace`:   x in [40..58), y in [8..56)
    - `unassigned`: x in [58..62), y in [8..56)  (opaque pixels outside all material masks)
    - border:       transparent (0, 0, 0, 0)
    """
    pixels = bytearray(width * height * 4)
    for y in range(8, 56):
        for x in range(4, 62):
            off = (y * width + x) * 4
            alpha = 160 if x == 4 else 255
            if x < 22:
                pixels[off : off + 4] = bytes((139, 90, 43, alpha))
            elif x < 40:
                pixels[off : off + 4] = bytes((176, 184, 193, alpha))
            elif x < 58:
                pixels[off : off + 4] = bytes((255, 212, 212, alpha))
            else:
                pixels[off : off + 4] = bytes((95, 125, 155, alpha))

    img = RgbaImage(width=width, height=height, pixels=bytes(pixels))
    masks = {
        "mat_wood": _make_rect_mask(width, height, 4, 8, 22, 56),
        "mat_metal": _make_rect_mask(width, height, 22, 8, 40, 56),
        "mat_lace": _make_rect_mask(width, height, 40, 8, 58, 56),
    }
    unassigned_mask = _make_rect_mask(width, height, 58, 8, 62, 56)
    return img, masks, unassigned_mask


def _build_three_material_payload(
    *,
    request_id: str,
    image: RgbaImage,
    masks: dict[str, bytes],
    wood_ref: dict[str, Any] | None = None,
    metal_ref: dict[str, Any] | None = None,
    lace_ref: dict[str, Any] | None = None,
    wood_ref_key: str = "reference_image",
    metal_ref_key: str = "reference",
    lace_ref_key: str = "reference_image",
    global_ref: dict[str, Any] | None = None,
    region_mask_weights: bytes | None = None,
    mode: str = "finish",
    interior_alpha_mode: str | None = None,
) -> dict[str, Any]:
    w, h = image.width, image.height
    mat_wood: dict[str, Any] = {
        "id": "mat_wood",
        "name": "Cedar Wood",
        "prompt": "warm carved cedar wood grain",
        "color": "#8B5A2B",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_wood"]).to_base64(),
    }
    if wood_ref is not None:
        mat_wood[wood_ref_key] = wood_ref

    mat_metal: dict[str, Any] = {
        "id": "mat_metal",
        "name": "Silver Metal",
        "prompt": "brushed silver steel ornament",
        "color": "#B0B8C1",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_metal"]).to_base64(),
    }
    if metal_ref is not None:
        mat_metal[metal_ref_key] = metal_ref

    mat_lace: dict[str, Any] = {
        "id": "mat_lace",
        "name": "Pink Lace",
        "prompt": "delicate pink floral lace trim",
        "color": "#FFD4D4",
        "opacity": 1.0,
        "mask_png_base64": mask_weights_to_rgba_image(w, h, masks["mat_lace"]).to_base64(),
    }
    if lace_ref is not None:
        mat_lace[lace_ref_key] = lace_ref

    settings: dict[str, Any] = {
        "steps": 6,
        "strength": 0.6,
        "guidance_scale": 7.0,
        "seed": 42,
    }
    if interior_alpha_mode is not None:
        settings["interior_alpha_mode"] = interior_alpha_mode

    payload: dict[str, Any] = {
        "request_id": request_id,
        "layer_id": "layer_01",
        "edit_revision": 1,
        "mode": mode,
        "image_png_base64": image.to_base64(),
        "global_prompt": "clean stylized game asset illustration",
        "negative_prompt": "blurry, watermark",
        "materials": [mat_wood, mat_metal, mat_lace],
        "settings": settings,
    }
    if global_ref is not None:
        payload["reference_image"] = global_ref
    if region_mask_weights is not None:
        payload["region_mask_png_base64"] = mask_weights_to_rgba_image(
            w, h, region_mask_weights
        ).to_base64()
    return payload


def _build_translucency_three_material_canvas(
    width: int = 96,
    height: int = 64,
    *,
    backdrop_rgb: tuple[int, int, int] = (255, 255, 255),
) -> tuple[
    RgbaImage,
    dict[str, bytes],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
    list[tuple[int, int]],
]:
    """Build 96x64 canvas with opaque wood + openwork lace + tinted blue glass.

    Layout:
    - `mat_wood`:  x in [4..28),  y in [8..56) — solid carved cedar brown (opaque)
    - `mat_lace`:  x in [32..64), y in [8..56) — pink threads with 4x4 white holes & 1px white highlight
    - `mat_glass`: x in [68..92), y in [8..56) — tinted blue glass with dark rim & specular glint
    """
    pixels = bytearray(width * height * 4)
    br, bg, bb = backdrop_rgb
    thread_rgb = (255, 196, 204)
    glass_tint = (40, 140, 235)
    glass_alpha = 0.50
    glass_comp = (
        int(round(glass_alpha * glass_tint[0] + (1.0 - glass_alpha) * br)),
        int(round(glass_alpha * glass_tint[1] + (1.0 - glass_alpha) * bg)),
        int(round(glass_alpha * glass_tint[2] + (1.0 - glass_alpha) * bb)),
    )

    lace_hole_coords: list[tuple[int, int]] = []
    lace_thread_coords: list[tuple[int, int]] = []
    lace_highlight_coords: list[tuple[int, int]] = []
    glass_interior_coords: list[tuple[int, int]] = []
    wood_coords: list[tuple[int, int]] = []

    # Wood region
    for y in range(8, 56):
        for x in range(4, 28):
            off = (y * width + x) * 4
            pixels[off : off + 4] = bytes((139, 90, 43, 255))
            wood_coords.append((x, y))

    # Lace region with 2px solid outer thread border + interior 4x4 backdrop holes + 1px white highlight spine
    for y in range(8, 56):
        for x in range(32, 64):
            off = (y * width + x) * 4
            is_border = x < 34 or x >= 62 or y < 10 or y >= 54
            lx = (x - 34) % 12
            ly = (y - 10) % 12
            if not is_border and 4 <= lx <= 7 and 4 <= ly <= 7:
                pixels[off : off + 4] = bytes((br, bg, bb, 255))
                lace_hole_coords.append((x, y))
            elif not is_border and lx == 1 and 14 <= y <= 50 and ly in (2, 3, 4, 9, 10):
                pixels[off : off + 4] = b"\xff\xff\xff\xff"
                lace_highlight_coords.append((x, y))
            else:
                pixels[off : off + 4] = bytes((thread_rgb[0], thread_rgb[1], thread_rgb[2], 255))
                lace_thread_coords.append((x, y))

    # Tinted glass region with dark rim + specular highlight
    for y in range(8, 56):
        for x in range(68, 92):
            off = (y * width + x) * 4
            is_rim = x in (68, 69, 90, 91) or y in (8, 9, 54, 55)
            is_spec = 73 <= x <= 77 and 14 <= y <= 17
            if is_rim:
                pixels[off : off + 4] = b"\x18\x28\x46\xff"
            elif is_spec:
                pixels[off : off + 4] = b"\xfd\xfe\xff\xff"
            else:
                pixels[off : off + 4] = bytes((glass_comp[0], glass_comp[1], glass_comp[2], 255))
                glass_interior_coords.append((x, y))

    masks = {
        "mat_wood": _make_rect_mask(width, height, 4, 8, 28, 56),
        "mat_lace": _make_rect_mask(width, height, 32, 8, 64, 56),
        "mat_glass": _make_rect_mask(width, height, 68, 8, 92, 56),
    }
    return (
        RgbaImage(width=width, height=height, pixels=bytes(pixels)),
        masks,
        lace_hole_coords,
        lace_thread_coords,
        lace_highlight_coords,
        glass_interior_coords,
        wood_coords,
    )


def _build_isolation_mock_cuda_stack(
    *,
    step_delay_s: float = 0.0,
    oom_on_call: int | None = None,
    runtime_error_on_call: int | None = None,
    render_fn: Any | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Mocked CUDA stack recording exact IP-Adapter lifecycle events across passes."""
    state: dict[str, Any] = {
        "events": [],
        "ip_adapter_loaded": False,
        "load_ip_adapter_count": 0,
        "unload_ip_adapter_count": 0,
        "pipe_calls": [],
        "empty_cache_calls": 0,
        "interrupt_seen": False,
    }

    class FakeOutOfMemoryError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            self.recorded = False

        def record(self) -> None:
            self.recorded = True

        def elapsed_time(self, other: "FakeEvent") -> float:
            return 14.5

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
        frombytes=lambda mode, size, data: FakePilImage(mode, size, data)
    )

    def _sched_cls(name: str) -> Any:
        class _S:
            scheduler_name = name

            def __init__(self) -> None:
                self.config = {"scheduler_name": name}

            @classmethod
            def from_config(cls, cfg: Any, **kwargs: Any) -> "_S":
                return cls()

        return _S

    class FakeIsolationPipe:
        def __init__(self) -> None:
            self.scheduler = _sched_cls("euler")()
            self._commit_hash = "fake-iso-77-79"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeIsolationPipe":
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "FakeIsolationPipe":
            state["events"].append(("to", (device, dtype)))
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
            state["load_ip_adapter_count"] += 1
            state["events"].append(("load_ip_adapter", repo))

        def set_ip_adapter_scale(self, scale: Any) -> None:
            state["events"].append(("set_ip_adapter_scale", scale))

        def unload_ip_adapter(self) -> None:
            state["ip_adapter_loaded"] = False
            state["unload_ip_adapter_count"] += 1
            state["events"].append(("unload_ip_adapter", None))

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
            ip_adapter_image: FakePilImage | None = None,
        ) -> Any:
            call_num = len(state["pipe_calls"]) + 1
            ref_rgb_first = (
                tuple(ip_adapter_image.tobytes()[:3]) if ip_adapter_image is not None else None
            )
            ref_digest = (
                hashlib.sha256(ip_adapter_image.tobytes()).hexdigest()[:12]
                if ip_adapter_image is not None
                else None
            )
            rec = {
                "call_num": call_num,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "ip_adapter_loaded": state["ip_adapter_loaded"],
                "ref_rgb_first": ref_rgb_first,
                "ref_digest": ref_digest,
            }
            state["pipe_calls"].append(rec)
            state["events"].append(("pipe_call", (call_num, state["ip_adapter_loaded"], ref_rgb_first)))

            if oom_on_call is not None and call_num == oom_on_call:
                raise FakeOutOfMemoryError("Simulated CUDA OOM during per-material pass")
            if runtime_error_on_call is not None and call_num == runtime_error_on_call:
                raise RuntimeError("Simulated runtime error during per-material pass")

            eff_steps = max(1, int(num_inference_steps * strength))
            for step_idx in range(eff_steps):
                if step_delay_s > 0:
                    time.sleep(step_delay_s)
                if callback_on_step_end is not None:
                    try:
                        callback_on_step_end(self, step_idx, step_idx, {})
                    except Exception:
                        if self._interrupt:
                            state["interrupt_seen"] = True
                        raise

            if render_fn is not None:
                out_bytes = render_fn(image.size[0], image.size[1], image.tobytes(), rec)
                return types.SimpleNamespace(images=[FakePilImage("RGB", image.size, out_bytes)])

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
            return types.SimpleNamespace(images=[FakePilImage("RGB", image.size, bytes(out))])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakeIsolationPipe,
        EulerDiscreteScheduler=_sched_cls("euler"),
        EulerAncestralDiscreteScheduler=_sched_cls("euler_a"),
        DPMSolverMultistepScheduler=_sched_cls("dpmpp_2m"),
        DDIMScheduler=_sched_cls("ddim"),
        LCMScheduler=_sched_cls("lcm"),
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, state


class TestCapabilitiesAndCliFlags(unittest.TestCase):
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

    def test_capabilities_expose_per_material_ref_and_interior_alpha_modes(self) -> None:
        # 1) Default GPU stub server
        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            st, _, caps = _http_request(url, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertTrue(caps["features"]["supports_reference_image"])
            self.assertTrue(caps["features"]["supports_per_material_reference"])
            self.assertTrue(caps["features"]["interior_alpha_translucency"])
            self.assertTrue(caps["modes"]["preview"]["supports_per_material_reference"])
            self.assertTrue(caps["modes"]["finish"]["supports_per_material_reference"])
            self.assertTrue(caps["reference_image"]["per_material_supported"])
            self.assertEqual(
                caps["reference_image"]["per_material_modes"], ["style", "texture", "pattern"]
            )
            self.assertTrue(caps["materials"]["supports_per_material_reference"])
            self.assertEqual(
                caps["materials"]["reference_modes"], ["style", "texture", "pattern"]
            )
            self.assertEqual(caps["interior_alpha_mode"], "preserve")
            self.assertEqual(caps["interior_alpha_modes"], list(VALID_INTERIOR_ALPHA_MODES))
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

        # 2) Disabled reference image + custom interior_alpha_mode
        srv2, rt2, url2 = self._start_stub_server(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                reference_image_mode="disabled",
                interior_alpha_mode="auto",
            )
        )
        try:
            st, _, caps = _http_request(url2, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertFalse(caps["features"]["supports_reference_image"])
            self.assertFalse(caps["features"]["supports_per_material_reference"])
            self.assertFalse(caps["modes"]["preview"]["supports_per_material_reference"])
            self.assertFalse(caps["modes"]["finish"]["supports_per_material_reference"])
            self.assertFalse(caps["reference_image"]["per_material_supported"])
            self.assertFalse(caps["materials"]["supports_per_material_reference"])
            self.assertEqual(caps["interior_alpha_mode"], "auto")
            self.assertEqual(caps["interior_alpha_modes"], list(VALID_INTERIOR_ALPHA_MODES))
        finally:
            srv2.shutdown()
            srv2.server_close()
            rt2.shutdown()

    def test_cli_interior_alpha_mode_flag_defaults_to_preserve(self) -> None:
        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.interior_alpha_mode, "preserve")
        for mode in VALID_INTERIOR_ALPHA_MODES:
            parsed = parser.parse_args(["--interior-alpha-mode", mode])
            self.assertEqual(parsed.interior_alpha_mode, mode)

    def test_protocol_roundtrip_and_validation_for_material_refs_and_interior_alpha(self) -> None:
        caps = default_mock_capabilities()
        img, masks, _ = _build_three_material_canvas()
        wood_b64 = _make_swatch_b64((150, 75, 25, 255))
        metal_b64 = _make_swatch_b64((190, 210, 235, 255))

        # Accepts both `reference_image` and alias `reference`, plus `settings.interior_alpha_mode`
        payload = _build_three_material_payload(
            request_id="proto-rt-1",
            image=img,
            masks=masks,
            wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.75},
            metal_ref={"image_png_base64": metal_b64, "mode": "style", "weight": 0.55},
            lace_ref=None,
            wood_ref_key="reference_image",
            metal_ref_key="reference",
            interior_alpha_mode="auto",
        )
        req = parse_generate_request(payload, caps)
        self.assertIsInstance(req.materials[0].reference, MaterialReferenceSpec)
        self.assertIs(req.materials[0].reference, req.materials[0].reference_image)
        assert req.materials[0].reference is not None
        self.assertEqual(req.materials[0].reference.mode, "texture")
        self.assertAlmostEqual(req.materials[0].reference.weight, 0.75)

        assert req.materials[1].reference is not None
        self.assertEqual(req.materials[1].reference.mode, "style")
        self.assertAlmostEqual(req.materials[1].reference.weight, 0.55)

        self.assertIsNone(req.materials[2].reference)
        self.assertEqual(req.settings.interior_alpha_mode, "auto")

        # Lossless round-trip via serialize_generate_request
        reserialized = serialize_generate_request(req)
        reparsed = parse_generate_request(reserialized, caps)
        assert reparsed.materials[0].reference is not None
        assert reparsed.materials[1].reference is not None
        self.assertEqual(reparsed.materials[0].reference.image.pixels, req.materials[0].reference.image.pixels)
        self.assertEqual(reparsed.materials[1].reference.image.pixels, req.materials[1].reference.image.pixels)
        self.assertIsNone(reparsed.materials[2].reference)
        self.assertEqual(reparsed.settings.interior_alpha_mode, "auto")

        # Passing both `reference` and `reference_image` non-null on one material is rejected cleanly
        bad_both = copy.deepcopy(payload)
        bad_both["materials"][0]["reference"] = {"image_png_base64": wood_b64}
        with self.assertRaises(ApiError) as ctx:
            parse_generate_request(bad_both, caps)
        self.assertEqual(ctx.exception.http_status, 422)
        self.assertEqual(ctx.exception.error_code, "UNSUPPORTED_SETTING")

        # Invalid settings.interior_alpha_mode rejected cleanly
        for bad_mode in ("glass", "", "AUTO", 42, True):
            bad_ia = copy.deepcopy(payload)
            bad_ia["settings"]["interior_alpha_mode"] = bad_mode
            with self.assertRaises(ApiError) as ctx2:
                parse_generate_request(bad_ia, caps)
            self.assertEqual(ctx2.exception.http_status, 422)
            self.assertEqual(ctx2.exception.error_code, "UNSUPPORTED_SETTING")


class TestLiveHttpPerMaterialReferenceStub(unittest.TestCase):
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

    def test_three_material_independent_refs_replace_clear_lasso_and_base64_hygiene(self) -> None:
        img, masks, unassigned_mask = _build_three_material_canvas()
        wood_b64 = _make_swatch_b64((220, 90, 20, 255))
        metal_b64 = _make_swatch_b64((30, 140, 240, 255))
        lace_b64_a = _make_swatch_b64((250, 40, 160, 255))
        lace_b64_b = _make_swatch_b64((40, 230, 110, 255))
        global_b64 = _make_swatch_b64((130, 40, 220, 255), width=64, height=64)

        wood_ref = {"image_png_base64": wood_b64, "mode": "texture", "weight": 0.85}
        metal_ref = {"image_png_base64": metal_b64, "mode": "style", "weight": 0.80}
        lace_ref_a = {"image_png_base64": lace_b64_a, "mode": "pattern", "weight": 0.90}
        lace_ref_b = {"image_png_base64": lace_b64_b, "mode": "pattern", "weight": 0.90}
        global_ref = {"image_png_base64": global_b64, "mode": "style", "weight": 0.75}

        # Use default regional_feather_radius_px=1 to prove 0px per-material reference bleed even across adjacent seams!
        srv, rt, url = self._start_stub_server(
            InferenceEngineConfig(backend="stub", device="cpu", regional_feather_radius_px=1)
        )
        try:
            # 1) Baseline (no refs)
            st0, _, b0 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-baseline",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st0, 200)
            resp_base = parse_generate_response(b0)
            self.assertFalse(resp_base.applied_settings["reference_image_applied"])
            self.assertEqual(resp_base.applied_settings["per_material_reference_count"], 0)

            # 2) All 3 materials have independent per-material references (no global ref)
            st1, _, b1 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-all-3",
                    image=img,
                    masks=masks,
                    wood_ref=wood_ref,
                    metal_ref=metal_ref,
                    lace_ref=lace_ref_a,
                ),
            )
            self.assertEqual(st1, 200, f"Unexpected error: {b1}")
            resp_all3 = parse_generate_response(b1)
            aset1 = resp_all3.applied_settings
            self.assertTrue(aset1["reference_image_applied"])
            self.assertFalse(aset1["global_reference_applied"])
            self.assertEqual(aset1["per_material_reference_count"], 3)
            self.assertEqual(
                aset1["material_references_applied"],
                {
                    "mat_wood": {"source": "material", "weight": 0.85, "mode": "texture"},
                    "mat_metal": {"source": "material", "weight": 0.80, "mode": "style"},
                    "mat_lace": {"source": "material", "weight": 0.90, "mode": "pattern"},
                },
            )
            self.assertEqual(
                aset1["unassigned_reference"],
                {"source": "none", "weight": None, "mode": None},
            )

            # Every material changed vs baseline; unassigned & transparent background have 0px bleed
            for mid in ("mat_wood", "mat_metal", "mat_lace"):
                self.assertGreater(
                    _diff_pixels_in_mask(resp_all3.image, resp_base.image, masks[mid]), 0
                )
            self.assertEqual(
                _diff_pixels_in_mask(resp_all3.image, resp_base.image, unassigned_mask), 0
            )
            self.assertEqual(resp_all3.image.get_pixel(0, 0), (0, 0, 0, 0))
            self.assertEqual(resp_all3.image.pixels[3::4], img.pixels[3::4])

            # Base64-free telemetry check
            telemetry_json = json.dumps(
                {"applied_settings": b1["applied_settings"], "warnings": b1["warnings"]}
            )
            self.assertNotIn("iVBOR", telemetry_json)
            self.assertNotIn("image_png_base64", telemetry_json)
            for secret in (wood_b64, metal_b64, lace_b64_a):
                self.assertNotIn(secret[:24], telemetry_json)

            # 3) Replace ONLY mat_lace -> ONLY mat_lace changes; 0px bleed onto mat_wood, mat_metal, unassigned!
            st2, _, b2 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-replace-lace",
                    image=img,
                    masks=masks,
                    wood_ref=wood_ref,
                    metal_ref=metal_ref,
                    lace_ref=lace_ref_b,
                ),
            )
            self.assertEqual(st2, 200)
            resp_rep = parse_generate_response(b2)
            self.assertGreater(
                _diff_pixels_in_mask(resp_rep.image, resp_all3.image, masks["mat_lace"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_rep.image, resp_all3.image, masks["mat_wood"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_rep.image, resp_all3.image, masks["mat_metal"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_rep.image, resp_all3.image, unassigned_mask), 0
            )

            # 4) Clear ONLY mat_lace (no global ref) -> mat_lace reverts bit-for-bit to baseline, siblings 0px change!
            st3, _, b3 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-clear-lace",
                    image=img,
                    masks=masks,
                    wood_ref=wood_ref,
                    metal_ref=metal_ref,
                    lace_ref=None,
                ),
            )
            self.assertEqual(st3, 200)
            resp_clr = parse_generate_response(b3)
            self.assertEqual(
                resp_clr.applied_settings["material_references_applied"]["mat_lace"],
                {"source": "none", "weight": None, "mode": None},
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_clr.image, resp_base.image, masks["mat_lace"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_clr.image, resp_all3.image, masks["mat_wood"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_clr.image, resp_all3.image, masks["mat_metal"]), 0
            )

            # 5) Combined global + per-material: cleared mat_lace & unassigned inherit global; wood & metal override!
            st_g, _, b_g = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-global-only",
                    image=img,
                    masks=masks,
                    global_ref=global_ref,
                ),
            )
            self.assertEqual(st_g, 200)
            resp_global = parse_generate_response(b_g)

            st_comb, _, b_comb = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-combined",
                    image=img,
                    masks=masks,
                    wood_ref=wood_ref,
                    metal_ref=metal_ref,
                    lace_ref=None,
                    global_ref=global_ref,
                ),
            )
            self.assertEqual(st_comb, 200)
            resp_comb = parse_generate_response(b_comb)
            self.assertEqual(
                resp_comb.applied_settings["material_references_applied"],
                {
                    "mat_wood": {"source": "material", "weight": 0.85, "mode": "texture"},
                    "mat_metal": {"source": "material", "weight": 0.80, "mode": "style"},
                    "mat_lace": {"source": "global", "weight": 0.75, "mode": "style"},
                },
            )
            self.assertEqual(
                resp_comb.applied_settings["unassigned_reference"],
                {"source": "global", "weight": 0.75, "mode": "style"},
            )
            # mat_lace & unassigned match global-only bit-for-bit; wood & metal match per-material override bit-for-bit!
            self.assertEqual(
                _diff_pixels_in_mask(resp_comb.image, resp_global.image, masks["mat_lace"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_comb.image, resp_global.image, unassigned_mask), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_comb.image, resp_all3.image, masks["mat_wood"]), 0
            )
            self.assertEqual(
                _diff_pixels_in_mask(resp_comb.image, resp_all3.image, masks["mat_metal"]), 0
            )

            # 6) Lasso region_mask covering only metal + lace -> 0px change outside lasso (mat_wood untouched!)
            lasso_mask = _make_rect_mask(64, 64, 22, 8, 58, 56)
            st_l, _, b_l = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="pmr-lasso",
                    image=img,
                    masks=masks,
                    wood_ref=wood_ref,
                    metal_ref=metal_ref,
                    lace_ref=lace_ref_a,
                    region_mask_weights=lasso_mask,
                ),
            )
            self.assertEqual(st_l, 200)
            resp_lasso = parse_generate_response(b_l)
            self.assertEqual(_diff_pixels_outside_mask(resp_lasso.image, img, lasso_mask), 0)
            self.assertGreater(
                _diff_pixels_in_mask(resp_lasso.image, img, masks["mat_metal"]), 0
            )
            self.assertGreater(
                _diff_pixels_in_mask(resp_lasso.image, img, masks["mat_lace"]), 0
            )
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

    def test_invalid_per_material_reference_payloads_rejected_without_base64_leak(self) -> None:
        img, masks, _ = _build_three_material_canvas()
        valid_b64 = _make_swatch_b64((200, 120, 60, 255))
        rgb_only_b64 = _make_rgb_png_base64(16, 16, (200, 120, 60))
        corrupt_b64 = base64.b64encode(b"not-a-valid-png-stream-xyz").decode("ascii")

        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            cases: list[tuple[str, dict[str, Any], int, str, str]] = [
                (
                    "corrupt_png",
                    {"image_png_base64": corrupt_b64, "mode": "texture", "weight": 0.5},
                    400,
                    "INVALID_PNG",
                    corrupt_b64[:20],
                ),
                (
                    "non_rgba_png",
                    {"image_png_base64": rgb_only_b64, "mode": "texture", "weight": 0.5},
                    400,
                    "INVALID_PNG",
                    rgb_only_b64[:20],
                ),
                (
                    "data_uri_prefix",
                    {
                        "image_png_base64": f"data:image/png;base64,{valid_b64}",
                        "mode": "texture",
                        "weight": 0.5,
                    },
                    400,
                    "INVALID_BASE64",
                    valid_b64[:20],
                ),
                (
                    "weight_out_of_range",
                    {"image_png_base64": valid_b64, "mode": "texture", "weight": 1.25},
                    422,
                    "UNSUPPORTED_SETTING",
                    valid_b64[:20],
                ),
                (
                    "weight_negative",
                    {"image_png_base64": valid_b64, "mode": "texture", "weight": -0.05},
                    422,
                    "UNSUPPORTED_SETTING",
                    valid_b64[:20],
                ),
                (
                    "invalid_mode",
                    {"image_png_base64": valid_b64, "mode": "composition", "weight": 0.5},
                    422,
                    "UNSUPPORTED_SETTING",
                    valid_b64[:20],
                ),
                (
                    "unknown_field",
                    {"image_png_base64": valid_b64, "mode": "texture", "weight": 0.5, "foo": 1},
                    422,
                    "UNSUPPORTED_SETTING",
                    valid_b64[:20],
                ),
            ]
            for label, bad_ref, exp_status, exp_code, secret_prefix in cases:
                with self.subTest(case=label):
                    payload = _build_three_material_payload(
                        request_id=f"pmr-bad-{label}",
                        image=img,
                        masks=masks,
                        wood_ref=bad_ref,
                    )
                    st, _, body = _http_request(url, "POST", "/generate", body=payload)
                    self.assertEqual(st, exp_status, f"{label}: {body}")
                    self.assertEqual(body["error_code"], exp_code)
                    err_blob = json.dumps(body)
                    self.assertNotIn("iVBOR", err_blob)
                    self.assertNotIn(secret_prefix, err_blob)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

    def test_unsupported_server_guard_zero_global_fallback_and_structured_warnings(self) -> None:
        img, masks, _ = _build_three_material_canvas()
        wood_b64 = _make_swatch_b64((220, 90, 20, 255))
        lace_b64 = _make_swatch_b64((250, 40, 160, 255))

        srv, rt, url = self._start_stub_server(
            InferenceEngineConfig(
                backend="stub",
                device="cpu",
                reference_image_mode="disabled",
            )
        )
        try:
            # Text-only baseline on unsupported server
            st0, _, b0 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="unsup-text-only",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st0, 200)
            base_img = parse_generate_response(b0).image

            # Per-material references on unsupported server -> 200 OK with source="none", warnings, 0 global leak!
            st1, _, b1 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="unsup-per-mat",
                    image=img,
                    masks=masks,
                    wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.8},
                    lace_ref={"image_png_base64": lace_b64, "mode": "pattern", "weight": 0.9},
                ),
            )
            self.assertEqual(st1, 200, f"Unexpected error: {b1}")
            resp = parse_generate_response(b1)
            aset = resp.applied_settings
            self.assertFalse(aset["reference_image_supported"])
            self.assertFalse(aset["reference_image_applied"])
            self.assertFalse(aset["global_reference_applied"])
            self.assertEqual(aset["per_material_reference_count"], 0)
            for mid in ("mat_wood", "mat_metal", "mat_lace"):
                self.assertEqual(
                    aset["material_references_applied"][mid],
                    {"source": "none", "weight": None, "mode": None},
                )
            self.assertEqual(
                aset["unassigned_reference"],
                {"source": "none", "weight": None, "mode": None},
            )
            self.assertTrue(
                any("mat_wood" in w and "without global fallback" in w for w in resp.warnings)
            )
            self.assertTrue(
                any("mat_lace" in w and "without global fallback" in w for w in resp.warnings)
            )
            # Pixel-for-pixel identical to text-only -> ZERO global fallback leak!
            self.assertEqual(resp.image.pixels, base_img.pixels)
            # Zero Base64 in warnings or applied_settings
            blob = json.dumps({"applied_settings": b1["applied_settings"], "warnings": b1["warnings"]})
            self.assertNotIn("iVBOR", blob)
            self.assertNotIn(wood_b64[:20], blob)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()


class TestDiffusersPerMaterialReferenceIsolation(unittest.TestCase):
    def _start_diffusers_server(
        self,
        *,
        cfg: InferenceEngineConfig | None = None,
        step_delay_s: float = 0.0,
        oom_on_call: int | None = None,
        runtime_error_on_call: int | None = None,
        render_fn: Any | None = None,
    ) -> tuple[AssetInkGpuServer, GpuServerRuntime, str, dict[str, Any]]:
        torch_mod, diffusers_mod, pil_mod, state = _build_isolation_mock_cuda_stack(
            step_delay_s=step_delay_s,
            oom_on_call=oom_on_call,
            runtime_error_on_call=runtime_error_on_call,
            render_fn=render_fn,
        )
        engine = DiffusersInferenceEngine(
            cfg
            or InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="preserve",
                regional_feather_radius_px=0,
            ),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, runtime, f"http://{host}:{port}", state

    def test_multi_material_ip_adapter_isolation_and_zero_overhead_without_refs(self) -> None:
        img, masks, _ = _build_three_material_canvas()
        wood_b64 = _make_swatch_b64((210, 85, 25, 255))
        metal_b64 = _make_swatch_b64((40, 150, 235, 255))

        srv, rt, url, state = self._start_diffusers_server()
        try:
            # 1) Text-only request -> ZERO IP-Adapter loads/unloads
            st0, _, b0 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-iso-noref",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st0, 200)
            baseline_img = parse_generate_response(b0).image
            self.assertEqual(state["load_ip_adapter_count"], 0)
            self.assertEqual(state["unload_ip_adapter_count"], 0)
            self.assertFalse(b0["applied_settings"]["reference_image_applied"])
            state["events"].clear()
            state["pipe_calls"].clear()

            # 2) Multi-material refs: mat_wood (texture) + mat_metal (style) + mat_lace (None) + unassigned
            st1, _, b1 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-iso-per-mat",
                    image=img,
                    masks=masks,
                    wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.8},
                    metal_ref={"image_png_base64": metal_b64, "mode": "style", "weight": 0.55},
                    lace_ref=None,
                ),
            )
            self.assertEqual(st1, 200, f"Unexpected error: {b1}")
            aset = b1["applied_settings"]
            self.assertTrue(aset["reference_image_applied"])
            self.assertEqual(aset["per_material_reference_count"], 2)
            self.assertEqual(aset["reference_image_method"], "instantstyle")
            self.assertEqual(
                aset["material_references_applied"],
                {
                    "mat_wood": {"source": "material", "weight": 0.8, "mode": "texture"},
                    "mat_metal": {"source": "material", "weight": 0.55, "mode": "style"},
                    "mat_lace": {"source": "none", "weight": None, "mode": None},
                },
            )
            # Base64-free check
            blob = json.dumps(aset)
            self.assertNotIn("iVBOR", blob)
            self.assertNotIn(wood_b64[:20], blob)

            # Verify exact per-region isolation sequence:
            # Pass 1 (wood): loaded -> texture scale -> call with wood RGB -> unloaded
            # Pass 2 (metal): loaded -> style scale -> call with metal RGB -> unloaded
            # Pass 3 (lace): NOT loaded, ref=None
            # Pass 4 (unassigned): NOT loaded, ref=None
            self.assertEqual(len(state["pipe_calls"]), 4)
            c_wood, c_metal, c_lace, c_un = state["pipe_calls"]
            self.assertTrue(c_wood["ip_adapter_loaded"])
            self.assertEqual(c_wood["ref_rgb_first"], (210, 85, 25))
            self.assertTrue(c_metal["ip_adapter_loaded"])
            self.assertEqual(c_metal["ref_rgb_first"], (40, 150, 235))
            self.assertFalse(c_lace["ip_adapter_loaded"])
            self.assertIsNone(c_lace["ref_rgb_first"])
            self.assertFalse(c_un["ip_adapter_loaded"])
            self.assertIsNone(c_un["ref_rgb_first"])
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["load_ip_adapter_count"], 2)
            self.assertEqual(state["unload_ip_adapter_count"], 2)

            # Confirm exact InstantStyle scale dicts passed per material mode
            expected_wood_scale = build_ip_adapter_scale(
                MaterialReferenceSpec(
                    image=RgbaImage.blank(4, 4, (210, 85, 25, 255)),
                    mode="texture",
                    weight=0.8,
                ),
                method="instantstyle",
            )
            expected_metal_scale = build_ip_adapter_scale(
                MaterialReferenceSpec(
                    image=RgbaImage.blank(4, 4, (40, 150, 235, 255)),
                    mode="style",
                    weight=0.55,
                ),
                method="instantstyle",
            )
            scales = [val for ev, val in state["events"] if ev == "set_ip_adapter_scale"]
            self.assertEqual(scales, [expected_wood_scale, expected_metal_scale])

            # Confirm unload happened strictly BETWEEN pass 1 and pass 2 (never overlapping!)
            ev_names = [ev for ev, _ in state["events"]]
            first_unload = ev_names.index("unload_ip_adapter")
            second_load = ev_names.index("load_ip_adapter", first_unload)
            self.assertLess(first_unload, second_load)

            # 3) Follow-up text-only matches baseline bit-for-bit (0 residue!)
            st2, _, b2 = _http_request(
                url,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-iso-after",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st2, 200)
            self.assertEqual(parse_generate_response(b2).image.pixels, baseline_img.pixels)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

    def test_try_finally_cleanup_on_runtime_error_oom_and_cancellation(self) -> None:
        img, masks, _ = _build_three_material_canvas()
        wood_b64 = _make_swatch_b64((210, 85, 25, 255))
        metal_b64 = _make_swatch_b64((40, 150, 235, 255))
        lace_b64 = _make_swatch_b64((240, 60, 150, 255))

        # A) RuntimeError on Pass 2 (mat_metal) -> IP-Adapter still unloaded cleanly!
        srv_err, rt_err, url_err, st_err = self._start_diffusers_server(runtime_error_on_call=2)
        try:
            st, _, body = _http_request(
                url_err,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-err-pass2",
                    image=img,
                    masks=masks,
                    wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.7},
                    metal_ref={"image_png_base64": metal_b64, "mode": "style", "weight": 0.6},
                    lace_ref={"image_png_base64": lace_b64, "mode": "pattern", "weight": 0.8},
                ),
            )
            self.assertEqual(st, 500)
            self.assertEqual(body["error_code"], "INTERNAL_ERROR")
            self.assertFalse(st_err["ip_adapter_loaded"])
            self.assertEqual(st_err["load_ip_adapter_count"], 2)
            self.assertEqual(st_err["unload_ip_adapter_count"], 2)

            # Follow-up text-only succeeds with 0 IP-Adapter state
            st_ok, _, b_ok = _http_request(
                url_err,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-err-recover",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st_ok, 200)
            self.assertFalse(b_ok["applied_settings"]["reference_image_applied"])
        finally:
            srv_err.shutdown()
            srv_err.server_close()
            rt_err.shutdown()

        # B) CUDA OOM on Pass 2 -> HTTP 503 GPU_OUT_OF_MEMORY + IP-Adapter unloaded + empty_cache()
        srv_oom, rt_oom, url_oom, st_oom = self._start_diffusers_server(oom_on_call=2)
        try:
            st, _, body = _http_request(
                url_oom,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-oom-pass2",
                    image=img,
                    masks=masks,
                    wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.7},
                    metal_ref={"image_png_base64": metal_b64, "mode": "style", "weight": 0.6},
                    lace_ref={"image_png_base64": lace_b64, "mode": "pattern", "weight": 0.8},
                ),
            )
            self.assertEqual(st, 503)
            self.assertEqual(body["error_code"], "GPU_OUT_OF_MEMORY")
            self.assertFalse(st_oom["ip_adapter_loaded"])
            self.assertEqual(st_oom["load_ip_adapter_count"], 2)
            self.assertEqual(st_oom["unload_ip_adapter_count"], 2)
            self.assertGreaterEqual(st_oom["empty_cache_calls"], 1)
        finally:
            srv_oom.shutdown()
            srv_oom.server_close()
            rt_oom.shutdown()

        # C) Mid-flight HTTP cancellation during Pass 2 -> 409 JOB_CANCELLED + IP-Adapter unloaded!
        srv_c, rt_c, url_c, st_c = self._start_diffusers_server(step_delay_s=0.04)
        try:
            payload_c = _build_three_material_payload(
                request_id="diff-cancel-pass2",
                image=img,
                masks=masks,
                wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.7},
                metal_ref={"image_png_base64": metal_b64, "mode": "style", "weight": 0.6},
                lace_ref={"image_png_base64": lace_b64, "mode": "pattern", "weight": 0.8},
            )
            payload_c["settings"]["steps"] = 10
            payload_c["settings"]["strength"] = 0.6  # 6 steps * 40ms = 240ms per pass

            box: dict[str, Any] = {}
            th = threading.Thread(
                target=lambda: box.update(
                    zip(
                        ("status", "headers", "body"),
                        _http_request(url_c, "POST", "/generate", body=payload_c),
                    )
                )
            )
            th.start()

            # Wait until Pass 2 (mat_metal) starts executing, then cancel mid-pass!
            for _ in range(80):
                if len(st_c["pipe_calls"]) >= 2:
                    break
                time.sleep(0.01)
            self.assertGreaterEqual(len(st_c["pipe_calls"]), 2)
            time.sleep(0.03)

            cst, _, cbody = _http_request(url_c, "POST", "/jobs/diff-cancel-pass2/cancel", body={})
            self.assertEqual(cst, 200)
            self.assertTrue(cbody["cancelled"])
            th.join(timeout=5.0)

            self.assertEqual(box["status"], 409)
            self.assertEqual(box["body"]["error_code"], "JOB_CANCELLED")
            self.assertTrue(st_c["interrupt_seen"])
            self.assertFalse(st_c["ip_adapter_loaded"])
            self.assertEqual(st_c["load_ip_adapter_count"], st_c["unload_ip_adapter_count"])
            self.assertLess(len(st_c["pipe_calls"]), 4)  # Pass 3/4 did not run
        finally:
            srv_c.shutdown()
            srv_c.server_close()
            rt_c.shutdown()

    def test_diffusers_unsupported_server_guard_and_single_material_per_material_ref(self) -> None:
        img, masks, _ = _build_three_material_canvas()
        wood_b64 = _make_swatch_b64((210, 85, 25, 255))
        metal_b64 = _make_swatch_b64((40, 150, 235, 255))

        # 1) Unsupported server (reference_image_mode="disabled"): 0 IP-Adapter loads + warnings + 0 global leak
        srv_u, rt_u, url_u, st_u = self._start_diffusers_server(
            cfg=InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="preserve",
                reference_image_mode="disabled",
                regional_feather_radius_px=0,
            )
        )
        try:
            st0, _, b0 = _http_request(
                url_u,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-unsup-base",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st0, 200)
            base_img = parse_generate_response(b0).image

            st1, _, b1 = _http_request(
                url_u,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-unsup-refs",
                    image=img,
                    masks=masks,
                    wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.8},
                    metal_ref={"image_png_base64": metal_b64, "mode": "style", "weight": 0.6},
                ),
            )
            self.assertEqual(st1, 200)
            resp_u = parse_generate_response(b1)
            self.assertEqual(st_u["load_ip_adapter_count"], 0)
            self.assertFalse(resp_u.applied_settings["reference_image_applied"])
            self.assertFalse(resp_u.applied_settings["global_reference_applied"])
            self.assertEqual(resp_u.applied_settings["per_material_reference_count"], 0)
            self.assertTrue(
                any("mat_wood" in w and "without global fallback" in w for w in resp_u.warnings)
            )
            self.assertTrue(
                any("mat_metal" in w and "without global fallback" in w for w in resp_u.warnings)
            )
            self.assertEqual(resp_u.image.pixels, base_img.pixels)
        finally:
            srv_u.shutdown()
            srv_u.server_close()
            rt_u.shutdown()

        # 2) Single-material active lasso (strategy == "single_pass") WITH per-material reference
        srv_s, rt_s, url_s, st_s = self._start_diffusers_server()
        try:
            lasso_metal = masks["mat_metal"]
            st_m, _, b_m = _http_request(
                url_s,
                "POST",
                "/generate",
                body=_build_three_material_payload(
                    request_id="diff-single-pass-pmr",
                    image=img,
                    masks=masks,
                    wood_ref={"image_png_base64": wood_b64, "mode": "texture", "weight": 0.8},
                    metal_ref={"image_png_base64": metal_b64, "mode": "pattern", "weight": 0.7},
                    region_mask_weights=lasso_metal,
                ),
            )
            self.assertEqual(st_m, 200)
            resp_s = parse_generate_response(b_m)
            self.assertEqual(resp_s.applied_settings["regional_conditioning_strategy"], "single_pass")
            self.assertEqual(resp_s.applied_settings["regional_pass_count"], 1)
            self.assertTrue(resp_s.applied_settings["reference_image_applied"])
            self.assertEqual(resp_s.applied_settings["per_material_reference_count"], 1)
            self.assertEqual(
                resp_s.applied_settings["material_references_applied"],
                {"mat_metal": {"source": "material", "weight": 0.7, "mode": "pattern"}},
            )
            self.assertEqual(st_s["load_ip_adapter_count"], 1)
            self.assertEqual(st_s["unload_ip_adapter_count"], 1)
            self.assertFalse(st_s["ip_adapter_loaded"])
            self.assertEqual(st_s["pipe_calls"][0]["ref_rgb_first"], (40, 150, 235))
            # Outside lasso untouched bit-for-bit
            self.assertEqual(_diff_pixels_outside_mask(resp_s.image, img, lasso_metal), 0)
        finally:
            srv_s.shutdown()
            srv_s.server_close()
            rt_s.shutdown()


class TestLiveHttpAndEngineInteriorAlphaTranslucency(unittest.TestCase):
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

    def _build_translucency_payload(
        self,
        *,
        request_id: str,
        image: RgbaImage,
        masks: dict[str, bytes],
        interior_alpha_mode: str | None = None,
        region_mask_weights: bytes | None = None,
    ) -> dict[str, Any]:
        w, h = image.width, image.height
        settings: dict[str, Any] = {
            "steps": 6,
            "strength": 0.55,
            "guidance_scale": 7.0,
            "seed": 42,
        }
        if interior_alpha_mode is not None:
            settings["interior_alpha_mode"] = interior_alpha_mode
        payload: dict[str, Any] = {
            "request_id": request_id,
            "layer_id": "layer_01",
            "edit_revision": 1,
            "mode": "finish",
            "image_png_base64": image.to_base64(),
            "global_prompt": "clean stylized game prop",
            "materials": [
                {
                    "id": "mat_wood",
                    "name": "Cedar Wood",
                    "prompt": "warm carved cedar wood, matte grain",
                    "color": "#8B5A2B",
                    "opacity": 1.0,
                    "mask_png_base64": mask_weights_to_rgba_image(
                        w, h, masks["mat_wood"]
                    ).to_base64(),
                },
                {
                    "id": "mat_lace",
                    "name": "Floral Lace",
                    "prompt": "pink floral lace with delicate openwork",
                    "color": "#FFC4CC",
                    "opacity": 1.0,
                    "mask_png_base64": mask_weights_to_rgba_image(
                        w, h, masks["mat_lace"]
                    ).to_base64(),
                },
                {
                    "id": "mat_glass",
                    "name": "Blue Glass",
                    "prompt": "tinted blue crystal glass bottle",
                    "color": "#288CEB",
                    "opacity": 0.6,
                    "mask_png_base64": mask_weights_to_rgba_image(
                        w, h, masks["mat_glass"]
                    ).to_base64(),
                },
            ],
            "settings": settings,
        }
        if region_mask_weights is not None:
            payload["region_mask_png_base64"] = mask_weights_to_rgba_image(
                w, h, region_mask_weights
            ).to_base64()
        return payload

    def test_live_http_stub_interior_alpha_preserve_auto_lace_glass_and_lasso(self) -> None:
        (
            img,
            masks,
            lace_holes,
            lace_threads,
            lace_highlights,
            glass_interior,
            wood_coords,
        ) = _build_translucency_three_material_canvas()

        # Server with default interior_alpha_mode="preserve"
        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            # 1) Default ("preserve") -> bit-for-bit identical input alpha
            st_p, _, b_p = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="ia-preserve-default",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st_p, 200)
            resp_p = parse_generate_response(b_p)
            self.assertEqual(resp_p.applied_settings["interior_alpha_mode"], "preserve")
            self.assertFalse(resp_p.applied_settings["interior_alpha_applied"])
            self.assertTrue(resp_p.applied_settings["alpha_preserved"])
            self.assertEqual(resp_p.image.pixels[3::4], img.pixels[3::4])

            # 2) settings.interior_alpha_mode="auto": lace holes punched, glass translucent, wood 100% opaque!
            st_a, _, b_a = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="ia-auto",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="auto",
                ),
            )
            self.assertEqual(st_a, 200, f"Unexpected error: {b_a}")
            resp_a = parse_generate_response(b_a)
            self.assertEqual(resp_a.applied_settings["interior_alpha_mode"], "auto")
            self.assertTrue(resp_a.applied_settings["interior_alpha_applied"])
            self.assertFalse(resp_a.applied_settings["alpha_preserved"])
            self.assertEqual(
                resp_a.applied_settings["material_interior_alpha_modes"],
                {
                    "mat_wood": "preserve",
                    "mat_lace": "lace_mesh",
                    "mat_glass": "tinted_glass",
                },
            )

            # Lace holes cleanly punched to canonical (0, 0, 0, 0); threads & 1px highlights stay opaque
            punched = sum(1 for x, y in lace_holes if resp_a.image.get_pixel(x, y) == (0, 0, 0, 0))
            self.assertEqual(punched, len(lace_holes))
            for x, y in lace_highlights:
                self.assertEqual(resp_a.image.get_pixel(x, y)[3], 255)
            opaque_threads = sum(1 for x, y in lace_threads if resp_a.image.get_pixel(x, y)[3] >= 220)
            self.assertGreater(opaque_threads / len(lace_threads), 0.90)

            # Tinted glass interior is smoothly semi-transparent (40 <= alpha <= 200)
            glass_alphas = [resp_a.image.get_pixel(x, y)[3] for x, y in glass_interior]
            mean_glass_a = sum(glass_alphas) / len(glass_alphas)
            self.assertGreaterEqual(mean_glass_a, 40.0)
            self.assertLessEqual(mean_glass_a, 200.0)

            # Opaque wood has ZERO unintended holes!
            wood_non_opaque = sum(1 for x, y in wood_coords if resp_a.image.get_pixel(x, y)[3] != 255)
            self.assertEqual(wood_non_opaque, 0)

            # 3) Explicit "lace_mesh" mode -> lace holes punched, wood still 0 holes
            st_lm, _, b_lm = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="ia-lace-mesh",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="lace_mesh",
                ),
            )
            self.assertEqual(st_lm, 200)
            resp_lm = parse_generate_response(b_lm)
            self.assertEqual(resp_lm.applied_settings["interior_alpha_mode"], "lace_mesh")
            self.assertEqual(
                sum(1 for x, y in lace_holes if resp_lm.image.get_pixel(x, y) == (0, 0, 0, 0)),
                len(lace_holes),
            )
            self.assertEqual(
                sum(1 for x, y in wood_coords if resp_lm.image.get_pixel(x, y)[3] != 255),
                0,
            )

            # 4) Explicit "tinted_glass" mode -> glass semi-transparent
            st_tg, _, b_tg = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="ia-tinted-glass",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="tinted_glass",
                ),
            )
            self.assertEqual(st_tg, 200)
            resp_tg = parse_generate_response(b_tg)
            self.assertEqual(resp_tg.applied_settings["interior_alpha_mode"], "tinted_glass")
            tg_alphas = [resp_tg.image.get_pixel(x, y)[3] for x, y in glass_interior]
            self.assertTrue(all(1 <= a < 245 for a in tg_alphas))

            # 5) Lasso region_mask covering only lace -> 0px changes outside lasso across all modes!
            lasso_lace = _make_rect_mask(96, 64, 32, 8, 64, 56)
            for mode_name in ("auto", "lace_mesh", "tinted_glass"):
                with self.subTest(lasso_mode=mode_name):
                    st_lo, _, b_lo = _http_request(
                        url,
                        "POST",
                        "/generate",
                        body=self._build_translucency_payload(
                            request_id=f"ia-lasso-{mode_name}",
                            image=img,
                            masks=masks,
                            interior_alpha_mode=mode_name,
                            region_mask_weights=lasso_lace,
                        ),
                    )
                    self.assertEqual(st_lo, 200)
                    resp_lo = parse_generate_response(b_lo)
                    self.assertEqual(_diff_pixels_outside_mask(resp_lo.image, img, lasso_lace), 0)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

        # 6) Server started with --interior-alpha-mode auto, overridden back to preserve per-request!
        srv_auto, rt_auto, url_auto = self._start_stub_server(
            InferenceEngineConfig(backend="stub", device="cpu", interior_alpha_mode="auto")
        )
        try:
            # Omitted in request -> uses server default "auto"
            st_d, _, b_d = _http_request(
                url_auto,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="ia-srv-auto-default",
                    image=img,
                    masks=masks,
                ),
            )
            self.assertEqual(st_d, 200)
            resp_d = parse_generate_response(b_d)
            self.assertEqual(resp_d.applied_settings["interior_alpha_mode"], "auto")
            self.assertTrue(resp_d.applied_settings["interior_alpha_applied"])

            # Request explicitly overrides with "preserve" -> bit-for-bit input alpha!
            st_ov, _, b_ov = _http_request(
                url_auto,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="ia-srv-auto-override-preserve",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="preserve",
                ),
            )
            self.assertEqual(st_ov, 200)
            resp_ov = parse_generate_response(b_ov)
            self.assertEqual(resp_ov.applied_settings["interior_alpha_mode"], "preserve")
            self.assertFalse(resp_ov.applied_settings["interior_alpha_applied"])
            self.assertEqual(resp_ov.image.pixels[3::4], img.pixels[3::4])
        finally:
            srv_auto.shutdown()
            srv_auto.server_close()
            rt_auto.shutdown()

    def test_diffusers_silhouette_refine_plus_interior_alpha_no_double_attenuation(self) -> None:
        """Verify #77 runs AFTER #70 exterior refinement (`exterior_refined=True`) cleanly."""
        (
            img,
            masks,
            lace_holes,
            lace_threads,
            lace_highlights,
            glass_interior,
            wood_coords,
        ) = _build_translucency_three_material_canvas(96, 64, backdrop_rgb=(255, 255, 255))

        # Mock SDXL render: returns clean studio RGB with white backdrop outside and exact interior
        # openwork holes / glass tint / wood grain, plus 1px feathered exterior border around shapes.
        def _render_refined_rgb(w: int, h: int, in_rgb: bytes, rec: dict[str, Any]) -> bytes:
            out = bytearray(in_rgb)
            # Soft 1px exterior AA ring around the lace patch top edge (y=7) to test #70 exterior refinement
            for x in range(34, 62):
                off = (7 * w + x) * 3
                out[off] = 255
                out[off + 1] = 226
                out[off + 2] = 230
            return bytes(out)

        torch_mod, diffusers_mod, pil_mod, _ = _build_isolation_mock_cuda_stack(
            render_fn=_render_refined_rgb
        )
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                silhouette_mode="refine",
                interior_alpha_mode="preserve",
                regional_strategy="pixel",
                regional_feather_radius_px=0,
            ),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        rt = GpuServerRuntime(engine, quiet=True)
        rt.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), rt)
        host, port = srv.server_address[:2]
        url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # 1) #70 refine ONLY (`interior_alpha_mode="preserve"`)
            st_ref_only, _, b_ref_only = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="diff-70-only",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="preserve",
                ),
            )
            self.assertEqual(st_ref_only, 200)
            resp_70 = parse_generate_response(b_ref_only)
            self.assertEqual(resp_70.applied_settings["silhouette_mode"], "refine")
            self.assertEqual(resp_70.applied_settings["interior_alpha_mode"], "preserve")
            self.assertFalse(resp_70.applied_settings["interior_alpha_applied"])

            # 2) #70 refine + #77 interior translucency (`interior_alpha_mode="auto"`)
            st_both, _, b_both = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="diff-70-plus-77",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="auto",
                ),
            )
            self.assertEqual(st_both, 200, f"Unexpected error: {b_both}")
            resp_both = parse_generate_response(b_both)
            self.assertEqual(resp_both.applied_settings["silhouette_mode"], "refine")
            self.assertEqual(resp_both.applied_settings["interior_alpha_mode"], "auto")
            self.assertTrue(resp_both.applied_settings["interior_alpha_applied"])

            # Lace interior holes punched cleanly to (0, 0, 0, 0)
            for x, y in lace_holes:
                self.assertEqual(resp_both.image.get_pixel(x, y), (0, 0, 0, 0))
            # 1px white highlights stay opaque
            for x, y in lace_highlights:
                self.assertEqual(resp_both.image.get_pixel(x, y)[3], 255)
            # Tinted glass interior is semi-transparent
            glass_alphas = [resp_both.image.get_pixel(x, y)[3] for x, y in glass_interior]
            self.assertTrue(all(30 <= a <= 215 for a in glass_alphas))
            # Opaque wood: #77 causes 0 changed pixels vs #70-only AND interior stays 100% opaque (0 holes!)
            self.assertEqual(
                _diff_pixels_in_mask(resp_both.image, resp_70.image, masks["mat_wood"]),
                0,
            )
            wood_interior_non_opaque = sum(
                1
                for x, y in wood_coords
                if (6 <= x <= 25 and 10 <= y <= 53) and resp_both.image.get_pixel(x, y)[3] != 255
            )
            self.assertEqual(wood_interior_non_opaque, 0)

            # Exterior #70 feathered pixels on top edge (y=7) are NOT double-attenuated!
            for x in range(34, 62):
                a_70 = resp_70.image.get_pixel(x, 7)[3]
                a_both = resp_both.image.get_pixel(x, 7)[3]
                if 1 <= a_70 <= 254:
                    self.assertEqual(a_both, a_70)

            # Multi-background fringe cleanliness across white, dark slate, and green
            fringe_lace = check_multi_background_fringe(
                resp_both.image,
                masks["mat_lace"],
                backdrop_rgb=(255, 255, 255),
            )
            self.assertTrue(fringe_lace["passed"], f"Lace fringe failed: {fringe_lace}")
            self.assertEqual(fringe_lace["non_canonical_transparent_pixels"], 0)
            self.assertEqual(fringe_lace["max_transparent_bleed"], 0.0)

            # 3) Lasso outside invariance on Diffusers refine + interior_alpha="auto"
            lasso = _make_rect_mask(96, 64, 32, 8, 92, 56)
            st_lo, _, b_lo = _http_request(
                url,
                "POST",
                "/generate",
                body=self._build_translucency_payload(
                    request_id="diff-70-77-lasso",
                    image=img,
                    masks=masks,
                    interior_alpha_mode="auto",
                    region_mask_weights=lasso,
                ),
            )
            self.assertEqual(st_lo, 200)
            resp_lo = parse_generate_response(b_lo)
            self.assertEqual(_diff_pixels_outside_mask(resp_lo.image, img, lasso), 0)
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()


if __name__ == "__main__":
    unittest.main()
