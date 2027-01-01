"""End-to-end and unit performance regression tests for Issue #149:
Resident IP-Adapter O(1) UNet processor swap, bounded-memory `ip_adapter_image_embeds` LRU cache,
single-material pass-count audit, `--preload-ip-adapter` opt-in startup preload, and granular timings.

Covers:
1. 12 repeated reference strokes: `load_ip_adapter` called AT MOST ONCE (`ip_adapter_load_count == 1`),
   `unload_ip_adapter` called 0 times, `prepare_ip_adapter_image_embeds` called ONCE (11/12 cache hits),
   and reference-free requests execute exact original `base_attn_processors` with 0.000 leak.
2. Reference replacement, CFG switch (`do_cfg`), and clearing: clean cache miss on change and
   0 residual influence after clear.
3. Strict LRU cache eviction bounds (`max_entries` & `max_bytes`) plus automatic cache release &
   UNet detach on `POST /stream/reset`, mid-flight HTTP cancellation (409), and CUDA OOM (503).
4. Single-material + 1-reference pass-count audit: anti-aliased brush edges run 1 pass (not 2),
   while genuinely unassigned pixels with a distinct per-material ref still isolate in 2 passes.
5. Multi-material isolation (2 distinct per-material refs + 1 unreferenced sibling + unassigned):
   1 total `load_ip_adapter`, 0 cross-material bleed, and full cache hits on repeated strokes.
6. Opt-in `--preload-ip-adapter` CLI flag (default False): eliminates first-reference load spike
   while leaving startup reference-free path detached on exact `base_attn_processors`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import (
    AssetInkGpuServer,
    GpuServerRuntime,
    build_arg_parser,
    create_engine_from_config,
)
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.material_reference import build_ip_adapter_scale, MaterialReferenceSpec
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import parse_generate_request, parse_generate_response


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | bytes | None = None,
    timeout: float = 20.0,
) -> tuple[int, dict[str, str], Any]:
    url = base_url.rstrip("/") + path
    headers: dict[str, str] = {}
    data: bytes | None = None
    if isinstance(body, bytes):
        data = body
    elif body is not None:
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


def _make_swatch_b64(
    rgba: tuple[int, int, int, int],
    *,
    width: int = 64,
    height: int = 64,
    accent: tuple[int, int, int, int] | None = None,
) -> str:
    buf = bytearray(bytes(rgba) * (width * height))
    if accent is not None:
        buf[0:4] = bytes(accent)
    return RgbaImage(width=width, height=height, pixels=bytes(buf)).to_base64()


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


def _diff_pixels_in_mask(img_a: RgbaImage, img_b: RgbaImage, mask_weights: bytes) -> int:
    changed = 0
    for idx, mw in enumerate(mask_weights):
        if mw == 0:
            continue
        off = idx * 4
        if img_a.pixels[off : off + 4] != img_b.pixels[off : off + 4]:
            changed += 1
    return changed


class _FrozenConfig(dict):
    """Simulates Diffusers FrozenDict that blocks direct item assignment."""

    def __setitem__(self, key: Any, value: Any) -> None:
        raise TypeError("FrozenConfig does not support direct item assignment; use register_to_config")

    def _internal_set(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)


class _MockTensor:
    """Lightweight GPU tensor stub with real `.element_size()` / `.nelement()` byte accounting."""

    def __init__(
        self,
        tag: str,
        *,
        num_elements: int = 2048,
        elem_size: int = 2,
        device: str = "cuda:0",
        dtype: str = "bf16",
    ) -> None:
        self.tag = tag
        self._num_elements = num_elements
        self._elem_size = elem_size
        self.device = device
        self.dtype = dtype
        self.to_calls = 0

    def element_size(self) -> int:
        return self._elem_size

    def nelement(self) -> int:
        return self._num_elements

    def to(self, device: Any = None, dtype: Any = None) -> "_MockTensor":
        self.to_calls += 1
        if device is not None:
            self.device = str(device)
        if dtype is not None:
            self.dtype = str(dtype)
        return self


class _MockModule:
    """Tracks `.to(...)` calls so tests verify zero redundant GPU copies."""

    def __init__(self, name: str, *, device: str = "cpu", dtype: str = "fp32") -> None:
        self.name = name
        self.device = device
        self.dtype = dtype
        self.to_calls = 0

    def to(self, device: Any = None, dtype: Any = None) -> "_MockModule":
        self.to_calls += 1
        if device is not None:
            self.device = str(device)
        if dtype is not None:
            self.dtype = str(dtype)
        return self


class _FullFidelityMockUNet:
    """Simulates real Diffusers `UNet2DConditionModel` processor & projection contracts.

    Critically: `set_attn_processor(dict_procs)` pops entries out of the passed dict
    just like real Diffusers `UNet2DConditionModel.set_attn_processor`!
    """

    def __init__(self) -> None:
        self.dtype = "bf16"
        self.base_procs: dict[str, _MockModule] = {
            "down_blocks.1.attentions.0.attn2.processor": _MockModule(
                "base_down1", device="cuda:0", dtype="bf16"
            ),
            "mid_block.attentions.0.attn2.processor": _MockModule(
                "base_mid", device="cuda:0", dtype="bf16"
            ),
            "up_blocks.0.attentions.0.attn2.processor": _MockModule(
                "base_up0", device="cuda:0", dtype="bf16"
            ),
        }
        self._procs: dict[str, Any] = dict(self.base_procs)
        self.encoder_hid_proj: Any = None
        self.config = _FrozenConfig(encoder_hid_dim_type=None)
        self.set_attn_processor_calls = 0

    @property
    def attn_processors(self) -> dict[str, Any]:
        return dict(self._procs)

    def register_to_config(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            self.config._internal_set(k, v)

    def set_attn_processor(self, processor: dict[str, Any]) -> None:
        self.set_attn_processor_calls += 1
        if len(processor) != len(self._procs):
            raise ValueError(
                f"Expected {len(self._procs)} attn processors, got {len(processor)}"
            )
        new_procs: dict[str, Any] = {}
        for key in list(self._procs.keys()):
            # Real Diffusers mutates the caller's dict via `.pop(...)`!
            new_procs[key] = processor.pop(key)
        self._procs = new_procs


def _build_full_fidelity_diffusers_stack(
    *,
    load_ip_delay_s: float = 0.0,
    encode_ip_delay_s: float = 0.0,
    step_delay_s: float = 0.0,
    oom_on_call: int | None = None,
    embed_num_elements: int = 2048,
    embed_elem_size: int = 2,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build a full-fidelity mocked Diffusers SDXL stack supporting resident UNet swap + embed cache."""
    state: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "load_ip_adapter_calls": [],
        "unload_ip_adapter_calls": 0,
        "prepare_embeds_calls": [],
        "set_scale_calls": [],
        "pipe_to_calls": 0,
        "pipe_calls": [],
        "empty_cache_calls": 0,
        "interrupt_seen": False,
        "pipe_ref": None,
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

    class FakeNoGrad:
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
        device=lambda d: str(d),
        cuda=fake_cuda,
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False))
        ),
        Generator=FakeGenerator,
        inference_mode=FakeNoGrad,
        no_grad=FakeNoGrad,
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

    class _FullFidelitySdxlIpPipe:
        def __init__(self) -> None:
            self.scheduler = _sched_cls("euler")()
            self.unet = _FullFidelityMockUNet()
            self.image_encoder: _MockModule | None = None
            self._commit_hash = "fake-sdxl-149-resident"
            self._interrupt = False
            self.current_scale: Any = None
            self.ip_procs_snapshot: dict[str, _MockModule] = {}
            self.ip_proj_snapshot: _MockModule | None = None
            state["pipe_ref"] = self

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "_FullFidelitySdxlIpPipe":
            state["from_pretrained_calls"] += 1
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "_FullFidelitySdxlIpPipe":
            state["pipe_to_calls"] += 1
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

        def load_ip_adapter(
            self,
            repo: str,
            *,
            subfolder: str = "",
            weight_name: str = "",
            local_files_only: bool = False,
            low_cpu_mem_usage: bool = False,
        ) -> None:
            if load_ip_delay_s > 0:
                time.sleep(load_ip_delay_s)
            state["load_ip_adapter_calls"].append(
                {
                    "repo": repo,
                    "subfolder": subfolder,
                    "weight_name": weight_name,
                    "local_files_only": local_files_only,
                    "low_cpu_mem_usage": low_cpu_mem_usage,
                }
            )
            self.image_encoder = _MockModule("clip_vision_encoder", device="cpu", dtype="fp32")
            ip_proj = _MockModule("ip_encoder_hid_proj", device="cpu", dtype="fp32")
            ip_procs = {
                k: _MockModule(f"ip_{k}", device="cpu", dtype="fp32")
                for k in self.unet.base_procs
            }
            self.unet.encoder_hid_proj = ip_proj
            self.unet.register_to_config(encoder_hid_dim_type="ip_image_proj")
            self.unet.set_attn_processor(dict(ip_procs))
            self.ip_procs_snapshot = dict(ip_procs)
            self.ip_proj_snapshot = ip_proj

        def set_ip_adapter_scale(self, scale: Any) -> None:
            self.current_scale = scale
            state["set_scale_calls"].append(scale)

        def unload_ip_adapter(self) -> None:
            state["unload_ip_adapter_calls"] += 1
            self.image_encoder = None
            self.unet.encoder_hid_proj = None
            self.unet.register_to_config(encoder_hid_dim_type=None)
            self.unet.set_attn_processor(dict(self.unet.base_procs))
            self.current_scale = None

        def prepare_ip_adapter_image_embeds(
            self,
            ip_adapter_image: Any,
            ip_adapter_image_embeds: Any,
            device: Any,
            num_images_per_prompt: int,
            do_classifier_free_guidance: bool,
        ) -> list[_MockTensor]:
            # Must be called only while IP-Adapter projection is attached, just like real Diffusers!
            if self.unet.encoder_hid_proj is None:
                raise RuntimeError("prepare_ip_adapter_image_embeds called while encoder_hid_proj is None")
            if encode_ip_delay_s > 0:
                time.sleep(encode_ip_delay_s)
            raw_bytes = ip_adapter_image.tobytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
            state["prepare_embeds_calls"].append(
                {
                    "digest": digest,
                    "first_rgb": tuple(raw_bytes[:3]),
                    "device": str(device),
                    "num_images_per_prompt": num_images_per_prompt,
                    "do_cfg": do_classifier_free_guidance,
                }
            )
            tensor = _MockTensor(
                tag=f"{digest}|cfg={int(do_classifier_free_guidance)}|rgb={tuple(raw_bytes[:3])}",
                num_elements=embed_num_elements,
                elem_size=embed_elem_size,
                device=str(device),
                dtype="bf16",
            )
            return [tensor]

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePilImage,
            strength: float = 0.55,
            num_inference_steps: int = 5,
            guidance_scale: float = 1.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
            ip_adapter_image: FakePilImage | None = None,
            ip_adapter_image_embeds: list[_MockTensor] | None = None,
        ) -> Any:
            # Enforce exact real-Diffusers contracts!
            if ip_adapter_image is not None and ip_adapter_image_embeds is not None:
                raise ValueError("Provide either ip_adapter_image or ip_adapter_image_embeds, not both")

            ip_active_on_unet = (
                self.unet.encoder_hid_proj is not None
                and self.unet.config.get("encoder_hid_dim_type") == "ip_image_proj"
            )
            if ip_active_on_unet and ip_adapter_image is None and ip_adapter_image_embeds is None:
                raise ValueError("image_embeds should be passed in added_cond_kwargs when IP-Adapter is attached")

            # Mutate the passed list with `.pop()` to prove cache protects against list mutation!
            embed_tag: str | None = None
            if ip_adapter_image_embeds is not None:
                embed_obj = ip_adapter_image_embeds.pop(0)
                embed_tag = embed_obj.tag

            base_active = all(
                self.unet.attn_processors[k] is self.unet.base_procs[k]
                for k in self.unet.base_procs
            )
            call_num = len(state["pipe_calls"]) + 1
            state["pipe_calls"].append(
                {
                    "call_num": call_num,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "guidance_scale": guidance_scale,
                    "ip_active_on_unet": ip_active_on_unet,
                    "base_procs_active": base_active,
                    "has_ip_image": ip_adapter_image is not None,
                    "has_ip_embeds": embed_tag is not None,
                    "embed_tag": embed_tag,
                    "scale": copy.deepcopy(self.current_scale),
                }
            )

            if oom_on_call is not None and call_num == oom_on_call:
                raise FakeOutOfMemoryError("Simulated CUDA OOM during reference stroke")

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

            # Deterministic RGB output conditioned ONLY on active UNet state + embeds + prompt + seed
            cond_key = f"{prompt}|{negative_prompt}|{generator.seed if generator else 0}"
            if ip_active_on_unet and embed_tag is not None:
                cond_key += f"|ip={embed_tag}|scale={self.current_scale}"
            sig = hashlib.sha256(cond_key.encode("utf-8")).digest()
            sr, sg, sb = (sig[0] % 41) - 20, (sig[1] % 41) - 20, (sig[2] % 41) - 20
            src = image.tobytes()
            out = bytearray(len(src))
            for i in range(0, len(src), 3):
                out[i] = max(0, min(255, src[i] + sr))
                out[i + 1] = max(0, min(255, src[i + 1] + sg))
                out[i + 2] = max(0, min(255, src[i + 2] + sb))
            return types.SimpleNamespace(images=[FakePilImage("RGB", image.size, bytes(out))])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=_FullFidelitySdxlIpPipe,
        EulerDiscreteScheduler=_sched_cls("euler"),
        EulerAncestralDiscreteScheduler=_sched_cls("euler_a"),
        DPMSolverMultistepScheduler=_sched_cls("dpmpp_2m"),
        DDIMScheduler=_sched_cls("ddim"),
        LCMScheduler=_sched_cls("lcm"),
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil, state


def _make_single_stroke_canvas(
    width: int = 64,
    height: int = 64,
    *,
    stroke_index: int = 0,
    antialiased: bool = False,
) -> tuple[RgbaImage, bytes]:
    """Create a canvas with a painted 1-material stroke (optionally with soft AA edges)."""
    px = bytearray(width * height * 4)
    mask = bytearray(width * height)
    x0, x1 = 12, 48 + (stroke_index % 6)
    y0, y1 = 12, 48
    for y in range(y0, y1):
        for x in range(x0, x1):
            idx = y * width + x
            on_edge = antialiased and (x in (x0, x1 - 1) or y in (y0, y1 - 1))
            alpha = 140 if on_edge else 255
            off = idx * 4
            px[off : off + 4] = bytes((140 + (stroke_index % 15), 95, 50, alpha))
            mask[idx] = alpha
    return RgbaImage(width=width, height=height, pixels=bytes(px)), bytes(mask)


def _make_three_material_canvas(
    width: int = 64,
    height: int = 64,
) -> tuple[RgbaImage, dict[str, bytes], bytes]:
    px = bytearray(width * height * 4)
    for y in range(8, 56):
        for x in range(4, 62):
            off = (y * width + x) * 4
            if x < 22:
                px[off : off + 4] = bytes((139, 90, 43, 255))
            elif x < 40:
                px[off : off + 4] = bytes((176, 184, 193, 255))
            elif x < 58:
                px[off : off + 4] = bytes((255, 212, 212, 255))
            else:
                px[off : off + 4] = bytes((95, 125, 155, 255))
    img = RgbaImage(width=width, height=height, pixels=bytes(px))
    masks = {
        "mat_wood": _make_rect_mask(width, height, 4, 8, 22, 56),
        "mat_metal": _make_rect_mask(width, height, 22, 8, 40, 56),
        "mat_lace": _make_rect_mask(width, height, 40, 8, 58, 56),
    }
    unassigned = _make_rect_mask(width, height, 58, 8, 62, 56)
    return img, masks, unassigned


class TestIpAdapterResidentCacheAndPerf(unittest.TestCase):
    def _start_server(
        self,
        *,
        cfg: InferenceEngineConfig | None = None,
        preload_ip_adapter: bool = False,
        max_entries: int = 16,
        max_bytes: int = 64 * 1024 * 1024,
        load_ip_delay_s: float = 0.0,
        encode_ip_delay_s: float = 0.0,
        step_delay_s: float = 0.0,
        oom_on_call: int | None = None,
        embed_num_elements: int = 2048,
        embed_elem_size: int = 2,
        log_sink: Any = None,
        quiet: bool = True,
    ) -> tuple[
        AssetInkGpuServer,
        GpuServerRuntime,
        DiffusersInferenceEngine,
        str,
        dict[str, Any],
    ]:
        torch_mod, diffusers_mod, pil_mod, state = _build_full_fidelity_diffusers_stack(
            load_ip_delay_s=load_ip_delay_s,
            encode_ip_delay_s=encode_ip_delay_s,
            step_delay_s=step_delay_s,
            oom_on_call=oom_on_call,
            embed_num_elements=embed_num_elements,
            embed_elem_size=embed_elem_size,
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
            preload_ip_adapter=preload_ip_adapter,
            ip_adapter_embed_cache_max_entries=max_entries,
            ip_adapter_embed_cache_max_bytes=max_bytes,
        )
        runtime = GpuServerRuntime(engine, log_sink=log_sink, quiet=quiet)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, runtime, engine, f"http://{host}:{port}", state

    def _stop_server(self, srv: AssetInkGpuServer, runtime: GpuServerRuntime) -> None:
        srv.shutdown()
        srv.server_close()
        runtime.shutdown()

    def test_01_twelve_repeated_reference_strokes_load_once_and_hit_embed_cache_11_of_12(self) -> None:
        logs: list[str] = []
        srv, rt, engine, url, state = self._start_server(
            load_ip_delay_s=0.04,
            encode_ip_delay_s=0.02,
            log_sink=logs.append,
            quiet=False,
        )
        try:
            pipe = state["pipe_ref"]
            assert pipe is not None
            pipe_to_after_startup = state["pipe_to_calls"]

            base_img, base_mask = _make_single_stroke_canvas(stroke_index=0)
            ref_a_b64 = _make_swatch_b64((220, 80, 30, 255), accent=(250, 200, 120, 255))

            # 1) Reference-free baseline executes exact original base_attn_processors
            st0, _, b0 = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "perf-noref-before",
                    "layer_id": "layer_01",
                    "edit_revision": 1,
                    "mode": "preview",
                    "image_png_base64": base_img.to_base64(),
                    "global_prompt": "stylized cedar wood prop",
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st0, 200)
            resp0 = parse_generate_response(b0)
            self.assertEqual(len(state["load_ip_adapter_calls"]), 0)
            self.assertEqual(state["pipe_calls"][0]["base_procs_active"], True)
            self.assertEqual(state["pipe_calls"][0]["ip_active_on_unet"], False)
            self.assertEqual(b0["timings"]["ip_adapter_load_count"], 0)
            self.assertEqual(b0["timings"]["ip_adapter_cache_hit"], 0)
            self.assertEqual(b0["timings"]["ip_adapter_load_ms"], 0.0)
            self.assertEqual(b0["timings"]["generation_pass_count"], 1)

            # 2) 12 repeated strokes with the SAME reference image
            stroke_timings: list[dict[str, Any]] = []
            for idx in range(12):
                stroke_img, _ = _make_single_stroke_canvas(stroke_index=idx)
                st, _, body = _http_request(
                    url,
                    "POST",
                    "/generate",
                    body={
                        "request_id": f"perf-ref-stroke-{idx + 1}",
                        "layer_id": "layer_01",
                        "edit_revision": idx + 2,
                        "mode": "preview",
                        "image_png_base64": stroke_img.to_base64(),
                        "global_prompt": "stylized cedar wood prop",
                        "reference_image": {
                            "image_png_base64": ref_a_b64,
                            "mode": "style",
                            "weight": 0.65,
                        },
                        "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                    },
                )
                self.assertEqual(st, 200, f"Stroke {idx + 1} failed: {body}")
                parse_generate_response(body)
                stroke_timings.append(body["timings"])

            # Core #149 invariants across all 12 strokes!
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)
            self.assertTrue(state["load_ip_adapter_calls"][0]["low_cpu_mem_usage"])
            self.assertEqual(state["unload_ip_adapter_calls"], 0)
            self.assertEqual(engine.ip_adapter_load_count, 1)
            # No redundant full-pipeline pipe.to(...) copy during IP-Adapter load!
            self.assertEqual(state["pipe_to_calls"], pipe_to_after_startup)
            # Newly loaded image_encoder & encoder_hid_proj were moved ONCE to cuda/bf16
            self.assertEqual(pipe.image_encoder.to_calls, 1)
            self.assertEqual(pipe.image_encoder.device, "cuda")
            self.assertEqual(pipe.image_encoder.dtype, "bf16")
            self.assertEqual(pipe.ip_proj_snapshot.to_calls, 1)
            # prepare_ip_adapter_image_embeds called strictly ONCE for 12 identical strokes!
            self.assertEqual(len(state["prepare_embeds_calls"]), 1)

            # Stroke #1: cold load + cache miss
            t_first = stroke_timings[0]
            self.assertGreaterEqual(t_first["ip_adapter_load_ms"], 30.0)
            self.assertGreaterEqual(t_first["ip_adapter_encode_ms"], 15.0)
            self.assertEqual(t_first["ip_adapter_cache_hit"], 0)
            self.assertEqual(t_first["ip_adapter_load_count"], 1)
            self.assertEqual(t_first["ip_adapter_embed_cache_entries"], 1)
            self.assertEqual(t_first["ip_adapter_embed_cache_bytes"], 2048 * 2)
            self.assertEqual(t_first["generation_pass_count"], 1)

            # Strokes #2..#12: 11/12 cache hits, 0.0 load_ms, negligible encode_ms!
            for idx in range(1, 12):
                tm = stroke_timings[idx]
                self.assertEqual(tm["ip_adapter_load_ms"], 0.0, f"Stroke {idx + 1} reloaded!")
                self.assertEqual(tm["ip_adapter_cache_hit"], 1, f"Stroke {idx + 1} missed cache!")
                self.assertLess(tm["ip_adapter_encode_ms"], 10.0)
                self.assertEqual(tm["ip_adapter_load_count"], 1)
                self.assertEqual(tm["ip_adapter_embed_cache_entries"], 1)
                self.assertEqual(tm["ip_adapter_embed_cache_bytes"], 4096)
                self.assertEqual(tm["generation_pass_count"], 1)
                self.assertGreaterEqual(tm["ip_adapter_attach_ms"], 0.0)
                self.assertGreaterEqual(tm["ip_adapter_detach_ms"], 0.0)

            # Confirm pipe received ONLY ip_adapter_image_embeds (never raw ip_adapter_image)
            for call_rec in state["pipe_calls"][1:13]:
                self.assertTrue(call_rec["ip_active_on_unet"])
                self.assertTrue(call_rec["has_ip_embeds"])
                self.assertFalse(call_rec["has_ip_image"])

            # Immediately after reference strokes, UNet is detached back to EXACT base_attn_processors
            for key, base_proc in pipe.unet.base_procs.items():
                self.assertIs(pipe.unet.attn_processors[key], base_proc)
            self.assertIsNone(pipe.unet.encoder_hid_proj)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))

            # 3) Reference-free follow-up matches baseline bit-for-bit (0.000 leak!)
            st_post, _, b_post = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "perf-noref-after",
                    "layer_id": "layer_01",
                    "edit_revision": 20,
                    "mode": "preview",
                    "image_png_base64": base_img.to_base64(),
                    "global_prompt": "stylized cedar wood prop",
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st_post, 200)
            resp_post = parse_generate_response(b_post)
            self.assertEqual(resp_post.image.pixels, resp0.image.pixels)
            self.assertTrue(state["pipe_calls"][-1]["base_procs_active"])
            self.assertFalse(state["pipe_calls"][-1]["ip_active_on_unet"])
            self.assertEqual(b_post["timings"]["ip_adapter_load_ms"], 0.0)
            self.assertEqual(b_post["timings"]["ip_adapter_attach_ms"], 0.0)
            self.assertEqual(b_post["timings"]["ip_adapter_encode_ms"], 0.0)
            self.assertEqual(b_post["timings"]["ip_adapter_detach_ms"], 0.0)

            # Confirm structured server logs include granular timings and zero Base64
            joined = "\n".join(logs)
            self.assertIn("ip_adapter_cache_hit", joined)
            self.assertIn("ip_adapter_embed_cache_bytes", joined)
            self.assertIn("generation_pass_count", joined)
            self.assertNotIn(ref_a_b64[:24], joined)

            # 4) Direct DiffusersInferenceEngine.generate() call also exposes full `result.timings`
            direct_req = parse_generate_request(
                {
                    "request_id": "perf-direct-engine-call",
                    "layer_id": "layer_01",
                    "edit_revision": 21,
                    "mode": "preview",
                    "image_png_base64": base_img.to_base64(),
                    "global_prompt": "stylized cedar wood prop",
                    "reference_image": {
                        "image_png_base64": ref_a_b64,
                        "mode": "style",
                        "weight": 0.65,
                    },
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
                rt.capabilities,
            )
            direct_out = engine.generate(direct_req, cancel_event=threading.Event())
            for required_key in (
                "ip_adapter_load_ms",
                "ip_adapter_attach_ms",
                "ip_adapter_encode_ms",
                "ip_adapter_detach_ms",
                "ip_adapter_cache_hit",
                "ip_adapter_load_count",
                "ip_adapter_embed_cache_entries",
                "ip_adapter_embed_cache_bytes",
                "generation_pass_count",
            ):
                self.assertIn(required_key, direct_out.timings)
            self.assertEqual(direct_out.timings["ip_adapter_load_ms"], 0.0)
            self.assertEqual(direct_out.timings["ip_adapter_cache_hit"], 1)
            self.assertEqual(direct_out.timings["ip_adapter_load_count"], 1)
            self.assertEqual(direct_out.timings["ip_adapter_embed_cache_entries"], 1)
            self.assertEqual(direct_out.timings["ip_adapter_embed_cache_bytes"], 4096)
            self.assertEqual(direct_out.timings["generation_pass_count"], 1)
        finally:
            self._stop_server(srv, rt)

    def test_02_replace_clear_and_cfg_switch_miss_cleanly_with_zero_residual_influence(self) -> None:
        srv, rt, engine, url, state = self._start_server()
        try:
            img, _ = _make_single_stroke_canvas(stroke_index=0)
            ref_a_b64 = _make_swatch_b64((230, 60, 40, 255))
            ref_b_b64 = _make_swatch_b64((30, 120, 240, 255))

            def _gen(
                req_id: str,
                *,
                ref_b64: str | None,
                guidance_scale: float = 1.5,
            ) -> tuple[RgbaImage, dict[str, Any]]:
                payload: dict[str, Any] = {
                    "request_id": req_id,
                    "layer_id": "layer_01",
                    "edit_revision": 1,
                    "mode": "preview",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "stylized wood",
                    "settings": {
                        "steps": 5,
                        "strength": 0.6,
                        "guidance_scale": guidance_scale,
                        "seed": 42,
                    },
                }
                if ref_b64 is not None:
                    payload["reference_image"] = {
                        "image_png_base64": ref_b64,
                        "mode": "style",
                        "weight": 0.7,
                    }
                st, _, body = _http_request(url, "POST", "/generate", body=payload)
                self.assertEqual(st, 200, f"{req_id}: {body}")
                return parse_generate_response(body).image, body

            base_out, _ = _gen("rc-base", ref_b64=None)
            out_a1, body_a1 = _gen("rc-a1", ref_b64=ref_a_b64)
            out_a2, body_a2 = _gen("rc-a2", ref_b64=ref_a_b64)
            out_b, body_b = _gen("rc-b", ref_b64=ref_b_b64)
            out_b_nocfg, body_b_nocfg = _gen("rc-b-nocfg", ref_b64=ref_b_b64, guidance_scale=1.0)
            out_cleared, body_cleared = _gen("rc-cleared", ref_b64=None)

            self.assertEqual(body_a1["timings"]["ip_adapter_cache_hit"], 0)
            self.assertEqual(body_a2["timings"]["ip_adapter_cache_hit"], 1)
            self.assertEqual(out_a1.pixels, out_a2.pixels)
            self.assertNotEqual(out_a1.pixels, base_out.pixels)

            # Replacing A -> B misses cache cleanly without reloading IP-Adapter weights!
            self.assertEqual(body_b["timings"]["ip_adapter_cache_hit"], 0)
            self.assertEqual(body_b["timings"]["ip_adapter_load_count"], 1)
            self.assertEqual(body_b["timings"]["ip_adapter_embed_cache_entries"], 2)
            self.assertNotEqual(out_b.pixels, out_a1.pixels)

            # Switching do_cfg (guidance_scale 1.5 -> 1.0) separates cache key cleanly!
            self.assertEqual(body_b_nocfg["timings"]["ip_adapter_cache_hit"], 0)
            self.assertEqual(body_b_nocfg["timings"]["ip_adapter_embed_cache_entries"], 3)
            self.assertEqual(len(state["prepare_embeds_calls"]), 3)
            self.assertFalse(state["prepare_embeds_calls"][-1]["do_cfg"])

            # Clearing reference reverts bit-for-bit to reference-free baseline (0 residual leak!)
            self.assertEqual(out_cleared.pixels, base_out.pixels)
            self.assertEqual(body_cleared["timings"]["ip_adapter_load_count"], 1)
            self.assertEqual(state["unload_ip_adapter_calls"], 0)
        finally:
            self._stop_server(srv, rt)

    def test_03_cache_eviction_bounds_and_cleanup_on_reset_cancel_oom(self) -> None:
        # Part A: Bounded max_entries=3 & max_bytes=10_000 (each embed is 4096 bytes -> max 2 fit!)
        srv, rt, engine, url, state = self._start_server(
            max_entries=3,
            max_bytes=10_000,
            embed_num_elements=2048,
            embed_elem_size=2,  # 4096 bytes/entry -> at most 2 entries fit under 10_000 bytes!
        )
        try:
            img, _ = _make_single_stroke_canvas(stroke_index=0)
            for i in range(6):
                ref_b64 = _make_swatch_b64((20 + i * 35, 80, 180 - i * 20, 255))
                st, _, body = _http_request(
                    url,
                    "POST",
                    "/generate",
                    body={
                        "request_id": f"evict-{i}",
                        "layer_id": "layer_01",
                        "edit_revision": i + 1,
                        "mode": "preview",
                        "image_png_base64": img.to_base64(),
                        "global_prompt": "stylized wood",
                        "reference_image": {
                            "image_png_base64": ref_b64,
                            "mode": "style",
                            "weight": 0.6,
                        },
                        "settings": {"steps": 4, "strength": 0.5, "guidance_scale": 1.5, "seed": 42},
                    },
                )
                self.assertEqual(st, 200)
                self.assertLessEqual(body["timings"]["ip_adapter_embed_cache_entries"], 2)
                self.assertLessEqual(body["timings"]["ip_adapter_embed_cache_bytes"], 10_000)
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)

            # POST /stream/reset clears reference embed cache while keeping weights resident
            sr, _, br = _http_request(url, "POST", "/stream/reset", body={"reason": "project_switch"})
            self.assertEqual(sr, 200)
            self.assertEqual(br["status"], "reset")
            self.assertEqual(br["cleared_reference_cache_entries"], 2)
            self.assertEqual(engine.ip_adapter_manager.embed_cache.entry_count, 0)
            self.assertEqual(engine.ip_adapter_manager.embed_cache.total_bytes, 0)
            self.assertEqual(engine.ip_adapter_load_count, 1)
        finally:
            self._stop_server(srv, rt)

        # Part B: Mid-flight HTTP cancellation releases cache & restores exact base_attn_processors
        srv_c, rt_c, eng_c, url_c, st_c = self._start_server(step_delay_s=0.05)
        try:
            pipe_c = st_c["pipe_ref"]
            assert pipe_c is not None
            img, _ = _make_single_stroke_canvas(stroke_index=0)
            ref_b64 = _make_swatch_b64((200, 100, 50, 255))
            payload_c = {
                "request_id": "cancel-ref-midflight",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "finish",
                "image_png_base64": img.to_base64(),
                "global_prompt": "stylized wood",
                "reference_image": {"image_png_base64": ref_b64, "mode": "style", "weight": 0.6},
                "settings": {"steps": 16, "strength": 0.75, "guidance_scale": 7.0, "seed": 42},
            }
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
            for _ in range(60):
                if len(st_c["pipe_calls"]) >= 1:
                    break
                time.sleep(0.01)
            time.sleep(0.06)
            cst, _, _ = _http_request(url_c, "POST", "/jobs/cancel-ref-midflight/cancel", body={})
            self.assertEqual(cst, 200)
            th.join(timeout=5.0)
            self.assertEqual(box["status"], 409)
            self.assertEqual(box["body"]["error_code"], "JOB_CANCELLED")
            # UNet detached back to exact base processors and cache cleared!
            for k, bp in pipe_c.unet.base_procs.items():
                self.assertIs(pipe_c.unet.attn_processors[k], bp)
            self.assertIsNone(pipe_c.unet.encoder_hid_proj)
            self.assertEqual(eng_c.ip_adapter_manager.embed_cache.entry_count, 0)
        finally:
            self._stop_server(srv_c, rt_c)

        # Part C: CUDA OOM detaches UNet, clears embed cache, runs empty_cache(), and recovers cleanly
        srv_o, rt_o, eng_o, url_o, st_o = self._start_server(oom_on_call=1)
        try:
            pipe_o = st_o["pipe_ref"]
            assert pipe_o is not None
            img, _ = _make_single_stroke_canvas(stroke_index=0)
            ref_b64 = _make_swatch_b64((200, 100, 50, 255))
            st_oom, _, body_oom = _http_request(
                url_o,
                "POST",
                "/generate",
                body={
                    "request_id": "oom-ref-1",
                    "layer_id": "layer_01",
                    "edit_revision": 1,
                    "mode": "preview",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "stylized wood",
                    "reference_image": {"image_png_base64": ref_b64, "mode": "style", "weight": 0.6},
                    "settings": {"steps": 4, "strength": 0.5, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st_oom, 503)
            self.assertEqual(body_oom["error_code"], "GPU_OUT_OF_MEMORY")
            self.assertGreaterEqual(st_o["empty_cache_calls"], 1)
            for k, bp in pipe_o.unet.base_procs.items():
                self.assertIs(pipe_o.unet.attn_processors[k], bp)
            self.assertIsNone(pipe_o.unet.encoder_hid_proj)
            self.assertEqual(eng_o.ip_adapter_manager.embed_cache.entry_count, 0)

            # Follow-up reference-free request succeeds with exact base UNet path
            st_rec, _, _ = _http_request(
                url_o,
                "POST",
                "/generate",
                body={
                    "request_id": "oom-recover-noref",
                    "layer_id": "layer_01",
                    "edit_revision": 2,
                    "mode": "preview",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "stylized wood",
                    "settings": {"steps": 4, "strength": 0.5, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st_rec, 200)
            self.assertTrue(st_o["pipe_calls"][-1]["base_procs_active"])
        finally:
            self._stop_server(srv_o, rt_o)

    def test_04_single_material_with_antialiased_edges_runs_single_pass_not_two(self) -> None:
        srv, rt, _, url, state = self._start_server()
        try:
            ref_b64 = _make_swatch_b64((210, 90, 40, 255))

            # 1) 1 material covering entire painted stroke WITH anti-aliased edges (0 < mask == alpha < 255)
            aa_img, aa_mask = _make_single_stroke_canvas(stroke_index=0, antialiased=True)
            state["pipe_calls"].clear()
            st_aa, _, b_aa = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "single-mat-aa-1ref",
                    "layer_id": "layer_01",
                    "edit_revision": 1,
                    "mode": "preview",
                    "image_png_base64": aa_img.to_base64(),
                    "global_prompt": "clean game prop",
                    "materials": [
                        {
                            "id": "mat_wood",
                            "name": "Wood",
                            "prompt": "carved cedar wood",
                            "color": "#8B5A2B",
                            "opacity": 1.0,
                            "mask_png_base64": mask_weights_to_rgba_image(64, 64, aa_mask).to_base64(),
                            "reference_image": {
                                "image_png_base64": ref_b64,
                                "mode": "texture",
                                "weight": 0.75,
                            },
                        }
                    ],
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st_aa, 200, f"Unexpected error: {b_aa}")
            resp_aa = parse_generate_response(b_aa)
            # Must run 1 SINGLE pass (not 2!) and preserve exact anti-aliased input alpha!
            self.assertEqual(len(state["pipe_calls"]), 1)
            self.assertEqual(b_aa["timings"]["generation_pass_count"], 1)
            self.assertEqual(b_aa["applied_settings"]["regional_pass_count"], 1)
            self.assertEqual(b_aa["applied_settings"]["regional_conditioning_strategy"], "single_pass")
            self.assertEqual(resp_aa.image.pixels[3::4], aa_img.pixels[3::4])

            # 2) 1 material covering ONLY left half + genuinely unassigned opaque pixels on right half
            #    WITH per-material reference -> MUST STILL run 2 passes so unassigned gets 0 bleed!
            px = bytearray(64 * 64 * 4)
            for y in range(12, 52):
                for x in range(8, 56):
                    off = (y * 64 + x) * 4
                    px[off : off + 4] = bytes((140, 90, 45, 255))
            split_img = RgbaImage(64, 64, bytes(px))
            left_mask = _make_rect_mask(64, 64, 8, 12, 32, 52)
            right_unassigned = _make_rect_mask(64, 64, 32, 12, 56, 52)

            state["pipe_calls"].clear()
            st_split, _, b_split = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "single-mat-plus-unassigned",
                    "layer_id": "layer_01",
                    "edit_revision": 2,
                    "mode": "preview",
                    "image_png_base64": split_img.to_base64(),
                    "global_prompt": "clean game prop",
                    "materials": [
                        {
                            "id": "mat_wood",
                            "name": "Wood",
                            "prompt": "carved cedar wood",
                            "color": "#8B5A2B",
                            "opacity": 1.0,
                            "mask_png_base64": mask_weights_to_rgba_image(64, 64, left_mask).to_base64(),
                            "reference_image": {
                                "image_png_base64": ref_b64,
                                "mode": "texture",
                                "weight": 0.75,
                            },
                        }
                    ],
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st_split, 200)
            self.assertEqual(len(state["pipe_calls"]), 2)
            self.assertEqual(b_split["timings"]["generation_pass_count"], 2)
            self.assertTrue(state["pipe_calls"][0]["ip_active_on_unet"])
            self.assertFalse(state["pipe_calls"][1]["ip_active_on_unet"])

            # Verify unassigned right half matches a pure reference-free global pass bit-for-bit!
            st_un_ref, _, b_un_ref = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "unassigned-baseline",
                    "layer_id": "layer_01",
                    "edit_revision": 3,
                    "mode": "preview",
                    "image_png_base64": split_img.to_base64(),
                    "global_prompt": "clean game prop",
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st_un_ref, 200)
            self.assertEqual(
                _diff_pixels_in_mask(
                    parse_generate_response(b_split).image,
                    parse_generate_response(b_un_ref).image,
                    right_unassigned,
                ),
                0,
            )
        finally:
            self._stop_server(srv, rt)

    def test_05_multi_material_two_refs_plus_unreferenced_sibling_zero_cross_bleed(self) -> None:
        srv, rt, engine, url, state = self._start_server()
        try:
            img, masks, unassigned_mask = _make_three_material_canvas()
            wood_b64 = _make_swatch_b64((220, 90, 20, 255))
            metal_b64_a = _make_swatch_b64((30, 140, 240, 255))
            metal_b64_b = _make_swatch_b64((50, 220, 110, 255))

            def _make_payload(req_id: str, *, metal_b64: str | None) -> dict[str, Any]:
                mats: list[dict[str, Any]] = [
                    {
                        "id": "mat_wood",
                        "name": "Wood",
                        "prompt": "cedar wood",
                        "color": "#8B5A2B",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(64, 64, masks["mat_wood"]).to_base64(),
                        "reference_image": {
                            "image_png_base64": wood_b64,
                            "mode": "texture",
                            "weight": 0.8,
                        },
                    },
                    {
                        "id": "mat_metal",
                        "name": "Metal",
                        "prompt": "silver steel",
                        "color": "#B0B8C1",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(64, 64, masks["mat_metal"]).to_base64(),
                    },
                    {
                        "id": "mat_lace",
                        "name": "Lace",
                        "prompt": "pink floral lace",
                        "color": "#FFD4D4",
                        "opacity": 1.0,
                        "mask_png_base64": mask_weights_to_rgba_image(64, 64, masks["mat_lace"]).to_base64(),
                    },
                ]
                if metal_b64 is not None:
                    mats[1]["reference_image"] = {
                        "image_png_base64": metal_b64,
                        "mode": "style",
                        "weight": 0.6,
                    }
                return {
                    "request_id": req_id,
                    "layer_id": "layer_01",
                    "edit_revision": 1,
                    "mode": "finish",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "stylized game prop",
                    "materials": mats,
                    "settings": {"steps": 6, "strength": 0.6, "guidance_scale": 7.0, "seed": 42},
                }

            # Pass 1: wood (Ref A) + metal (Ref B1) + lace (None) + unassigned (None)
            st1, _, b1 = _http_request(url, "POST", "/generate", body=_make_payload("mm-1", metal_b64=metal_b64_a))
            self.assertEqual(st1, 200)
            resp1 = parse_generate_response(b1)
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)
            self.assertEqual(state["unload_ip_adapter_calls"], 0)
            self.assertEqual(len(state["prepare_embeds_calls"]), 2)
            self.assertEqual(b1["timings"]["generation_pass_count"], 4)
            self.assertEqual(b1["timings"]["ip_adapter_load_count"], 1)
            self.assertEqual(b1["timings"]["ip_adapter_embed_cache_entries"], 2)

            # Verify exact pass-by-pass UNet isolation
            c_wood, c_metal, c_lace, c_un = state["pipe_calls"][:4]
            self.assertTrue(c_wood["ip_active_on_unet"])
            self.assertTrue(c_metal["ip_active_on_unet"])
            self.assertNotEqual(c_wood["embed_tag"], c_metal["embed_tag"])
            self.assertEqual(
                c_wood["scale"],
                build_ip_adapter_scale(
                    MaterialReferenceSpec(RgbaImage.blank(4, 4, (220, 90, 20, 255)), "texture", 0.8),
                    method="instantstyle",
                ),
            )
            self.assertEqual(
                c_metal["scale"],
                build_ip_adapter_scale(
                    MaterialReferenceSpec(RgbaImage.blank(4, 4, (30, 140, 240, 255)), "style", 0.6),
                    method="instantstyle",
                ),
            )
            self.assertFalse(c_lace["ip_active_on_unet"])
            self.assertTrue(c_lace["base_procs_active"])
            self.assertFalse(c_un["ip_active_on_unet"])
            self.assertTrue(c_un["base_procs_active"])

            # Pass 2: Repeat identical multi-material request -> 100% cache hit on BOTH refs!
            st2, _, b2 = _http_request(url, "POST", "/generate", body=_make_payload("mm-2-repeat", metal_b64=metal_b64_a))
            self.assertEqual(st2, 200)
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)
            self.assertEqual(len(state["prepare_embeds_calls"]), 2)  # 0 new encodes!
            self.assertEqual(b2["timings"]["ip_adapter_cache_hit"], 1)
            self.assertEqual(parse_generate_response(b2).image.pixels, resp1.image.pixels)

            # Pass 3: Replace ONLY metal ref (B1 -> B2) -> 0px cross-bleed onto wood, lace, unassigned!
            st3, _, b3 = _http_request(url, "POST", "/generate", body=_make_payload("mm-3-swap-metal", metal_b64=metal_b64_b))
            self.assertEqual(st3, 200)
            resp3 = parse_generate_response(b3)
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)
            self.assertEqual(len(state["prepare_embeds_calls"]), 3)  # wood hit, metal missed!
            self.assertGreater(_diff_pixels_in_mask(resp3.image, resp1.image, masks["mat_metal"]), 0)
            self.assertEqual(_diff_pixels_in_mask(resp3.image, resp1.image, masks["mat_wood"]), 0)
            self.assertEqual(_diff_pixels_in_mask(resp3.image, resp1.image, masks["mat_lace"]), 0)
            self.assertEqual(_diff_pixels_in_mask(resp3.image, resp1.image, unassigned_mask), 0)
            self.assertEqual(engine.ip_adapter_load_count, 1)
        finally:
            self._stop_server(srv, rt)

    def test_06_preload_ip_adapter_cli_flag_and_startup_behavior(self) -> None:
        parser = build_arg_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.preload_ip_adapter, "off")
        bare_args = parser.parse_args(["--preload-ip-adapter"])
        self.assertEqual(bare_args.preload_ip_adapter, "sync")
        bg_args = parser.parse_args(["--preload-ip-adapter", "background"])
        self.assertEqual(bg_args.preload_ip_adapter, "background")
        off_args = parser.parse_args(["--preload-ip-adapter", "off"])
        self.assertEqual(off_args.preload_ip_adapter, "off")

        # create_engine_from_config forwards preload_ip_adapter cleanly
        cfg_diff = InferenceEngineConfig(backend="diffusers", device="cuda")
        eng_default = create_engine_from_config(cfg_diff)
        self.assertFalse(getattr(eng_default, "preload_ip_adapter", True))
        eng_pre = create_engine_from_config(cfg_diff, preload_ip_adapter=True)
        self.assertTrue(getattr(eng_pre, "preload_ip_adapter", False))

        # Startup with preload_ip_adapter=True loads IP-Adapter ONCE and detaches IMMEDIATELY!
        srv, rt, engine, url, state = self._start_server(
            preload_ip_adapter=True,
            load_ip_delay_s=0.03,
        )
        try:
            pipe = state["pipe_ref"]
            assert pipe is not None
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)
            self.assertEqual(engine.ip_adapter_load_count, 1)
            # Detached immediately after preload -> exact base processors active at startup!
            for key, bp in pipe.unet.base_procs.items():
                self.assertIs(pipe.unet.attn_processors[key], bp)
            self.assertIsNone(pipe.unet.encoder_hid_proj)
            self.assertIsNone(pipe.unet.config.get("encoder_hid_dim_type"))

            st_h, _, health = _http_request(url, "GET", "/health")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["ip_adapter_load_count"], 1)

            # Reference-free request runs on exact base UNet path with 0.0 load_ms
            img, _ = _make_single_stroke_canvas(stroke_index=0)
            st0, _, b0 = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "pre-noref",
                    "layer_id": "layer_01",
                    "edit_revision": 1,
                    "mode": "preview",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "stylized wood",
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st0, 200)
            self.assertTrue(state["pipe_calls"][0]["base_procs_active"])
            self.assertEqual(b0["timings"]["ip_adapter_load_ms"], 0.0)

            # FIRST reference request skips load_ip_adapter completely (`ip_adapter_load_ms == 0.0`)!
            ref_b64 = _make_swatch_b64((220, 80, 30, 255))
            st1, _, b1 = _http_request(
                url,
                "POST",
                "/generate",
                body={
                    "request_id": "pre-first-ref",
                    "layer_id": "layer_01",
                    "edit_revision": 2,
                    "mode": "preview",
                    "image_png_base64": img.to_base64(),
                    "global_prompt": "stylized wood",
                    "reference_image": {
                        "image_png_base64": ref_b64,
                        "mode": "style",
                        "weight": 0.6,
                    },
                    "settings": {"steps": 5, "strength": 0.6, "guidance_scale": 1.5, "seed": 42},
                },
            )
            self.assertEqual(st1, 200)
            self.assertEqual(b1["timings"]["ip_adapter_load_ms"], 0.0)
            self.assertEqual(b1["timings"]["ip_adapter_load_count"], 1)
            self.assertEqual(len(state["load_ip_adapter_calls"]), 1)
            self.assertEqual(state["unload_ip_adapter_calls"], 0)
        finally:
            self._stop_server(srv, rt)


if __name__ == "__main__":
    unittest.main()
