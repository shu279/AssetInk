"""Unit and integration tests for Issue #11 material, region, mode-switch, and reference inference.

Verifies:
- Dynamic loading of Issue #8 presets (`experiments/presets/mvp_inference_presets.json`)
  and `GET /capabilities` flags (`supports_negative_prompt`, `reference_image`, `regional_materials`).
- Wood/metal adjacent material prompt swap (both distinct colors and identical `#8B5A2B` color),
  interior delta vs seam/boundary bleed diagnostics, lasso outside-region invariance (`0` px),
  and transparent/semi-transparent straight-alpha preservation (`0` mismatches).
- Single-resident-UNet `preview -> finish -> preview` switching (`enable_lora()`/`disable_lora()`
  + `LCMScheduler`/`EulerDiscreteScheduler`) with `model_load_count == 1`, `lora_load_count == 1`,
  and `weights_reloaded == False`.
- `negative_prompt` omission & warning when `guidance_scale <= 1.0` or `--preview-no-cfg`.
- Multi-material regional conditioning in mocked-CUDA `DiffusersInferenceEngine` (separate
  per-material prompts sharing `global_prompt`, zero prompt cross-contamination, cancellation).
- Reference image select -> switch -> clear -> text-only zero-leakage isolation (including
  `try/finally` `unload_ip_adapter()` cleanup even after CUDA OOM!).
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from typing import Any

from server.gpu_server import AssetInkGpuServer, GpuServerRuntime
from server.inference.base import InferenceEngineConfig
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.presets import DEFAULT_PRESETS_PATH, load_inference_presets
from server.inference.regional import analyze_material_swap, build_regional_conditioning_plan
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage
from server.protocol import parse_generate_request, parse_generate_response

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "api"


def _load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _http_request(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 15.0,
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


def _build_full_mock_cuda_stack(
    *,
    gpu_name: str = "NVIDIA A100-SXM4-40GB",
    step_delay_s: float = 0.0,
    oom_on_call: int | None = None,
    elapsed_ms: float = 28.0,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build mocked CUDA torch/diffusers/PIL stack with LoRA toggle + IP-Adapter hooks."""
    state: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "load_lora_calls": [],
        "enable_lora_calls": 0,
        "disable_lora_calls": 0,
        "lora_enabled": False,
        "load_ip_adapter_calls": [],
        "set_ip_adapter_scale_calls": [],
        "unload_ip_adapter_calls": 0,
        "ip_adapter_loaded": False,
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
            return elapsed_ms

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
        get_device_name=lambda idx=0: gpu_name,
        get_device_properties=lambda idx=0: types.SimpleNamespace(total_memory=40 * 1024**3),
        synchronize=lambda idx=0: None,
        reset_peak_memory_stats=lambda idx=0: None,
        memory_allocated=lambda idx=0: 9 * 1024**3,
        memory_reserved=lambda idx=0: 11 * 1024**3,
        max_memory_allocated=lambda idx=0: 13 * 1024**3,
        max_memory_reserved=lambda idx=0: 15 * 1024**3,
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

    fake_pil_mod = types.SimpleNamespace(
        frombytes=lambda mode, size, data: FakePilImage(mode, size, data)
    )

    def _make_scheduler_cls(sched_name: str) -> Any:
        class _Sched:
            name = sched_name

            def __init__(self) -> None:
                self.config = {"scheduler_name": sched_name}

            @classmethod
            def from_config(cls, cfg: Any, **kwargs: Any) -> "_Sched":
                return cls()

        return _Sched

    class FakeFullSDXLPipeline:
        def __init__(self) -> None:
            self.scheduler = _make_scheduler_cls("euler")()
            self._commit_hash = "fake-sdxl-11"
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, model_id: str, **kwargs: Any) -> "FakeFullSDXLPipeline":
            state["from_pretrained_calls"] += 1
            return cls()

        def to(self, device: str | None = None, dtype: Any = None) -> "FakeFullSDXLPipeline":
            self.last_to = (device, dtype)
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_lora_weights(self, repo: str, **kwargs: Any) -> None:
            state["load_lora_calls"].append({"repo": repo, **kwargs})

        def enable_lora(self) -> None:
            state["enable_lora_calls"] += 1
            state["lora_enabled"] = True

        def disable_lora(self) -> None:
            state["disable_lora_calls"] += 1
            state["lora_enabled"] = False

        def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
            state["last_adapters"] = (names, adapter_weights)

        def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
            state["load_ip_adapter_calls"].append({"repo": repo, **kwargs})
            state["ip_adapter_loaded"] = True

        def set_ip_adapter_scale(self, scale: Any) -> None:
            state["set_ip_adapter_scale_calls"].append(scale)

        def unload_ip_adapter(self) -> None:
            state["unload_ip_adapter_calls"] += 1
            state["ip_adapter_loaded"] = False

        def __call__(
            self,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            image: FakePilImage,
            strength: float = 0.55,
            num_inference_steps: int = 6,
            guidance_scale: float = 1.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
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
                    "scheduler": self.scheduler.name,
                    "lora_enabled": state["lora_enabled"],
                    "ip_adapter_loaded": state["ip_adapter_loaded"],
                    "ip_adapter_ref_digest": ref_digest,
                    "guidance_scale": guidance_scale,
                    "steps": num_inference_steps,
                }
            )
            if oom_on_call is not None and call_num == oom_on_call:
                raise FakeOutOfMemoryError("CUDA out of memory during mocked call")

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

            # Deterministic RGB output uniquely determined by prompt + negative_prompt + scheduler + lora + ip_adapter_image!
            sig = hashlib.sha256(
                f"{prompt}|{negative_prompt}|{self.scheduler.name}|{state['lora_enabled']}|{ref_digest}|{generator.seed if generator else 0}".encode(
                    "utf-8"
                )
            ).digest()
            shift_r, shift_g, shift_b = (sig[0] % 61) - 30, (sig[1] % 61) - 30, (sig[2] % 61) - 30
            src = image.tobytes()
            out = bytearray(len(src))
            for i in range(0, len(src), 3):
                out[i] = max(0, min(255, src[i] + shift_r))
                out[i + 1] = max(0, min(255, src[i + 1] + shift_g))
                out[i + 2] = max(0, min(255, src[i + 2] + shift_b))
            return types.SimpleNamespace(images=[FakePilImage("RGB", image.size, bytes(out))])

    fake_diffusers = types.SimpleNamespace(
        StableDiffusionXLImg2ImgPipeline=FakeFullSDXLPipeline,
        EulerDiscreteScheduler=_make_scheduler_cls("euler"),
        EulerAncestralDiscreteScheduler=_make_scheduler_cls("euler_a"),
        DPMSolverMultistepScheduler=_make_scheduler_cls("dpmpp_2m"),
        DDIMScheduler=_make_scheduler_cls("ddim"),
        LCMScheduler=_make_scheduler_cls("lcm"),
        AutoencoderKL=types.SimpleNamespace(from_pretrained=lambda *a, **kw: object()),
    )
    return fake_torch, fake_diffusers, fake_pil_mod, state


class TestPresetsAndCapabilities(unittest.TestCase):
    def _start_stub_server(self, cfg: InferenceEngineConfig) -> tuple[AssetInkGpuServer, GpuServerRuntime, str]:
        engine = StubInferenceEngine(cfg)
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, runtime, f"http://{host}:{port}"

    def test_default_presets_and_dynamic_capabilities_overrides(self) -> None:
        self.assertTrue(DEFAULT_PRESETS_PATH.is_file())
        presets = load_inference_presets()
        self.assertEqual(presets.preset_id, "assetink-mvp-sdxl-preview-finish-v1")
        self.assertEqual(presets.preview.scheduler, "lcm")
        self.assertTrue(presets.preview.lcm_lora_enabled)
        self.assertEqual(presets.finish.scheduler, "dpmpp_2m_karras")
        self.assertFalse(presets.finish.lcm_lora_enabled)

        # 1) Default presets reflected in GET /capabilities
        srv, rt, url = self._start_stub_server(InferenceEngineConfig(backend="stub", device="cpu"))
        try:
            st, _, caps = _http_request(url, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertEqual(caps["preset_id"], "assetink-mvp-sdxl-preview-finish-v1")
            self.assertEqual(caps["preset_verification_status"], "verified_a100_40gb")
            self.assertTrue(caps["modes"]["preview"]["supports_negative_prompt"])
            self.assertTrue(caps["modes"]["preview"]["lcm_lora_enabled"])
            self.assertEqual(caps["modes"]["preview"]["scheduler"], "lcm")
            self.assertEqual(caps["modes"]["finish"]["scheduler"], "dpmpp_2m_karras")
            self.assertTrue(caps["features"]["regional_materials"])
            self.assertTrue(caps["features"]["lasso_region_mask"])
            self.assertTrue(caps["features"]["reference_image"])
            self.assertTrue(caps["features"]["single_unet_mode_switch"])
        finally:
            srv.shutdown()
            srv.server_close()
            rt.shutdown()

        # 2) preview_no_cfg=True flips modes.preview.supports_negative_prompt to False & emits warning
        srv2, rt2, url2 = self._start_stub_server(
            InferenceEngineConfig(backend="stub", device="cpu", preview_no_cfg=True)
        )
        try:
            st, _, caps = _http_request(url2, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertFalse(caps["modes"]["preview"]["supports_negative_prompt"])
            self.assertEqual(caps["modes"]["preview"]["defaults"]["guidance_scale"], 1.0)

            payload = _load_fixture("request_whole_no_ref.json")
            payload["request_id"] = "preview-nocfg-warn"
            payload["settings"]["guidance_scale"] = 1.0
            s_gen, _, body = _http_request(url2, "POST", "/generate", body=payload)
            self.assertEqual(s_gen, 200)
            self.assertFalse(body["applied_settings"]["negative_prompt_applied"])
            self.assertTrue(any("negative_prompt" in w for w in body["warnings"]))
        finally:
            srv2.shutdown()
            srv2.server_close()
            rt2.shutdown()

        # 3) reference_image_mode="disabled" disables reference image cleanly while text-only works
        srv3, rt3, url3 = self._start_stub_server(
            InferenceEngineConfig(backend="stub", device="cpu", reference_image_mode="disabled")
        )
        try:
            st, _, caps = _http_request(url3, "GET", "/capabilities")
            self.assertEqual(st, 200)
            self.assertFalse(caps["reference_image"]["supported"])
            self.assertFalse(caps["features"]["reference_image"])

            with_ref = _load_fixture("request_full_with_ref.json")
            with_ref["request_id"] = "ref-disabled-reject"
            sr, _, br = _http_request(url3, "POST", "/generate", body=with_ref)
            self.assertEqual(sr, 422)
            self.assertEqual(br["error_code"], "UNSUPPORTED_SETTING")

            text_only = _load_fixture("request_whole_no_ref.json")
            text_only["request_id"] = "ref-disabled-text-ok"
            st_ok, _, b_ok = _http_request(url3, "POST", "/generate", body=text_only)
            self.assertEqual(st_ok, 200)
            self.assertFalse(b_ok["applied_settings"]["reference_image_applied"])
        finally:
            srv3.shutdown()
            srv3.server_close()
            rt3.shutdown()


class TestMaterialSwapAndRegionIsolation(unittest.TestCase):
    def test_wood_metal_swap_distinct_and_same_color_plus_lasso_invariance(self) -> None:
        engine = StubInferenceEngine(
            InferenceEngineConfig(backend="stub", device="cpu", regional_feather_radius_px=1)
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            def _run_http(req_dict: dict[str, Any]) -> RgbaImage:
                st, _, body = _http_request(base_url, "POST", "/generate", body=req_dict)
                self.assertEqual(st, 200, f"Unexpected error: {body}")
                return parse_generate_response(body).image

            # 1) Whole-canvas adjacent wood + metal swap (distinct colors)
            whole_payload = _load_fixture("request_whole_no_ref.json")
            diag_distinct = analyze_material_swap(
                whole_payload, _run_http, capabilities=runtime.capabilities, same_color=False
            )
            self.assertGreater(diag_distinct["material_0_interior_mean_l1_rgb_diff"], 0.0)
            self.assertGreater(diag_distinct["material_1_interior_mean_l1_rgb_diff"], 0.0)
            self.assertEqual(diag_distinct["transparent_bg_changed_pixels"], 0)
            self.assertEqual(diag_distinct["alpha_mismatched_pixels"], 0)
            self.assertEqual(diag_distinct["seam_x_columns"], [31, 32])
            self.assertEqual(diag_distinct["seam_pixel_count"], 64)

            # 2) Same-color (#8B5A2B for both wood & metal!) prompt-only swap
            diag_same = analyze_material_swap(
                whole_payload, _run_http, capabilities=runtime.capabilities, same_color=True
            )
            self.assertGreater(diag_same["material_0_interior_mean_l1_rgb_diff"], 0.0)
            self.assertGreater(diag_same["material_1_interior_mean_l1_rgb_diff"], 0.0)
            self.assertEqual(diag_same["transparent_bg_changed_pixels"], 0)
            self.assertEqual(diag_same["alpha_mismatched_pixels"], 0)

            # 3) Lasso mask on metal only -> wood region outside lasso has ZERO changed pixels
            lasso_payload = _load_fixture("request_finish_lasso_no_ref.json")
            diag_lasso = analyze_material_swap(
                lasso_payload, _run_http, capabilities=runtime.capabilities, same_color=False
            )
            self.assertEqual(diag_lasso["outside_region_changed_pixels"], 0)
            self.assertEqual(diag_lasso["transparent_bg_changed_pixels"], 0)
            self.assertEqual(diag_lasso["alpha_mismatched_pixels"], 0)
            self.assertGreater(diag_lasso["material_1_interior_mean_l1_rgb_diff"], 0.0)
            self.assertEqual(diag_lasso["material_0_interior_pixels"], 0)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_stub_reference_image_select_change_clear_zero_leakage(self) -> None:
        engine = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            text_req = _load_fixture("request_finish_lasso_no_ref.json")
            text_req["request_id"] = "stub-ref-text-before"
            s0, _, b0 = _http_request(base_url, "POST", "/generate", body=text_req)
            self.assertEqual(s0, 200)
            img_text_before = parse_generate_response(b0).image

            # Request with Ref A
            ref_a_req = _load_fixture("request_full_with_ref.json")
            ref_a_req["request_id"] = "stub-ref-a"
            sa, _, ba = _http_request(base_url, "POST", "/generate", body=ref_a_req)
            self.assertEqual(sa, 200)
            img_ref_a = parse_generate_response(ba).image
            self.assertTrue(ba["applied_settings"]["reference_image_applied"])
            self.assertNotEqual(img_ref_a.pixels, img_text_before.pixels)

            # Request with different Ref B (warm yellow solid 64x64)
            ref_b_req = copy.deepcopy(ref_a_req)
            ref_b_req["request_id"] = "stub-ref-b"
            ref_b_req["reference_image"]["image_png_base64"] = RgbaImage.blank(
                64, 64, (245, 210, 40, 255)
            ).to_base64()
            sb, _, bb = _http_request(base_url, "POST", "/generate", body=ref_b_req)
            self.assertEqual(sb, 200)
            img_ref_b = parse_generate_response(bb).image
            self.assertNotEqual(img_ref_b.pixels, img_ref_a.pixels)

            # Clear reference -> text-only request must match img_text_before byte-for-byte!
            text_after = copy.deepcopy(text_req)
            text_after["request_id"] = "stub-ref-text-after"
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=text_after)
            self.assertEqual(s1, 200)
            img_text_after = parse_generate_response(b1).image
            self.assertFalse(b1["applied_settings"]["reference_image_applied"])
            self.assertEqual(img_text_after.pixels, img_text_before.pixels)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()


class TestDiffusersEngineIssue11MockedCuda(unittest.TestCase):
    def test_preview_finish_preview_single_unet_toggle_and_regional_materials(self) -> None:
        torch_mod, diffusers_mod, pil_mod, state = _build_full_mock_cuda_stack()
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda", regional_feather_radius_px=1),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # Startup loaded base SDXL ONCE and LCM-LoRA ONCE (initially disabled)
            self.assertEqual(state["from_pretrained_calls"], 1)
            self.assertEqual(len(state["load_lora_calls"]), 1)
            self.assertEqual(state["load_lora_calls"][0]["repo"], "latent-consistency/lcm-lora-sdxl")
            self.assertFalse(state["lora_enabled"])

            # 1) Preview request on wood+metal whole canvas -> enables LoRA + LCMScheduler + 2 regional passes
            p_prev = _load_fixture("request_whole_no_ref.json")
            p_prev["request_id"] = "cuda11-preview-1"
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=p_prev)
            self.assertEqual(s1, 200)
            app1 = b1["applied_settings"]
            self.assertEqual(app1["scheduler"], "lcm")
            self.assertTrue(app1["lcm_lora_active"])
            self.assertFalse(app1["weights_reloaded"])
            self.assertEqual(app1["model_load_count"], 1)
            self.assertEqual(app1["lora_load_count"], 1)
            self.assertEqual(app1["regional_conditioning_strategy"], "regional_multidiffusion")
            self.assertEqual(app1["regional_pass_count"], 2)
            self.assertEqual(app1["active_material_ids"], ["mat_wood", "mat_metal"])

            # Confirm wood pass never saw metal prompt and metal pass never saw wood prompt, both kept global_prompt
            wood_call, metal_call = state["pipe_calls"][0], state["pipe_calls"][1]
            self.assertEqual(wood_call["scheduler"], "lcm")
            self.assertTrue(wood_call["lora_enabled"])
            self.assertIn("pop dark illustration", wood_call["prompt"])
            self.assertIn("cedar wood", wood_call["prompt"])
            self.assertNotIn("brushed silver metal", wood_call["prompt"])
            self.assertIn("pop dark illustration", metal_call["prompt"])
            self.assertIn("brushed silver metal", metal_call["prompt"])
            self.assertNotIn("cedar wood", metal_call["prompt"])

            # 2) Switch to finish mode (lasso on metal only) -> disables LoRA + EulerDiscreteScheduler, 0 reloads
            p_fin = _load_fixture("request_finish_lasso_no_ref.json")
            p_fin["request_id"] = "cuda11-finish-2"
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=p_fin)
            self.assertEqual(s2, 200)
            app2 = b2["applied_settings"]
            self.assertEqual(app2["scheduler"], "euler")
            self.assertFalse(app2["lcm_lora_active"])
            self.assertTrue(app2["mode_switched"])
            self.assertFalse(app2["weights_reloaded"])
            self.assertEqual(app2["regional_conditioning_strategy"], "single_pass")
            self.assertEqual(app2["regional_pass_count"], 1)
            self.assertEqual(app2["active_material_ids"], ["mat_metal"])
            fin_call = state["pipe_calls"][2]
            self.assertEqual(fin_call["scheduler"], "euler")
            self.assertFalse(fin_call["lora_enabled"])

            # 3) Switch back to preview with guidance_scale=1.0 -> negative_prompt omitted + warning, 0 reloads
            p_prev2 = _load_fixture("request_whole_no_ref.json")
            p_prev2["request_id"] = "cuda11-preview-3-nocfg"
            p_prev2["settings"]["guidance_scale"] = 1.0
            s3, _, b3 = _http_request(base_url, "POST", "/generate", body=p_prev2)
            self.assertEqual(s3, 200)
            app3 = b3["applied_settings"]
            self.assertEqual(app3["scheduler"], "lcm")
            self.assertTrue(app3["lcm_lora_active"])
            self.assertTrue(app3["mode_switched"])
            self.assertFalse(app3["weights_reloaded"])
            self.assertFalse(app3["negative_prompt_applied"])
            self.assertTrue(any("negative_prompt" in w for w in b3["warnings"]))
            self.assertIsNone(state["pipe_calls"][3]["negative_prompt"])

            # Base SDXL and LCM-LoRA were each loaded strictly ONCE across all preview<->finish switches
            self.assertEqual(state["from_pretrained_calls"], 1)
            self.assertEqual(len(state["load_lora_calls"]), 1)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_reference_image_zero_leakage_and_oom_cleanup_in_mocked_cuda(self) -> None:
        # OOM on call 4 (Ref A #2) to prove finally: still unloads IP-Adapter before call 5 (text-only)
        torch_mod, diffusers_mod, pil_mod, state = _build_full_mock_cuda_stack(oom_on_call=4)
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda"),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            # Call 1: baseline text-only (lasso -> single pass)
            text_req = _load_fixture("request_finish_lasso_no_ref.json")
            text_req["request_id"] = "cuda-ref-text-1"
            s1, _, b1 = _http_request(base_url, "POST", "/generate", body=text_req)
            self.assertEqual(s1, 200)
            baseline_img = parse_generate_response(b1).image
            self.assertFalse(b1["applied_settings"]["reference_image_applied"])
            self.assertEqual(len(state["load_ip_adapter_calls"]), 0)
            self.assertIsNone(state["pipe_calls"][0]["ip_adapter_ref_digest"])

            # Call 2: InstantStyle with Ref A -> loads IP-Adapter, applies style-only block scale, unloads in finally
            ref_a = _load_fixture("request_full_with_ref.json")
            ref_a["request_id"] = "cuda-ref-a-2"
            s2, _, b2 = _http_request(base_url, "POST", "/generate", body=ref_a)
            self.assertEqual(s2, 200)
            ref_a_img = parse_generate_response(b2).image
            self.assertTrue(b2["applied_settings"]["reference_image_applied"])
            self.assertEqual(b2["applied_settings"]["reference_image_method"], "instantstyle")
            self.assertEqual(
                state["set_ip_adapter_scale_calls"][0],
                {"up": {"block_0": [0.0, 0.6, 0.0]}},
            )
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["unload_ip_adapter_calls"], 1)
            self.assertNotEqual(ref_a_img.pixels, baseline_img.pixels)

            # Call 3: different Ref B -> different output, unloads in finally
            ref_b = copy.deepcopy(ref_a)
            ref_b["request_id"] = "cuda-ref-b-3"
            ref_b["reference_image"]["image_png_base64"] = RgbaImage.blank(
                64, 64, (240, 200, 30, 255)
            ).to_base64()
            s3, _, b3 = _http_request(base_url, "POST", "/generate", body=ref_b)
            self.assertEqual(s3, 200)
            ref_b_img = parse_generate_response(b3).image
            self.assertNotEqual(ref_b_img.pixels, ref_a_img.pixels)
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["unload_ip_adapter_calls"], 2)

            # Call 4: Ref A triggers mocked CUDA OOM -> HTTP 503 AND IP-Adapter STILL unloaded in finally!
            ref_oom = copy.deepcopy(ref_a)
            ref_oom["request_id"] = "cuda-ref-oom-4"
            s4, _, b4 = _http_request(base_url, "POST", "/generate", body=ref_oom)
            self.assertEqual(s4, 503)
            self.assertEqual(b4["error_code"], "GPU_OUT_OF_MEMORY")
            self.assertFalse(state["ip_adapter_loaded"])
            self.assertEqual(state["unload_ip_adapter_calls"], 3)
            self.assertGreaterEqual(state["empty_cache_calls"], 1)

            # Call 5: Clear reference -> text-only MUST match Call 1 byte-for-byte (ZERO leakage!)
            text_after = copy.deepcopy(text_req)
            text_after["request_id"] = "cuda-ref-text-5"
            s5, _, b5 = _http_request(base_url, "POST", "/generate", body=text_after)
            self.assertEqual(s5, 200)
            after_img = parse_generate_response(b5).image
            self.assertFalse(b5["applied_settings"]["reference_image_applied"])
            self.assertIsNone(state["pipe_calls"][4]["ip_adapter_ref_digest"])
            self.assertEqual(after_img.pixels, baseline_img.pixels)
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()

    def test_multi_region_mid_flight_cancellation_in_mocked_cuda(self) -> None:
        torch_mod, diffusers_mod, pil_mod, state = _build_full_mock_cuda_stack(step_delay_s=0.05)
        engine = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda"),
            torch_module=torch_mod,
            diffusers_module=diffusers_mod,
            pil_image_module=pil_mod,
        )
        runtime = GpuServerRuntime(engine, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        host, port = srv.server_address[:2]
        base_url = f"http://{host}:{port}"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            payload = _load_fixture("request_whole_no_ref.json")
            payload["request_id"] = "cuda-reg-cancel"
            payload["settings"]["steps"] = 12
            payload["settings"]["strength"] = 0.8  # 9 steps per region * 2 regions

            box: dict[str, Any] = {}
            t = threading.Thread(
                target=lambda: box.update(
                    zip(("status", "headers", "body"), _http_request(base_url, "POST", "/generate", body=payload))
                )
            )
            t.start()
            for _ in range(40):
                if state["pipe_calls"]:
                    break
                time.sleep(0.01)
            time.sleep(0.06)

            cs, _, cb = _http_request(base_url, "POST", "/jobs/cuda-reg-cancel/cancel", body={})
            self.assertEqual(cs, 200)
            self.assertEqual(cb["previous_state"], "running")
            t.join(timeout=5.0)
            self.assertEqual(box["status"], 409)
            self.assertEqual(box["body"]["error_code"], "JOB_CANCELLED")
            self.assertTrue(state["interrupt_seen"])
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
