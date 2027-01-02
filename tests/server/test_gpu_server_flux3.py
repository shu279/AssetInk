"""Unit tests for Issue #159 / #346 FLUX 3 CLI wiring and capabilities in `server.gpu_server`.

Run standalone:
    PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests/server -p 'test_gpu_server*.py' -v
"""

from __future__ import annotations

import contextlib
import io
import json
import threading
import types
from typing import Any
import unittest
from unittest import mock
import urllib.request

from server.gpu_server import (
    AssetInkGpuServer,
    GpuServerRuntime,
    build_arg_parser,
    create_dual_gpu_engines_from_config,
    create_engine_from_config,
    main as gpu_server_main,
)
from server.inference.base import DEFAULT_SDXL_MODEL_ID, InferenceEngineConfig
from server.inference.diffusers_engine import DEFAULT_PREVIEW_PRESET, DiffusersInferenceEngine
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    DEFAULT_FLUX3_PUP_MODEL_ID,
    VALID_FLUX3_CPU_OFFLOAD_MODES,
    Flux3EngineConfig,
    Flux3InferenceEngine,
)
from server.inference.stub_engine import StubInferenceEngine
from server.png_codec import RgbaImage


def _make_mock_modular_stack(*, gpu_name: str, vram_gib: int) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Build lightweight offline mocks for PyTorch CUDA, Diffusers ModularPipeline, and PIL."""
    log: dict[str, Any] = {
        "offload_devices": [],
        "to_devices": [],
        "load_components_calls": [],
    }

    class _FakeProps:
        total_memory = vram_gib * 1024 * 1024 * 1024

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 2

        @staticmethod
        def get_device_name(_idx: int = 0) -> str:
            return gpu_name

        @staticmethod
        def get_device_properties(_idx: int = 0) -> _FakeProps:
            return _FakeProps()

        @staticmethod
        def memory_allocated(_idx: int = 0) -> int:
            return 1024 * 1024 * 512

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=_FakeCuda,
    )

    class _FakeComponentsManager:
        def enable_auto_cpu_offload(self, device: str = "cuda:0") -> None:
            log["offload_devices"].append(device)

    class _FakePupPipe:
        def load_components(self, dtype: Any = None, local_files_only: bool = False) -> None:
            log["load_components_calls"].append(("pup", dtype, local_files_only))

        def to(self, device: str) -> "_FakePupPipe":
            log["to_devices"].append(("pup", device))
            return self

    class _FakePupBlock:
        def init_pipeline(self, _model_id: str, **_kwargs: Any) -> _FakePupPipe:
            return _FakePupPipe()

    class _FakeBlocks:
        def __init__(self) -> None:
            self.sub_blocks: dict[str, Any] = {"prompt_upsampler": _FakePupBlock()}

        def init_pipeline(self, _model_id: str, **_kwargs: Any) -> "_FakeModularPipe":
            return _FakeModularPipe(self)

    class _FakeModularPipe:
        def __init__(self, blocks: _FakeBlocks | None = None) -> None:
            self.blocks = blocks if blocks is not None else _FakeBlocks()

        @classmethod
        def from_pretrained(cls, _model_id: str, **_kwargs: Any) -> "_FakeModularPipe":
            return cls()

        def load_components(self, dtype: Any = None, local_files_only: bool = False) -> None:
            log["load_components_calls"].append(("main", dtype, local_files_only))

        def to(self, device: str) -> "_FakeModularPipe":
            log["to_devices"].append(("main", device))
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            _ = disable

    fake_diffusers = types.SimpleNamespace(
        ModularPipeline=_FakeModularPipe,
        ComponentsManager=_FakeComponentsManager,
    )
    fake_pil = types.SimpleNamespace()
    return fake_torch, fake_diffusers, fake_pil, log


def _http_json(url: str, method: str = "GET", payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


class TestGpuServerFlux3CliAndFactory(unittest.TestCase):
    def test_cli_defaults_preserve_sdxl_and_expose_flux3_flags(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args([])
        self.assertEqual(args.backend, "diffusers")
        self.assertEqual(args.model_id, DEFAULT_SDXL_MODEL_ID)
        self.assertEqual(args.preview_preset, DEFAULT_PREVIEW_PRESET)
        self.assertFalse(args.enable_texture_prior)
        self.assertEqual(args.flux3_cpu_offload, "auto")
        self.assertFalse(args.flux3_disable_prompt_upsampler)
        self.assertEqual(args.flux3_pup_model_id, DEFAULT_FLUX3_PUP_MODEL_ID)

    def test_cli_flux3_flags_parse_and_validate_choices(self) -> None:
        parser = build_arg_parser()
        for mode in VALID_FLUX3_CPU_OFFLOAD_MODES:
            parsed = parser.parse_args(["--backend", "flux3", "--flux3-cpu-offload", mode])
            self.assertEqual(parsed.backend, "flux3")
            self.assertEqual(parsed.flux3_cpu_offload, mode)

        custom = parser.parse_args(
            [
                "--backend",
                "flux3",
                "--flux3-cpu-offload",
                "always",
                "--flux3-disable-prompt-upsampler",
                "--flux3-pup-model-id",
                "org/custom-flux3-pup",
                "--enable-texture-prior",
            ]
        )
        self.assertEqual(custom.flux3_cpu_offload, "always")
        self.assertTrue(custom.flux3_disable_prompt_upsampler)
        self.assertEqual(custom.flux3_pup_model_id, "org/custom-flux3-pup")
        self.assertTrue(custom.enable_texture_prior)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["--backend", "flux3", "--flux3-cpu-offload", "invalid_mode"])

    def test_create_engine_and_dual_gpu_engines_forward_flux3_config(self) -> None:
        cfg = InferenceEngineConfig(backend="flux3", model_id=DEFAULT_SDXL_MODEL_ID, device="cuda:0")

        eng = create_engine_from_config(
            cfg,
            flux3_stub=True,
            flux3_cpu_offload="always",
            flux3_enable_prompt_upsampler=True,
            flux3_pup_model_id="org/custom-pup",
        )
        self.assertIsInstance(eng, Flux3InferenceEngine)
        assert isinstance(eng, Flux3InferenceEngine)
        self.assertEqual(eng.config.model_id, DEFAULT_FLUX3_MODEL_ID)
        self.assertEqual(eng.config.cpu_offload, "always")
        self.assertTrue(eng.config.enable_prompt_upsampler)
        self.assertEqual(eng.config.prompt_upsampler_model_id, "org/custom-pup")

        eng_no_pup = create_engine_from_config(
            cfg,
            flux3_stub=True,
            flux3_cpu_offload="never",
            flux3_enable_prompt_upsampler=False,
            flux3_pup_model_id="org/ignored-pup",
        )
        assert isinstance(eng_no_pup, Flux3InferenceEngine)
        self.assertEqual(eng_no_pup.config.cpu_offload, "never")
        self.assertFalse(eng_no_pup.config.enable_prompt_upsampler)
        self.assertIsNone(eng_no_pup.config.prompt_upsampler_model_id)

        eng0, eng1 = create_dual_gpu_engines_from_config(
            cfg,
            devices=("cuda:0", "cuda:1"),
            flux3_stub=True,
            flux3_cpu_offload="always",
            flux3_enable_prompt_upsampler=False,
            flux3_pup_model_id="org/custom-pup",
        )
        assert isinstance(eng0, Flux3InferenceEngine)
        assert isinstance(eng1, Flux3InferenceEngine)
        self.assertEqual(eng0.config.device, "cuda:0")
        self.assertEqual(eng1.config.device, "cuda:1")
        for eng_i in (eng0, eng1):
            self.assertEqual(eng_i.config.cpu_offload, "always")
            self.assertFalse(eng_i.config.enable_prompt_upsampler)
            self.assertIsNone(eng_i.config.prompt_upsampler_model_id)

    def test_sdxl_diffusers_factory_unchanged(self) -> None:
        sdxl_cfg = InferenceEngineConfig(
            backend="diffusers",
            model_id=DEFAULT_SDXL_MODEL_ID,
            device="cuda",
        )
        eng = create_engine_from_config(
            sdxl_cfg,
            enable_texture_prior=True,
        )
        self.assertIsInstance(eng, DiffusersInferenceEngine)
        assert isinstance(eng, DiffusersInferenceEngine)
        self.assertTrue(eng.enable_texture_prior)
        self.assertEqual(eng.preview_preset, DEFAULT_PREVIEW_PRESET)

        runtime = GpuServerRuntime(eng, enable_texture_prior=True, quiet=True)
        _, health = runtime.health_snapshot()
        self.assertTrue(health["texture_prior_enabled"])
        self.assertFalse(runtime.capabilities["features"]["flux3"])
        self.assertNotIn("flux3", runtime.capabilities)


class TestGpuServerFlux3CapabilitiesAndIssue346(unittest.TestCase):
    def test_flux3_forces_texture_prior_false_even_when_flag_passed(self) -> None:
        eng = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_stub",
                cpu_offload="always",
                enable_prompt_upsampler=False,
                prompt_upsampler_model_id=None,
            )
        )
        runtime = GpuServerRuntime(eng, enable_texture_prior=True, quiet=True)
        runtime.start(load_sync=True)
        srv = AssetInkGpuServer(("127.0.0.1", 0), runtime)
        port = srv.server_address[1]
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            base_url = f"http://127.0.0.1:{port}"
            st_h, health = _http_json(f"{base_url}/health")
            self.assertEqual(st_h, 200)
            self.assertFalse(health["texture_prior_enabled"])

            st_c, caps = _http_json(f"{base_url}/capabilities")
            self.assertEqual(st_c, 200)
            flux3 = caps["flux3"]
            self.assertEqual(flux3["pipeline_architecture"], "legacy")
            self.assertFalse(flux3["prompt_upsampler_enabled"])
            self.assertIsNone(flux3["prompt_upsampler_model_id"])
            self.assertEqual(flux3["cpu_offload_policy"], "always")
            self.assertFalse(flux3["cpu_offload_enabled"])
            self.assertEqual(flux3["execution_strategy"], "regional_multidiffusion")
            self.assertFalse(flux3["depends_on_texture_prior"])

            # /generate applied_settings must also report texture_prior_enabled == False
            img = RgbaImage(width=64, height=64, pixels=bytes((180, 120, 90, 255)) * (64 * 64))
            payload = {
                "request_id": "flux3-tp-check-1",
                "layer_id": "layer_01",
                "edit_revision": 1,
                "mode": "preview",
                "image_png_base64": img.to_base64(),
                "global_prompt": "wooden prop, soft lighting",
                "settings": {"steps": 2, "strength": 0.5, "guidance_scale": 1.0, "seed": 42},
            }
            st_g, gen = _http_json(f"{base_url}/generate", method="POST", payload=payload)
            self.assertEqual(st_g, 200)
            self.assertFalse(gen["applied_settings"]["texture_prior_enabled"])
            self.assertFalse(gen["applied_settings"]["depends_on_texture_prior"])
        finally:
            srv.shutdown()
            srv.server_close()
            runtime.shutdown()
            thread.join(timeout=5.0)

    def test_stub_non_flux3_keeps_texture_prior_opt_in(self) -> None:
        stub_eng = StubInferenceEngine(InferenceEngineConfig(backend="stub", device="cpu"))
        runtime = GpuServerRuntime(stub_eng, enable_texture_prior=True, quiet=True)
        _, health = runtime.health_snapshot()
        self.assertTrue(health["texture_prior_enabled"])

    def test_capabilities_refresh_after_modular_pipeline_load_a100_vs_h100(self) -> None:
        # Case 1: Mocked NVIDIA A100 40 GB -> auto CPU offload activates on load()
        t_a100, d_a100, p_a100, log_a100 = _make_mock_modular_stack(
            gpu_name="NVIDIA A100-SXM4-40GB", vram_gib=40
        )
        eng_a100 = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                cpu_offload="auto",
                enable_prompt_upsampler=True,
                prompt_upsampler_model_id=DEFAULT_FLUX3_PUP_MODEL_ID,
            ),
            torch_module=t_a100,
            diffusers_module=d_a100,
            pil_image_module=p_a100,
        )
        rt_a100 = GpuServerRuntime(eng_a100, enable_texture_prior=True, quiet=True)
        # Pre-load capabilities
        self.assertEqual(rt_a100.capabilities["flux3"]["pipeline_architecture"], "legacy")
        self.assertFalse(rt_a100.capabilities["flux3"]["cpu_offload_enabled"])
        self.assertFalse(rt_a100.capabilities["flux3"]["depends_on_texture_prior"])
        # Post-load refresh
        rt_a100.start(load_sync=True)
        try:
            self.assertEqual(rt_a100.wait_until_ready(timeout=5.0), "ready")
            caps_a100 = rt_a100.capabilities["flux3"]
            self.assertEqual(caps_a100["pipeline_architecture"], "modular")
            self.assertTrue(caps_a100["prompt_upsampler_enabled"])
            self.assertEqual(caps_a100["prompt_upsampler_model_id"], DEFAULT_FLUX3_PUP_MODEL_ID)
            self.assertEqual(caps_a100["prompt_upsampler_mode"], "separated_cached")
            self.assertEqual(caps_a100["cpu_offload_policy"], "auto")
            self.assertTrue(caps_a100["cpu_offload_enabled"])
            self.assertEqual(caps_a100["execution_strategy"], "single_pass_native")
            self.assertFalse(caps_a100["depends_on_texture_prior"])
            self.assertEqual(log_a100["offload_devices"], ["cuda:0"])
            _, health_a100 = rt_a100.health_snapshot()
            self.assertFalse(health_a100["texture_prior_enabled"])
        finally:
            rt_a100.shutdown()

        # Case 2: Mocked NVIDIA H100 80 GB -> stays GPU-resident on load()
        t_h100, d_h100, p_h100, log_h100 = _make_mock_modular_stack(
            gpu_name="NVIDIA H100 80GB HBM3", vram_gib=80
        )
        eng_h100 = Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_diffusers",
                device="cuda:0",
                cpu_offload="auto",
                enable_prompt_upsampler=False,
                prompt_upsampler_model_id=None,
            ),
            torch_module=t_h100,
            diffusers_module=d_h100,
            pil_image_module=p_h100,
        )
        rt_h100 = GpuServerRuntime(eng_h100, enable_texture_prior=True, quiet=True)
        rt_h100.start(load_sync=True)
        try:
            self.assertEqual(rt_h100.wait_until_ready(timeout=5.0), "ready")
            caps_h100 = rt_h100.capabilities["flux3"]
            self.assertEqual(caps_h100["pipeline_architecture"], "modular")
            self.assertFalse(caps_h100["prompt_upsampler_enabled"])
            self.assertIsNone(caps_h100["prompt_upsampler_model_id"])
            self.assertEqual(caps_h100["prompt_upsampler_mode"], "disabled")
            self.assertEqual(caps_h100["cpu_offload_policy"], "auto")
            self.assertFalse(caps_h100["cpu_offload_enabled"])
            self.assertEqual(caps_h100["execution_strategy"], "single_pass_native")
            self.assertFalse(caps_h100["depends_on_texture_prior"])
            self.assertEqual(log_h100["offload_devices"], [])
            self.assertIn(("main", "cuda:0"), log_h100["to_devices"])
        finally:
            rt_h100.shutdown()

    def test_main_cli_wires_flux3_flags_and_disables_texture_prior(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeServer:
            server_address = ("127.0.0.1", 18999)

            def __init__(self, _addr: tuple[str, int], runtime: GpuServerRuntime) -> None:
                captured["runtime"] = runtime

            def serve_forever(self) -> None:
                raise KeyboardInterrupt

            def server_close(self) -> None:
                pass

        with (
            mock.patch("server.gpu_server.AssetInkGpuServer", _FakeServer),
            mock.patch.object(GpuServerRuntime, "start", lambda self, load_sync=False: None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc = gpu_server_main(
                [
                    "--backend",
                    "flux3",
                    "--flux3-cpu-offload",
                    "always",
                    "--flux3-disable-prompt-upsampler",
                    "--flux3-pup-model-id",
                    "org/custom-pup",
                    "--enable-texture-prior",
                    "--quiet",
                ]
            )
        self.assertEqual(rc, 0)
        runtime: GpuServerRuntime = captured["runtime"]
        eng = runtime._engine
        self.assertIsInstance(eng, Flux3InferenceEngine)
        assert isinstance(eng, Flux3InferenceEngine)
        self.assertEqual(eng.config.cpu_offload, "always")
        self.assertFalse(eng.config.enable_prompt_upsampler)
        self.assertIsNone(eng.config.prompt_upsampler_model_id)
        _, health = runtime.health_snapshot()
        self.assertFalse(health["texture_prior_enabled"])
        self.assertFalse(runtime.capabilities["flux3"]["depends_on_texture_prior"])
        self.assertEqual(runtime.capabilities["flux3"]["cpu_offload_policy"], "always")
        self.assertFalse(runtime.capabilities["flux3"]["prompt_upsampler_enabled"])
        self.assertIsNone(runtime.capabilities["flux3"]["prompt_upsampler_model_id"])

        # Verify --dual-gpu + --backend flux3 + custom PUP model ID + --enable-texture-prior
        captured.clear()
        with (
            mock.patch("server.gpu_server.AssetInkGpuServer", _FakeServer),
            mock.patch.object(GpuServerRuntime, "start", lambda self, load_sync=False: None),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rc_dual = gpu_server_main(
                [
                    "--backend",
                    "flux3",
                    "--dual-gpu",
                    "--dual-gpu-devices",
                    "cuda:0,cuda:1",
                    "--flux3-cpu-offload",
                    "never",
                    "--flux3-pup-model-id",
                    "org/custom-dual-pup",
                    "--enable-texture-prior",
                    "--quiet",
                ]
            )
        self.assertEqual(rc_dual, 0)
        rt_dual: GpuServerRuntime = captured["runtime"]
        self.assertTrue(rt_dual.dual_gpu_enabled)
        self.assertEqual(len(rt_dual._dual_gpu_engines), 2)
        for _, slot_eng in rt_dual._dual_gpu_engines:
            assert isinstance(slot_eng, Flux3InferenceEngine)
            self.assertEqual(slot_eng.config.cpu_offload, "never")
            self.assertTrue(slot_eng.config.enable_prompt_upsampler)
            self.assertEqual(slot_eng.config.prompt_upsampler_model_id, "org/custom-dual-pup")
        _, health_dual = rt_dual.health_snapshot()
        self.assertFalse(health_dual["texture_prior_enabled"])
        self.assertFalse(rt_dual.capabilities["flux3"]["depends_on_texture_prior"])
        self.assertEqual(rt_dual.capabilities["flux3"]["cpu_offload_policy"], "never")
        self.assertTrue(rt_dual.capabilities["flux3"]["prompt_upsampler_enabled"])
        self.assertEqual(
            rt_dual.capabilities["flux3"]["prompt_upsampler_model_id"],
            "org/custom-dual-pup",
        )


if __name__ == "__main__":
    unittest.main()
