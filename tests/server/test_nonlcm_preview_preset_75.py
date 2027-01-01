"""Comprehensive unit & integration tests for Issue #75 / #72 fast non-LCM DPM++ Karras preview presets.

Covers:
1. Preview preset registry, resolution, and strict parameter validation:
   - `lcm_default`, `nonlcm_karras_fast` (DPM++ 2M Karras, 8 steps, CFG 5.0, str 0.65, LoRA off),
     and `nonlcm_karras_detail` (DPM++ 2M Karras, 10 steps, CFG 5.0, str 0.70, LoRA off).
   - Invalid preset names, non-string values, and invalid `PreviewPresetSpec` fields raise `ValueError`.
2. Scheduler caching, base config immutability, LoRA toggling, and VAE management:
   - `DPMSolverMultistepScheduler(use_karras_sigmas=True)` is constructed at most once and cached.
   - Base scheduler config is defensively cloned so `from_config(...)` mutations never corrupt it.
   - Redundant `enable_lora()`/`disable_lora()`/`set_adapters()` walks are skipped on consecutive
     same-state calls while `mode_switched` and `finish` mode isolation stay 100% intact.
   - Stream preview falls back cleanly to Condition B under non-LCM presets.
3. Strict `try/finally` scheduler, LoRA, and VAE state restoration:
   - Transient per-request `preview_preset` overrides restore exact pre-call state upon return.
   - Inference exceptions (`RuntimeError` -> `EngineRuntimeError`, CUDA OOM -> `GpuOutOfMemoryError`,
     mid-step `JobCancelledError`, and `#76` crop-detail failures) NEVER leak scheduler, LoRA,
     or VAE state across subsequent preview or finish calls.
4. Integration with `material_texture_prior` and `detail_metrics`:
   - Flat lace / wood / metal swatches receive deterministic micro-structure priors under
     both `nonlcm_karras_fast` and `nonlcm_karras_detail` while plain `#FFD4D4` control cloth
     preserves strictly 0 bytes mutated (plus opt-out `enable_texture_prior=False` and zero
     outside-lasso mutation in both `preserve` and `refine` silhouette modes).
"""

from __future__ import annotations

import threading
import types
import unittest
from typing import Any

from server.inference.base import (
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    InferenceEngineConfig,
    JobCancelledError,
    composite_rgba_over_rgb,
)
from server.inference.detail_metrics import (
    compute_directional_anisotropy,
    compute_high_freq_texture_energy,
    compute_highlight_contrast,
)
from server.inference.diffusers_engine import (
    DEFAULT_PREVIEW_PRESET,
    PREVIEW_PRESETS,
    VALID_PREVIEW_PRESETS,
    DiffusersInferenceEngine,
    PreviewPresetSpec,
    resolve_preview_preset,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, GenerationSettings, MaterialSpec


# ---------------------------------------------------------------------------
# Helpers & Mocked CUDA/Diffusers Stack
# ---------------------------------------------------------------------------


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


def _count_diff_outside_mask(a: RgbaImage, b: RgbaImage, mask: bytes) -> int:
    pa, pb = a.pixels, b.pixels
    return sum(
        1
        for i, mv in enumerate(mask)
        if mv == 0 and pa[i * 4 : i * 4 + 4] != pb[i * 4 : i * 4 + 4]
    )


def _count_transparent_ratio(img: RgbaImage, mask: bytes) -> float:
    px = img.pixels
    total = 0
    trans = 0
    for i, mv in enumerate(mask):
        if mv == 0:
            continue
        total += 1
        if px[i * 4 + 3] == 0:
            trans += 1
    return (trans / float(total)) if total > 0 else 0.0


def _build_simple_request(
    *,
    mode: str = "preview",
    steps: int = 4,
    strength: float = 0.55,
    guidance_scale: float = 1.5,
    seed: int = 42,
    negative_prompt: str = "blurry, low quality",
    phase: str | None = None,
    stream_mode: str | None = None,
    size: int = 64,
    crop_detail_mode: str = "off",
    materials: tuple[MaterialSpec, ...] = (),
) -> GenerateRequest:
    px = bytes((180, 140, 110, 255)) * (size * size)
    img = RgbaImage(width=size, height=size, pixels=px)
    return GenerateRequest(
        request_id=f"req-{mode}-{steps}",
        layer_id="layer_01",
        edit_revision=1,
        mode=mode,
        image=img,
        global_prompt="stylized rpg wooden shield with silver trim",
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
            crop_detail_mode=crop_detail_mode,
        ),
        phase=phase,
        stream_mode=stream_mode,
    )


def _build_four_material_request(
    *,
    mode: str = "preview",
    size: int = 128,
    crop_detail_mode: str = "off",
    interior_alpha_mode: str = "auto",
    region_mask_weights: bytes | None = None,
    steps: int = 4,
    strength: float = 0.55,
    guidance_scale: float = 1.5,
) -> tuple[GenerateRequest, dict[str, bytes]]:
    w = h = size
    px = bytearray(w * h * 4)
    m_wood = _make_rect_mask(w, h, 8, 8, 60, 60)
    m_metal = _make_rect_mask(w, h, 68, 8, 120, 60)
    m_lace = _make_rect_mask(w, h, 8, 68, 60, 120)
    m_plain = _make_rect_mask(w, h, 68, 68, 120, 120)

    for i in range(w * h):
        o = i * 4
        if m_wood[i]:
            px[o : o + 4] = bytes((139, 90, 43, 255))
        elif m_metal[i]:
            px[o : o + 4] = bytes((176, 184, 193, 255))
        elif m_lace[i]:
            px[o : o + 4] = bytes((255, 212, 212, 255))
        elif m_plain[i]:
            px[o : o + 4] = bytes((255, 212, 212, 255))

    img = RgbaImage(width=w, height=h, pixels=bytes(px))
    mats = (
        MaterialSpec(
            id="mat_wood",
            name="Carved Wood",
            prompt="carved oak wood grain",
            color="#8B5A2B",
            palette_colors=("#8B5A2B",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, m_wood),
            mask_weights=m_wood,
        ),
        MaterialSpec(
            id="mat_metal",
            name="Brushed Metal",
            prompt="brushed polished silver metal plate",
            color="#B0B8C1",
            palette_colors=("#B0B8C1",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, m_metal),
            mask_weights=m_metal,
        ),
        MaterialSpec(
            id="mat_lace",
            name="Floral Lace",
            prompt="delicate pale pink openwork floral lace mesh",
            color="#FFD4D4",
            palette_colors=("#FFD4D4",),
            opacity=0.85,
            mask_image=mask_weights_to_rgba_image(w, h, m_lace),
            mask_weights=m_lace,
        ),
        MaterialSpec(
            id="mat_plain",
            name="Plain Cloth",
            prompt="plain smooth matte pale pink cotton cloth, no floral pattern, no lace",
            color="#FFD4D4",
            palette_colors=("#FFD4D4",),
            opacity=1.0,
            mask_image=mask_weights_to_rgba_image(w, h, m_plain),
            mask_weights=m_plain,
        ),
    )
    req = GenerateRequest(
        request_id=f"tp-nonlcm-{mode}",
        layer_id="layer_01",
        edit_revision=1,
        mode=mode,
        image=img,
        global_prompt="detailed stylized game material swatch",
        negative_prompt="blurry, plastic",
        materials=mats,
        region_mask_image=(
            mask_weights_to_rgba_image(w, h, region_mask_weights)
            if region_mask_weights is not None
            else None
        ),
        region_mask_weights=region_mask_weights,
        reference_image=None,
        settings=GenerationSettings(
            steps=steps,
            strength=strength,
            guidance_scale=guidance_scale,
            seed=42,
            crop_detail_mode=crop_detail_mode,
            interior_alpha_mode=interior_alpha_mode,
        ),
    )
    return req, {"mat_wood": m_wood, "mat_metal": m_metal, "mat_lace": m_lace, "mat_plain": m_plain}


def _build_mock_cuda_stack(
    *,
    include_tiny_vae: bool = True,
    include_dpmpp: bool = True,
    include_encode_prompt: bool = False,
    mutate_config_on_from_config: bool = False,
    fail_on_call: dict[int, BaseException] | None = None,
    cancel_on_step_call: dict[int, threading.Event] | None = None,
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Deterministic zero-GPU mocked CUDA/Diffusers/PIL stack recording all state transitions."""
    state: dict[str, Any] = {
        "from_pretrained_calls": 0,
        "load_lora_calls": 0,
        "enable_lora_calls": 0,
        "disable_lora_calls": 0,
        "set_adapters_calls": [],
        "lora_enabled": False,
        "scheduler_builds": [],
        "encode_prompt_calls": [],
        "pipe_calls": [],
        "pipe_instance": None,
        "full_vae": None,
        "tiny_vae": None,
        "call_index": 0,
    }
    fail_map = dict(fail_on_call or {})
    cancel_map = dict(cancel_on_step_call or {})

    class FakeCudaOomError(RuntimeError):
        pass

    class FakeEvent:
        def __init__(self, enable_timing: bool = True) -> None:
            self.enable_timing = enable_timing

        def record(self) -> None:
            pass

        def elapsed_time(self, _other: "FakeEvent") -> float:
            return 6.5

    class FakeGenerator:
        def __init__(self, device: str = "cuda") -> None:
            self.device = device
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
        empty_cache=lambda: None,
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
        inference_mode=FakeNoGrad,
        no_grad=FakeNoGrad,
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

    class FakeSchedulerBase:
        sched_kind = "base"

        def __init__(
            self,
            *,
            config: dict[str, Any] | None = None,
            use_karras_sigmas: bool = False,
        ) -> None:
            self.config = dict(config or {"beta_schedule": "scaled_linear", "num_train_timesteps": 1000})
            self.use_karras_sigmas = bool(use_karras_sigmas)

        @classmethod
        def from_config(cls, cfg: Any, **kwargs: Any) -> "FakeSchedulerBase":
            if mutate_config_on_from_config and isinstance(cfg, dict):
                cfg["mutated_by_from_config"] = cls.__name__
            use_karras = bool(kwargs.get("use_karras_sigmas", False))
            state["scheduler_builds"].append((cls.__name__, use_karras))
            return cls(config=cfg if isinstance(cfg, dict) else {}, use_karras_sigmas=use_karras)

    class EulerDiscreteScheduler(FakeSchedulerBase):
        sched_kind = "euler"

    class EulerAncestralDiscreteScheduler(FakeSchedulerBase):
        sched_kind = "euler_a"

    class DPMSolverMultistepScheduler(FakeSchedulerBase):
        sched_kind = "dpmpp_2m"

    class DDIMScheduler(FakeSchedulerBase):
        sched_kind = "ddim"

    class LCMScheduler(FakeSchedulerBase):
        sched_kind = "lcm"

    class FakeVae:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def to(self, *args: Any, **kwargs: Any) -> "FakeVae":
            return self

        def eval(self) -> "FakeVae":
            return self

    class FakeAutoencoderTiny(FakeVae):
        @classmethod
        def from_pretrained(cls, repo: str, **kwargs: Any) -> "FakeAutoencoderTiny":
            inst = cls("tiny")
            state["tiny_vae"] = inst
            return inst

    class FakePipe:
        def __init__(self) -> None:
            self.scheduler: Any = EulerDiscreteScheduler()
            self.vae: Any = FakeVae("full")
            state["full_vae"] = self.vae
            self._interrupt = False

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> "FakePipe":
            state["from_pretrained_calls"] += 1
            inst = cls()
            state["pipe_instance"] = inst
            return inst

        def to(self, *args: Any, **kwargs: Any) -> "FakePipe":
            return self

        def set_progress_bar_config(self, disable: bool = True) -> None:
            pass

        def load_lora_weights(self, *args: Any, **kwargs: Any) -> None:
            state["load_lora_calls"] += 1

        def enable_lora(self) -> None:
            state["enable_lora_calls"] += 1
            state["lora_enabled"] = True

        def disable_lora(self) -> None:
            state["disable_lora_calls"] += 1
            state["lora_enabled"] = False

        def set_adapters(self, names: list[str], adapter_weights: list[float] | None = None) -> None:
            state["set_adapters_calls"].append((list(names), list(adapter_weights or [])))

        def __call__(
            self,
            *,
            prompt: str | None = None,
            negative_prompt: str | None = None,
            prompt_embeds: Any = None,
            negative_prompt_embeds: Any = None,
            pooled_prompt_embeds: Any = None,
            negative_pooled_prompt_embeds: Any = None,
            image: FakePil,
            strength: float = 0.65,
            num_inference_steps: int = 8,
            guidance_scale: float = 7.5,
            generator: FakeGenerator | None = None,
            callback_on_step_end: Any = None,
        ) -> Any:
            state["call_index"] += 1
            idx = state["call_index"]
            in_rgb = image.tobytes()
            w, h = image.size
            rec = {
                "call_index": idx,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "used_prompt_embeds": prompt_embeds is not None,
                "steps": num_inference_steps,
                "strength": strength,
                "guidance_scale": guidance_scale,
                "scheduler_class": type(self.scheduler).__name__,
                "scheduler_obj": self.scheduler,
                "use_karras_sigmas": bool(getattr(self.scheduler, "use_karras_sigmas", False)),
                "lora_enabled": bool(state["lora_enabled"]),
                "vae_kind": getattr(self.vae, "kind", "unknown"),
                "size": (w, h),
                "input_rgb": in_rgb,
            }
            state["pipe_calls"].append(rec)

            if idx in cancel_map and callback_on_step_end is not None:
                cancel_map[idx].set()
                callback_on_step_end(self, 0, 500, {})

            if idx in fail_map:
                raise fail_map[idx]

            return types.SimpleNamespace(images=[FakePil("RGB", (w, h), in_rgb)])

    if include_encode_prompt:
        def _encode_prompt(
            self: Any,
            *,
            prompt: str,
            negative_prompt: str | None = None,
            do_classifier_free_guidance: bool = True,
            **kwargs: Any,
        ) -> tuple[Any, Any, Any, Any]:
            state["encode_prompt_calls"].append((prompt, negative_prompt, do_classifier_free_guidance))
            tag = f"{prompt}|{negative_prompt}|{do_classifier_free_guidance}"
            return (f"pe:{tag}", f"npe:{tag}" if do_classifier_free_guidance else None, f"ppe:{tag}", f"nppe:{tag}" if do_classifier_free_guidance else None)

        FakePipe.encode_prompt = _encode_prompt  # type: ignore[attr-defined]

    diffusers_ns: dict[str, Any] = {
        "StableDiffusionXLImg2ImgPipeline": FakePipe,
        "EulerDiscreteScheduler": EulerDiscreteScheduler,
        "EulerAncestralDiscreteScheduler": EulerAncestralDiscreteScheduler,
        "DDIMScheduler": DDIMScheduler,
        "LCMScheduler": LCMScheduler,
    }
    if include_dpmpp:
        diffusers_ns["DPMSolverMultistepScheduler"] = DPMSolverMultistepScheduler
    if include_tiny_vae:
        diffusers_ns["AutoencoderTiny"] = FakeAutoencoderTiny

    fake_diffusers = types.SimpleNamespace(**diffusers_ns)
    return fake_torch, fake_diffusers, fake_pil, state


# ---------------------------------------------------------------------------
# 1. Preset Registry, Resolution & Parameter Validation
# ---------------------------------------------------------------------------


class TestPreviewPresetResolutionAndValidation(unittest.TestCase):
    def test_preview_presets_registry_values_and_immutability(self) -> None:
        self.assertEqual(DEFAULT_PREVIEW_PRESET, "lcm_default")
        self.assertEqual(
            VALID_PREVIEW_PRESETS,
            ("lcm_default", "nonlcm_karras_fast", "nonlcm_karras_detail"),
        )
        self.assertEqual(tuple(PREVIEW_PRESETS.keys()), VALID_PREVIEW_PRESETS)

        # MappingProxyType prevents external mutation
        with self.assertRaises(TypeError):
            PREVIEW_PRESETS["custom"] = PREVIEW_PRESETS["lcm_default"]  # type: ignore[index]

        lcm = PREVIEW_PRESETS["lcm_default"]
        self.assertEqual(lcm.name, "lcm_default")
        self.assertEqual(lcm.scheduler, "lcm")
        self.assertTrue(lcm.use_lcm_lora)
        self.assertFalse(lcm.override_request_settings)
        self.assertFalse(lcm.use_full_vae)

        fast = PREVIEW_PRESETS["nonlcm_karras_fast"]
        self.assertEqual(fast.name, "nonlcm_karras_fast")
        self.assertEqual(fast.scheduler, "dpmpp_2m_karras")
        self.assertFalse(fast.use_lcm_lora)
        self.assertEqual(fast.steps, 8)
        self.assertAlmostEqual(fast.guidance_scale, 5.0)
        self.assertAlmostEqual(fast.strength, 0.65)
        self.assertEqual(fast.effective_steps, 5)
        self.assertTrue(fast.use_full_vae)
        self.assertTrue(fast.supports_negative_prompt)
        self.assertTrue(fast.override_request_settings)
        self.assertEqual(fast.to_dict()["effective_steps"], 5)

        detail = PREVIEW_PRESETS["nonlcm_karras_detail"]
        self.assertEqual(detail.name, "nonlcm_karras_detail")
        self.assertEqual(detail.scheduler, "dpmpp_2m_karras")
        self.assertFalse(detail.use_lcm_lora)
        self.assertEqual(detail.steps, 10)
        self.assertAlmostEqual(detail.guidance_scale, 5.0)
        self.assertAlmostEqual(detail.strength, 0.70)
        self.assertEqual(detail.effective_steps, 7)
        self.assertTrue(detail.use_full_vae)
        self.assertTrue(detail.supports_negative_prompt)
        self.assertTrue(detail.override_request_settings)
        self.assertEqual(detail.to_dict()["steps"], 10)

    def test_resolve_preview_preset_valid_and_invalid_inputs(self) -> None:
        self.assertEqual(resolve_preview_preset(None), PREVIEW_PRESETS["lcm_default"])
        self.assertEqual(resolve_preview_preset("lcm_default"), PREVIEW_PRESETS["lcm_default"])
        self.assertEqual(resolve_preview_preset("  nonlcm_karras_fast  "), PREVIEW_PRESETS["nonlcm_karras_fast"])
        self.assertEqual(resolve_preview_preset("nonlcm_karras_detail"), PREVIEW_PRESETS["nonlcm_karras_detail"])

        for bad in ("", "   ", "unknown_preset", "dpmpp_karras", "LCM_DEFAULT", 123, ["nonlcm_karras_fast"]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resolve_preview_preset(bad)  # type: ignore[arg-type]

        # Invalid PreviewPresetSpec fields are rejected cleanly
        bad_specs = [
            PreviewPresetSpec("x", "x", "invalid_sched", False, 8, 5.0, 0.65),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 0, 5.0, 0.65),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, True, 5.0, 0.65),  # type: ignore[arg-type]
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 8, 5.0, 0.0),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 8, 5.0, 1.5),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 8, 5.0, float("nan")),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 8, -0.5, 0.65),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 8, float("inf"), 0.65),
            PreviewPresetSpec("x", "x", "dpmpp_2m_karras", False, 1, 5.0, 0.5),  # eff steps == 0
        ]
        for spec in bad_specs:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    resolve_preview_preset(spec)

    def test_engine_init_setter_and_generate_reject_invalid_preset(self) -> None:
        ft, fd, fp, _ = _build_mock_cuda_stack()
        with self.assertRaises(ValueError):
            DiffusersInferenceEngine(
                InferenceEngineConfig(backend="diffusers", device="cuda"),
                torch_module=ft,
                diffusers_module=fd,
                pil_image_module=fp,
                preview_preset="no_such_preset",
            )

        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(backend="diffusers", device="cuda", silhouette_mode="preserve"),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
        )
        self.assertEqual(eng.preview_preset, "lcm_default")
        with self.assertRaises(ValueError):
            eng.set_preview_preset("bogus")
        self.assertEqual(eng.preview_preset, "lcm_default")

        eng.load()
        req = _build_simple_request(mode="preview")
        with self.assertRaises(ValueError):
            eng.generate(req, cancel_event=threading.Event(), preview_preset="bogus")
        # Also rejected on finish requests so typos never fail silently
        fin_req = _build_simple_request(mode="finish", steps=24, strength=0.65, guidance_scale=7.0)
        with self.assertRaises(ValueError):
            eng.generate(fin_req, cancel_event=threading.Event(), preview_preset="bogus")


# ---------------------------------------------------------------------------
# 2. Execution, Scheduler Caching, LoRA Toggling & Finish Isolation
# ---------------------------------------------------------------------------


class TestNonLcmPreviewPresetExecutionAndCaching(unittest.TestCase):
    def test_preset_execution_specs_and_negative_prompt_behavior(self) -> None:
        ft, fd, fp, state = _build_mock_cuda_stack(
            include_tiny_vae=True,
            mutate_config_on_from_config=True,
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                preview_no_cfg=True,  # LCM preview has CFG off, non-LCM presets still enable CFG=5.0!
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
        )
        meta = eng.load()
        self.assertEqual(meta.extra["preview_preset"], "lcm_default")
        self.assertEqual(meta.extra["available_preview_presets"], list(VALID_PREVIEW_PRESETS))
        self.assertFalse(meta.supports_preview_negative_prompt)
        # Base config was cloned defensively and never polluted by fake from_config mutation
        self.assertNotIn("mutated_by_from_config", eng._base_scheduler_config)

        # 1) Default lcm_default preserves 100% backward compatibility
        req_lcm = _build_simple_request(
            mode="preview",
            steps=4,
            strength=0.55,
            guidance_scale=1.0,
            negative_prompt="blurry",
        )
        out_lcm = eng.generate(req_lcm, cancel_event=threading.Event())
        c0 = state["pipe_calls"][0]
        self.assertEqual(c0["scheduler_class"], "LCMScheduler")
        self.assertTrue(c0["lora_enabled"])
        self.assertEqual(c0["vae_kind"], "tiny")
        self.assertEqual(c0["steps"], 4)
        self.assertAlmostEqual(c0["strength"], 0.55)
        self.assertAlmostEqual(c0["guidance_scale"], 1.0)
        self.assertIsNone(c0["negative_prompt"])
        self.assertEqual(out_lcm.applied_settings["preview_preset"], "lcm_default")
        self.assertFalse(out_lcm.applied_settings["preview_preset_override_applied"])
        self.assertEqual(out_lcm.applied_settings["scheduler"], "lcm")
        self.assertTrue(out_lcm.applied_settings["lcm_lora_active"])
        self.assertEqual(out_lcm.applied_settings["active_vae"], "tiny")

        # 2) Switch runtime preset to nonlcm_karras_fast -> DPM++ 2M Karras, 8 steps, CFG 5.0, str 0.65, LoRA off, Full VAE
        eng.set_preview_preset("nonlcm_karras_fast")
        out_fast = eng.generate(req_lcm, cancel_event=threading.Event())
        c1 = state["pipe_calls"][1]
        self.assertEqual(c1["scheduler_class"], "DPMSolverMultistepScheduler")
        self.assertTrue(c1["use_karras_sigmas"])
        self.assertFalse(c1["lora_enabled"])
        self.assertEqual(c1["vae_kind"], "full")
        self.assertEqual(c1["steps"], 8)
        self.assertAlmostEqual(c1["strength"], 0.65)
        self.assertAlmostEqual(c1["guidance_scale"], 5.0)
        self.assertEqual(c1["negative_prompt"], "blurry")
        self.assertEqual(out_fast.applied_settings["preview_preset"], "nonlcm_karras_fast")
        self.assertTrue(out_fast.applied_settings["preview_preset_override_applied"])
        self.assertEqual(out_fast.applied_settings["scheduler"], "dpmpp_2m_karras")
        self.assertFalse(out_fast.applied_settings["lcm_lora_active"])
        self.assertEqual(out_fast.applied_settings["steps"], 8)
        self.assertEqual(out_fast.applied_settings["effective_steps"], 5)
        self.assertAlmostEqual(out_fast.applied_settings["strength"], 0.65)
        self.assertAlmostEqual(out_fast.applied_settings["guidance_scale"], 5.0)
        self.assertEqual(out_fast.applied_settings["active_vae"], "full")
        self.assertFalse(out_fast.applied_settings["preview_tiny_vae_active"])
        self.assertTrue(out_fast.applied_settings["negative_prompt_applied"])

        # 3) Switch runtime preset to nonlcm_karras_detail -> DPM++ 2M Karras, 10 steps, CFG 5.0, str 0.70, LoRA off, Full VAE
        eng.set_preview_preset("nonlcm_karras_detail")
        out_detail = eng.generate(req_lcm, cancel_event=threading.Event())
        c2 = state["pipe_calls"][2]
        self.assertEqual(c2["scheduler_class"], "DPMSolverMultistepScheduler")
        self.assertTrue(c2["use_karras_sigmas"])
        self.assertIs(c2["scheduler_obj"], c1["scheduler_obj"])  # Reused cached instance!
        self.assertFalse(c2["lora_enabled"])
        self.assertEqual(c2["vae_kind"], "full")
        self.assertEqual(c2["steps"], 10)
        self.assertAlmostEqual(c2["strength"], 0.70)
        self.assertAlmostEqual(c2["guidance_scale"], 5.0)
        self.assertEqual(out_detail.applied_settings["preview_preset"], "nonlcm_karras_detail")
        self.assertEqual(out_detail.applied_settings["steps"], 10)
        self.assertEqual(out_detail.applied_settings["effective_steps"], 7)
        self.assertAlmostEqual(out_detail.applied_settings["strength"], 0.70)
        self.assertAlmostEqual(out_detail.applied_settings["guidance_scale"], 5.0)

        # 4) Finish mode stays 100% isolated from active preview preset
        req_fin = _build_simple_request(
            mode="finish",
            steps=28,
            strength=0.74,
            guidance_scale=7.5,
            negative_prompt="watermark",
        )
        out_fin = eng.generate(req_fin, cancel_event=threading.Event())
        c3 = state["pipe_calls"][3]
        self.assertEqual(c3["scheduler_class"], "EulerDiscreteScheduler")
        self.assertFalse(c3["lora_enabled"])
        self.assertEqual(c3["vae_kind"], "full")
        self.assertEqual(c3["steps"], 28)
        self.assertAlmostEqual(c3["strength"], 0.74)
        self.assertAlmostEqual(c3["guidance_scale"], 7.5)
        self.assertIsNone(out_fin.applied_settings["preview_preset"])
        self.assertEqual(out_fin.applied_settings["configured_preview_preset"], "nonlcm_karras_detail")
        self.assertTrue(out_fin.applied_settings["mode_switched"])

        # DPMSolverMultistepScheduler was built strictly ONCE across all calls, zero weight reloads
        dpmpp_builds = [b for b in state["scheduler_builds"] if b[0] == "DPMSolverMultistepScheduler"]
        self.assertEqual(dpmpp_builds, [("DPMSolverMultistepScheduler", True)])
        self.assertEqual(state["from_pretrained_calls"], 1)
        self.assertEqual(state["load_lora_calls"], 1)
        self.assertNotIn("mutated_by_from_config", eng._base_scheduler_config)

    def test_startup_precache_shared_scheduler_and_redundant_lora_walk_avoidance(self) -> None:
        # When finish scheduler defaults to preset's dpmpp_2m_karras (config.scheduler=None)
        # AND preview_preset="nonlcm_karras_fast", DPMSolverMultistepScheduler is built strictly ONCE!
        ft, fd, fp, state = _build_mock_cuda_stack(include_tiny_vae=True)
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler=None,
                silhouette_mode="preserve",
                preview_no_cfg=True,
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="nonlcm_karras_fast",
        )
        meta = eng.load()
        self.assertTrue(meta.supports_preview_negative_prompt)
        self.assertEqual(meta.scheduler, "dpmpp_2m_karras")
        self.assertEqual(eng.cached_schedulers, ("dpmpp_2m_karras", "lcm"))
        dpmpp_builds = [b for b in state["scheduler_builds"] if b[0] == "DPMSolverMultistepScheduler"]
        self.assertEqual(dpmpp_builds, [("DPMSolverMultistepScheduler", True)])

        # Load disabled LoRA once (disable_lora_calls == 1). Consecutive non-LCM previews + finish
        # should NOT redundantly walk PEFT UNet modules!
        self.assertEqual(state["disable_lora_calls"], 1)
        self.assertEqual(state["enable_lora_calls"], 0)
        req_prev = _build_simple_request(mode="preview")
        req_fin = _build_simple_request(mode="finish", steps=25, strength=0.74, guidance_scale=7.5)
        eng.generate(req_prev, cancel_event=threading.Event())
        eng.generate(req_prev, cancel_event=threading.Event())
        eng.generate(req_fin, cancel_event=threading.Event())
        self.assertEqual(state["disable_lora_calls"], 1)
        self.assertEqual(state["enable_lora_calls"], 0)
        self.assertEqual(len([b for b in state["scheduler_builds"] if b[0] == "DPMSolverMultistepScheduler"]), 1)

        # Switching to lcm_default enables LoRA once; 2nd lcm_default preview skips redundant enable_lora
        eng.set_preview_preset("lcm_default")
        eng.generate(req_prev, cancel_event=threading.Event())
        eng.generate(req_prev, cancel_event=threading.Event())
        self.assertEqual(state["enable_lora_calls"], 1)
        self.assertEqual(len(state["set_adapters_calls"]), 1)

    def test_missing_dpmpp_scheduler_raises_engine_load_error(self) -> None:
        ft, fd, fp, _ = _build_mock_cuda_stack(include_dpmpp=False)
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                use_prompt_cache=False,
                use_preview_tiny_vae=False,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="nonlcm_karras_fast",
        )
        with self.assertRaises(EngineLoadError):
            eng.load()

    def test_prompt_embed_cache_separates_lcm_cfg15_and_nonlcm_cfg50(self) -> None:
        ft, fd, fp, state = _build_mock_cuda_stack(
            include_tiny_vae=False,
            include_encode_prompt=True,
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                use_prompt_cache=True,
                use_preview_tiny_vae=False,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
        )
        eng.load()
        req = _build_simple_request(mode="preview", steps=6, strength=0.65, guidance_scale=1.5)

        eng.generate(req, cancel_event=threading.Event())  # miss: CFG=1.5
        eng.generate(req, cancel_event=threading.Event(), preview_preset="nonlcm_karras_fast")  # miss: CFG=5.0
        eng.generate(req, cancel_event=threading.Event(), preview_preset="nonlcm_karras_detail")  # hit: CFG=5.0!
        eng.generate(req, cancel_event=threading.Event())  # hit: CFG=1.5!

        self.assertEqual(len(state["encode_prompt_calls"]), 2)
        self.assertTrue(all(c["used_prompt_embeds"] for c in state["pipe_calls"]))
        assert eng._prompt_cache is not None
        stats = eng._prompt_cache.stats()
        self.assertEqual(stats["misses"], 2)
        self.assertEqual(stats["hits"], 2)

    def test_stream_preview_falls_back_cleanly_for_nonlcm_presets(self) -> None:
        ft, fd, fp, state = _build_mock_cuda_stack(include_tiny_vae=True)
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                enable_stream_preview=True,
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="nonlcm_karras_fast",
        )
        eng.load()
        req = _build_simple_request(
            mode="preview",
            phase="stroke_stream",
            stream_mode="stream_diffusion",
        )
        out = eng.generate(req, cancel_event=threading.Event())
        self.assertFalse(out.applied_settings["stream_preview_applied"])
        self.assertIn(
            "UNSUPPORTED_NONLCM_PREVIEW_PRESET_IN_STREAM_BATCH",
            out.applied_settings["stream_fallback_reasons"],
        )
        self.assertEqual(out.applied_settings["scheduler"], "dpmpp_2m_karras")
        self.assertFalse(out.applied_settings["lcm_lora_active"])
        self.assertEqual(state["pipe_calls"][0]["steps"], 8)
        self.assertAlmostEqual(state["pipe_calls"][0]["guidance_scale"], 5.0)

    def test_custom_preview_preset_spec_without_settings_override(self) -> None:
        ft, fd, fp, state = _build_mock_cuda_stack(include_tiny_vae=True)
        custom = PreviewPresetSpec(
            name="custom_karras_passthrough",
            label="Custom Karras passthrough",
            scheduler="dpmpp_2m_karras",
            use_lcm_lora=False,
            steps=9,
            guidance_scale=5.5,
            strength=0.68,
            use_full_vae=True,
            override_request_settings=False,
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset=custom,
        )
        eng.load()
        self.assertIn("dpmpp_2m_karras", eng.cached_schedulers)
        req = _build_simple_request(mode="preview", steps=12, strength=0.60, guidance_scale=4.5)
        out = eng.generate(req, cancel_event=threading.Event())
        c0 = state["pipe_calls"][0]
        self.assertEqual(c0["scheduler_class"], "DPMSolverMultistepScheduler")
        self.assertTrue(c0["use_karras_sigmas"])
        self.assertFalse(c0["lora_enabled"])
        self.assertEqual(c0["vae_kind"], "full")
        self.assertEqual(c0["steps"], 12)
        self.assertAlmostEqual(c0["strength"], 0.60)
        self.assertAlmostEqual(c0["guidance_scale"], 4.5)
        self.assertEqual(out.applied_settings["preview_preset"], "custom_karras_passthrough")
        self.assertFalse(out.applied_settings["preview_preset_override_applied"])


# ---------------------------------------------------------------------------
# 3. try/finally Scheduler, LoRA & VAE Restoration (Normal & Exception Paths)
# ---------------------------------------------------------------------------


class TestTryFinallySchedulerAndLoraRestoration(unittest.TestCase):
    def test_transient_preset_override_restores_lcm_state_on_success(self) -> None:
        ft, fd, fp, state = _build_mock_cuda_stack(include_tiny_vae=True)
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="lcm_default",
        )
        eng.load()
        pipe = state["pipe_instance"]
        req = _build_simple_request(mode="preview", steps=6, strength=0.65, guidance_scale=1.5)

        # Establish active lcm_default state
        eng.generate(req, cancel_event=threading.Event())
        lcm_sched = pipe.scheduler
        self.assertEqual(type(lcm_sched).__name__, "LCMScheduler")
        self.assertTrue(state["lora_enabled"])
        self.assertTrue(eng.lora_enabled)
        self.assertIs(pipe.vae, state["tiny_vae"])

        # Transient per-request override to nonlcm_karras_fast
        out_fast = eng.generate(
            req,
            cancel_event=threading.Event(),
            preview_preset="nonlcm_karras_fast",
        )
        # Telemetry reflects the executed non-LCM run
        self.assertEqual(out_fast.applied_settings["preview_preset"], "nonlcm_karras_fast")
        self.assertEqual(out_fast.applied_settings["scheduler"], "dpmpp_2m_karras")
        self.assertFalse(out_fast.applied_settings["lcm_lora_active"])
        self.assertEqual(out_fast.applied_settings["active_vae"], "full")
        self.assertEqual(state["pipe_calls"][1]["scheduler_class"], "DPMSolverMultistepScheduler")
        self.assertFalse(state["pipe_calls"][1]["lora_enabled"])
        self.assertEqual(state["pipe_calls"][1]["vae_kind"], "full")

        # Post-return state is restored bit-for-bit to lcm_default via finally:
        self.assertIs(pipe.scheduler, lcm_sched)
        self.assertEqual(eng.active_scheduler_name, "lcm")
        self.assertTrue(state["lora_enabled"])
        self.assertTrue(eng.lora_enabled)
        self.assertIs(pipe.vae, state["tiny_vae"])
        self.assertEqual(eng._active_vae, "tiny")
        self.assertEqual(eng._active_mode, "preview")

        # Subsequent default call runs cleanly as LCM without leakage
        out_next = eng.generate(req, cancel_event=threading.Event())
        self.assertEqual(out_next.applied_settings["scheduler"], "lcm")
        self.assertTrue(out_next.applied_settings["lcm_lora_active"])
        self.assertEqual(state["pipe_calls"][2]["scheduler_class"], "LCMScheduler")
        self.assertTrue(state["pipe_calls"][2]["lora_enabled"])
        self.assertEqual(state["pipe_calls"][2]["vae_kind"], "tiny")

    def test_transient_lcm_override_restores_nonlcm_state_on_success(self) -> None:
        ft, fd, fp, state = _build_mock_cuda_stack(include_tiny_vae=True)
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="nonlcm_karras_detail",
        )
        eng.load()
        pipe = state["pipe_instance"]
        req = _build_simple_request(mode="preview", steps=6, strength=0.65, guidance_scale=1.5)

        eng.generate(req, cancel_event=threading.Event())
        dpmpp_sched = pipe.scheduler
        self.assertEqual(type(dpmpp_sched).__name__, "DPMSolverMultistepScheduler")
        self.assertFalse(state["lora_enabled"])
        self.assertIs(pipe.vae, state["full_vae"])

        # Transient override to lcm_default
        out_lcm = eng.generate(req, cancel_event=threading.Event(), preview_preset="lcm_default")
        self.assertEqual(out_lcm.applied_settings["scheduler"], "lcm")
        self.assertTrue(out_lcm.applied_settings["lcm_lora_active"])
        self.assertEqual(out_lcm.applied_settings["active_vae"], "tiny")
        self.assertTrue(state["pipe_calls"][1]["lora_enabled"])
        self.assertEqual(state["pipe_calls"][1]["vae_kind"], "tiny")

        # Immediately restored back to nonlcm_karras_detail state
        self.assertIs(pipe.scheduler, dpmpp_sched)
        self.assertEqual(eng.active_scheduler_name, "dpmpp_2m_karras")
        self.assertFalse(state["lora_enabled"])
        self.assertFalse(eng.lora_enabled)
        self.assertIs(pipe.vae, state["full_vae"])
        self.assertEqual(eng._active_vae, "full")

    def test_try_finally_restores_state_on_runtime_error_oom_and_cancellation(self) -> None:
        cancel_ev = threading.Event()
        ft, fd, fp, state = _build_mock_cuda_stack(
            include_tiny_vae=True,
            fail_on_call={
                2: RuntimeError("simulated unet kernel failure"),
                3: RuntimeError("CUDA out of memory while running finish"),
            },
            cancel_on_step_call={
                5: cancel_ev,
            },
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="lcm_default",
        )
        eng.load()
        pipe = state["pipe_instance"]
        req_prev = _build_simple_request(mode="preview", steps=6, strength=0.65, guidance_scale=1.5)
        req_fin = _build_simple_request(mode="finish", steps=24, strength=0.70, guidance_scale=7.5)

        # Call 1: establish lcm_default state
        eng.generate(req_prev, cancel_event=threading.Event())
        lcm_sched = pipe.scheduler
        self.assertTrue(state["lora_enabled"])
        self.assertIs(pipe.vae, state["tiny_vae"])

        # Call 2: nonlcm_karras_fast raises RuntimeError -> EngineRuntimeError, state restored to LCM!
        with self.assertRaises(EngineRuntimeError):
            eng.generate(
                req_prev,
                cancel_event=threading.Event(),
                preview_preset="nonlcm_karras_fast",
            )
        self.assertEqual(state["pipe_calls"][1]["scheduler_class"], "DPMSolverMultistepScheduler")
        self.assertFalse(state["pipe_calls"][1]["lora_enabled"])
        self.assertIs(pipe.scheduler, lcm_sched)
        self.assertTrue(state["lora_enabled"])
        self.assertTrue(eng.lora_enabled)
        self.assertIs(pipe.vae, state["tiny_vae"])
        self.assertEqual(eng._active_mode, "preview")

        # Call 3: finish raises CUDA OOM -> GpuOutOfMemoryError, state restored to LCM!
        with self.assertRaises(GpuOutOfMemoryError):
            eng.generate(req_fin, cancel_event=threading.Event())
        self.assertEqual(state["pipe_calls"][2]["scheduler_class"], "EulerDiscreteScheduler")
        self.assertFalse(state["pipe_calls"][2]["lora_enabled"])
        self.assertIs(pipe.scheduler, lcm_sched)
        self.assertTrue(state["lora_enabled"])
        self.assertIs(pipe.vae, state["tiny_vae"])
        self.assertEqual(eng._active_mode, "preview")

        # Call 4: finish succeeds -> establishes Euler + LoRA off + Full VAE
        eng.generate(req_fin, cancel_event=threading.Event())
        euler_sched = pipe.scheduler
        self.assertEqual(type(euler_sched).__name__, "EulerDiscreteScheduler")
        self.assertFalse(state["lora_enabled"])
        self.assertIs(pipe.vae, state["full_vae"])
        self.assertEqual(eng._active_mode, "finish")

        # Call 5: lcm_default preview cancelled mid-step -> JobCancelledError, state restored to finish!
        with self.assertRaises(JobCancelledError):
            eng.generate(req_prev, cancel_event=cancel_ev)
        self.assertEqual(state["pipe_calls"][4]["scheduler_class"], "LCMScheduler")
        self.assertTrue(state["pipe_calls"][4]["lora_enabled"])
        self.assertIs(pipe.scheduler, euler_sched)
        self.assertEqual(eng.active_scheduler_name, "euler")
        self.assertFalse(state["lora_enabled"])
        self.assertFalse(eng.lora_enabled)
        self.assertIs(pipe.vae, state["full_vae"])
        self.assertEqual(eng._active_mode, "finish")

    def test_try_finally_restores_state_when_crop_detail_stage_fails(self) -> None:
        # Call 1 = establish LCM preview; Call 2 = main pass of nonlcm_karras_detail succeeds;
        # Call 3 = #76 crop-detail pass fails -> finally: MUST still restore LCM state!
        ft, fd, fp, state = _build_mock_cuda_stack(
            include_tiny_vae=True,
            fail_on_call={3: RuntimeError("crop detail pass failure")},
        )
        eng = DiffusersInferenceEngine(
            InferenceEngineConfig(
                backend="diffusers",
                device="cuda",
                scheduler="euler",
                silhouette_mode="preserve",
                regional_strategy="pixel",
                use_prompt_cache=False,
                use_preview_tiny_vae=True,
            ),
            torch_module=ft,
            diffusers_module=fd,
            pil_image_module=fp,
            preview_preset="lcm_default",
        )
        eng.load()
        pipe = state["pipe_instance"]

        base_req = _build_simple_request(mode="preview", size=64)
        eng.generate(base_req, cancel_event=threading.Event())
        lcm_sched = pipe.scheduler
        self.assertTrue(state["lora_enabled"])
        self.assertIs(pipe.vae, state["tiny_vae"])

        mask = _make_rect_mask(64, 64, 16, 16, 48, 48)
        mat = MaterialSpec(
            id="mat_lace",
            name="Floral Lace",
            prompt="pink floral lace",
            color="#FFD4D4",
            palette_colors=("#FFD4D4",),
            opacity=0.85,
            mask_image=mask_weights_to_rgba_image(64, 64, mask),
            mask_weights=mask,
        )
        crop_req = _build_simple_request(
            mode="preview",
            size=64,
            crop_detail_mode="force",
            materials=(mat,),
        )
        with self.assertRaises(EngineRuntimeError):
            eng.generate(
                crop_req,
                cancel_event=threading.Event(),
                preview_preset="nonlcm_karras_detail",
            )

        self.assertIs(pipe.scheduler, lcm_sched)
        self.assertTrue(state["lora_enabled"])
        self.assertIs(pipe.vae, state["tiny_vae"])
        self.assertEqual(eng._active_mode, "preview")


# ---------------------------------------------------------------------------
# 4. Integration with Material Texture Prior & Detail Metrics
# ---------------------------------------------------------------------------


class TestNonLcmPresetMaterialTexturePriorIntegration(unittest.TestCase):
    def test_texture_prior_with_nonlcm_presets_and_plain_control_zero_mutation(self) -> None:
        req, masks = _build_four_material_request(mode="preview", interior_alpha_mode="auto")
        raw_rgb = composite_rgba_over_rgb(req.image, (255, 255, 255))

        for preset_name, expected_steps, expected_strength in (
            ("nonlcm_karras_fast", 8, 0.65),
            ("nonlcm_karras_detail", 10, 0.70),
        ):
            with self.subTest(preset=preset_name):
                ft, fd, fp, state = _build_mock_cuda_stack(include_tiny_vae=True)
                eng = DiffusersInferenceEngine(
                    InferenceEngineConfig(
                        backend="diffusers",
                        device="cuda",
                        scheduler="euler",
                        silhouette_mode="preserve",
                        regional_strategy="pixel",
                        use_prompt_cache=False,
                        use_preview_tiny_vae=True,
                    ),
                    torch_module=ft,
                    diffusers_module=fd,
                    pil_image_module=fp,
                    preview_preset=preset_name,
                )
                self.assertTrue(eng.enable_texture_prior)
                eng.load()

                out = eng.generate(req, cancel_event=threading.Event())
                app = out.applied_settings
                self.assertEqual(app["preview_preset"], preset_name)
                self.assertEqual(app["scheduler"], "dpmpp_2m_karras")
                self.assertFalse(app["lcm_lora_active"])
                self.assertEqual(app["steps"], expected_steps)
                self.assertAlmostEqual(app["strength"], expected_strength)
                self.assertAlmostEqual(app["guidance_scale"], 5.0)
                self.assertEqual(app["active_vae"], "full")
                self.assertTrue(app["texture_prior_enabled"])
                self.assertTrue(app["texture_prior_applied"])
                self.assertEqual(
                    app["texture_prior_materials"],
                    {"mat_wood": "wood", "mat_metal": "metal", "mat_lace": "lace"},
                )

                # Plain #FFD4D4 control region received strictly 0 bytes mutated in SDXL input!
                pipe_in_rgb = state["pipe_calls"][0]["input_rgb"]
                plain_diffs = sum(
                    1
                    for i, mv in enumerate(masks["mat_plain"])
                    if mv > 0 and pipe_in_rgb[i * 3 : i * 3 + 3] != raw_rgb[i * 3 : i * 3 + 3]
                )
                self.assertEqual(plain_diffs, 0)

                # Quantitative detail metrics verify crisp wood/metal/lace detail vs flat plain control
                hf_lace = compute_high_freq_texture_energy(out.image, masks["mat_lace"])
                hf_plain = compute_high_freq_texture_energy(out.image, masks["mat_plain"])
                self.assertGreater(hf_lace["high_freq_energy"], 0.01)
                self.assertEqual(hf_plain["high_freq_energy"], 0.0)

                aniso_wood = compute_directional_anisotropy(out.image, masks["mat_wood"])
                self.assertGreater(aniso_wood["directional_grain_score"], 0.4)

                hl_metal = compute_highlight_contrast(out.image, masks["mat_metal"])
                self.assertGreater(hl_metal["highlight_contrast_score"], 0.01)

                # End-to-end #77 lace pore carving (> 8%) with 0 opaque holes on wood/metal/plain
                self.assertGreater(_count_transparent_ratio(out.image, masks["mat_lace"]), 0.08)
                self.assertEqual(_count_transparent_ratio(out.image, masks["mat_wood"]), 0.0)
                self.assertEqual(_count_transparent_ratio(out.image, masks["mat_metal"]), 0.0)
                self.assertEqual(_count_transparent_ratio(out.image, masks["mat_plain"]), 0.0)

                # Per-request opt-out enable_texture_prior=False passes raw flat RGB cleanly
                prev_calls = len(state["pipe_calls"])
                out_opt_out = eng.generate(
                    req,
                    cancel_event=threading.Event(),
                    enable_texture_prior=False,
                )
                self.assertFalse(out_opt_out.applied_settings["texture_prior_enabled"])
                self.assertFalse(out_opt_out.applied_settings["texture_prior_applied"])
                self.assertEqual(out_opt_out.applied_settings["texture_prior_materials"], {})
                self.assertEqual(state["pipe_calls"][prev_calls]["input_rgb"], raw_rgb)
                self.assertEqual(_count_transparent_ratio(out_opt_out.image, masks["mat_lace"]), 0.0)

    def test_nonlcm_preset_lasso_zero_outside_mutation_preserve_and_refine(self) -> None:
        lasso = _make_rect_mask(128, 128, 0, 0, 64, 128)
        for sil_mode in ("preserve", "refine"):
            with self.subTest(silhouette_mode=sil_mode):
                req, masks = _build_four_material_request(
                    mode="preview",
                    interior_alpha_mode="auto",
                    region_mask_weights=lasso,
                )
                ft, fd, fp, _ = _build_mock_cuda_stack(include_tiny_vae=True)
                eng = DiffusersInferenceEngine(
                    InferenceEngineConfig(
                        backend="diffusers",
                        device="cuda",
                        scheduler="euler",
                        silhouette_mode=sil_mode,
                        regional_strategy="pixel",
                        use_prompt_cache=False,
                        use_preview_tiny_vae=True,
                    ),
                    torch_module=ft,
                    diffusers_module=fd,
                    pil_image_module=fp,
                    preview_preset="nonlcm_karras_detail",
                )
                eng.load()
                out = eng.generate(req, cancel_event=threading.Event())
                self.assertEqual(out.applied_settings["preview_preset"], "nonlcm_karras_detail")
                self.assertEqual(out.applied_settings["scheduler"], "dpmpp_2m_karras")
                self.assertFalse(out.applied_settings["lcm_lora_active"])
                self.assertEqual(_count_diff_outside_mask(req.image, out.image, lasso), 0)
                self.assertGreater(_count_transparent_ratio(out.image, masks["mat_lace"]), 0.08)
                self.assertEqual(_count_transparent_ratio(out.image, masks["mat_wood"]), 0.0)


if __name__ == "__main__":
    unittest.main()
