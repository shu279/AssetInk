"""Resident Diffusers SDXL img2img inference engine for NVIDIA A100/H100 (Issues #9 & #11).

Key guarantees:
- Strict NVIDIA A100 / H100 GPU enforcement (AGENTS.md) — refuses other GPUs.
- Loads SDXL once at startup and loads LCM-LoRA once onto the same resident UNet
  so `preview` <-> `finish` switches toggle `enable_lora()`/`disable_lora()` and
  swap `LCMScheduler` <-> `EulerDiscreteScheduler` with zero weight reload.
- Applies multi-material regional conditioning (MultiDiffusion / soft-feathered
  masked regional compositing) under the shared `global_prompt` while strictly
  preserving pixels outside `region_mask` and straight transparent/semi-transparent alpha.
- Isolates optional `reference_image` conditioning (InstantStyle / IP-Adapter)
  inside `try/finally` with `unload_ip_adapter()` so previous reference images
  never leak into subsequent requests.
- Measures GPU execution via `torch.cuda.Event` + `torch.cuda.synchronize(0)` and
  peak VRAM via `torch.cuda.max_memory_allocated(0)`.
- Supports mid-flight cancellation between denoising steps via Diffusers
  `callback_on_step_end` (`pipe._interrupt = True` + `JobCancelledError`).
- Catches CUDA OOM, clears cache via `gc.collect()` + `torch.cuda.empty_cache()`,
  and surfaces structured `GpuOutOfMemoryError` (never returning HTTP 200).
"""

from __future__ import annotations

import gc
import inspect
import threading
import time
from typing import Any

from experiments.hf_revision import resolve_hf_commit_hash
from server.inference.base import (
    VALID_DTYPES,
    VALID_INTERIOR_ALPHA_MODES,
    VALID_SCHEDULERS,
    VALID_SILHOUETTE_MODES,
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceEngineConfig,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
    check_allowed_gpu_name,
    compose_output_rgba,
    composite_rgba_over_rgb,
    crop_rgb,
    pad_rgb_to_multiple,
)
from server.inference.interior_alpha import (
    apply_interior_material_translucency,
    infer_material_translucency_mode,
)
from server.inference.latent_multidiffusion import (
    LatentRegionSpec,
    run_latent_multidiffusion_img2img,
)
from server.inference.material_reference import (
    ResolvedRegionReference,
    prepare_material_reference_isolation_guard,
    resolve_regional_references,
)
from server.inference.presets import LoadedPresets, load_inference_presets
from server.inference.preview_accel import (
    PromptEmbedCache,
    TinyVaePreviewManager,
    prompt_kwargs_for_pipe,
)
from server.inference.prompt_i18n import (
    DEFAULT_FALLBACK_STYLE_PROMPT,
    merge_negative_prompts,
    translate_prompt_to_english,
)
from server.inference.regional import (
    RegionalConditioningPlan,
    build_regional_conditioning_plan,
    composite_regional_rgb,
)
from server.inference.silhouette import (
    analyze_silhouette_context,
    build_silhouette_refinement_prompts,
    extract_refined_foreground_alpha,
    prepare_shape_guide_rgb,
    select_studio_backdrop_rgb,
)
from server.protocol import ApiError, GenerateRequest


def _bytes_to_mb(num_bytes: int) -> float:
    return round(num_bytes / (1024.0 * 1024.0), 2)


def build_latent_region_specs(
    plan: RegionalConditioningPlan,
    *,
    negative_prompt_allowed: bool = True,
) -> list[LatentRegionSpec]:
    """Build Latent-Space MultiDiffusion region specs from a RegionalConditioningPlan.

    Ensures every material region carries its effective translated English prompt
    (falling back cleanly to `material_name` when `material_prompt` is blank),
    matching `combined_prompt` / `applied_settings`, and per-region negative prompt
    guidance for Japanese negation clauses.
    """
    latent_regions: list[LatentRegionSpec] = []
    for region in plan.regions:
        reg_neg = (
            plan.negative_prompt_for_region(region)
            if negative_prompt_allowed
            else ""
        )
        latent_regions.append(
            LatentRegionSpec(
                region_id=region.material_id,
                prompt=region.effective_material_prompt,
                mask_weights=region.mask_weights,
                is_fallback=False,
                negative_prompt=reg_neg,
                full_prompt=region.combined_prompt,
            )
        )
    if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
        latent_regions.append(
            LatentRegionSpec(
                region_id="unassigned",
                prompt="",
                mask_weights=plan.unassigned_mask_weights,
                is_fallback=True,
                negative_prompt=plan.negative_prompt if negative_prompt_allowed else "",
                full_prompt=plan.global_prompt,
            )
        )
    return latent_regions


def _apply_reference_color_tone_blend(
    rgb_bytes: bytes,
    ref_rgb: tuple[int, int, int],
    weight: float,
) -> bytes:
    """Stateless fallback reference color-tone blend when pipeline lacks IP-Adapter API."""
    blend = max(0.0, min(0.35, weight * 0.25))
    if blend <= 0.0:
        return rgb_bytes
    inv = 1.0 - blend
    luts: list[bytes] = []
    for ch_val in ref_rgb:
        table = bytearray(256)
        for v in range(256):
            blended = int(round(v * inv + ch_val * blend))
            table[v] = 0 if blended < 0 else (255 if blended > 255 else blended)
        luts.append(bytes(table))
    out = bytearray(len(rgb_bytes))
    out[0::3] = rgb_bytes[0::3].translate(luts[0])
    out[1::3] = rgb_bytes[1::3].translate(luts[1])
    out[2::3] = rgb_bytes[2::3].translate(luts[2])
    return bytes(out)


class DiffusersInferenceEngine:
    """Resident SDXL img2img backend supporting #8 presets, #11 regional materials & IP-Adapter."""

    def __init__(
        self,
        config: InferenceEngineConfig | None = None,
        *,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
        pil_image_module: Any | None = None,
    ) -> None:
        self._config = config or InferenceEngineConfig(backend="diffusers", device="cuda")
        if self._config.scheduler is not None and self._config.scheduler not in VALID_SCHEDULERS:
            raise EngineLoadError(f"Unsupported scheduler '{self._config.scheduler}'")
        if self._config.dtype not in VALID_DTYPES:
            raise EngineLoadError(f"Unsupported dtype '{self._config.dtype}'")
        if self._config.silhouette_mode not in VALID_SILHOUETTE_MODES:
            raise EngineLoadError(
                f"Unsupported silhouette_mode '{self._config.silhouette_mode}' "
                f"(expected one of {VALID_SILHOUETTE_MODES})"
            )
        if self._config.interior_alpha_mode not in VALID_INTERIOR_ALPHA_MODES:
            raise EngineLoadError(
                f"Unsupported interior_alpha_mode '{self._config.interior_alpha_mode}' "
                f"(expected one of {VALID_INTERIOR_ALPHA_MODES})"
            )
        if self._config.device != "cuda":
            raise GpuPolicyError(
                f"DiffusersInferenceEngine requires device='cuda' on NVIDIA A100/H100, got '{self._config.device}'. "
                "Use --backend stub for GPU-free CPU verification."
            )

        self._presets: LoadedPresets = load_inference_presets(
            self._config.presets_path,
            preview_no_cfg=self._config.preview_no_cfg,
            reference_image_mode=self._config.reference_image_mode,
        )
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._pil_image = pil_image_module
        self._pipe: Any | None = None
        self._schedulers: dict[str, Any] = {}
        self._lcm_lora_loaded = False
        self._lora_load_count = 0
        self._active_mode: str | None = None
        self._load_count = 0
        self._metadata: ModelMetadata | None = None
        self._prompt_cache: PromptEmbedCache | None = None
        self._tiny_vae_mgr: TinyVaePreviewManager | None = None
        self._tiny_vae_loaded = False
        self._active_vae: str = "full"

    @property
    def presets(self) -> LoadedPresets:
        return self._presets

    @property
    def silhouette_mode(self) -> str:
        return self._config.silhouette_mode

    @property
    def interior_alpha_mode(self) -> str:
        return self._config.interior_alpha_mode

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def lora_load_count(self) -> int:
        return self._lora_load_count

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._metadata

    def _import_deps(self) -> tuple[Any, Any, Any]:
        missing: list[str] = []
        torch_mod = self._torch
        diffusers_mod = self._diffusers
        pil_mod = self._pil_image

        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("torch")
        if diffusers_mod is None:
            try:
                import diffusers as diffusers_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("diffusers")
        if pil_mod is None:
            try:
                from PIL import Image as pil_mod  # type: ignore[import-not-found]
            except ImportError:
                missing.append("Pillow")

        if missing:
            raise EngineLoadError(
                f"Missing required GPU inference packages: {', '.join(missing)}. "
                "Install PyTorch CUDA wheel and experiments/requirements-gpu.txt on an A100/H100 VM, "
                "or run with --backend stub on CPU."
            )
        return torch_mod, diffusers_mod, pil_mod

    @staticmethod
    def _is_oom(torch_mod: Any, exc: BaseException) -> bool:
        oom_cls = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
        if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
            return True
        return False

    @staticmethod
    def _cleanup_cuda(torch_mod: Any) -> None:
        gc.collect()
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and hasattr(cuda, "empty_cache"):
            try:
                cuda.empty_cache()
            except Exception:
                pass

    @staticmethod
    def _snapshot_cuda_mb(torch_mod: Any) -> dict[str, float]:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is None:
            return {}
        out: dict[str, float] = {}
        try:
            out["vram_allocated_mb"] = _bytes_to_mb(int(cuda.memory_allocated(0)))
            out["vram_reserved_mb"] = _bytes_to_mb(int(cuda.memory_reserved(0)))
            out["peak_vram_allocated_mb"] = _bytes_to_mb(int(cuda.max_memory_allocated(0)))
            out["peak_vram_reserved_mb"] = _bytes_to_mb(int(cuda.max_memory_reserved(0)))
        except Exception:
            pass
        return out

    @staticmethod
    def _build_scheduler(diffusers_mod: Any, base_config: Any, scheduler_name: str) -> Any:
        if scheduler_name == "euler":
            return diffusers_mod.EulerDiscreteScheduler.from_config(base_config)
        if scheduler_name == "euler_a":
            return diffusers_mod.EulerAncestralDiscreteScheduler.from_config(base_config)
        if scheduler_name == "dpmpp_2m":
            return diffusers_mod.DPMSolverMultistepScheduler.from_config(base_config)
        if scheduler_name == "dpmpp_2m_karras":
            return diffusers_mod.DPMSolverMultistepScheduler.from_config(
                base_config, use_karras_sigmas=True
            )
        if scheduler_name == "ddim":
            return diffusers_mod.DDIMScheduler.from_config(base_config)
        if scheduler_name == "lcm":
            return diffusers_mod.LCMScheduler.from_config(base_config)
        raise EngineLoadError(f"Unsupported scheduler '{scheduler_name}'")

    def load(self) -> ModelMetadata:
        torch_mod, diffusers_mod, pil_mod = self._import_deps()
        self._torch = torch_mod
        self._diffusers = diffusers_mod
        self._pil_image = pil_mod

        if not torch_mod.cuda.is_available():
            raise GpuPolicyError(
                "CUDA is not available on this host. AssetInk Diffusers backend requires an "
                "NVIDIA A100 or H100 GPU (use --backend stub on CPU)."
            )

        device_name = str(torch_mod.cuda.get_device_name(0))
        policy_match = check_allowed_gpu_name(device_name)
        props = torch_mod.cuda.get_device_properties(0)
        total_mem_bytes = int(getattr(props, "total_memory", 0))
        vram_total_mb = _bytes_to_mb(total_mem_bytes) if total_mem_bytes > 0 else None

        # Enable TF32 matmul on A100/H100
        cuda_backend = getattr(getattr(torch_mod, "backends", None), "cuda", None)
        if cuda_backend is not None and hasattr(cuda_backend, "matmul"):
            cuda_backend.matmul.allow_tf32 = True

        dtype_map = {
            "bf16": torch_mod.bfloat16,
            "fp16": torch_mod.float16,
            "fp32": torch_mod.float32,
        }
        torch_dtype = dtype_map[self._config.dtype]

        torch_mod.cuda.synchronize(0)
        torch_mod.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()

        try:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "use_safetensors": True,
                "local_files_only": self._config.local_files_only,
                "add_watermarker": False,
            }
            if self._config.model_revision:
                load_kwargs["revision"] = self._config.model_revision
            if self._config.variant and self._config.variant.lower() != "none":
                load_kwargs["variant"] = self._config.variant
            if self._config.vae_id:
                load_kwargs["vae"] = diffusers_mod.AutoencoderKL.from_pretrained(
                    self._config.vae_id,
                    torch_dtype=torch_dtype,
                    local_files_only=self._config.local_files_only,
                )

            pipe = diffusers_mod.StableDiffusionXLImg2ImgPipeline.from_pretrained(
                self._config.model_id,
                **load_kwargs,
            )

            # Pre-instantiate both finish and preview schedulers on the single resident pipeline
            base_sched_cfg = pipe.scheduler.config
            finish_sched_name = self._config.scheduler or self._presets.finish.scheduler
            preview_sched_name = self._presets.preview.scheduler
            self._schedulers = {
                "finish": self._build_scheduler(diffusers_mod, base_sched_cfg, finish_sched_name),
                "preview": self._build_scheduler(diffusers_mod, base_sched_cfg, preview_sched_name),
            }
            pipe.scheduler = self._schedulers["finish"]
            # Explicitly cast all components (e.g. text_encoder_2 loaded from fp16 variant) to torch_dtype.
            pipe = pipe.to(device="cuda", dtype=torch_dtype)
            self._torch_dtype = torch_dtype
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)

            # Load LCM-LoRA once onto the same resident UNet (kept unfused for instant toggle)
            self._lcm_lora_loaded = False
            if (
                self._presets.preview.lcm_lora_enabled
                and self._presets.preview.lcm_lora_repo
                and hasattr(pipe, "load_lora_weights")
            ):
                lora_kwargs: dict[str, Any] = {
                    "adapter_name": self._presets.preview.lcm_lora_adapter_name,
                    "local_files_only": self._config.local_files_only,
                }
                if self._config.local_files_only:
                    lora_kwargs["weight_name"] = "pytorch_lora_weights.safetensors"
                pipe.load_lora_weights(self._presets.preview.lcm_lora_repo, **lora_kwargs)
                if hasattr(pipe, "disable_lora"):
                    pipe.disable_lora()
                self._lcm_lora_loaded = True
                self._lora_load_count = 1

            # Optional preview TAESDXL tiny VAE swapper (Issue #47): keep full VAE resident for finish
            self._tiny_vae_loaded = False
            self._tiny_vae_mgr = None
            self._active_vae = "full"
            if (
                self._config.use_preview_tiny_vae
                and hasattr(diffusers_mod, "AutoencoderTiny")
                and hasattr(pipe, "vae")
            ):
                try:
                    mgr = TinyVaePreviewManager(
                        taesdxl_repo=self._config.preview_tiny_vae_repo,
                        local_files_only=self._config.local_files_only,
                        torch_module=torch_mod,
                        diffusers_module=diffusers_mod,
                    )
                    mgr.load_tiny_vae(pipe, device="cuda", torch_dtype=torch_dtype)
                    self._tiny_vae_mgr = mgr
                    self._tiny_vae_loaded = True
                except Exception:
                    # Gracefully keep full SDXL VAE if offline cache lacks TAESDXL
                    self._tiny_vae_mgr = None
                    self._tiny_vae_loaded = False

            self._prompt_cache = (
                PromptEmbedCache(maxsize=32, torch_module=torch_mod)
                if self._config.use_prompt_cache
                else None
            )

            torch_mod.cuda.synchronize(0)
        except BaseException as exc:
            if self._is_oom(torch_mod, exc):
                details = self._snapshot_cuda_mb(torch_mod)
                self._cleanup_cuda(torch_mod)
                raise GpuOutOfMemoryError(
                    f"CUDA out of memory while loading '{self._config.model_id}': {exc}",
                    details=details,
                ) from exc
            if isinstance(exc, (GpuPolicyError, EngineLoadError)):
                raise
            raise EngineLoadError(f"Failed to load SDXL pipeline '{self._config.model_id}': {exc}") from exc

        load_wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self._pipe = pipe
        self._active_mode = None
        self._load_count += 1
        resolved_revision = resolve_hf_commit_hash(
            self._config.model_id,
            self._config.model_revision,
            pipe,
        )

        self._metadata = ModelMetadata(
            backend="diffusers",
            model_id=self._config.model_id,
            model_revision=str(resolved_revision) if resolved_revision else None,
            scheduler=finish_sched_name,
            dtype=self._config.dtype,
            pipeline_class=type(pipe).__name__,
            gpu_available=True,
            gpu_device_name=device_name,
            gpu_policy_matched=policy_match,
            vram_total_mb=vram_total_mb,
            load_wall_ms=load_wall_ms,
            model_load_count=self._load_count,
            real_gpu_verified=True,
            supports_preview_negative_prompt=self._presets.preview.supports_negative_prompt,
            lora_load_count=self._lora_load_count,
            lcm_lora_loaded=self._lcm_lora_loaded,
            preset_id=self._presets.preset_id,
            preset_verification_status=self._presets.verification_status,
            extra=self._snapshot_cuda_mb(torch_mod),
        )
        return self._metadata

    def current_vram_used_mb(self) -> float | None:
        if self._torch is None:
            return None
        cuda = getattr(self._torch, "cuda", None)
        if cuda is None or not cuda.is_available():
            return None
        try:
            return _bytes_to_mb(int(cuda.memory_allocated(0)))
        except Exception:
            return None

    def _switch_mode(self, mode: str) -> tuple[bool, float, str, bool]:
        """Switch resident pipeline between preview and finish with zero weight reload."""
        assert self._pipe is not None
        pipe = self._pipe
        t_sw = time.perf_counter()
        prev_mode = self._active_mode
        mode_switched = prev_mode is not None and prev_mode != mode

        if mode == "preview":
            pipe.scheduler = self._schedulers["preview"]
            sched_name = self._presets.preview.scheduler
            lora_active = False
            if self._lcm_lora_loaded:
                if hasattr(pipe, "enable_lora"):
                    pipe.enable_lora()
                if hasattr(pipe, "set_adapters"):
                    pipe.set_adapters(
                        [self._presets.preview.lcm_lora_adapter_name],
                        adapter_weights=[self._presets.preview.lcm_lora_scale],
                    )
                lora_active = True
            if self._tiny_vae_loaded and self._tiny_vae_mgr is not None:
                self._tiny_vae_mgr.use_preview_vae(pipe, device="cuda", torch_dtype=self._torch_dtype)
                self._active_vae = "tiny"
        else:
            if self._lcm_lora_loaded and hasattr(pipe, "disable_lora"):
                pipe.disable_lora()
            pipe.scheduler = self._schedulers["finish"]
            sched_name = self._config.scheduler or self._presets.finish.scheduler
            lora_active = False
            if self._tiny_vae_loaded and self._tiny_vae_mgr is not None:
                self._tiny_vae_mgr.use_finish_vae(pipe)
                self._active_vae = "full"

        self._active_mode = mode
        switch_ms = round((time.perf_counter() - t_sw) * 1000.0, 3)
        return mode_switched, switch_ms, sched_name, lora_active

    def _pipe_accepts_kwarg(self, pipe: Any, kwarg_name: str) -> bool:
        try:
            sig = inspect.signature(pipe.__call__)
            return kwarg_name in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            return True

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput:
        if self._pipe is None or self._metadata is None or self._torch is None or self._pil_image is None:
            raise EngineRuntimeError("DiffusersInferenceEngine.load() must succeed before generate()")

        effective_steps = int(req.settings.steps * req.settings.strength)
        if effective_steps < 1:
            raise ApiError(
                422,
                "UNSUPPORTED_SETTING",
                (
                    f"Effective denoising steps int(steps={req.settings.steps} * "
                    f"strength={req.settings.strength}) is 0; SDXL img2img requires >= 1 step"
                ),
                details={
                    "steps": req.settings.steps,
                    "strength": req.settings.strength,
                    "effective_steps": effective_steps,
                },
                request_id=req.request_id,
            )

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled before Diffusers inference started")

        torch_mod = self._torch
        pil_mod = self._pil_image
        pipe = self._pipe
        mode_preset = self._presets.preview if req.mode == "preview" else self._presets.finish
        is_refine = self._config.silhouette_mode == "refine"

        if is_refine:
            backdrop_rgb = select_studio_backdrop_rgb(req.image)
            sil_ctx = analyze_silhouette_context(req.image, req.region_mask_weights)
            refinement_margin_px = sil_ctx.margin_px
            raw_global = req.global_prompt.strip()
            t_global = translate_prompt_to_english(raw_global) if raw_global else None
            base_global = (
                (t_global.english if t_global is not None and t_global.english else raw_global)
                or DEFAULT_FALLBACK_STYLE_PROMPT
            )
            raw_neg = req.negative_prompt.strip()
            t_neg = translate_prompt_to_english(raw_neg) if raw_neg else None
            base_neg = t_neg.english if t_neg is not None else ""
            if t_global is not None and t_global.negative_hints:
                base_neg = merge_negative_prompts(base_neg, t_global.negative_hints)
            refined_global, refined_neg = build_silhouette_refinement_prompts(
                base_global,
                base_neg,
                backdrop_rgb,
                has_region_mask=req.region_mask_weights is not None,
                is_interior_only_region=sil_ctx.is_interior_only_region,
                is_full_bleed=sil_ctx.is_full_bleed,
            )
            plan = build_regional_conditioning_plan(
                req,
                silhouette_mode="refine",
                refinement_margin_px=refinement_margin_px,
                global_prompt_override=refined_global,
                negative_prompt_override=refined_neg,
                prioritize_material_prompt=not bool(raw_global),
            )
            rgb_in = prepare_shape_guide_rgb(
                req.image,
                backdrop_rgb,
                region_mask_weights=req.region_mask_weights,
            )
        else:
            backdrop_rgb = self._config.background_rgb
            refinement_margin_px = 0
            plan = build_regional_conditioning_plan(req, silhouette_mode="preserve")
            rgb_in = composite_rgba_over_rgb(req.image, backdrop_rgb)

        mode_switched, switch_ms, active_scheduler, lora_active = self._switch_mode(req.mode)

        warnings: list[str] = []
        neg_allowed = mode_preset.supports_negative_prompt and req.settings.guidance_scale > 1.0
        effective_neg = (plan.negative_prompt or None) if neg_allowed else None
        has_user_neg_intent = bool(
            req.negative_prompt.strip()
            or plan.global_negative_prompt_hints
            or plan.has_regional_negative_hints
        )
        if has_user_neg_intent and not neg_allowed:
            warnings.append(
                "negative_prompt cannot be applied under current mode/CFG settings "
                "(guidance_scale <= 1.0 or mode disables CFG)"
            )

        padded_rgb, pad_w, pad_h = pad_rgb_to_multiple(rgb_in, req.image.width, req.image.height, 8)
        pil_input = pil_mod.frombytes("RGB", (pad_w, pad_h), padded_rgb)

        supports_step_cb = self._pipe_accepts_kwarg(pipe, "callback_on_step_end")
        supports_ip_kwarg = self._pipe_accepts_kwarg(pipe, "ip_adapter_image")

        # Resolve per-material & global references with strict priority and unsupported-server guard
        ref_supported = self._presets.reference_style.method != "disabled"
        ref_resolution = resolve_regional_references(
            {m.id: m.reference for m in req.materials},
            req.reference_image,
            [r.material_id for r in plan.regions],
            server_supports_reference=ref_supported,
        )
        for ref_warn in ref_resolution.warnings:
            if ref_warn not in warnings:
                warnings.append(ref_warn)

        ref_method: str | None = None
        ref_applied = False
        guard = (
            prepare_material_reference_isolation_guard(
                pipe if supports_ip_kwarg else None,
                ip_adapter_repo=self._presets.reference_style.ip_adapter_repo,
                ip_adapter_subfolder=self._presets.reference_style.ip_adapter_subfolder,
                ip_adapter_weight=self._presets.reference_style.ip_adapter_weight,
                method=self._presets.reference_style.method,
                pil_image_module=pil_mod,
                background_rgb=self._config.background_rgb,
                device="cuda",
                torch_dtype=self._torch_dtype,
                local_files_only=self._config.local_files_only,
            )
            if ref_resolution.any_reference_applied
            else None
        )

        supports_prompt_embeds = (
            self._prompt_cache is not None
            and self._pipe_accepts_kwarg(pipe, "prompt_embeds")
            and callable(getattr(pipe, "encode_prompt", None))
        )

        def _run_single_pass(
            prompt_text: str,
            *,
            negative_prompt_text: str | None = None,
            ip_adapter_kwargs: dict[str, Any] | None = None,
        ) -> tuple[bytes, float, int]:
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before Diffusers pass")

            generator = torch_mod.Generator(device="cuda").manual_seed(req.settings.seed)
            pass_steps = 0

            def _on_step_end(
                pipeline: Any,
                step_index: int,
                timestep: Any,
                callback_kwargs: dict[str, Any],
            ) -> dict[str, Any]:
                nonlocal pass_steps
                pass_steps += 1
                if cancel_event.is_set():
                    if hasattr(pipeline, "_interrupt"):
                        pipeline._interrupt = True
                    raise JobCancelledError(
                        f"Cancelled during SDXL denoising at step {step_index + 1}"
                    )
                return callback_kwargs

            do_cfg = req.settings.guidance_scale > 1.0
            pass_neg = (
                (negative_prompt_text.strip() or None)
                if (neg_allowed and negative_prompt_text is not None)
                else effective_neg
            )
            call_kwargs: dict[str, Any] = {
                "image": pil_input,
                "strength": req.settings.strength,
                "num_inference_steps": req.settings.steps,
                "guidance_scale": req.settings.guidance_scale,
                "generator": generator,
            }
            if supports_prompt_embeds and self._prompt_cache is not None:
                embeds = self._prompt_cache.get_or_encode(
                    pipe,
                    prompt=prompt_text,
                    negative_prompt=pass_neg,
                    guidance_scale=req.settings.guidance_scale,
                    do_cfg=do_cfg,
                    model_id=self._config.model_id,
                    device="cuda",
                    dtype=self._config.dtype,
                    torch_dtype=self._torch_dtype,
                )
                call_kwargs.update(
                    prompt_kwargs_for_pipe(
                        embeds,
                        prompt=prompt_text,
                        negative_prompt=pass_neg,
                        do_cfg=do_cfg,
                    )
                )
            else:
                call_kwargs["prompt"] = prompt_text
                call_kwargs["negative_prompt"] = pass_neg

            if supports_step_cb:
                call_kwargs["callback_on_step_end"] = _on_step_end
            if ip_adapter_kwargs:
                call_kwargs.update(ip_adapter_kwargs)

            if hasattr(pipe, "_interrupt"):
                pipe._interrupt = False

            start_event = torch_mod.cuda.Event(enable_timing=True)
            end_event = torch_mod.cuda.Event(enable_timing=True)
            start_event.record()
            with torch_mod.inference_mode():
                result = pipe(**call_kwargs)
            end_event.record()
            torch_mod.cuda.synchronize(0)

            elapsed_ms = float(start_event.elapsed_time(end_event))
            out_pil = result.images[0].convert("RGB")
            out_w, out_h = out_pil.size
            cropped = crop_rgb(out_pil.tobytes(), out_w, out_h, req.image.width, req.image.height)
            return cropped, elapsed_ms, (pass_steps or effective_steps)

        def _run_pass_with_resolved_ref(
            prompt_text: str,
            *,
            negative_prompt_text: str | None,
            resolved_ref: ResolvedRegionReference,
        ) -> tuple[bytes, float, int]:
            nonlocal pipe, ref_applied, ref_method
            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before Diffusers reference pass")
            if guard is None or resolved_ref.source == "none" or resolved_ref.reference is None:
                return _run_single_pass(
                    prompt_text,
                    negative_prompt_text=negative_prompt_text,
                )
            with guard.isolate(resolved_ref) as ref_ctx:
                if guard._pipe is not None:
                    pipe = guard._pipe
                    self._pipe = pipe
                if ref_ctx.warning and ref_ctx.warning not in warnings:
                    warnings.append(ref_ctx.warning)
                pass_rgb, pass_ms, pass_steps = _run_single_pass(
                    prompt_text,
                    negative_prompt_text=negative_prompt_text,
                    ip_adapter_kwargs=ref_ctx.call_kwargs(),
                )
                if ref_ctx.fallback_rgb is not None:
                    pass_rgb = _apply_reference_color_tone_blend(
                        pass_rgb,
                        ref_ctx.fallback_rgb,
                        resolved_ref.reference.weight,
                    )
                if ref_ctx.active:
                    ref_applied = True
                    if ref_ctx.ip_adapter_loaded:
                        ref_method = self._presets.reference_style.method
                    elif ref_method is None:
                        ref_method = "color_tone_baseline"
                return pass_rgb, pass_ms, pass_steps

        total_gpu_ms = 0.0
        total_steps_executed = 0
        pass_count = 0
        applied_regional_strategy = plan.strategy

        try:
            torch_mod.cuda.synchronize(0)
            torch_mod.cuda.reset_peak_memory_stats(0)

            if plan.strategy == "regional_multidiffusion":
                can_run_latent_md = (
                    self._config.regional_strategy == "latent_multidiffusion"
                    and not ref_resolution.any_reference_applied
                    and all(hasattr(pipe, attr) for attr in ("vae", "unet", "encode_prompt"))
                    and callable(getattr(pipe, "encode_prompt", None))
                )
                if can_run_latent_md:
                    latent_regions = build_latent_region_specs(
                        plan,
                        negative_prompt_allowed=neg_allowed,
                    )
                    md_res = run_latent_multidiffusion_img2img(
                        pipe,
                        rgb_bytes=rgb_in,
                        width=req.image.width,
                        height=req.image.height,
                        regions=latent_regions,
                        global_prompt=plan.global_prompt,
                        negative_prompt=effective_neg or "",
                        strength=req.settings.strength,
                        num_inference_steps=req.settings.steps,
                        guidance_scale=req.settings.guidance_scale,
                        seed=req.settings.seed,
                        latent_feather_px=self._config.latent_feather_px,
                        device="cuda",
                        torch_dtype=self._torch_dtype,
                        cancel_event=cancel_event,
                        torch_module=torch_mod,
                        pil_image_module=pil_mod,
                    )
                    cropped_rgb = md_res.rgb_bytes
                    total_gpu_ms = md_res.gpu_ms
                    total_steps_executed = md_res.steps_executed
                    pass_count = 1
                    applied_regional_strategy = "latent_multidiffusion"
                elif ref_resolution.has_per_material_overrides:
                    regional_passes: list[tuple[bytes, bytes]] = []
                    for region in plan.regions:
                        reg_neg = plan.negative_prompt_for_region(region) if neg_allowed else None
                        reg_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                            region.combined_prompt,
                            negative_prompt_text=reg_neg,
                            resolved_ref=ref_resolution.regions[region.material_id],
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        regional_passes.append((region.mask_weights, reg_rgb))

                    fallback_rgb = rgb_in
                    if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
                        base_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                            plan.global_prompt,
                            negative_prompt_text=effective_neg,
                            resolved_ref=ref_resolution.unassigned,
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        fallback_rgb = base_rgb
                        regional_passes.append((plan.unassigned_mask_weights, base_rgb))

                    pass_count = len(regional_passes)
                    cropped_rgb = composite_regional_rgb(
                        req.image.width,
                        req.image.height,
                        regional_passes,
                        fallback_rgb=fallback_rgb,
                        feather_radius=self._config.regional_feather_radius_px,
                    )
                elif guard is not None and ref_resolution.global_reference is not None:
                    # Global-only reference across multiple regions: isolate once for the full request
                    if cancel_event.is_set():
                        raise JobCancelledError("Cancelled before Diffusers global reference pass")
                    regional_passes = []
                    with guard.isolate(ref_resolution.unassigned) as global_ctx:
                        if guard._pipe is not None:
                            pipe = guard._pipe
                            self._pipe = pipe
                        if global_ctx.warning and global_ctx.warning not in warnings:
                            warnings.append(global_ctx.warning)
                        global_ip_kwargs = global_ctx.call_kwargs()
                        for region in plan.regions:
                            reg_neg = (
                                plan.negative_prompt_for_region(region) if neg_allowed else None
                            )
                            reg_rgb, pass_ms, pass_steps = _run_single_pass(
                                region.combined_prompt,
                                negative_prompt_text=reg_neg,
                                ip_adapter_kwargs=global_ip_kwargs,
                            )
                            total_gpu_ms += pass_ms
                            total_steps_executed += pass_steps
                            regional_passes.append((region.mask_weights, reg_rgb))

                        fallback_rgb = rgb_in
                        if (
                            plan.unassigned_mask_weights is not None
                            and plan.unassigned_pixel_count > 0
                        ):
                            base_rgb, pass_ms, pass_steps = _run_single_pass(
                                plan.global_prompt,
                                negative_prompt_text=effective_neg,
                                ip_adapter_kwargs=global_ip_kwargs,
                            )
                            total_gpu_ms += pass_ms
                            total_steps_executed += pass_steps
                            fallback_rgb = base_rgb
                            regional_passes.append((plan.unassigned_mask_weights, base_rgb))

                        pass_count = len(regional_passes)
                        cropped_rgb = composite_regional_rgb(
                            req.image.width,
                            req.image.height,
                            regional_passes,
                            fallback_rgb=fallback_rgb,
                            feather_radius=self._config.regional_feather_radius_px,
                        )
                        if global_ctx.fallback_rgb is not None:
                            cropped_rgb = _apply_reference_color_tone_blend(
                                cropped_rgb,
                                global_ctx.fallback_rgb,
                                ref_resolution.global_reference.weight,
                            )
                        if global_ctx.active:
                            ref_applied = True
                            if global_ctx.ip_adapter_loaded:
                                ref_method = self._presets.reference_style.method
                            elif ref_method is None:
                                ref_method = "color_tone_baseline"
                else:
                    regional_passes = []
                    for region in plan.regions:
                        reg_neg = plan.negative_prompt_for_region(region) if neg_allowed else None
                        reg_rgb, pass_ms, pass_steps = _run_single_pass(
                            region.combined_prompt,
                            negative_prompt_text=reg_neg,
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        regional_passes.append((region.mask_weights, reg_rgb))

                    fallback_rgb = rgb_in
                    if plan.unassigned_mask_weights is not None and plan.unassigned_pixel_count > 0:
                        base_rgb, pass_ms, pass_steps = _run_single_pass(
                            plan.global_prompt,
                            negative_prompt_text=effective_neg,
                        )
                        total_gpu_ms += pass_ms
                        total_steps_executed += pass_steps
                        fallback_rgb = base_rgb
                        regional_passes.append((plan.unassigned_mask_weights, base_rgb))

                    pass_count = len(regional_passes)
                    cropped_rgb = composite_regional_rgb(
                        req.image.width,
                        req.image.height,
                        regional_passes,
                        fallback_rgb=fallback_rgb,
                        feather_radius=self._config.regional_feather_radius_px,
                    )
            else:
                single_resolved_ref = (
                    ref_resolution.regions[plan.regions[0].material_id]
                    if (len(plan.regions) == 1 and plan.unassigned_pixel_count == 0)
                    else ref_resolution.unassigned
                )
                single_neg = plan.single_pass_negative_prompt if neg_allowed else None
                cropped_rgb, pass_ms, pass_steps = _run_pass_with_resolved_ref(
                    plan.single_pass_prompt,
                    negative_prompt_text=single_neg,
                    resolved_ref=single_resolved_ref,
                )
                total_gpu_ms += pass_ms
                total_steps_executed += pass_steps
                pass_count = 1

            peak_alloc_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_allocated(0)))
            peak_reserved_mb = _bytes_to_mb(int(torch_mod.cuda.max_memory_reserved(0)))
        except JobCancelledError:
            if hasattr(pipe, "_interrupt"):
                pipe._interrupt = False
            try:
                torch_mod.cuda.synchronize(0)
            except Exception:
                pass
            self._cleanup_cuda(torch_mod)
            raise
        except BaseException as exc:
            if hasattr(pipe, "_interrupt"):
                pipe._interrupt = False
            if self._is_oom(torch_mod, exc):
                details = self._snapshot_cuda_mb(torch_mod)
                self._cleanup_cuda(torch_mod)
                raise GpuOutOfMemoryError(
                    f"CUDA out of memory during inference ({req.image.width}x{req.image.height}): {exc}",
                    details=details,
                ) from exc
            raise EngineRuntimeError(f"SDXL inference failed: {exc}") from exc

        if cancel_event.is_set():
            raise JobCancelledError("Cancelled immediately after Diffusers inference")

        if is_refine:
            output_image = extract_refined_foreground_alpha(
                req.image,
                cropped_rgb,
                backdrop_rgb,
                region_mask_weights=req.region_mask_weights,
                margin_px=refinement_margin_px,
            )
        else:
            output_image = compose_output_rgba(req.image, cropped_rgb, req.region_mask_weights)

        effective_interior_alpha_mode = (
            req.settings.interior_alpha_mode
            if req.settings.interior_alpha_mode is not None
            else self._config.interior_alpha_mode
        )
        if effective_interior_alpha_mode == "preserve":
            material_interior_modes = {m.id: "preserve" for m in req.materials}
        elif effective_interior_alpha_mode == "auto":
            material_interior_modes = {
                m.id: infer_material_translucency_mode(
                    prompt=m.prompt, name=m.name, opacity=m.opacity
                )
                for m in req.materials
            }
        else:
            material_interior_modes = {m.id: effective_interior_alpha_mode for m in req.materials}

        interior_materials = plan.regions if is_refine else req.materials
        interior_alpha_applied = False
        if effective_interior_alpha_mode != "preserve" and interior_materials:
            output_image = apply_interior_material_translucency(
                req.image,
                output_image,
                interior_materials,
                backdrop_rgb=backdrop_rgb,
                region_mask_weights=req.region_mask_weights,
                mode_overrides=effective_interior_alpha_mode,
                exterior_refined=is_refine,
            )
            interior_alpha_applied = any(m != "preserve" for m in material_interior_modes.values())

        plan_applied = plan.to_applied_settings(
            negative_prompt_allowed=neg_allowed,
            regional_strategy_override=applied_regional_strategy,
        )
        ref_summary = ref_resolution.to_applied_settings_summary()
        any_neg_applied = bool(
            effective_neg or (neg_allowed and plan.has_regional_negative_hints)
        )
        applied: dict[str, Any] = {
            "mode": req.mode,
            "steps": req.settings.steps,
            "effective_steps": effective_steps,
            "strength": req.settings.strength,
            "guidance_scale": req.settings.guidance_scale,
            "seed": req.settings.seed,
            "scheduler": active_scheduler,
            "lcm_lora_active": lora_active,
            "switch_ms": switch_ms,
            "mode_switched": mode_switched,
            "weights_reloaded": False,
            "dtype": self._metadata.dtype,
            "model_id": self._metadata.model_id,
            "model_revision": self._metadata.model_revision,
            "preset_id": self._presets.preset_id,
            "backend": "diffusers",
            "timing_method": "cuda_event",
            "model_load_count": self._load_count,
            "lora_load_count": self._lora_load_count,
            "silhouette_mode": self._config.silhouette_mode,
            "interior_alpha_mode": effective_interior_alpha_mode,
            "interior_alpha_applied": interior_alpha_applied,
            "material_interior_alpha_modes": material_interior_modes,
            "studio_backdrop_rgb": list(backdrop_rgb),
            "silhouette_margin_px": refinement_margin_px,
            "alpha_preserved": (not is_refine) and (not interior_alpha_applied),
            "negative_prompt_applied": any_neg_applied,
            **ref_summary,
            "reference_image_applied": ref_applied,
            "reference_image_method": ref_method,
            "region_mask_applied": req.region_mask_weights is not None,
            "material_ids_applied": [m.id for m in req.materials],
            **plan_applied,
            "regional_pass_count": pass_count,
            "regional_feather_radius_px": self._config.regional_feather_radius_px,
            "active_vae": self._active_vae,
            "preview_tiny_vae_active": self._active_vae == "tiny",
            "prompt_cache_enabled": self._prompt_cache is not None,
            "prompt_cache_stats": self._prompt_cache.stats() if self._prompt_cache is not None else None,
            "peak_vram_allocated_mb": peak_alloc_mb,
            "peak_vram_reserved_mb": peak_reserved_mb,
        }
        return InferenceOutput(
            image=output_image,
            gpu_ms=total_gpu_ms,
            timing_method="cuda_event",
            peak_vram_allocated_mb=peak_alloc_mb,
            peak_vram_reserved_mb=peak_reserved_mb,
            steps_executed=total_steps_executed,
            applied_settings=applied,
            warnings=tuple(warnings),
            switch_ms=switch_ms,
            mode_switched=mode_switched,
            weights_reloaded=False,
        )
