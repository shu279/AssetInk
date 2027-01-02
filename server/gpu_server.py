"""Resident AssetInk GPU inference HTTP server implementing the Issue #4 API (Issue #9).

Usage:
    # On an NVIDIA A100/H100 VM (recommended behind SSH port-forward 127.0.0.1:18000 -> 127.0.0.1:8000):
    python3 -m server.gpu_server --host 127.0.0.1 --port 8000 --backend diffusers

    # CPU-only stub verification without GPU packages:
    python3 -m server.gpu_server --host 127.0.0.1 --port 18000 --backend stub

Features:
- Serves the exact #4 HTTP/JSON API (`/health`, `/capabilities`, `/generate`,
  `/jobs/{request_id}/cancel`) with HTTP/1.1 keep-alive body draining and loopback
  CORS allowlist for Mac Chrome/Safari.
- Loads the inference model once at startup and reuses it across requests
  (`model_load_count == 1`).
- Distinguishes `starting`, `ready`, `busy`, and `error` in `GET /health`.
- Serializes single-GPU execution through a FIFO worker queue with immediate
  cancellation of queued jobs and step-callback cancellation of running jobs.
- Records per-stage server timings (`queue_ms`, `preprocess_ms`, `gpu_ms`,
  `encode_ms`, `total_ms`), `applied_settings`, and peak VRAM without logging
  credentials, headers, prompts, or raw image payloads.
"""

from __future__ import annotations

import argparse
from collections import deque
import contextlib
import copy
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import unquote, urlparse

from server import API_VERSION
from server.inference.base import (
    DEFAULT_SDXL_MODEL_ID,
    VALID_CROP_DETAIL_MODES,
    VALID_DTYPES,
    VALID_INTERIOR_ALPHA_MODES,
    VALID_SCHEDULERS,
    VALID_SILHOUETTE_MODES,
    VALID_SYNTHESIS_MODES,
    EngineLoadError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceEngine,
    InferenceEngineConfig,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
)
from server.inference.diffusers_engine import (
    DEFAULT_PREVIEW_PRESET,
    VALID_PREVIEW_PRESETS,
    DiffusersInferenceEngine,
)
from server.inference.dual_gpu_scheduler import (
    DualGpuInferenceScheduler,
    DualGpuSchedulerConfig,
    DualGpuUnavailableError,
)
from server.inference.flux3_engine import (
    DEFAULT_FLUX3_MODEL_ID,
    DEFAULT_FLUX3_PUP_MODEL_ID,
    VALID_FLUX3_CPU_OFFLOAD_MODES,
    Flux3DependencyError,
    Flux3EngineConfig,
    Flux3InferenceEngine,
    parse_cuda_device_index,
)
from server.inference.presets import (
    DEFAULT_PRESETS_PATH,
    build_capabilities_from_presets,
    load_inference_presets,
)
from server.inference.prompt_suggester import (
    DEFAULT_LLM_MODEL_ID,
    SUGGESTION_COUNT,
    VALID_QUANTIZATION_MODES,
    GpuShareArbitrator,
    HeuristicLocalPromptSuggester,
    LocalTransformersPromptSuggester,
    LocalTransformersSuggesterConfig,
    PromptSuggesterBackend,
    PromptSuggestionRequest,
    PromptSuggestionResult,
)
from server.inference.stub_engine import StubInferenceEngine
from server.protocol import (
    VALID_PROMPT_SUGGESTION_FIELD_KINDS,
    ApiError,
    CorsPolicy,
    GenerateRequest,
    GenerateResponse,
    StageTimings,
    SuggestPromptsRequest,
    default_mock_capabilities,
    parse_generate_request,
    parse_suggest_prompts_request,
)


VALID_IP_ADAPTER_PRELOAD_MODES: tuple[str, ...] = ("off", "background", "sync")


def _default_log_sink(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


_GRANULAR_TIMING_FLOAT_KEYS: tuple[str, ...] = (
    "ip_adapter_load_ms",
    "ip_adapter_attach_ms",
    "ip_adapter_encode_ms",
    "ip_adapter_detach_ms",
)
_GRANULAR_TIMING_INT_KEYS: tuple[str, ...] = (
    "ip_adapter_cache_hit",
    "ip_adapter_load_count",
    "ip_adapter_embed_cache_entries",
    "ip_adapter_embed_cache_bytes",
    "generation_pass_count",
)


@dataclass(frozen=True)
class DetailedStageTimings(StageTimings):
    """`StageTimings` subclass exposing core #4 timings plus granular #149 IP-Adapter telemetry."""

    extra_timings: tuple[tuple[str, int | float | bool], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = super().to_dict()
        for key, val in self.extra_timings:
            if key not in payload:
                payload[key] = round(val, 3) if isinstance(val, float) else val
        return payload

    def __getattr__(self, name: str) -> Any:
        for key, val in self.extra_timings:
            if key == name:
                return val
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")


@dataclass
class QueuedJob:
    req: GenerateRequest
    preprocess_ms: float
    t_request_start: float
    enqueued_at: float
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    state: str = "queued"  # "queued" | "running" | "completed" | "cancelled" | "failed"
    started_at: float | None = None
    finished_at: float | None = None
    response: GenerateResponse | None = None
    encoded_b64: str | None = None
    error: ApiError | None = None


def _is_flux3_engine(engine: Any) -> bool:
    unwrapped = getattr(engine, "_engine", engine)
    if isinstance(unwrapped, Flux3InferenceEngine):
        return True
    cfg = getattr(unwrapped, "_config", None) or getattr(unwrapped, "config", None)
    backend = getattr(cfg, "backend", "")
    return isinstance(backend, str) and backend.startswith("flux3")


def _classify_load_error_code(message: str) -> str:
    lower = message.lower()
    if "flux 3" in lower or "flux3" in lower or ".venv-flux3" in lower:
        return "FLUX3_DEPENDENCY_MISSING"
    if "not permitted" in lower or "gpu policy" in lower:
        return "GPU_POLICY_ERROR"
    if "out of memory" in lower or "cuda oom" in lower:
        return "GPU_OUT_OF_MEMORY"
    return "MODEL_LOAD_FAILED"


class _DeviceScopedEngineAdapter:
    """Binds a CUDA device index around a resident engine for --dual-gpu diffusers."""

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        cuda_device: str,
        gpu_slot_id: str,
    ) -> None:
        self._engine = engine
        self._cuda_device = cuda_device
        self._gpu_slot_id = gpu_slot_id
        self._device_index = parse_cuda_device_index(cuda_device)

    @property
    def cuda_device(self) -> str:
        return self._cuda_device

    @property
    def gpu_slot_id(self) -> str:
        return self._gpu_slot_id

    @property
    def load_count(self) -> int:
        return self._engine.load_count

    @property
    def metadata(self) -> ModelMetadata | None:
        return self._engine.metadata

    @contextlib.contextmanager
    def _device_ctx(self) -> Any:
        if self._cuda_device.startswith("cuda"):
            try:
                import torch  # type: ignore[import-not-found]

                if torch.cuda.is_available() and self._device_index < torch.cuda.device_count():
                    with torch.cuda.device(self._device_index):
                        yield
                    return
            except ImportError:
                pass
        yield

    def load(self) -> ModelMetadata:
        with self._device_ctx():
            return self._engine.load()

    def current_vram_used_mb(self) -> float | None:
        with self._device_ctx():
            return self._engine.current_vram_used_mb()

    def generate(
        self,
        req: GenerateRequest,
        *,
        cancel_event: threading.Event,
    ) -> InferenceOutput:
        with self._device_ctx():
            return self._engine.generate(req, cancel_event=cancel_event)

    def reset_stream_state(
        self,
        reason: str = "manual_reset",
        *,
        clear_prompt_cache: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        with self._device_ctx():
            return self._engine.reset_stream_state(
                reason=reason,
                clear_prompt_cache=clear_prompt_cache,
                **kwargs,
            )

    def clear_reference_cache(self, *, reset_stats: bool = False) -> int:
        clear_fn = getattr(self._engine, "clear_reference_cache", None)
        if callable(clear_fn):
            with self._device_ctx():
                return int(clear_fn(reset_stats=reset_stats))
        return 0

    def prompt_embed_cache_stats(self) -> dict[str, Any]:
        fn = getattr(self._engine, "prompt_embed_cache_stats", None)
        if callable(fn):
            return fn()
        return {
            "enabled": False,
            "hits": 0,
            "misses": 0,
            "entries": 0,
            "maxsize": 0,
            "fallbacks": 0,
            "evictions": 0,
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)


def parse_dual_gpu_devices(
    spec: str,
    *,
    backend: str = "diffusers",
) -> tuple[str, str]:
    """Parse and validate `--dual-gpu-devices` (e.g. `'cuda:0,cuda:1'`)."""
    parts = [p.strip() for p in (spec or "").split(",") if p.strip()]
    if len(parts) != 2:
        raise ValueError(
            f"--dual-gpu-devices must specify exactly 2 comma-separated devices "
            f"(e.g. 'cuda:0,cuda:1'), got '{spec}'"
        )
    dev0, dev1 = parts[0], parts[1]
    for dev in (dev0, dev1):
        if dev.startswith("cuda"):
            parse_cuda_device_index(dev)
    if backend in ("diffusers", "flux3") and dev0 == dev1:
        raise ValueError(
            f"--dual-gpu-devices must specify two distinct CUDA devices for backend "
            f"'{backend}', got '{spec}'"
        )
    return dev0, dev1


def create_prompt_suggester_from_config(
    *,
    backend: str = "heuristic",
    model_id: str = DEFAULT_LLM_MODEL_ID,
    quantization: str = "none",
    dtype: str = "bf16",
    device: str = "cpu",
    local_files_only: bool = False,
) -> HeuristicLocalPromptSuggester | LocalTransformersPromptSuggester:
    """Create a local offline prompt suggester backend (Issue #158)."""
    if backend == "heuristic":
        return HeuristicLocalPromptSuggester()
    if backend in ("local_llm", "transformers"):
        cfg = LocalTransformersSuggesterConfig(
            model_id=model_id,
            device=device,
            dtype=dtype,
            quantization=quantization,
            local_files_only=local_files_only,
        )
        return LocalTransformersPromptSuggester(config=cfg)
    raise ValueError(
        f"Unsupported prompt suggester backend '{backend}' "
        "(expected 'heuristic' or 'local_llm')"
    )


class GpuServerRuntime:
    """Thread-safe resident model loader and GPU job executor (1-GPU, Dual-GPU, & #158 arbitrator)."""

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        secondary_engine: InferenceEngine | None = None,
        dual_gpu_scheduler: DualGpuInferenceScheduler | None = None,
        dual_gpu: bool = False,
        dual_gpu_devices: tuple[str, str] = ("cuda:0", "cuda:1"),
        dual_gpu_object_sharding: bool = False,
        enable_prompt_suggestions: bool = False,
        preload_ip_adapter_mode: str = "off",
        preview_preset: str | None = None,
        enable_texture_prior: bool | None = None,
        prompt_suggester: PromptSuggesterBackend | None = None,
        prompt_suggester_backend: str = "heuristic",
        prompt_suggester_model: str = DEFAULT_LLM_MODEL_ID,
        prompt_suggester_quantization: str = "none",
        arbitrator: GpuShareArbitrator | None = None,
        arbitrator_mode: str = "input_priority",
        capabilities: dict[str, Any] | None = None,
        cors_policy: CorsPolicy | None = None,
        log_sink: Callable[[str], None] | None = None,
        quiet: bool = False,
    ) -> None:
        self._engine = engine
        self._secondary_engine = secondary_engine
        self._dual_gpu_enabled = bool(
            dual_gpu or dual_gpu_scheduler is not None or secondary_engine is not None
        )
        self._dual_gpu_devices = (str(dual_gpu_devices[0]), str(dual_gpu_devices[1]))
        self._dual_gpu_object_sharding = bool(dual_gpu_object_sharding)

        if dual_gpu_scheduler is not None:
            self._dual_gpu_scheduler: DualGpuInferenceScheduler | None = dual_gpu_scheduler
            self._dual_gpu_object_sharding = bool(
                getattr(getattr(dual_gpu_scheduler, "_config", None), "enable_per_object_sharding", dual_gpu_object_sharding)
            )
            if secondary_engine is not None:
                self._dual_gpu_engines: tuple[tuple[str, InferenceEngine], ...] = (
                    ("gpu0", engine),
                    ("gpu1", secondary_engine),
                )
            else:
                slots = getattr(dual_gpu_scheduler, "_slots", {})
                self._dual_gpu_engines = tuple(
                    (gid, slot.engine) for gid, slot in slots.items()
                ) or (("gpu0", engine),)
        elif self._dual_gpu_enabled:
            if secondary_engine is None:
                raise ValueError(
                    "dual_gpu=True requires either secondary_engine or dual_gpu_scheduler"
                )
            self._dual_gpu_scheduler = DualGpuInferenceScheduler(
                engine,
                secondary_engine,
                config=DualGpuSchedulerConfig(
                    enable_per_object_sharding=self._dual_gpu_object_sharding,
                ),
            )
            self._dual_gpu_engines = (
                ("gpu0", engine),
                ("gpu1", secondary_engine),
            )
        else:
            self._dual_gpu_scheduler = None
            self._dual_gpu_engines = ()

        self._is_flux3 = _is_flux3_engine(engine) or any(
            _is_flux3_engine(eng) for _, eng in self._dual_gpu_engines
        )

        self._enable_prompt_suggestions = bool(
            enable_prompt_suggestions or prompt_suggester is not None
        )
        self._prompt_suggester_backend_label = prompt_suggester_backend
        self._prompt_suggester_loaded = False
        if self._enable_prompt_suggestions:
            self._prompt_suggester: PromptSuggesterBackend | None = (
                prompt_suggester
                if prompt_suggester is not None
                else create_prompt_suggester_from_config(
                    backend=prompt_suggester_backend,
                    model_id=prompt_suggester_model,
                    quantization=prompt_suggester_quantization,
                    device="cpu",
                )
            )
        else:
            self._prompt_suggester = None

        self._arbitrator_mode = arbitrator_mode
        self._arbitrator: GpuShareArbitrator | None = arbitrator
        self._owns_arbitrator = arbitrator is None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._started_at = time.perf_counter()
        self._status = "starting"  # "starting" | "ready" | "error"
        self._load_error_code: str | None = None
        self._load_error_message: str | None = None
        self._metadata: ModelMetadata | None = None

        self._queue: deque[QueuedJob] = deque()
        self._active_job: QueuedJob | None = None
        self._jobs: dict[str, QueuedJob] = {}
        self._job_order: list[str] = []
        self._dual_active_ids: set[str] = set()
        self._shutdown = False
        self._ready_event = threading.Event()
        self._loader_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None

        if preload_ip_adapter_mode not in VALID_IP_ADAPTER_PRELOAD_MODES:
            raise ValueError(
                f"Invalid preload_ip_adapter_mode {preload_ip_adapter_mode!r}; "
                f"expected one of {VALID_IP_ADAPTER_PRELOAD_MODES}"
            )
        self._ip_adapter_preload_mode = preload_ip_adapter_mode
        self._ip_adapter_preload_state = (
            "disabled" if preload_ip_adapter_mode == "off" else "loading"
        )
        self._ip_adapter_preload_ms: float = 0.0
        self._ip_adapter_preload_error: str | None = None
        self._ip_adapter_preload_done_event = threading.Event()
        if preload_ip_adapter_mode == "off":
            self._ip_adapter_preload_done_event.set()
        self._ip_adapter_preload_thread: threading.Thread | None = None

        resolved_preview_preset = (
            preview_preset
            if preview_preset is not None
            else str(getattr(engine, "preview_preset", DEFAULT_PREVIEW_PRESET))
        )
        if resolved_preview_preset not in VALID_PREVIEW_PRESETS:
            raise ValueError(
                f"Invalid preview_preset {resolved_preview_preset!r}; "
                f"expected one of {VALID_PREVIEW_PRESETS}"
            )
        self._preview_preset = resolved_preview_preset
        if self._is_flux3:
            # Issue #346: FLUX 3 must never depend on or advertise Material Texture Prior.
            self._texture_prior_enabled = False
        else:
            self._texture_prior_enabled = (
                bool(enable_texture_prior)
                if enable_texture_prior is not None
                else bool(getattr(engine, "enable_texture_prior", False))
            )

        engine_presets = getattr(engine, "presets", None)
        enable_stream_preview = bool(getattr(engine, "enable_stream_preview", False))
        custom_caps = capabilities is not None
        if capabilities is not None:
            self.capabilities = copy.deepcopy(capabilities)
        elif engine_presets is not None:
            self.capabilities = build_capabilities_from_presets(
                engine_presets,
                server_kind="gpu",
                mock_fault_injection=False,
                silhouette_mode=getattr(engine, "silhouette_mode", "preserve"),
                interior_alpha_mode=getattr(engine, "interior_alpha_mode", "preserve"),
                crop_detail_mode=getattr(engine, "crop_detail_mode", "off"),
                synthesis_mode=getattr(engine, "synthesis_mode", "standard"),
                enable_stream_preview=enable_stream_preview,
            )
        else:
            self.capabilities = default_mock_capabilities(
                server_kind="gpu",
                mock_fault_injection=False,
                preview_supports_negative_prompt=not self._is_flux3,
                crop_detail_mode=getattr(engine, "crop_detail_mode", "off"),
                synthesis_mode=getattr(engine, "synthesis_mode", "standard"),
                enable_stream_preview=enable_stream_preview,
                enable_prompt_suggestions=self._enable_prompt_suggestions,
                enable_flux3=self._is_flux3,
                enable_dual_gpu=self._dual_gpu_enabled,
            )

        features = self.capabilities.setdefault("features", {})
        features["prompt_suggestions"] = self._enable_prompt_suggestions
        features["flux3"] = self._is_flux3
        features["dual_gpu"] = self._dual_gpu_enabled
        if self._dual_gpu_enabled:
            features["dual_gpu_object_sharding"] = self._dual_gpu_object_sharding

        if self._enable_prompt_suggestions and self._prompt_suggester is not None:
            self.capabilities["prompt_suggestions"] = {
                "supported": True,
                "endpoint": "/suggest-prompts",
                "field_kinds": list(VALID_PROMPT_SUGGESTION_FIELD_KINDS),
                "suggestion_count": SUGGESTION_COUNT,
                "backend": getattr(self._prompt_suggester, "backend_name", self._prompt_suggester_backend_label),
                "model_id": getattr(self._prompt_suggester, "model_id", prompt_suggester_model),
                "local_only": True,
                "arbitrator_mode": self._arbitrator_mode,
            }
        elif not custom_caps:
            self.capabilities.pop("prompt_suggestions", None)

        if self._is_flux3:
            self.capabilities["flux3"] = self._build_flux3_capabilities_dict()
            if not custom_caps:
                features["supports_per_material_reference"] = False
                if isinstance(self.capabilities.get("reference_image"), dict):
                    self.capabilities["reference_image"]["per_material_supported"] = False
                if isinstance(self.capabilities.get("materials"), dict):
                    self.capabilities["materials"]["supports_per_material_reference"] = False
                modes_dict = self.capabilities.get("modes")
                if isinstance(modes_dict, dict):
                    for mkey in ("preview", "finish"):
                        if isinstance(modes_dict.get(mkey), dict):
                            modes_dict[mkey]["supports_per_material_reference"] = False
                    if isinstance(modes_dict.get("preview"), dict):
                        modes_dict["preview"]["supports_negative_prompt"] = False

        if self._dual_gpu_enabled:
            self.capabilities["dual_gpu"] = {
                "supported": True,
                "devices": list(self._dual_gpu_devices),
                "roles": {
                    "gpu0": ["live_preview"],
                    "gpu1": ["high_detail_preview", "finish"],
                },
                "object_sharding_enabled": self._dual_gpu_object_sharding,
                "auto_failover": True,
                "auto_commit": False,
            }

        self.cors_policy = cors_policy or CorsPolicy()
        self._log_sink = log_sink or _default_log_sink
        self._quiet = quiet

    @property
    def prompt_suggestions_enabled(self) -> bool:
        return self._enable_prompt_suggestions

    @property
    def prompt_suggester(self) -> PromptSuggesterBackend | None:
        return self._prompt_suggester

    @property
    def arbitrator(self) -> GpuShareArbitrator | None:
        return self._arbitrator

    @property
    def dual_gpu_enabled(self) -> bool:
        return self._dual_gpu_enabled

    @property
    def dual_gpu_scheduler(self) -> DualGpuInferenceScheduler | None:
        return self._dual_gpu_scheduler

    def _build_flux3_capabilities_dict(self) -> dict[str, Any]:
        candidates: list[InferenceEngine] = [self._engine]
        for _, eng in self._dual_gpu_engines:
            if eng is not self._engine:
                candidates.append(eng)
        flux3_candidates = [eng for eng in candidates if _is_flux3_engine(eng)]
        source_engine: InferenceEngine = self._engine
        for eng in flux3_candidates:
            if getattr(eng, "metadata", None) is not None:
                source_engine = eng
                break
        else:
            if flux3_candidates:
                source_engine = flux3_candidates[0]
        flux3_caps = (
            source_engine.capabilities()
            if hasattr(source_engine, "capabilities") and callable(source_engine.capabilities)
            else {}
        )
        pup_enabled = bool(flux3_caps.get("prompt_upsampler_enabled", True))
        pup_model_id = (
            flux3_caps.get("prompt_upsampler_model_id", DEFAULT_FLUX3_PUP_MODEL_ID)
            if pup_enabled
            else None
        )
        return {
            "supported": True,
            "backend": flux3_caps.get("backend", "flux3_diffusers"),
            "model_id": flux3_caps.get("model_id", DEFAULT_FLUX3_MODEL_ID),
            "pipeline_architecture": flux3_caps.get("pipeline_architecture", "legacy"),
            "prompt_upsampler_enabled": pup_enabled,
            "prompt_upsampler_model_id": pup_model_id,
            "prompt_upsampler_mode": flux3_caps.get(
                "prompt_upsampler_mode", "not_applicable"
            ),
            "cpu_offload_policy": flux3_caps.get("cpu_offload_policy", "auto"),
            "cpu_offload_enabled": bool(flux3_caps.get("cpu_offload_enabled", False)),
            "execution_strategy": flux3_caps.get(
                "execution_strategy", "regional_multidiffusion"
            ),
            "depends_on_texture_prior": False,
            "supports_global_reference_image": True,
            "supports_per_material_reference": False,
            "auto_commit": False,
        }

    def emit_log(self, event: str, **fields: Any) -> None:
        """Emit structured operational logs without secrets, headers, prompts, or base64 images."""
        if self._quiet:
            return
        record = {"event": event, **fields}
        self._log_sink(json.dumps(record, ensure_ascii=False, sort_keys=True))

    def start(self, *, load_sync: bool = False) -> None:
        """Start worker thread(s) and load resident model(s) once (async by default)."""
        with self._cond:
            if self._enable_prompt_suggestions and self._arbitrator is None:
                self._arbitrator = GpuShareArbitrator(
                    mode=self._arbitrator_mode,
                    start_worker=True,
                )
                self._owns_arbitrator = True

            # Only spawn legacy single-GPU FIFO worker when neither Dual-GPU nor Arbitrator drives execution.
            if (
                not self._dual_gpu_enabled
                and not self._enable_prompt_suggestions
                and self._worker_thread is None
            ):
                self._worker_thread = threading.Thread(
                    target=self._worker_loop,
                    name="assetink-gpu-worker",
                    daemon=True,
                )
                self._worker_thread.start()

        if load_sync:
            self._load_model()
        else:
            self._loader_thread = threading.Thread(
                target=self._load_model,
                name="assetink-model-loader",
                daemon=True,
            )
            self._loader_thread.start()

    def wait_until_ready(self, timeout: float | None = 30.0) -> str:
        """Wait until startup loading reaches either 'ready' or 'error'."""
        self._ready_event.wait(timeout=timeout)
        with self._lock:
            return self._status

    def wait_until_ip_adapter_preload_done(self, timeout: float | None = 60.0) -> str:
        """Wait until IP-Adapter preload reaches 'disabled', 'ready', or 'failed'."""
        self._ip_adapter_preload_done_event.wait(timeout=timeout)
        with self._lock:
            return self._ip_adapter_preload_state

    def shutdown(self) -> None:
        """Stop worker loops cleanly and cancel any waiting/running jobs."""
        with self._cond:
            self._shutdown = True
            while self._queue:
                job = self._queue.popleft()
                job.state = "cancelled"
                job.cancel_event.set()
                job.error = ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    "Server is shutting down",
                    retryable=True,
                    request_id=job.req.request_id,
                )
                job.done_event.set()
            for job in self._jobs.values():
                if job.state == "queued":
                    job.state = "cancelled"
                    job.cancel_event.set()
                    job.error = ApiError(
                        503,
                        "SERVER_UNAVAILABLE",
                        "Server is shutting down",
                        retryable=True,
                        request_id=job.req.request_id,
                    )
                    job.done_event.set()
            if self._active_job is not None:
                self._active_job.cancel_event.set()
            self._cond.notify_all()

        if self._dual_gpu_scheduler is not None:
            self._dual_gpu_scheduler.shutdown()
        if self._arbitrator is not None and self._owns_arbitrator:
            self._arbitrator.shutdown(wait=True, timeout=5.0)
        if self._prompt_suggester is not None and self._prompt_suggester_loaded:
            try:
                self._prompt_suggester.unload()
            except Exception:
                pass
            self._prompt_suggester_loaded = False

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
        if self._loader_thread is not None and self._loader_thread.is_alive():
            self._loader_thread.join(timeout=5.0)
        if (
            self._ip_adapter_preload_thread is not None
            and self._ip_adapter_preload_thread.is_alive()
        ):
            self._ip_adapter_preload_thread.join(timeout=5.0)

    def _load_model(self) -> None:
        self.emit_log("model_load_start", dual_gpu=self._dual_gpu_enabled, flux3=self._is_flux3)
        try:
            if self._dual_gpu_scheduler is not None:
                self._dual_gpu_scheduler.start(load_sync=True)
                meta: ModelMetadata | None = None
                for _, eng in self._dual_gpu_engines:
                    if eng.metadata is not None:
                        meta = eng.metadata
                        break
                if meta is None:
                    meta = self._engine.metadata
                if meta is None:
                    raise EngineLoadError("Dual-GPU scheduler started without loaded model metadata")
            else:
                meta = self._engine.load()

            if self._enable_prompt_suggestions and self._prompt_suggester is not None:
                self._prompt_suggester.load()
                self._prompt_suggester_loaded = True
                if isinstance(self.capabilities.get("prompt_suggestions"), dict):
                    self.capabilities["prompt_suggestions"]["backend"] = getattr(
                        self._prompt_suggester,
                        "backend_name",
                        self._prompt_suggester_backend_label,
                    )
                    self.capabilities["prompt_suggestions"]["model_id"] = getattr(
                        self._prompt_suggester,
                        "model_id",
                        self.capabilities["prompt_suggestions"].get("model_id"),
                    )
        except Flux3DependencyError as exc:
            self._set_load_error("FLUX3_DEPENDENCY_MISSING", str(exc))
            return
        except DualGpuUnavailableError as exc:
            self._set_load_error(_classify_load_error_code(str(exc)), str(exc))
            return
        except GpuPolicyError as exc:
            self._set_load_error("GPU_POLICY_ERROR", str(exc))
            return
        except GpuOutOfMemoryError as exc:
            self._set_load_error("GPU_OUT_OF_MEMORY", str(exc))
            return
        except EngineLoadError as exc:
            self._set_load_error("MODEL_LOAD_FAILED", str(exc))
            return
        except Exception as exc:  # pragma: no cover - defensive guard
            self._set_load_error("MODEL_LOAD_FAILED", f"Unexpected model load failure: {exc}")
            return

        if self._ip_adapter_preload_mode == "sync":
            extra_meta = getattr(meta, "extra", None)
            if isinstance(extra_meta, dict) and extra_meta.get("ip_adapter_preloaded"):
                preload_ms = round(float(extra_meta.get("ip_adapter_preload_ms", 0.0)), 3)
                with self._lock:
                    self._ip_adapter_preload_state = "ready"
                    self._ip_adapter_preload_ms = preload_ms
                    self._ip_adapter_preload_error = None
                self._ip_adapter_preload_done_event.set()
            else:
                self._run_ip_adapter_preload()

        with self._cond:
            self._metadata = meta
            if self._is_flux3:
                self.capabilities["flux3"] = self._build_flux3_capabilities_dict()
            self._status = "ready"
            self._load_error_code = None
            self._load_error_message = None
            self._ready_event.set()
            self._cond.notify_all()
            should_spawn_bg_preload = (
                self._ip_adapter_preload_mode == "background"
                and not self._shutdown
                and self._ip_adapter_preload_thread is None
            )

        if should_spawn_bg_preload:
            bg_thread = threading.Thread(
                target=self._run_ip_adapter_preload,
                name="assetink-ip-adapter-preload",
                daemon=True,
            )
            self._ip_adapter_preload_thread = bg_thread
            bg_thread.start()

        self.emit_log(
            "model_load_complete",
            backend=meta.backend,
            model_id=meta.model_id,
            scheduler=meta.scheduler,
            dtype=meta.dtype,
            gpu_device=meta.gpu_device_name,
            load_wall_ms=meta.load_wall_ms,
            model_load_count=meta.model_load_count,
            dual_gpu=self._dual_gpu_enabled,
            prompt_suggestions=self._enable_prompt_suggestions,
        )

    def _preload_single_engine_ip_adapter(self, eng: InferenceEngine) -> None:
        raw = getattr(eng, "_engine", eng)
        dev_ctx = (
            eng._device_ctx()
            if hasattr(eng, "_device_ctx") and callable(eng._device_ctx)
            else contextlib.nullcontext()
        )
        with dev_ctx:
            if hasattr(raw, "preload_ip_adapter_weights") and callable(
                raw.preload_ip_adapter_weights
            ):
                raw.preload_ip_adapter_weights()
                return
            mgr = getattr(raw, "ip_adapter_manager", None)
            if mgr is None:
                return
            pipe = (
                getattr(raw, "_pipe", None)
                or getattr(raw, "_slow_pipe", None)
                or getattr(raw, "pipe", None)
            )
            if pipe is None:
                return
            presets = getattr(raw, "presets", None) or getattr(raw, "_presets", None)
            ref_style = getattr(presets, "reference_style", None) if presets is not None else None
            if ref_style is not None and getattr(ref_style, "method", None) == "disabled":
                return
            kwargs: dict[str, Any] = {
                "device": getattr(getattr(raw, "_config", None), "device", "cpu"),
                "local_files_only": bool(
                    getattr(getattr(raw, "_config", None), "local_files_only", False)
                ),
            }
            if getattr(pipe, "dtype", None) is not None:
                kwargs["torch_dtype"] = pipe.dtype
            if ref_style is not None:
                kwargs["ip_adapter_repo"] = ref_style.ip_adapter_repo
                kwargs["ip_adapter_subfolder"] = ref_style.ip_adapter_subfolder
                kwargs["ip_adapter_weight"] = ref_style.ip_adapter_weight
            mgr.preload(pipe, **kwargs)

    def _run_ip_adapter_preload(self) -> None:
        t0 = time.perf_counter()
        self.emit_log("ip_adapter_preload_start", mode=self._ip_adapter_preload_mode)
        try:
            engines: list[InferenceEngine] = (
                [eng for _, eng in self._dual_gpu_engines]
                if self._dual_gpu_engines
                else [self._engine]
            )
            for eng in engines:
                self._preload_single_engine_ip_adapter(eng)
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            with self._lock:
                self._ip_adapter_preload_state = "failed"
                self._ip_adapter_preload_ms = elapsed_ms
                self._ip_adapter_preload_error = str(exc)
            self._ip_adapter_preload_done_event.set()
            self.emit_log(
                "ip_adapter_preload_error",
                mode=self._ip_adapter_preload_mode,
                preload_ms=elapsed_ms,
                message=str(exc),
            )
            return

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        with self._lock:
            self._ip_adapter_preload_state = "ready"
            self._ip_adapter_preload_ms = elapsed_ms
            self._ip_adapter_preload_error = None
        self._ip_adapter_preload_done_event.set()
        self.emit_log(
            "ip_adapter_preload_complete",
            mode=self._ip_adapter_preload_mode,
            preload_ms=elapsed_ms,
        )

    def _set_load_error(self, code: str, message: str) -> None:
        with self._cond:
            self._status = "error"
            self._load_error_code = code
            self._load_error_message = message
            if self._ip_adapter_preload_mode != "off":
                self._ip_adapter_preload_state = "failed"
                self._ip_adapter_preload_error = message
            self._ready_event.set()
            self._cond.notify_all()
        self._ip_adapter_preload_done_event.set()
        self.emit_log("model_load_error", error_code=code, message=message)

    def health_snapshot(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            base_status = self._status
            if self._dual_gpu_scheduler is not None:
                active_jobs = 0
                queued_jobs = 0
            elif self._arbitrator is not None:
                active_jobs = 1 if self._active_job is not None else 0
                queued_jobs = sum(1 for j in self._jobs.values() if j.state == "queued")
            else:
                active_jobs = 1 if self._active_job is not None else 0
                queued_jobs = len(self._queue)
            meta = self._metadata
            err_code = self._load_error_code
            err_msg = self._load_error_message
            preload_mode = self._ip_adapter_preload_mode
            preload_state = self._ip_adapter_preload_state
            preload_ms = self._ip_adapter_preload_ms

        dual_gpu_payload: dict[str, Any] | None = None
        if self._dual_gpu_scheduler is not None:
            sched_health = self._dual_gpu_scheduler.health_snapshot()
            gpus_raw = sched_health.get("gpus", {})
            active_jobs = sum(
                1 for g in gpus_raw.values() if g.get("active_request_id") is not None
            )
            queued_jobs = sum(int(g.get("queue_depth", 0)) for g in gpus_raw.values())
            engine_by_id = dict(self._dual_gpu_engines)
            device_by_id = {
                "gpu0": self._dual_gpu_devices[0],
                "gpu1": self._dual_gpu_devices[1],
            }
            per_gpu: dict[str, dict[str, Any]] = {}
            for gid, ginfo in gpus_raw.items():
                eng = engine_by_id.get(gid)
                vram_now = (
                    eng.current_vram_used_mb()
                    if eng is not None and base_status == "ready" and ginfo.get("healthy", False)
                    else None
                )
                per_gpu[gid] = {
                    **ginfo,
                    "device": device_by_id.get(gid, gid),
                    "model_load_count": eng.load_count if eng is not None else 0,
                    "vram_used_mb": vram_now,
                }
            dual_gpu_payload = {
                "enabled": True,
                "healthy_gpu_count": sched_health["healthy_gpu_count"],
                "total_gpu_count": sched_health["total_gpu_count"],
                "degraded_single_gpu_mode": sched_health["degraded_single_gpu_mode"],
                "object_sharding_enabled": self._dual_gpu_object_sharding,
                "active_project_id": sched_health["active_project_id"],
                "project_generation": sched_health["project_generation"],
                "gpus": per_gpu,
                "failover_events": sched_health["failover_events"],
            }
            if base_status == "ready" and sched_health["healthy_gpu_count"] == 0:
                base_status = "error"
                err_code = "ALL_GPUS_UNHEALTHY"
                err_msg = "All configured Dual-GPU workers are unhealthy"

        if base_status == "ready":
            status = "busy" if active_jobs > 0 else "ready"
        else:
            status = base_status

        http_status = 200 if status in ("ready", "busy") else 503
        primary_healthy_engine = self._engine
        model_load_count = self._engine.load_count
        if self._dual_gpu_engines:
            model_load_count = max(
                (eng.load_count for _, eng in self._dual_gpu_engines),
                default=self._engine.load_count,
            )
            if dual_gpu_payload is not None:
                gpus_map = dual_gpu_payload.get("gpus", {})
                for gid, eng in self._dual_gpu_engines:
                    if gpus_map.get(gid, {}).get("healthy", False):
                        primary_healthy_engine = eng
                        break
        vram_used_mb = (
            primary_healthy_engine.current_vram_used_mb()
            if status in ("ready", "busy")
            else None
        )
        gpu_info = {
            "available": meta.gpu_available if meta is not None else False,
            "device_name": meta.gpu_device_name if meta is not None else "initializing",
            "vram_total_mb": meta.vram_total_mb if meta is not None else None,
            "vram_used_mb": vram_used_mb,
        }
        error_obj = (
            {"code": err_code or "SERVER_UNAVAILABLE", "message": err_msg or "Server error"}
            if status == "error"
            else None
        )
        ip_adapter_load_count = getattr(self._engine, "ip_adapter_load_count", None)
        if ip_adapter_load_count is None:
            ip_adapter_mgr = getattr(self._engine, "ip_adapter_manager", None)
            ip_adapter_load_count = (
                ip_adapter_mgr.load_count if ip_adapter_mgr is not None else 0
            )

        prompt_embed_cache_stats: dict[str, Any] | None = None
        get_cache_stats = getattr(primary_healthy_engine, "prompt_embed_cache_stats", None)
        if callable(get_cache_stats):
            try:
                prompt_embed_cache_stats = get_cache_stats()
            except Exception:
                pass
        if not isinstance(prompt_embed_cache_stats, dict):
            prompt_embed_cache_stats = {
                "enabled": False,
                "hits": 0,
                "misses": 0,
                "entries": 0,
                "maxsize": 0,
                "fallbacks": 0,
                "evictions": 0,
            }

        body: dict[str, Any] = {
            "api_version": API_VERSION,
            "status": status,
            "server_kind": self.capabilities.get("server_kind", "gpu"),
            "server_name": "assetink-gpu-server",
            "model_loaded": status in ("ready", "busy"),
            "model_load_count": model_load_count,
            "lora_load_count": getattr(self._engine, "lora_load_count", 0),
            "ip_adapter_load_count": ip_adapter_load_count,
            "ip_adapter_preload_mode": preload_mode,
            "ip_adapter_preload_state": preload_state,
            "ip_adapter_preload_ms": preload_ms,
            "preview_preset": self._preview_preset,
            "texture_prior_enabled": self._texture_prior_enabled,
            "prompt_embed_cache": prompt_embed_cache_stats,
            "preset_id": meta.preset_id if meta is not None else self.capabilities.get("preset_id"),
            "active_jobs": active_jobs,
            "queued_jobs": queued_jobs,
            "gpu": gpu_info,
            "uptime_ms": round((time.perf_counter() - self._started_at) * 1000.0, 2),
            "error": error_obj,
        }
        if dual_gpu_payload is not None:
            body["dual_gpu"] = dual_gpu_payload
        if self._enable_prompt_suggestions and self._prompt_suggester is not None:
            body["prompt_suggestions"] = {
                "enabled": True,
                "backend": getattr(
                    self._prompt_suggester,
                    "backend_name",
                    self._prompt_suggester_backend_label,
                ),
                "model_id": getattr(self._prompt_suggester, "model_id", None),
                "loaded": self._prompt_suggester_loaded,
                "arbitrator": self._arbitrator.get_stats() if self._arbitrator is not None else None,
            }
        return http_status, body

    def _prune_old_jobs_locked(self) -> None:
        while len(self._job_order) > 1000:
            oldest_id = self._job_order[0]
            oldest = self._jobs.get(oldest_id)
            if oldest is not None and oldest.state in ("queued", "running"):
                break
            self._job_order.pop(0)
            self._jobs.pop(oldest_id, None)

    def _build_generate_response(
        self,
        req: GenerateRequest,
        output: InferenceOutput,
        *,
        queue_ms: float,
        preprocess_ms: float,
        t_request_start: float,
        extra_applied_settings: dict[str, Any] | None = None,
    ) -> tuple[GenerateResponse, str]:
        t_encode = time.perf_counter()
        encode_level = 1 if req.mode in ("preview", "stream_preview") else 6
        encoded_b64 = output.image.to_base64(compress_level=encode_level)
        encode_ms = (time.perf_counter() - t_encode) * 1000.0
        total_ms = (time.perf_counter() - t_request_start) * 1000.0

        applied = copy.deepcopy(output.applied_settings)
        if extra_applied_settings:
            applied.update(extra_applied_settings)

        applied.setdefault("preview_preset", self._preview_preset)
        applied.setdefault("texture_prior_enabled", self._texture_prior_enabled)
        if "prompt_embed_cache" not in applied or applied["prompt_embed_cache"] is None:
            cache_stats_fn = getattr(self._engine, "prompt_embed_cache_stats", None)
            if callable(cache_stats_fn):
                try:
                    applied["prompt_embed_cache"] = cache_stats_fn()
                except Exception:
                    applied["prompt_embed_cache"] = None
            else:
                applied["prompt_embed_cache"] = {
                    "enabled": False,
                    "hits": 0,
                    "misses": 0,
                    "entries": 0,
                    "maxsize": 0,
                    "fallbacks": 0,
                    "evictions": 0,
                }

        raw_out_timings = getattr(output, "timings", None)
        if not isinstance(raw_out_timings, dict):
            raw_out_timings = {}
        default_pass_count = int(
            applied.get(
                "generation_pass_count",
                applied.get("regional_pass_count", 1),
            )
        )
        extra_pairs: list[tuple[str, int | float | bool]] = []
        for fkey in _GRANULAR_TIMING_FLOAT_KEYS:
            extra_pairs.append((fkey, round(float(raw_out_timings.get(fkey, 0.0)), 3)))
        for ikey in _GRANULAR_TIMING_INT_KEYS:
            default_i = default_pass_count if ikey == "generation_pass_count" else 0
            raw_val = raw_out_timings.get(ikey, default_i)
            if ikey == "ip_adapter_cache_hit":
                extra_pairs.append((ikey, 1 if bool(raw_val) else 0))
            else:
                extra_pairs.append((ikey, int(raw_val)))

        timings = DetailedStageTimings(
            queue_ms=queue_ms,
            preprocess_ms=preprocess_ms,
            gpu_ms=output.gpu_ms,
            encode_ms=encode_ms,
            total_ms=total_ms,
            extra_timings=tuple(extra_pairs),
        )
        combined_warnings = tuple(list(req.warnings) + list(output.warnings))
        response = GenerateResponse(
            request_id=req.request_id,
            layer_id=req.layer_id,
            edit_revision=req.edit_revision,
            mode=req.mode,
            status="completed",
            image=output.image,
            applied_settings=applied,
            timings=timings,
            warnings=combined_warnings,
        )
        self.emit_log(
            "job_completed",
            request_id=req.request_id,
            layer_id=req.layer_id,
            edit_revision=req.edit_revision,
            mode=req.mode,
            width=output.image.width,
            height=output.image.height,
            steps_executed=output.steps_executed,
            timings=timings.to_dict(),
            peak_vram_allocated_mb=output.peak_vram_allocated_mb,
            gpu_id=applied.get("gpu_id"),
        )
        return response, encoded_b64

    def _submit_generate_dual_gpu(
        self,
        req: GenerateRequest,
        *,
        preprocess_ms: float,
        t_request_start: float,
    ) -> tuple[GenerateResponse, str]:
        assert self._dual_gpu_scheduler is not None
        with self._cond:
            if self._status == "starting":
                raise ApiError(
                    503,
                    "SERVER_STARTING",
                    "Server is loading the model and not ready to accept generation requests yet",
                    retryable=True,
                    request_id=req.request_id,
                )
            if self._status == "error":
                raise ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    self._load_error_message or "Server is in error state",
                    retryable=True,
                    details={"cause": self._load_error_code},
                    request_id=req.request_id,
                )
            if req.request_id in self._dual_active_ids:
                raise ApiError(
                    409,
                    "DUPLICATE_REQUEST_ID",
                    f"An active generation job already exists for request_id '{req.request_id}'",
                    details={"request_id": req.request_id, "existing_state": "running"},
                    request_id=req.request_id,
                )
            self._dual_active_ids.add(req.request_id)

        try:
            dispatch_mode = (
                "per_object_sharding" if self._dual_gpu_object_sharding else "role_split"
            )
            handle = self._dual_gpu_scheduler.submit(req, dispatch_mode=dispatch_mode)
            result = handle.wait(timeout=None)
        finally:
            with self._cond:
                self._dual_active_ids.discard(req.request_id)

        if result.status == "completed" and result.accepted and result.output is not None:
            extra_applied: dict[str, Any] = {
                "gpu_id": result.gpu_id,
                "dual_gpu_role": result.role,
                "failover_rerouted": result.failover_rerouted,
                "sharded": result.sharded,
                "auto_commit": False,
            }
            if result.original_gpu_id is not None:
                extra_applied["original_gpu_id"] = result.original_gpu_id
            if result.sharded:
                extra_applied["shard_gpu_ids"] = list(result.shard_gpu_ids)
                extra_applied["shard_material_map"] = dict(result.shard_material_map)
            if result.sharding_fallback_reason is not None:
                extra_applied["sharding_fallback_reason"] = result.sharding_fallback_reason
            return self._build_generate_response(
                req,
                result.output,
                queue_ms=result.queue_wait_ms,
                preprocess_ms=preprocess_ms,
                t_request_start=t_request_start,
                extra_applied_settings=extra_applied,
            )

        if result.status in ("cancelled", "superseded", "project_fenced"):
            raise ApiError(
                409,
                "JOB_CANCELLED",
                f"Generation job '{req.request_id}' was {result.status}",
                retryable=False,
                details={
                    "status": result.status,
                    "stale_reason": result.stale_reason,
                    "layer_id": req.layer_id,
                    "edit_revision": req.edit_revision,
                    "gpu_id": result.gpu_id,
                },
                request_id=req.request_id,
            )

        if result.error_code == "GPU_OUT_OF_MEMORY":
            self.emit_log(
                "job_failed",
                request_id=req.request_id,
                error_code="GPU_OUT_OF_MEMORY",
                gpu_id=result.gpu_id,
            )
            raise ApiError(
                503,
                "GPU_OUT_OF_MEMORY",
                result.error_message or "CUDA out of memory",
                retryable=True,
                details={"gpu_id": result.gpu_id},
                request_id=req.request_id,
            )

        if result.error_code == "ALL_GPUS_UNHEALTHY":
            self.emit_log(
                "job_failed",
                request_id=req.request_id,
                error_code="ALL_GPUS_UNHEALTHY",
            )
            raise ApiError(
                503,
                "SERVER_UNAVAILABLE",
                result.error_message or "No healthy GPU worker available",
                retryable=True,
                details={"cause": "ALL_GPUS_UNHEALTHY"},
                request_id=req.request_id,
            )

        self.emit_log(
            "job_failed",
            request_id=req.request_id,
            error_code=result.error_code or "INTERNAL_ERROR",
            gpu_id=result.gpu_id,
        )
        raise ApiError(
            500,
            "INTERNAL_ERROR",
            result.error_message or "Dual-GPU inference failed",
            retryable=True,
            details={"gpu_id": result.gpu_id, "cause": result.error_code},
            request_id=req.request_id,
        )

    def _submit_generate_arbitrated(
        self,
        req: GenerateRequest,
        *,
        preprocess_ms: float,
        t_request_start: float,
    ) -> tuple[GenerateResponse, str]:
        assert self._arbitrator is not None
        t_enqueue = time.perf_counter()
        with self._cond:
            if self._status == "starting":
                raise ApiError(
                    503,
                    "SERVER_STARTING",
                    "Server is loading the model and not ready to accept generation requests yet",
                    retryable=True,
                    request_id=req.request_id,
                )
            if self._status == "error":
                raise ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    self._load_error_message or "Server is in error state",
                    retryable=True,
                    details={"cause": self._load_error_code},
                    request_id=req.request_id,
                )
            existing = self._jobs.get(req.request_id)
            if existing is not None and existing.state in ("queued", "running"):
                raise ApiError(
                    409,
                    "DUPLICATE_REQUEST_ID",
                    f"An active generation job already exists for request_id '{req.request_id}'",
                    details={"request_id": req.request_id, "existing_state": existing.state},
                    request_id=req.request_id,
                )

            job = QueuedJob(
                req=req,
                preprocess_ms=preprocess_ms,
                t_request_start=t_request_start,
                enqueued_at=t_enqueue,
            )
            self._jobs[req.request_id] = job
            self._job_order.append(req.request_id)
            self._prune_old_jobs_locked()

        def _run_job() -> None:
            with self._cond:
                if self._shutdown or job.cancel_event.is_set() or job.state == "cancelled":
                    job.state = "cancelled"
                    if job.error is None:
                        job.error = ApiError(
                            409,
                            "JOB_CANCELLED",
                            f"Generation job '{job.req.request_id}' was cancelled while queued",
                            retryable=False,
                            details={
                                "status": "cancelled",
                                "cancelled_from": "queued",
                                "layer_id": job.req.layer_id,
                                "edit_revision": job.req.edit_revision,
                            },
                            request_id=job.req.request_id,
                        )
                    job.finished_at = time.perf_counter()
                    job.done_event.set()
                    return
                job.state = "running"
                job.started_at = time.perf_counter()
                self._active_job = job

            self._execute_single_gpu_job(job)

        if req.mode == "finish":
            handle = self._arbitrator.submit_manual_finish(
                _run_job,
                task_id=req.request_id,
                layer_id=req.layer_id,
                revision=req.edit_revision,
            )
        else:
            handle = self._arbitrator.submit_auto_preview(
                _run_job,
                task_id=req.request_id,
                layer_id=req.layer_id,
                revision=req.edit_revision,
            )

        while not job.done_event.is_set() and not handle.done_event.is_set():
            handle.done_event.wait(timeout=0.01)

        if not job.done_event.is_set() and handle.done_event.is_set():
            with self._cond:
                if not job.done_event.is_set():
                    extra_details = handle.result if isinstance(handle.result, dict) else {}
                    if extra_details.get("reason") == "shutdown":
                        job.state = "cancelled"
                        job.error = ApiError(
                            503,
                            "SERVER_UNAVAILABLE",
                            "Server is shutting down",
                            retryable=True,
                            request_id=req.request_id,
                        )
                    else:
                        job.state = "cancelled"
                        job.error = ApiError(
                            409,
                            "JOB_CANCELLED",
                            f"Generation job '{req.request_id}' was {handle.status} while queued",
                            retryable=False,
                            details={
                                "status": handle.status,
                                "cancelled_from": "queued",
                                "layer_id": req.layer_id,
                                "edit_revision": req.edit_revision,
                                **extra_details,
                            },
                            request_id=req.request_id,
                        )
                    job.finished_at = time.perf_counter()
                    job.done_event.set()

        if job.error is not None:
            raise job.error
        assert job.response is not None and job.encoded_b64 is not None
        return job.response, job.encoded_b64

    def submit_prompt_suggestions(
        self,
        req: SuggestPromptsRequest,
    ) -> dict[str, Any]:
        """Dispatch a validated POST /suggest-prompts request via GpuShareArbitrator (Issue #158)."""
        if not self._enable_prompt_suggestions or self._prompt_suggester is None:
            raise ApiError(
                422,
                "UNSUPPORTED_FEATURE",
                "Prompt suggestions are disabled on this server "
                "(start with --enable-prompt-suggestions)",
                retryable=False,
                details={"feature": "prompt_suggestions", "endpoint": "/suggest-prompts"},
                request_id=req.request_id,
            )

        with self._lock:
            status = self._status
            err_code = self._load_error_code
            err_msg = self._load_error_message
            arbitrator = self._arbitrator

        if status == "starting":
            raise ApiError(
                503,
                "SERVER_STARTING",
                "Server is loading the model and not ready to accept prompt suggestion requests yet",
                retryable=True,
                request_id=req.request_id,
            )
        if status == "error":
            raise ApiError(
                503,
                "SERVER_UNAVAILABLE",
                err_msg or "Server is in error state",
                retryable=True,
                details={"cause": err_code},
                request_id=req.request_id,
            )
        if arbitrator is None:
            raise ApiError(
                503,
                "SERVER_UNAVAILABLE",
                "Prompt suggestion arbitrator is not running",
                retryable=True,
                request_id=req.request_id,
            )

        sug_req = PromptSuggestionRequest(
            field_kind=req.field_kind,
            current_text=req.current_text,
            material_name=req.material_name,
            global_style=req.global_style,
            previous_suggestions=req.previous_suggestions,
            user_language=req.user_language,
            request_id=req.request_id,
            max_phrase_length=req.max_phrase_length,
        )
        t_start = time.perf_counter()
        suggester = self._prompt_suggester
        handle = arbitrator.submit_prompt_suggestion(
            lambda: suggester.suggest(sug_req),
            task_id=req.request_id,
        )
        handle.done_event.wait()

        if handle.status == "completed":
            result: PromptSuggestionResult = handle.result
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            queue_wait_ms = round(float(handle.queue_wait_ms or 0.0), 3)
            payload: dict[str, Any] = {
                "api_version": API_VERSION,
                "suggestions": list(result.suggestions),
                "language": result.language,
                "backend": result.backend,
                "model_id": result.model_id,
                "model_revision": result.model_revision,
                "latency_ms": round(float(result.latency_ms), 3),
                "queue_wait_ms": queue_wait_ms,
                "total_ms": total_ms,
                "vram_mb": round(float(result.vram_mb), 2) if result.vram_mb is not None else None,
                "fallback_used": bool(result.fallback_used),
                "fallback_reason": result.fallback_reason,
            }
            if req.request_id is not None:
                payload["request_id"] = req.request_id
            self.emit_log(
                "prompt_suggestions_completed",
                request_id=req.request_id,
                field_kind=req.field_kind,
                language=result.language,
                backend=result.backend,
                model_id=result.model_id,
                latency_ms=payload["latency_ms"],
                queue_wait_ms=queue_wait_ms,
                fallback_used=result.fallback_used,
            )
            return payload

        if handle.status == "superseded":
            raise ApiError(
                409,
                "REQUEST_SUPERSEDED",
                "Prompt suggestion request was superseded by a newer request",
                retryable=False,
                details=handle.result if isinstance(handle.result, dict) else {},
                request_id=req.request_id,
            )

        if handle.status == "skipped":
            details = handle.result if isinstance(handle.result, dict) else {}
            if details.get("reason") == "shutdown":
                raise ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    "Server is shutting down",
                    retryable=True,
                    request_id=req.request_id,
                )
            raise ApiError(
                422,
                "UNSUPPORTED_FEATURE",
                "Prompt suggestions are disabled by GPU arbitrator policy",
                retryable=False,
                details=details,
                request_id=req.request_id,
            )

        if isinstance(handle.error, GpuOutOfMemoryError):
            self.emit_log(
                "prompt_suggestions_failed",
                request_id=req.request_id,
                error_code="GPU_OUT_OF_MEMORY",
            )
            raise ApiError(
                503,
                "GPU_OUT_OF_MEMORY",
                str(handle.error),
                retryable=True,
                request_id=req.request_id,
            )

        self.emit_log(
            "prompt_suggestions_failed",
            request_id=req.request_id,
            error_code="INTERNAL_ERROR",
        )
        raise ApiError(
            500,
            "INTERNAL_ERROR",
            f"Prompt suggestion failed: {handle.error}",
            retryable=True,
            request_id=req.request_id,
        )

    def submit_generate(
        self,
        req: GenerateRequest,
        *,
        preprocess_ms: float,
        t_request_start: float,
    ) -> tuple[GenerateResponse, str]:
        """Enqueue a validated GenerateRequest and wait for execution."""
        if self._dual_gpu_scheduler is not None:
            return self._submit_generate_dual_gpu(
                req,
                preprocess_ms=preprocess_ms,
                t_request_start=t_request_start,
            )
        if self._arbitrator is not None:
            return self._submit_generate_arbitrated(
                req,
                preprocess_ms=preprocess_ms,
                t_request_start=t_request_start,
            )

        t_enqueue = time.perf_counter()
        with self._cond:
            if self._status == "starting":
                raise ApiError(
                    503,
                    "SERVER_STARTING",
                    "Server is loading the model and not ready to accept generation requests yet",
                    retryable=True,
                    request_id=req.request_id,
                )
            if self._status == "error":
                raise ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    self._load_error_message or "Server is in error state",
                    retryable=True,
                    details={"cause": self._load_error_code},
                    request_id=req.request_id,
                )
            existing = self._jobs.get(req.request_id)
            if existing is not None and existing.state in ("queued", "running"):
                raise ApiError(
                    409,
                    "DUPLICATE_REQUEST_ID",
                    f"An active generation job already exists for request_id '{req.request_id}'",
                    details={"request_id": req.request_id, "existing_state": existing.state},
                    request_id=req.request_id,
                )

            job = QueuedJob(
                req=req,
                preprocess_ms=preprocess_ms,
                t_request_start=t_request_start,
                enqueued_at=t_enqueue,
            )
            self._jobs[req.request_id] = job
            self._job_order.append(req.request_id)
            self._prune_old_jobs_locked()
            self._queue.append(job)
            self._cond.notify_all()

        job.done_event.wait()
        if job.error is not None:
            raise job.error
        assert job.response is not None and job.encoded_b64 is not None
        return job.response, job.encoded_b64

    def _clear_engine_reference_cache(
        self,
        engine: InferenceEngine,
        *,
        reset_stats: bool = False,
    ) -> int:
        clear_fn = getattr(engine, "clear_reference_cache", None)
        if callable(clear_fn):
            return int(clear_fn(reset_stats=reset_stats))
        return 0

    def clear_reference_cache(self, *, reset_stats: bool = False) -> int:
        """Clear cached IP-Adapter image embeddings on resident engine(s) (Issue #149)."""
        if self._dual_gpu_engines:
            return sum(
                self._clear_engine_reference_cache(eng, reset_stats=reset_stats)
                for _, eng in self._dual_gpu_engines
            )
        return self._clear_engine_reference_cache(self._engine, reset_stats=reset_stats)

    def _reset_single_engine_stream_state(
        self,
        engine: InferenceEngine,
        *,
        reason: str,
        clear_prompt_cache: bool,
        clear_reference_cache: bool,
    ) -> tuple[int, int, int]:
        reset_fn = getattr(engine, "reset_stream_state", None)
        cleared_ref_entries = 0
        if callable(reset_fn):
            try:
                sig = inspect.signature(reset_fn)
                accepts_ref_kw = "clear_reference_cache" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_ref_kw = False
            if accepts_ref_kw:
                result = reset_fn(
                    reason=reason,
                    clear_prompt_cache=clear_prompt_cache,
                    clear_reference_cache=clear_reference_cache,
                )
            else:
                result = reset_fn(reason=reason, clear_prompt_cache=clear_prompt_cache)
                if clear_reference_cache:
                    cleared_ref_entries = self._clear_engine_reference_cache(engine)
        else:
            result = {}
            if clear_reference_cache:
                cleared_ref_entries = self._clear_engine_reference_cache(engine)
        if isinstance(result, dict):
            stream_epoch = int(result.get("stream_epoch", result.get("epoch", 0)))
            cleared_slots = int(result.get("cleared_slots", 0))
            if "cleared_reference_cache_entries" in result:
                cleared_ref_entries = int(result["cleared_reference_cache_entries"])
        else:
            stream_epoch = int(getattr(result, "epoch", 0))
            cleared_slots = int(getattr(result, "cleared_slots", 0))
        return stream_epoch, cleared_slots, cleared_ref_entries

    def reset_stream_state(
        self,
        *,
        reason: str = "http_reset",
        clear_prompt_cache: bool = False,
        clear_reference_cache: bool = True,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Reset resident stream preview pipeline state across 1-GPU or Dual-GPU engines."""
        if self._dual_gpu_scheduler is not None:
            project_switch_info: dict[str, Any] | None = None
            if project_id is not None:
                project_switch_info = self._dual_gpu_scheduler.switch_project(
                    project_id,
                    session_id=session_id,
                )
            per_gpu_resets: dict[str, dict[str, Any]] = {}
            max_epoch = 0
            total_slots = 0
            total_ref = 0
            for gid, eng in self._dual_gpu_engines:
                epoch_i, slots_i, ref_i = self._reset_single_engine_stream_state(
                    eng,
                    reason=reason,
                    clear_prompt_cache=clear_prompt_cache,
                    clear_reference_cache=clear_reference_cache,
                )
                per_gpu_resets[gid] = {
                    "stream_epoch": epoch_i,
                    "cleared_slots": slots_i,
                    "cleared_reference_cache_entries": ref_i,
                }
                if epoch_i > max_epoch:
                    max_epoch = epoch_i
                total_slots += slots_i
                total_ref += ref_i
            self.emit_log(
                "stream_state_reset",
                reason=reason,
                dual_gpu=True,
                stream_epoch=max_epoch,
                cleared_slots=total_slots,
                clear_prompt_cache=bool(clear_prompt_cache),
                clear_reference_cache=bool(clear_reference_cache),
                cleared_reference_cache_entries=total_ref,
            )
            payload: dict[str, Any] = {
                "api_version": API_VERSION,
                "status": "reset",
                "stream_epoch": max_epoch,
                "cleared_slots": total_slots,
                "cleared_reference_cache_entries": total_ref,
                "reason": reason,
                "per_gpu_resets": per_gpu_resets,
            }
            if project_switch_info is not None:
                payload["project_switch"] = {
                    "project_id": project_switch_info["project_id"],
                    "session_id": project_switch_info["session_id"],
                    "project_generation": project_switch_info["project_generation"],
                    "cancelled_request_ids": project_switch_info["cancelled_request_ids"],
                }
            return payload

        stream_epoch, cleared_slots, cleared_ref_entries = (
            self._reset_single_engine_stream_state(
                self._engine,
                reason=reason,
                clear_prompt_cache=clear_prompt_cache,
                clear_reference_cache=clear_reference_cache,
            )
        )
        self.emit_log(
            "stream_state_reset",
            reason=reason,
            stream_epoch=stream_epoch,
            cleared_slots=cleared_slots,
            clear_prompt_cache=bool(clear_prompt_cache),
            clear_reference_cache=bool(clear_reference_cache),
            cleared_reference_cache_entries=cleared_ref_entries,
        )
        return {
            "api_version": API_VERSION,
            "status": "reset",
            "stream_epoch": stream_epoch,
            "cleared_slots": cleared_slots,
            "cleared_reference_cache_entries": cleared_ref_entries,
            "reason": reason,
        }

    def cancel_job(self, request_id: str) -> dict[str, Any]:
        if self._dual_gpu_scheduler is not None:
            res = self._dual_gpu_scheduler.cancel(request_id)
            if not res.get("found", False):
                raise ApiError(
                    404,
                    "JOB_NOT_FOUND",
                    f"No generation job found for request_id '{request_id}'",
                    details={"request_id": request_id, "cancelled": False},
                    request_id=request_id,
                )
            if res.get("sharded", False):
                prev_states = res.get("previous_states", [])
                if any(s in ("queued", "running") for s in prev_states):
                    prev_label = "running" if "running" in prev_states else "queued"
                    self.emit_log(
                        "job_cancelled",
                        request_id=request_id,
                        previous_state=prev_label,
                        dual_gpu=True,
                        sharded=True,
                    )
                    return {
                        "api_version": API_VERSION,
                        "request_id": request_id,
                        "status": "cancelled",
                        "previous_state": prev_label,
                        "cancelled": True,
                        "sharded": True,
                    }
                if prev_states and all(s == "cancelled" for s in prev_states):
                    return {
                        "api_version": API_VERSION,
                        "request_id": request_id,
                        "status": "cancelled",
                        "previous_state": "cancelled",
                        "cancelled": True,
                        "sharded": True,
                    }
                raise ApiError(
                    409,
                    "JOB_ALREADY_FINISHED",
                    f"Job '{request_id}' has already finished",
                    details={"status": prev_states, "cancelled": False},
                    request_id=request_id,
                )

            prev_state = res.get("previous_state")
            if res.get("cancelled", False):
                self.emit_log(
                    "job_cancelled",
                    request_id=request_id,
                    previous_state=prev_state,
                    dual_gpu=True,
                )
                return {
                    "api_version": API_VERSION,
                    "request_id": request_id,
                    "status": "cancelled",
                    "previous_state": prev_state,
                    "cancelled": True,
                }
            if prev_state == "cancelled":
                return {
                    "api_version": API_VERSION,
                    "request_id": request_id,
                    "status": "cancelled",
                    "previous_state": "cancelled",
                    "cancelled": True,
                }
            raise ApiError(
                409,
                "JOB_ALREADY_FINISHED",
                f"Job '{request_id}' has already finished with state '{prev_state}'",
                details={"status": prev_state, "cancelled": False},
                request_id=request_id,
            )

        should_reset_stream = False
        with self._cond:
            job = self._jobs.get(request_id)
            if job is None:
                raise ApiError(
                    404,
                    "JOB_NOT_FOUND",
                    f"No generation job found for request_id '{request_id}'",
                    details={"request_id": request_id, "cancelled": False},
                    request_id=request_id,
                )
            if job.state == "queued":
                try:
                    self._queue.remove(job)
                except ValueError:
                    pass
                job.state = "cancelled"
                job.cancel_event.set()
                job.finished_at = time.perf_counter()
                job.error = ApiError(
                    409,
                    "JOB_CANCELLED",
                    f"Generation job '{request_id}' was cancelled while queued",
                    retryable=False,
                    details={
                        "status": "cancelled",
                        "cancelled_from": "queued",
                        "layer_id": job.req.layer_id,
                        "edit_revision": job.req.edit_revision,
                    },
                    request_id=request_id,
                )
                job.done_event.set()
                should_reset_stream = job.req.wants_stream_preview and self._active_job is None
                self._cond.notify_all()
                self.emit_log("job_cancelled", request_id=request_id, previous_state="queued")
                result = {
                    "api_version": API_VERSION,
                    "request_id": request_id,
                    "status": "cancelled",
                    "previous_state": "queued",
                    "cancelled": True,
                }
            elif job.state == "running":
                job.state = "cancelled"
                job.cancel_event.set()
                self._cond.notify_all()
                self.emit_log("job_cancelled", request_id=request_id, previous_state="running")
                return {
                    "api_version": API_VERSION,
                    "request_id": request_id,
                    "status": "cancelled",
                    "previous_state": "running",
                    "cancelled": True,
                }
            elif job.state == "cancelled":
                return {
                    "api_version": API_VERSION,
                    "request_id": request_id,
                    "status": "cancelled",
                    "previous_state": "cancelled",
                    "cancelled": True,
                }
            else:
                raise ApiError(
                    409,
                    "JOB_ALREADY_FINISHED",
                    f"Job '{request_id}' has already finished with state '{job.state}'",
                    details={"status": job.state, "cancelled": False},
                    request_id=request_id,
                )
        if should_reset_stream:
            reset_fn = getattr(self._engine, "reset_stream_state", None)
            if callable(reset_fn):
                reset_fn(reason="job_cancelled_queued")
        return result

    def _execute_single_gpu_job(self, job: QueuedJob) -> None:
        final_state = "failed"
        try:
            assert job.started_at is not None
            queue_ms = (job.started_at - job.enqueued_at) * 1000.0
            output = self._engine.generate(job.req, cancel_event=job.cancel_event)

            if job.cancel_event.is_set():
                raise JobCancelledError("Cancelled before encoding response")

            response, encoded_b64 = self._build_generate_response(
                job.req,
                output,
                queue_ms=queue_ms,
                preprocess_ms=job.preprocess_ms,
                t_request_start=job.t_request_start,
            )
            job.response = response
            job.encoded_b64 = encoded_b64
            final_state = "completed"
        except JobCancelledError:
            final_state = "cancelled"
            job.error = ApiError(
                409,
                "JOB_CANCELLED",
                f"Generation job '{job.req.request_id}' was cancelled while running",
                retryable=False,
                details={
                    "status": "cancelled",
                    "cancelled_from": "running",
                    "layer_id": job.req.layer_id,
                    "edit_revision": job.req.edit_revision,
                },
                request_id=job.req.request_id,
            )
        except GpuOutOfMemoryError as exc:
            final_state = "failed"
            job.error = ApiError(
                503,
                "GPU_OUT_OF_MEMORY",
                str(exc),
                retryable=True,
                details=exc.details,
                request_id=job.req.request_id,
            )
            self.emit_log(
                "job_failed",
                request_id=job.req.request_id,
                error_code="GPU_OUT_OF_MEMORY",
            )
        except ApiError as exc:
            final_state = "failed"
            job.error = exc
            self.emit_log(
                "job_failed",
                request_id=job.req.request_id,
                error_code=exc.error_code,
            )
        except Exception as exc:
            final_state = "failed"
            job.error = ApiError(
                500,
                "INTERNAL_ERROR",
                f"Inference failed: {exc}",
                retryable=True,
                request_id=job.req.request_id,
            )
            self.emit_log(
                "job_failed",
                request_id=job.req.request_id,
                error_code="INTERNAL_ERROR",
            )
        finally:
            with self._cond:
                self._active_job = None
                if job.state != "cancelled":
                    job.state = final_state
                job.finished_at = time.perf_counter()
                job.done_event.set()
                self._cond.notify_all()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while not self._shutdown and (self._status != "ready" or not self._queue):
                    self._cond.wait(timeout=0.1)
                if self._shutdown:
                    return
                job = self._queue.popleft()
                if job.cancel_event.is_set() or job.state == "cancelled":
                    job.state = "cancelled"
                    if job.error is None:
                        job.error = ApiError(
                            409,
                            "JOB_CANCELLED",
                            f"Generation job '{job.req.request_id}' was cancelled while queued",
                            retryable=False,
                            details={
                                "status": "cancelled",
                                "cancelled_from": "queued",
                                "layer_id": job.req.layer_id,
                                "edit_revision": job.req.edit_revision,
                            },
                            request_id=job.req.request_id,
                        )
                    job.finished_at = time.perf_counter()
                    job.done_event.set()
                    continue

                job.state = "running"
                job.started_at = time.perf_counter()
                self._active_job = job

            self._execute_single_gpu_job(job)


def make_gpu_handler(runtime: GpuServerRuntime) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP/1.1 handler serving the #4 API against a GpuServerRuntime."""

    class AssetInkGpuHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress default stderr logger so raw request metadata/headers never leak
            return

        def _origin(self) -> str | None:
            return self.headers.get("Origin")

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            for k, v in runtime.cors_policy.response_headers(self._origin()).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _drain_optional_body(self, *, max_drain_bytes: int = 65_536) -> None:
            if self.headers.get("Transfer-Encoding"):
                self.close_connection = True
                return
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return
            try:
                length = int(raw_len)
            except ValueError:
                self.close_connection = True
                return
            if length <= 0:
                if length < 0:
                    self.close_connection = True
                return
            if length > max_drain_bytes:
                self.close_connection = True
                return
            self.rfile.read(length)

        def _read_json_body(self) -> Any:
            max_bytes = int(runtime.capabilities["limits"]["max_request_bytes"])
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                self.close_connection = True
                raise ApiError(400, "INVALID_JSON", "Missing Content-Length header")
            try:
                length = int(raw_len)
            except ValueError as exc:
                self.close_connection = True
                raise ApiError(400, "INVALID_JSON", "Invalid Content-Length header") from exc
            if length < 0:
                self.close_connection = True
                raise ApiError(400, "INVALID_JSON", "Invalid negative Content-Length")
            if length > max_bytes:
                self.close_connection = True
                raise ApiError(
                    413,
                    "PAYLOAD_TOO_LARGE",
                    f"Request body ({length} bytes) exceeds limit ({max_bytes} bytes)",
                    details={"max_request_bytes": max_bytes, "received_bytes": length},
                )
            raw_body = self.rfile.read(length) if length > 0 else b""
            if not raw_body:
                return {}
            try:
                return json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(400, "INVALID_JSON", f"Malformed JSON request body: {exc}") from exc

        def do_OPTIONS(self) -> None:
            self._drain_optional_body()
            origin = self._origin()
            if origin and not runtime.cors_policy.is_origin_allowed(origin):
                err = ApiError(
                    403,
                    "ORIGIN_NOT_ALLOWED",
                    f"Origin '{origin}' is not permitted by CORS policy",
                    details={"origin": origin},
                )
                self._send_json(err.http_status, err.to_dict())
                return
            self.send_response(204)
            self.send_header("Content-Length", "0")
            if self.close_connection:
                self.send_header("Connection", "close")
            for k, v in runtime.cors_policy.response_headers(origin).items():
                self.send_header(k, v)
            self.end_headers()

        def do_GET(self) -> None:
            self._drain_optional_body()
            path = urlparse(self.path).path.rstrip("/") or "/"
            if path == "/health":
                http_status, body = runtime.health_snapshot()
                self._send_json(http_status, body)
                return
            if path == "/capabilities":
                self._send_json(200, runtime.capabilities)
                return
            err = ApiError(404, "NOT_FOUND", f"Unknown endpoint 'GET {path}'")
            self._send_json(err.http_status, err.to_dict())

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            try:
                if path == "/generate":
                    t_req_start = time.perf_counter()
                    payload = self._read_json_body()
                    # Pass only non-sensitive header names needed by protocol validator
                    req = parse_generate_request(
                        payload,
                        runtime.capabilities,
                        headers={
                            k: v
                            for k, v in self.headers.items()
                            if k.lower().startswith("x-assetink-")
                        },
                    )
                    preprocess_ms = (time.perf_counter() - t_req_start) * 1000.0
                    response, encoded_b64 = runtime.submit_generate(
                        req,
                        preprocess_ms=preprocess_ms,
                        t_request_start=t_req_start,
                    )
                    self._send_json(200, response.to_dict(image_png_base64=encoded_b64))
                    return

                if path == "/suggest-prompts":
                    if not runtime.prompt_suggestions_enabled:
                        raw_len = self.headers.get("Content-Length")
                        early_req_id: str | None = None
                        if raw_len is not None and raw_len.strip() not in ("", "0"):
                            try:
                                maybe_payload = self._read_json_body()
                                if isinstance(maybe_payload, dict) and isinstance(
                                    maybe_payload.get("request_id"), str
                                ):
                                    early_req_id = maybe_payload["request_id"] or None
                            except ApiError:
                                pass
                        else:
                            self._drain_optional_body()
                        raise ApiError(
                            422,
                            "UNSUPPORTED_FEATURE",
                            "Prompt suggestions are disabled on this server "
                            "(start with --enable-prompt-suggestions)",
                            retryable=False,
                            details={
                                "feature": "prompt_suggestions",
                                "endpoint": "/suggest-prompts",
                            },
                            request_id=early_req_id,
                        )
                    payload = self._read_json_body()
                    req = parse_suggest_prompts_request(payload, runtime.capabilities)
                    result = runtime.submit_prompt_suggestions(req)
                    self._send_json(200, result)
                    return

                if path == "/stream/reset":
                    raw_len = self.headers.get("Content-Length")
                    if raw_len is not None and raw_len.strip() not in ("", "0"):
                        payload = self._read_json_body()
                        if not isinstance(payload, dict):
                            raise ApiError(
                                400,
                                "INVALID_JSON",
                                "Request body must be a JSON object",
                            )
                    else:
                        self._drain_optional_body()
                        payload = {}
                    raw_reason = payload.get("reason", "http_reset")
                    if not isinstance(raw_reason, str) or not raw_reason.strip():
                        raise ApiError(
                            400,
                            "INVALID_FIELD_TYPE",
                            "Field 'reason' must be a non-empty string",
                            details={"field": "reason"},
                        )
                    raw_clear_cache = payload.get("clear_prompt_cache", False)
                    if not isinstance(raw_clear_cache, bool):
                        raise ApiError(
                            400,
                            "INVALID_FIELD_TYPE",
                            "Field 'clear_prompt_cache' must be a boolean",
                            details={"field": "clear_prompt_cache"},
                        )
                    raw_clear_ref_cache = payload.get("clear_reference_cache", True)
                    if not isinstance(raw_clear_ref_cache, bool):
                        raise ApiError(
                            400,
                            "INVALID_FIELD_TYPE",
                            "Field 'clear_reference_cache' must be a boolean",
                            details={"field": "clear_reference_cache"},
                        )
                    raw_project_id = payload.get("project_id")
                    if raw_project_id is not None and (
                        not isinstance(raw_project_id, str) or not raw_project_id.strip()
                    ):
                        raise ApiError(
                            400,
                            "INVALID_FIELD_TYPE",
                            "Field 'project_id' must be a non-empty string",
                            details={"field": "project_id"},
                        )
                    raw_session_id = payload.get("session_id")
                    if raw_session_id is not None and (
                        not isinstance(raw_session_id, str) or not raw_session_id.strip()
                    ):
                        raise ApiError(
                            400,
                            "INVALID_FIELD_TYPE",
                            "Field 'session_id' must be a non-empty string",
                            details={"field": "session_id"},
                        )
                    result = runtime.reset_stream_state(
                        reason=raw_reason.strip()[:128],
                        clear_prompt_cache=raw_clear_cache,
                        clear_reference_cache=raw_clear_ref_cache,
                        project_id=raw_project_id.strip()[:128] if raw_project_id else None,
                        session_id=raw_session_id.strip()[:128] if raw_session_id else None,
                    )
                    self._send_json(200, result)
                    return

                if path.startswith("/jobs/") and path.endswith("/cancel"):
                    parts = path.split("/")
                    if len(parts) == 4 and parts[2]:
                        self._drain_optional_body()
                        req_id = unquote(parts[2])
                        result = runtime.cancel_job(req_id)
                        self._send_json(200, result)
                        return

                self._drain_optional_body()
                err = ApiError(404, "NOT_FOUND", f"Unknown endpoint 'POST {path}'")
                self._send_json(err.http_status, err.to_dict())
            except ApiError as err:
                runtime.emit_log(
                    "http_error",
                    method="POST",
                    path=path,
                    status_code=err.http_status,
                    error_code=err.error_code,
                    request_id=err.request_id,
                )
                self._send_json(err.http_status, err.to_dict())
            except BrokenPipeError:
                self.close_connection = True
            except Exception as exc:  # pragma: no cover - defensive fallback
                err = ApiError(
                    500,
                    "INTERNAL_ERROR",
                    f"Unhandled server error: {exc}",
                    retryable=True,
                )
                runtime.emit_log(
                    "http_error",
                    method="POST",
                    path=path,
                    status_code=500,
                    error_code="INTERNAL_ERROR",
                )
                self._send_json(err.http_status, err.to_dict())

    return AssetInkGpuHandler


class AssetInkGpuServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: GpuServerRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, make_gpu_handler(runtime))


def create_engine_from_config(
    config: InferenceEngineConfig,
    *,
    preload_ip_adapter: bool = False,
    preview_preset: str = DEFAULT_PREVIEW_PRESET,
    enable_texture_prior: bool = False,
    gpu_slot_id: str = "gpu0",
    flux3_stub: bool = False,
    flux3_cpu_offload: str = "auto",
    flux3_enable_prompt_upsampler: bool = True,
    flux3_pup_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID,
) -> InferenceEngine:
    if config.backend == "stub":
        return StubInferenceEngine(config)
    if config.backend == "diffusers":
        return DiffusersInferenceEngine(
            config,
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
        )
    if config.backend == "flux3":
        flux_model_id = (
            DEFAULT_FLUX3_MODEL_ID
            if (not config.model_id or config.model_id == DEFAULT_SDXL_MODEL_ID)
            else config.model_id
        )
        flux_device = config.device if config.device and config.device != "cpu" else "cuda:0"
        return Flux3InferenceEngine(
            Flux3EngineConfig(
                backend="flux3_stub" if flux3_stub else "flux3_diffusers",
                model_id=flux_model_id,
                model_revision=config.model_revision,
                device=flux_device,
                dtype=config.dtype,
                local_files_only=config.local_files_only,
                interior_alpha_mode=config.interior_alpha_mode,
                regional_feather_radius_px=config.regional_feather_radius_px,
                stub_step_delay_ms=config.stub_step_delay_ms,
                gpu_slot_id=gpu_slot_id,
                prompt_upsampler_model_id=(
                    flux3_pup_model_id if flux3_enable_prompt_upsampler else None
                ),
                enable_prompt_upsampler=flux3_enable_prompt_upsampler,
                cpu_offload=flux3_cpu_offload,
            )
        )
    raise ValueError(f"Unsupported backend '{config.backend}'")


def create_dual_gpu_engines_from_config(
    config: InferenceEngineConfig,
    *,
    devices: tuple[str, str] = ("cuda:0", "cuda:1"),
    preload_ip_adapter: bool = False,
    preview_preset: str = DEFAULT_PREVIEW_PRESET,
    enable_texture_prior: bool = False,
    flux3_stub: bool = False,
    flux3_cpu_offload: str = "auto",
    flux3_enable_prompt_upsampler: bool = True,
    flux3_pup_model_id: str | None = DEFAULT_FLUX3_PUP_MODEL_ID,
) -> tuple[InferenceEngine, InferenceEngine]:
    """Create a pair of resident engines bound to `(gpu0, gpu1)` for `--dual-gpu`."""
    dev0, dev1 = devices
    if config.backend == "stub":
        eng0 = create_engine_from_config(
            replace(config, device="cpu"),
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            gpu_slot_id="gpu0",
        )
        eng1 = create_engine_from_config(
            replace(config, device="cpu"),
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            gpu_slot_id="gpu1",
        )
        return eng0, eng1
    if config.backend == "flux3":
        eng0 = create_engine_from_config(
            replace(config, device=dev0),
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            gpu_slot_id="gpu0",
            flux3_stub=flux3_stub,
            flux3_cpu_offload=flux3_cpu_offload,
            flux3_enable_prompt_upsampler=flux3_enable_prompt_upsampler,
            flux3_pup_model_id=flux3_pup_model_id,
        )
        eng1 = create_engine_from_config(
            replace(config, device=dev1),
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            gpu_slot_id="gpu1",
            flux3_stub=flux3_stub,
            flux3_cpu_offload=flux3_cpu_offload,
            flux3_enable_prompt_upsampler=flux3_enable_prompt_upsampler,
            flux3_pup_model_id=flux3_pup_model_id,
        )
        return eng0, eng1
    if config.backend == "diffusers":
        base0 = create_engine_from_config(
            replace(config, device="cuda"),
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            gpu_slot_id="gpu0",
        )
        base1 = create_engine_from_config(
            replace(config, device="cuda"),
            preload_ip_adapter=preload_ip_adapter,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            gpu_slot_id="gpu1",
        )
        return (
            _DeviceScopedEngineAdapter(base0, cuda_device=dev0, gpu_slot_id="gpu0"),
            _DeviceScopedEngineAdapter(base1, cuda_device=dev1, gpu_slot_id="gpu1"),
        )
    raise ValueError(f"Unsupported backend '{config.backend}'")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the resident AssetInk GPU inference server (Issue #9)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18000, help="Bind port (default: 18000)")
    parser.add_argument(
        "--backend",
        choices=("diffusers", "stub", "flux3"),
        default="diffusers",
        help=(
            "Inference backend: 'diffusers' (A100/H100 SDXL CUDA), 'flux3' (opt-in FLUX 3 "
            "Image Klein CUDA, Issue #159), or 'stub' (CPU stdlib verification)"
        ),
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_SDXL_MODEL_ID,
        help=f"Diffusers model ID or local path (default: {DEFAULT_SDXL_MODEL_ID})",
    )
    parser.add_argument("--model-revision", default=None, help="Optional pinned Hugging Face revision")
    parser.add_argument("--variant", default="fp16", help="Optional model weight variant (default: fp16)")
    parser.add_argument("--vae-id", default=None, help="Optional override VAE model ID")
    parser.add_argument(
        "--scheduler",
        choices=VALID_SCHEDULERS,
        default=None,
        help="Optional finish SDXL scheduler override (default: preset finish scheduler, e.g. dpmpp_2m_karras)",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="bf16",
        help="Model precision on CUDA (default: bf16)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Load model weights strictly from local Hugging Face cache",
    )
    parser.add_argument(
        "--stub-step-delay-ms",
        type=int,
        default=0,
        help="Optional per-step delay in ms for --backend stub cancellation testing",
    )
    parser.add_argument(
        "--presets-path",
        default=str(DEFAULT_PRESETS_PATH),
        help=f"Path to Issue #8 inference presets JSON (default: {DEFAULT_PRESETS_PATH})",
    )
    parser.add_argument(
        "--preview-no-cfg",
        action="store_true",
        help="Run preview mode with guidance_scale=1.0 (disables negative_prompt in /capabilities)",
    )
    parser.add_argument(
        "--preview-preset",
        choices=sorted(VALID_PREVIEW_PRESETS),
        default=DEFAULT_PREVIEW_PRESET,
        help=(
            "Opt-in preview inference preset (Issue #75 / #72): "
            "'lcm_default' (default, 100%% backward-compatible), "
            "'nonlcm_karras_fast' (DPM++ 2M Karras 8-step CFG 5.0), or "
            "'nonlcm_karras_detail' (DPM++ 2M Karras 10-step CFG 5.0)."
        ),
    )
    parser.add_argument(
        "--enable-texture-prior",
        action="store_true",
        default=False,
        help=(
            "Opt-in texture prior conditioning during inference (Issue #75 / #72; "
            "default: False)."
        ),
    )
    parser.add_argument(
        "--reference-image-mode",
        choices=("instantstyle", "ip_adapter", "disabled"),
        default=None,
        help="Override reference image strategy (instantstyle, ip_adapter, or disabled for text-only)",
    )
    parser.add_argument(
        "--preload-ip-adapter",
        nargs="?",
        const="sync",
        default="off",
        choices=VALID_IP_ADAPTER_PRELOAD_MODES,
        help=(
            "Opt-in startup preload mode for resident IP-Adapter weights: "
            "'off' (default, 0 startup penalty), 'background' (starts a daemon thread right "
            "after server init so /health responds immediately while weights warm in background), "
            "or 'sync' (preloads before serving, recording ip_adapter_preload_ms)."
        ),
    )
    parser.add_argument(
        "--regional-feather-radius",
        type=int,
        default=1,
        help="Soft feathering radius in pixels between adjacent material regions (default: 1)",
    )
    parser.add_argument(
        "--regional-strategy",
        choices=("latent_multidiffusion", "pixel"),
        default="latent_multidiffusion",
        help="Multi-material regional conditioning strategy (default: latent_multidiffusion, Issue #48)",
    )
    parser.add_argument(
        "--silhouette-mode",
        choices=VALID_SILHOUETTE_MODES,
        default="refine",
        help="Silhouette handling: 'refine' reshapes contours & extracts clean straight-alpha RGBA (default, Issue #70); 'preserve' locks exact input alpha",
    )
    parser.add_argument(
        "--interior-alpha-mode",
        choices=VALID_INTERIOR_ALPHA_MODES,
        default="preserve",
        help=(
            "Optional interior material translucency (Issue #77): 'preserve' keeps existing alpha "
            "(default); 'auto' infers per material (lace_mesh/tinted_glass/preserve); "
            "'lace_mesh' or 'tinted_glass' forces that translucency mode"
        ),
    )
    parser.add_argument(
        "--crop-detail-mode",
        choices=VALID_CROP_DETAIL_MODES,
        default="off",
        help=(
            "Optional small-region crop-upscale detail refinement (Issue #76): 'off' disables "
            "crop refinement (default); 'auto' refines qualifying small material ROIs; "
            "'force' refines all non-empty material ROIs"
        ),
    )
    parser.add_argument(
        "--synthesis-mode",
        choices=VALID_SYNTHESIS_MODES,
        default="standard",
        help=(
            "Generation synthesis mode (Issue #86): 'standard' runs standard whole/regional "
            "img2img (default); 'layout_guided' extracts per-object coarse layouts and "
            "synthesizes each material object independently"
        ),
    )
    parser.add_argument(
        "--disable-preview-tiny-vae",
        action="store_true",
        help="Disable TAESDXL tiny VAE swap in preview mode and use full SDXL AutoencoderKL",
    )
    parser.add_argument(
        "--disable-prompt-cache",
        action="store_true",
        help="Disable SDXL prompt embedding LRU cache",
    )
    parser.add_argument(
        "--enable-stream-preview",
        action="store_true",
        default=False,
        help=(
            "Opt-in SDXL + LCM-LoRA StreamDiffusion continuous preview mode (Issue #108). "
            "Disabled by default so /capabilities reports features.stream_diffusion=false "
            "and mode='stream_preview' returns HTTP 422 UNSUPPORTED_MODE."
        ),
    )
    parser.add_argument(
        "--enable-prompt-suggestions",
        action="store_true",
        default=False,
        help=(
            "Opt-in local POST /suggest-prompts endpoint backed by GpuShareArbitrator (Issue #158). "
            "Disabled by default so /capabilities reports features.prompt_suggestions=false "
            "and POST /suggest-prompts returns HTTP 422 UNSUPPORTED_FEATURE."
        ),
    )
    parser.add_argument(
        "--prompt-suggester-backend",
        choices=("heuristic", "local_llm"),
        default="heuristic",
        help=(
            "Local prompt suggestion backend when --enable-prompt-suggestions is enabled: "
            "'heuristic' (offline deterministic, default) or 'local_llm' (resident local HF LLM)"
        ),
    )
    parser.add_argument(
        "--prompt-suggester-model",
        default=DEFAULT_LLM_MODEL_ID,
        help=(
            "Local Hugging Face causal LM model ID for --prompt-suggester-backend local_llm "
            f"(default: {DEFAULT_LLM_MODEL_ID})"
        ),
    )
    parser.add_argument(
        "--prompt-suggester-quantization",
        choices=VALID_QUANTIZATION_MODES,
        default="none",
        help=(
            "Optional quantization for --prompt-suggester-backend local_llm: "
            "'none' (default), '4bit', or '8bit'"
        ),
    )
    parser.add_argument(
        "--flux3-cpu-offload",
        choices=VALID_FLUX3_CPU_OFFLOAD_MODES,
        default="auto",
        help=(
            "Opt-in ComponentsManager CPU offload policy for --backend flux3 "
            "(Issue #159): 'auto' (default, enables offload below 48 GiB VRAM such as "
            "A100 40 GB and stays GPU-resident on H100 80 GB), 'always', or 'never'."
        ),
    )
    parser.add_argument(
        "--flux3-disable-prompt-upsampler",
        action="store_true",
        default=False,
        help=(
            "Disable the companion FLUX 3 Prompt Upsampler (flux-3-image-klein-pup) "
            "when running --backend flux3 (default: False)."
        ),
    )
    parser.add_argument(
        "--flux3-pup-model-id",
        default=DEFAULT_FLUX3_PUP_MODEL_ID,
        help=(
            "Companion FLUX 3 Prompt Upsampler Hugging Face model ID for --backend flux3 "
            f"(default: {DEFAULT_FLUX3_PUP_MODEL_ID})."
        ),
    )
    parser.add_argument(
        "--dual-gpu",
        action="store_true",
        default=False,
        help=(
            "Opt-in Dual-GPU parallel preview (GPU 0) and high-detail/finish (GPU 1) scheduler "
            "(Issue #159; default: False)."
        ),
    )
    parser.add_argument(
        "--dual-gpu-devices",
        default="cuda:0,cuda:1",
        help=(
            "Comma-separated pair of CUDA devices for --dual-gpu (default: cuda:0,cuda:1)"
        ),
    )
    parser.add_argument(
        "--dual-gpu-object-sharding",
        action="store_true",
        default=False,
        help=(
            "Opt-in per-object sharding across both healthy GPUs when --dual-gpu is enabled "
            "(default: False)."
        ),
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="Additional allowed CORS origin (may be passed multiple times)",
    )
    parser.add_argument(
        "--wait-ready",
        action="store_true",
        help="Block until initial model load finishes before accepting HTTP connections",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress structured server logs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    dual_devices = ("cuda:0", "cuda:1")
    if args.dual_gpu:
        dual_devices = parse_dual_gpu_devices(args.dual_gpu_devices, backend=args.backend)

    effective_model_id = (
        DEFAULT_FLUX3_MODEL_ID
        if (args.backend == "flux3" and args.model_id == DEFAULT_SDXL_MODEL_ID)
        else args.model_id
    )
    default_device = (
        "cuda:0"
        if args.backend == "flux3"
        else ("cuda" if args.backend == "diffusers" else "cpu")
    )
    engine_cfg = InferenceEngineConfig(
        backend=args.backend,
        model_id=effective_model_id,
        model_revision=args.model_revision,
        variant=None if args.variant.lower() == "none" else args.variant,
        vae_id=args.vae_id,
        scheduler=args.scheduler,
        dtype=args.dtype,
        device=default_device,
        local_files_only=args.local_files_only,
        stub_step_delay_ms=max(0, args.stub_step_delay_ms),
        presets_path=args.presets_path,
        preview_no_cfg=args.preview_no_cfg,
        reference_image_mode=args.reference_image_mode,
        regional_feather_radius_px=max(0, min(4, args.regional_feather_radius)),
        use_prompt_cache=not args.disable_prompt_cache,
        use_preview_tiny_vae=not args.disable_preview_tiny_vae,
        regional_strategy=args.regional_strategy,
        silhouette_mode=args.silhouette_mode,
        interior_alpha_mode=args.interior_alpha_mode,
        crop_detail_mode=args.crop_detail_mode,
        synthesis_mode=args.synthesis_mode,
        enable_stream_preview=args.enable_stream_preview,
    )

    preload_mode = str(args.preload_ip_adapter or "off")
    preload_sync = preload_mode == "sync"
    preview_preset = str(args.preview_preset or DEFAULT_PREVIEW_PRESET)
    enable_texture_prior = (
        False if args.backend == "flux3" else bool(args.enable_texture_prior)
    )
    flux3_cpu_offload = str(args.flux3_cpu_offload or "auto")
    flux3_enable_prompt_upsampler = not bool(args.flux3_disable_prompt_upsampler)
    flux3_pup_model_id = (
        args.flux3_pup_model_id if flux3_enable_prompt_upsampler else None
    )

    secondary_engine: InferenceEngine | None = None
    if args.dual_gpu:
        engine, secondary_engine = create_dual_gpu_engines_from_config(
            engine_cfg,
            devices=dual_devices,
            preload_ip_adapter=preload_sync,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            flux3_cpu_offload=flux3_cpu_offload,
            flux3_enable_prompt_upsampler=flux3_enable_prompt_upsampler,
            flux3_pup_model_id=flux3_pup_model_id,
        )
    else:
        engine = create_engine_from_config(
            engine_cfg,
            preload_ip_adapter=preload_sync,
            preview_preset=preview_preset,
            enable_texture_prior=enable_texture_prior,
            flux3_cpu_offload=flux3_cpu_offload,
            flux3_enable_prompt_upsampler=flux3_enable_prompt_upsampler,
            flux3_pup_model_id=flux3_pup_model_id,
        )

    prompt_suggester: PromptSuggesterBackend | None = None
    if args.enable_prompt_suggestions:
        sug_device = "cuda" if args.backend in ("diffusers", "flux3") else "cpu"
        if args.dual_gpu and args.backend in ("diffusers", "flux3"):
            sug_device = dual_devices[0]
        prompt_suggester = create_prompt_suggester_from_config(
            backend=args.prompt_suggester_backend,
            model_id=args.prompt_suggester_model,
            quantization=args.prompt_suggester_quantization,
            dtype=args.dtype,
            device=sug_device,
            local_files_only=args.local_files_only,
        )

    runtime = GpuServerRuntime(
        engine,
        secondary_engine=secondary_engine,
        dual_gpu=args.dual_gpu,
        dual_gpu_devices=dual_devices,
        dual_gpu_object_sharding=args.dual_gpu_object_sharding,
        enable_prompt_suggestions=args.enable_prompt_suggestions,
        preload_ip_adapter_mode=preload_mode,
        preview_preset=preview_preset,
        enable_texture_prior=enable_texture_prior,
        prompt_suggester=prompt_suggester,
        prompt_suggester_backend=args.prompt_suggester_backend,
        prompt_suggester_model=args.prompt_suggester_model,
        prompt_suggester_quantization=args.prompt_suggester_quantization,
        cors_policy=CorsPolicy(allowed_origins=args.allow_origin, allow_loopback=True),
        quiet=args.quiet,
    )
    runtime.start(load_sync=args.wait_ready)

    server = AssetInkGpuServer((args.host, args.port), runtime)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"AssetInk GPU server listening on http://{actual_host}:{actual_port} "
        f"(api_version={API_VERSION}, backend={args.backend}, model={effective_model_id}, "
        f"dual_gpu={args.dual_gpu}, prompt_suggestions={args.enable_prompt_suggestions})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        runtime.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
