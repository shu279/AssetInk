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
from dataclasses import dataclass, field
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
    JobCancelledError,
    ModelMetadata,
)
from server.inference.diffusers_engine import DiffusersInferenceEngine
from server.inference.presets import (
    DEFAULT_PRESETS_PATH,
    build_capabilities_from_presets,
    load_inference_presets,
)
from server.inference.stub_engine import StubInferenceEngine
from server.protocol import (
    ApiError,
    CorsPolicy,
    GenerateRequest,
    GenerateResponse,
    StageTimings,
    default_mock_capabilities,
    parse_generate_request,
)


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


class GpuServerRuntime:
    """Thread-safe resident model loader and single-GPU FIFO job executor."""

    def __init__(
        self,
        engine: InferenceEngine,
        *,
        capabilities: dict[str, Any] | None = None,
        cors_policy: CorsPolicy | None = None,
        log_sink: Callable[[str], None] | None = None,
        quiet: bool = False,
    ) -> None:
        self._engine = engine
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
        self._shutdown = False
        self._ready_event = threading.Event()
        self._loader_thread: threading.Thread | None = None
        self._worker_thread: threading.Thread | None = None

        engine_presets = getattr(engine, "presets", None)
        enable_stream_preview = bool(getattr(engine, "enable_stream_preview", False))
        if capabilities is not None:
            self.capabilities = capabilities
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
                crop_detail_mode=getattr(engine, "crop_detail_mode", "off"),
                synthesis_mode=getattr(engine, "synthesis_mode", "standard"),
                enable_stream_preview=enable_stream_preview,
            )
        self.cors_policy = cors_policy or CorsPolicy()
        self._log_sink = log_sink or _default_log_sink
        self._quiet = quiet

    def emit_log(self, event: str, **fields: Any) -> None:
        """Emit structured operational logs without secrets, headers, prompts, or base64 images."""
        if self._quiet:
            return
        record = {"event": event, **fields}
        self._log_sink(json.dumps(record, ensure_ascii=False, sort_keys=True))

    def start(self, *, load_sync: bool = False) -> None:
        """Start worker thread and load the resident model once (async by default)."""
        with self._cond:
            if self._worker_thread is None:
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

    def shutdown(self) -> None:
        """Stop worker loop cleanly and cancel any waiting/running jobs."""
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
            if self._active_job is not None:
                self._active_job.cancel_event.set()
            self._cond.notify_all()

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
        if self._loader_thread is not None and self._loader_thread.is_alive():
            self._loader_thread.join(timeout=5.0)

    def _load_model(self) -> None:
        self.emit_log("model_load_start")
        try:
            meta = self._engine.load()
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

        with self._cond:
            self._metadata = meta
            self._status = "ready"
            self._load_error_code = None
            self._load_error_message = None
            self._ready_event.set()
            self._cond.notify_all()

        self.emit_log(
            "model_load_complete",
            backend=meta.backend,
            model_id=meta.model_id,
            scheduler=meta.scheduler,
            dtype=meta.dtype,
            gpu_device=meta.gpu_device_name,
            load_wall_ms=meta.load_wall_ms,
            model_load_count=meta.model_load_count,
        )

    def _set_load_error(self, code: str, message: str) -> None:
        with self._cond:
            self._status = "error"
            self._load_error_code = code
            self._load_error_message = message
            self._ready_event.set()
            self._cond.notify_all()
        self.emit_log("model_load_error", error_code=code, message=message)

    def health_snapshot(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            base_status = self._status
            active_jobs = 1 if self._active_job is not None else 0
            queued_jobs = len(self._queue)
            meta = self._metadata
            err_code = self._load_error_code
            err_msg = self._load_error_message

        if base_status == "ready":
            status = "busy" if active_jobs > 0 else "ready"
        else:
            status = base_status

        http_status = 200 if status in ("ready", "busy") else 503
        vram_used_mb = self._engine.current_vram_used_mb() if status in ("ready", "busy") else None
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
        body = {
            "api_version": API_VERSION,
            "status": status,
            "server_kind": self.capabilities.get("server_kind", "gpu"),
            "server_name": "assetink-gpu-server",
            "model_loaded": status in ("ready", "busy"),
            "model_load_count": self._engine.load_count,
            "lora_load_count": getattr(self._engine, "lora_load_count", 0),
            "ip_adapter_load_count": getattr(self._engine, "ip_adapter_load_count", 0),
            "preset_id": meta.preset_id if meta is not None else self.capabilities.get("preset_id"),
            "active_jobs": active_jobs,
            "queued_jobs": queued_jobs,
            "gpu": gpu_info,
            "uptime_ms": round((time.perf_counter() - self._started_at) * 1000.0, 2),
            "error": error_obj,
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

    def submit_generate(
        self,
        req: GenerateRequest,
        *,
        preprocess_ms: float,
        t_request_start: float,
    ) -> tuple[GenerateResponse, str]:
        """Enqueue a validated GenerateRequest and wait for single-GPU execution."""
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

    def clear_reference_cache(self, *, reset_stats: bool = False) -> int:
        """Clear cached IP-Adapter image embeddings on the resident engine (Issue #149)."""
        clear_fn = getattr(self._engine, "clear_reference_cache", None)
        if callable(clear_fn):
            return int(clear_fn(reset_stats=reset_stats))
        return 0

    def reset_stream_state(
        self,
        *,
        reason: str = "http_reset",
        clear_prompt_cache: bool = False,
        clear_reference_cache: bool = True,
    ) -> dict[str, Any]:
        """Reset resident stream preview pipeline state (Issue #108 & #149)."""
        reset_fn = getattr(self._engine, "reset_stream_state", None)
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
                    cleared_ref_entries = self.clear_reference_cache()
        else:
            result = {}
            if clear_reference_cache:
                cleared_ref_entries = self.clear_reference_cache()
        if isinstance(result, dict):
            stream_epoch = int(result.get("stream_epoch", result.get("epoch", 0)))
            cleared_slots = int(result.get("cleared_slots", 0))
            if "cleared_reference_cache_entries" in result:
                cleared_ref_entries = int(result["cleared_reference_cache_entries"])
        else:
            stream_epoch = int(getattr(result, "epoch", 0))
            cleared_slots = int(getattr(result, "cleared_slots", 0))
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

            final_state = "failed"
            try:
                queue_ms = (job.started_at - job.enqueued_at) * 1000.0
                output = self._engine.generate(job.req, cancel_event=job.cancel_event)

                if job.cancel_event.is_set():
                    raise JobCancelledError("Cancelled before encoding response")

                t_encode = time.perf_counter()
                encode_level = 1 if job.req.mode in ("preview", "stream_preview") else 6
                encoded_b64 = output.image.to_base64(compress_level=encode_level)
                encode_ms = (time.perf_counter() - t_encode) * 1000.0
                total_ms = (time.perf_counter() - job.t_request_start) * 1000.0

                raw_out_timings = getattr(output, "timings", None)
                if not isinstance(raw_out_timings, dict):
                    raw_out_timings = {}
                default_pass_count = int(
                    output.applied_settings.get(
                        "generation_pass_count",
                        output.applied_settings.get("regional_pass_count", 1),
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
                    preprocess_ms=job.preprocess_ms,
                    gpu_ms=output.gpu_ms,
                    encode_ms=encode_ms,
                    total_ms=total_ms,
                    extra_timings=tuple(extra_pairs),
                )
                combined_warnings = tuple(list(job.req.warnings) + list(output.warnings))
                job.response = GenerateResponse(
                    request_id=job.req.request_id,
                    layer_id=job.req.layer_id,
                    edit_revision=job.req.edit_revision,
                    mode=job.req.mode,
                    status="completed",
                    image=output.image,
                    applied_settings=output.applied_settings,
                    timings=timings,
                    warnings=combined_warnings,
                )
                job.encoded_b64 = encoded_b64
                final_state = "completed"
                self.emit_log(
                    "job_completed",
                    request_id=job.req.request_id,
                    layer_id=job.req.layer_id,
                    edit_revision=job.req.edit_revision,
                    mode=job.req.mode,
                    width=output.image.width,
                    height=output.image.height,
                    steps_executed=output.steps_executed,
                    timings=timings.to_dict(),
                    peak_vram_allocated_mb=output.peak_vram_allocated_mb,
                )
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
                    result = runtime.reset_stream_state(
                        reason=raw_reason.strip()[:128],
                        clear_prompt_cache=raw_clear_cache,
                        clear_reference_cache=raw_clear_ref_cache,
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
) -> InferenceEngine:
    if config.backend == "stub":
        return StubInferenceEngine(config)
    if config.backend == "diffusers":
        return DiffusersInferenceEngine(config, preload_ip_adapter=preload_ip_adapter)
    raise ValueError(f"Unsupported backend '{config.backend}'")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the resident AssetInk GPU inference server (Issue #9)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18000, help="Bind port (default: 18000)")
    parser.add_argument(
        "--backend",
        choices=("diffusers", "stub"),
        default="diffusers",
        help="Inference backend: 'diffusers' (A100/H100 CUDA) or 'stub' (CPU stdlib verification)",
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
        "--reference-image-mode",
        choices=("instantstyle", "ip_adapter", "disabled"),
        default=None,
        help="Override reference image strategy (instantstyle, ip_adapter, or disabled for text-only)",
    )
    parser.add_argument(
        "--preload-ip-adapter",
        action="store_true",
        default=False,
        help=(
            "Opt-in startup preload of resident IP-Adapter weights (detached back to base UNet "
            "immediately so reference-free latency is unchanged while eliminating the first-reference spike; "
            "default: False)."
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
    engine_cfg = InferenceEngineConfig(
        backend=args.backend,
        model_id=args.model_id,
        model_revision=args.model_revision,
        variant=None if args.variant.lower() == "none" else args.variant,
        vae_id=args.vae_id,
        scheduler=args.scheduler,
        dtype=args.dtype,
        device="cuda" if args.backend == "diffusers" else "cpu",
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
    engine = create_engine_from_config(
        engine_cfg,
        preload_ip_adapter=args.preload_ip_adapter,
    )
    runtime = GpuServerRuntime(
        engine,
        cors_policy=CorsPolicy(allowed_origins=args.allow_origin, allow_loopback=True),
        quiet=args.quiet,
    )
    runtime.start(load_sync=args.wait_ready)

    server = AssetInkGpuServer((args.host, args.port), runtime)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"AssetInk GPU server listening on http://{actual_host}:{actual_port} "
        f"(api_version={API_VERSION}, backend={args.backend}, model={args.model_id})",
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
