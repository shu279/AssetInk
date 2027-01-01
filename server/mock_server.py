"""GPU-free deterministic AssetInk mock inference server with fault simulation.

Usage:
    python3 -m server.mock_server --host 127.0.0.1 --port 18000

Features:
- Standard library only (Python 3.12+).
- Deterministic stylized RGBA PNG generation honoring mode, global/material prompts,
  material masks, lasso region mask, optional reference image, and straight alpha.
- Per-request and runtime-configurable fault simulation:
  * Configurable delay (`delay_ms`, `queue_delay_ms`) for deterministic out-of-order
    responses on the same `layer_id` and queued/running cancellation tests.
  * Mid-flight cancellation via `POST /jobs/{request_id}/cancel` without degrading
    subsequent requests.
  * Simulated TCP connection drop (`drop_connection`, `drop_after_delay`) and server
    errors (`500`, `503`, `GPU_OUT_OF_MEMORY`).
- Explicit loopback & configurable CORS support for Mac Chrome/Safari.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from server import API_VERSION
from server.inference.interior_alpha import apply_interior_material_translucency
from server.inference.material_reference import (
    compute_average_opaque_rgb,
    resolve_regional_references,
)
from server.png_codec import RgbaImage
from server.protocol import (
    VALID_HEALTH_STATES,
    VALID_MOCK_FAULTS,
    ApiError,
    CorsPolicy,
    GenerateRequest,
    GenerateResponse,
    StageTimings,
    default_mock_capabilities,
    parse_generate_request,
)


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    return (
        int(hex_color[1:3], 16),
        int(hex_color[3:5], 16),
        int(hex_color[5:7], 16),
    )


def _prompt_tint(tag: str, seed: int) -> tuple[int, int, int]:
    digest = hashlib.sha256(f"{tag}:{seed}".encode("utf-8")).digest()
    # Small deterministic RGB offset (-28..+28) to make prompt/seed changes visible.
    return (
        (digest[0] % 57) - 28,
        (digest[1] % 57) - 28,
        (digest[2] % 57) - 28,
    )


def _average_opaque_rgb(img: RgbaImage) -> tuple[int, int, int]:
    pixels = img.pixels
    r_sum = 0
    g_sum = 0
    b_sum = 0
    count = 0
    for idx in range(0, len(pixels), 4):
        if pixels[idx + 3] > 0:
            r_sum += pixels[idx]
            g_sum += pixels[idx + 1]
            b_sum += pixels[idx + 2]
            count += 1
    if count == 0:
        return (128, 128, 128)
    return (r_sum // count, g_sum // count, b_sum // count)


def stylize_deterministic(
    req: GenerateRequest,
    *,
    server_supports_reference: bool = True,
    default_interior_alpha_mode: str = "preserve",
) -> RgbaImage:
    """Deterministically stylize an RGBA image preserving dimensions, alpha, and mask bounds."""
    src = req.image.pixels
    width = req.image.width
    height = req.image.height
    out = bytearray(src)

    region_weights = req.region_mask_weights
    strength = req.settings.strength
    seed = req.settings.seed
    is_finish = req.mode == "finish"

    global_tag = f"{req.mode}|{req.global_prompt}|{req.negative_prompt}|{req.settings.steps}"
    g_dr, g_dg, g_db = _prompt_tint(global_tag, seed)

    ref_resolution = resolve_regional_references(
        {m.id: m.reference for m in req.materials},
        req.reference_image,
        [m.id for m in req.materials],
        server_supports_reference=server_supports_reference,
    )

    # Precompute per-material color, deterministic texture tint, opacity, weights, and resolved ref.
    mat_entries: list[
        tuple[
            bytes,
            tuple[int, int, int],
            tuple[int, int, int],
            float,
            tuple[int, int, int] | None,
            float,
        ]
    ] = []
    for mat in req.materials:
        mat_rgb = _hex_to_rgb(mat.color)
        mat_tint = _prompt_tint(f"{mat.id}|{mat.prompt}|{mat.color}", seed)
        resolved = ref_resolution.regions[mat.id]
        mat_ref_rgb: tuple[int, int, int] | None = None
        mat_ref_blend = 0.0
        if resolved.source == "material" and resolved.reference is not None:
            mat_ref_rgb = compute_average_opaque_rgb(resolved.reference.image)
            mat_ref_blend = resolved.reference.weight * 0.35
        mat_entries.append(
            (mat.mask_weights, mat_rgb, mat_tint, mat.opacity, mat_ref_rgb, mat_ref_blend)
        )

    global_ref_rgb: tuple[int, int, int] | None = None
    global_ref_blend = 0.0
    if ref_resolution.global_reference is not None:
        global_ref_rgb = compute_average_opaque_rgb(ref_resolution.global_reference.image)
        global_ref_blend = ref_resolution.global_reference.weight * 0.35

    # Strength-scaled deterministic tone shift so preview vs finish are clearly distinct.
    mode_scale = 1.0 if is_finish else 0.72
    eff_strength = max(0.05, min(1.0, strength * mode_scale))
    has_materials = bool(mat_entries)

    total_pixels = width * height
    for px_idx in range(total_pixels):
        base = px_idx * 4
        a = src[base + 3]
        if a == 0:
            # Fully transparent pixel: guarantee canonical (0, 0, 0, 0)
            out[base] = 0
            out[base + 1] = 0
            out[base + 2] = 0
            out[base + 3] = 0
            continue

        if region_weights is not None:
            rw = region_weights[px_idx]
            if rw == 0:
                # Outside generation region: preserve input pixel byte-for-byte
                continue
        else:
            rw = 255

        r = src[base]
        g = src[base + 1]
        b = src[base + 2]

        # Subtle deterministic spatial texture pattern (finish has finer tonal contrast)
        x = px_idx % width
        y = px_idx // width
        if is_finish:
            grain = (((x * 3 + y * 5 + seed) & 7) - 3) * 4
        else:
            grain = (((x + y + seed) & 3) - 1) * 3

        tr = r + int(g_dr * eff_strength) + grain
        tg = g + int(g_dg * eff_strength) + grain
        tb = b + int(g_db * eff_strength) + grain

        px_ref_rgb = global_ref_rgb
        px_ref_blend = global_ref_blend

        if has_materials:
            best_w = 0
            best_entry: (
                tuple[
                    bytes,
                    tuple[int, int, int],
                    tuple[int, int, int],
                    float,
                    tuple[int, int, int] | None,
                    float,
                ]
                | None
            ) = None
            for entry in mat_entries:
                mw = entry[0][px_idx]
                if mw > best_w:
                    best_w = mw
                    best_entry = entry
            if best_entry is not None and best_w > 0:
                _, (mr, mg, mb), (mdr, mdg, mdb), mop, mref_rgb, mref_blend = best_entry
                m_factor = (best_w / 255.0) * mop * (0.45 * eff_strength)
                # Blend toward material palette color + material prompt texture offset
                tr = int(tr * (1.0 - m_factor) + (mr + mdr) * m_factor)
                tg = int(tg * (1.0 - m_factor) + (mg + mdg) * m_factor)
                tb = int(tb * (1.0 - m_factor) + (mb + mdb) * m_factor)
                if mref_rgb is not None:
                    px_ref_rgb = mref_rgb
                    px_ref_blend = mref_blend

        if px_ref_rgb is not None and px_ref_blend > 0.0:
            rr, rg, rb = px_ref_rgb
            tr = int(tr * (1.0 - px_ref_blend) + rr * px_ref_blend)
            tg = int(tg * (1.0 - px_ref_blend) + rg * px_ref_blend)
            tb = int(tb * (1.0 - px_ref_blend) + rb * px_ref_blend)

        tr = 0 if tr < 0 else (255 if tr > 255 else tr)
        tg = 0 if tg < 0 else (255 if tg > 255 else tg)
        tb = 0 if tb < 0 else (255 if tb > 255 else tb)

        if rw < 255:
            inv = 255 - rw
            tr = (r * inv + tr * rw + 127) // 255
            tg = (g * inv + tg * rw + 127) // 255
            tb = (b * inv + tb * rw + 127) // 255

        out[base] = tr
        out[base + 1] = tg
        out[base + 2] = tb
        out[base + 3] = a  # Preserve straight alpha identically

    result = RgbaImage(width=width, height=height, pixels=bytes(out))
    effective_interior = (
        req.settings.interior_alpha_mode
        if req.settings.interior_alpha_mode is not None
        else default_interior_alpha_mode
    )
    if effective_interior != "preserve" and req.materials:
        result = apply_interior_material_translucency(
            req.image,
            result,
            req.materials,
            backdrop_rgb=(255, 255, 255),
            region_mask_weights=req.region_mask_weights,
            mode_overrides=effective_interior,
            exterior_refined=False,
        )
    return result


@dataclass
class JobRecord:
    request_id: str
    layer_id: str
    edit_revision: int
    mode: str
    state: str  # "queued" | "running" | "completed" | "cancelled" | "failed"
    cancel_event: threading.Event
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None


class MockServerRuntime:
    """Thread-safe job scheduler and fault-injection state for the mock server."""

    def __init__(
        self,
        *,
        max_concurrent_jobs: int = 4,
        initial_status: str = "ready",
        default_delay_ms: int = 0,
        default_queue_delay_ms: int = 0,
        default_fault: str | None = None,
        capabilities: dict[str, Any] | None = None,
        cors_policy: CorsPolicy | None = None,
    ) -> None:
        if initial_status not in VALID_HEALTH_STATES:
            raise ValueError(f"Invalid initial_status: {initial_status}")
        if max_concurrent_jobs < 1:
            raise ValueError("max_concurrent_jobs must be >= 1")
        if default_fault is not None and default_fault not in VALID_MOCK_FAULTS:
            raise ValueError(f"Invalid default_fault: {default_fault}")

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._started_at = time.perf_counter()
        self._max_concurrent_jobs = max_concurrent_jobs
        self._health_override: str | None = None if initial_status == "ready" else initial_status
        self._error_message: str | None = (
            "Mock server configured in error state" if initial_status == "error" else None
        )
        self._default_delay_ms = default_delay_ms
        self._default_queue_delay_ms = default_queue_delay_ms
        self._default_fault = default_fault
        self._active_jobs = 0
        self._queued_jobs = 0
        self._jobs: dict[str, JobRecord] = {}
        self._job_order: list[str] = []
        self.capabilities = capabilities or default_mock_capabilities()
        self.cors_policy = cors_policy or CorsPolicy()

    def health_snapshot(self) -> tuple[int, dict[str, Any]]:
        with self._lock:
            if self._health_override in ("starting", "error"):
                status = self._health_override
            elif self._health_override == "busy" or self._active_jobs > 0:
                status = "busy"
            else:
                status = "ready"
            http_status = 200 if status in ("ready", "busy") else 503
            error_obj = (
                {"code": "SERVER_UNAVAILABLE", "message": self._error_message or "Server error"}
                if status == "error"
                else None
            )
            body = {
                "api_version": API_VERSION,
                "status": status,
                "server_kind": self.capabilities.get("server_kind", "mock"),
                "server_name": "assetink-mock-server",
                "model_loaded": status in ("ready", "busy"),
                "active_jobs": self._active_jobs,
                "queued_jobs": self._queued_jobs,
                "gpu": {
                    "available": False,
                    "device_name": "CPU (mock)",
                    "vram_total_mb": None,
                    "vram_used_mb": None,
                },
                "uptime_ms": round((time.perf_counter() - self._started_at) * 1000.0, 2),
                "error": error_obj,
            }
            return http_status, body

    def mock_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "api_version": API_VERSION,
                "health_override": self._health_override,
                "error_message": self._error_message,
                "max_concurrent_jobs": self._max_concurrent_jobs,
                "default_delay_ms": self._default_delay_ms,
                "default_queue_delay_ms": self._default_queue_delay_ms,
                "default_fault": self._default_fault,
                "active_jobs": self._active_jobs,
                "queued_jobs": self._queued_jobs,
                "recent_jobs": [
                    {
                        "request_id": j.request_id,
                        "layer_id": j.layer_id,
                        "edit_revision": j.edit_revision,
                        "mode": j.mode,
                        "state": j.state,
                    }
                    for j in list(self._jobs.values())[-50:]
                ],
            }

    def configure_mock(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(cfg, dict):
            raise ApiError(400, "INVALID_JSON", "Config body must be a JSON object")
        with self._cond:
            if "health_status" in cfg:
                st = cfg["health_status"]
                if st is None or st == "auto" or st == "ready":
                    self._health_override = None
                    self._error_message = None
                elif st in VALID_HEALTH_STATES:
                    self._health_override = st
                    if st == "error":
                        self._error_message = str(
                            cfg.get("error_message") or "Mock server configured in error state"
                        )
                    else:
                        self._error_message = None
                else:
                    raise ApiError(
                        422,
                        "UNSUPPORTED_SETTING",
                        f"Invalid health_status '{st}'",
                        details={"valid": sorted(VALID_HEALTH_STATES)},
                    )
            if "max_concurrent_jobs" in cfg:
                val = cfg["max_concurrent_jobs"]
                if not isinstance(val, int) or isinstance(val, bool) or val < 1 or val > 64:
                    raise ApiError(
                        422,
                        "UNSUPPORTED_SETTING",
                        "max_concurrent_jobs must be an integer between 1 and 64",
                    )
                self._max_concurrent_jobs = val
                self._cond.notify_all()
            if "default_delay_ms" in cfg:
                val = cfg["default_delay_ms"]
                if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 60_000):
                    raise ApiError(
                        422,
                        "UNSUPPORTED_SETTING",
                        "default_delay_ms must be an integer between 0 and 60000",
                    )
                self._default_delay_ms = val
            if "default_queue_delay_ms" in cfg:
                val = cfg["default_queue_delay_ms"]
                if not isinstance(val, int) or isinstance(val, bool) or not (0 <= val <= 60_000):
                    raise ApiError(
                        422,
                        "UNSUPPORTED_SETTING",
                        "default_queue_delay_ms must be an integer between 0 and 60000",
                    )
                self._default_queue_delay_ms = val
            if "default_fault" in cfg:
                val = cfg["default_fault"]
                if val is not None and (not isinstance(val, str) or val not in VALID_MOCK_FAULTS):
                    raise ApiError(
                        422,
                        "UNSUPPORTED_SETTING",
                        f"Invalid default_fault '{val}'",
                        details={"supported_faults": sorted(VALID_MOCK_FAULTS)},
                    )
                self._default_fault = val
        return self.mock_state_snapshot()

    def reset_mock(self) -> dict[str, Any]:
        with self._cond:
            for job in self._jobs.values():
                if job.state in ("queued", "running"):
                    job.cancel_event.set()
                    job.state = "cancelled"
            self._health_override = None
            self._error_message = None
            self._max_concurrent_jobs = 4
            self._default_delay_ms = 0
            self._default_queue_delay_ms = 0
            self._default_fault = None
            self._cond.notify_all()
        return self.mock_state_snapshot()

    def cancel_job(self, request_id: str) -> dict[str, Any]:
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
            if job.state in ("queued", "running"):
                prev = job.state
                job.state = "cancelled"
                job.cancel_event.set()
                self._cond.notify_all()
                return {
                    "api_version": API_VERSION,
                    "request_id": request_id,
                    "status": "cancelled",
                    "previous_state": prev,
                    "cancelled": True,
                }
            if job.state == "cancelled":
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
                f"Job '{request_id}' has already finished with state '{job.state}'",
                details={"status": job.state, "cancelled": False},
                request_id=request_id,
            )

    def _prune_old_jobs_locked(self) -> None:
        while len(self._job_order) > 1000:
            oldest_id = self._job_order[0]
            oldest = self._jobs.get(oldest_id)
            if oldest is not None and oldest.state in ("queued", "running"):
                break
            self._job_order.pop(0)
            self._jobs.pop(oldest_id, None)

    def execute_generate(
        self,
        req: GenerateRequest,
        *,
        preprocess_ms: float,
        t_request_start: float,
    ) -> tuple[GenerateResponse | None, str | None, bool]:
        """Run a validated GenerateRequest.

        Returns `(response, encoded_image_base64, should_drop_connection)`.
        Raises `ApiError` for 409/500/503 failure paths.
        """
        t_enqueue = time.perf_counter()
        with self._cond:
            if self._health_override == "starting":
                raise ApiError(
                    503,
                    "SERVER_STARTING",
                    "Server is starting and not ready to accept generation requests yet",
                    retryable=True,
                    request_id=req.request_id,
                )
            if self._health_override == "error":
                raise ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    self._error_message or "Server is in error state",
                    retryable=True,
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

            delay_ms = req.mock.delay_ms if req.mock.delay_ms > 0 else self._default_delay_ms
            queue_delay_ms = (
                req.mock.queue_delay_ms
                if req.mock.queue_delay_ms > 0
                else self._default_queue_delay_ms
            )
            fault = req.mock.fault if req.mock.fault is not None else self._default_fault

            job = JobRecord(
                request_id=req.request_id,
                layer_id=req.layer_id,
                edit_revision=req.edit_revision,
                mode=req.mode,
                state="queued",
                cancel_event=threading.Event(),
                created_at=t_enqueue,
            )
            self._jobs[req.request_id] = job
            self._job_order.append(req.request_id)
            self._prune_old_jobs_locked()
            self._queued_jobs += 1

            # 1) Optional simulated queue wait (immediately interruptible on cancel)
            if queue_delay_ms > 0:
                deadline = t_enqueue + (queue_delay_ms / 1000.0)
                while not job.cancel_event.is_set():
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._cond.wait(timeout=remaining)

            # 2) Wait for concurrency slot (also interruptible on cancel)
            while self._active_jobs >= self._max_concurrent_jobs and not job.cancel_event.is_set():
                self._cond.wait(timeout=0.05)

            if job.cancel_event.is_set() or job.state == "cancelled":
                self._queued_jobs -= 1
                job.state = "cancelled"
                job.finished_at = time.perf_counter()
                self._cond.notify_all()
                raise ApiError(
                    409,
                    "JOB_CANCELLED",
                    f"Generation job '{req.request_id}' was cancelled while queued",
                    retryable=False,
                    details={
                        "status": "cancelled",
                        "cancelled_from": "queued",
                        "layer_id": req.layer_id,
                        "edit_revision": req.edit_revision,
                    },
                    request_id=req.request_id,
                )

            self._queued_jobs -= 1
            self._active_jobs += 1
            job.state = "running"
            job.started_at = time.perf_counter()
            queue_ms = (job.started_at - t_enqueue) * 1000.0

        # 3) Running phase
        final_state = "failed"
        try:
            if fault == "drop_connection":
                return None, None, True
            if fault == "server_error":
                raise ApiError(
                    500,
                    "INTERNAL_ERROR",
                    "Simulated internal server error during generation",
                    retryable=True,
                    details={"simulated_fault": "server_error"},
                    request_id=req.request_id,
                )
            if fault == "service_unavailable":
                raise ApiError(
                    503,
                    "SERVER_UNAVAILABLE",
                    "Simulated service unavailable error during generation",
                    retryable=True,
                    details={"simulated_fault": "service_unavailable"},
                    request_id=req.request_id,
                )
            if fault == "oom":
                raise ApiError(
                    503,
                    "GPU_OUT_OF_MEMORY",
                    "Simulated CUDA out-of-memory error during generation",
                    retryable=True,
                    details={"simulated_fault": "oom"},
                    request_id=req.request_id,
                )

            t_gpu_start = time.perf_counter()
            if delay_ms > 0:
                # Immediately wakes when POST /jobs/{request_id}/cancel sets cancel_event
                job.cancel_event.wait(timeout=delay_ms / 1000.0)

            if job.cancel_event.is_set():
                final_state = "cancelled"
                raise ApiError(
                    409,
                    "JOB_CANCELLED",
                    f"Generation job '{req.request_id}' was cancelled while running",
                    retryable=False,
                    details={
                        "status": "cancelled",
                        "cancelled_from": "running",
                        "layer_id": req.layer_id,
                        "edit_revision": req.edit_revision,
                    },
                    request_id=req.request_id,
                )

            if fault == "drop_after_delay":
                return None, None, True

            ref_supported = bool(self.capabilities.get("reference_image", {}).get("supported", True))
            default_interior_mode = str(self.capabilities.get("interior_alpha_mode", "preserve"))
            ref_resolution = resolve_regional_references(
                {m.id: m.reference for m in req.materials},
                req.reference_image,
                [m.id for m in req.materials],
                server_supports_reference=ref_supported,
            )
            effective_interior_mode = (
                req.settings.interior_alpha_mode
                if req.settings.interior_alpha_mode is not None
                else default_interior_mode
            )

            output_image = stylize_deterministic(
                req,
                server_supports_reference=ref_supported,
                default_interior_alpha_mode=default_interior_mode,
            )
            gpu_ms = (time.perf_counter() - t_gpu_start) * 1000.0

            if job.cancel_event.is_set():
                final_state = "cancelled"
                raise ApiError(
                    409,
                    "JOB_CANCELLED",
                    f"Generation job '{req.request_id}' was cancelled before completion",
                    retryable=False,
                    details={
                        "status": "cancelled",
                        "cancelled_from": "running",
                        "layer_id": req.layer_id,
                        "edit_revision": req.edit_revision,
                    },
                    request_id=req.request_id,
                )

            t_encode_start = time.perf_counter()
            # Pre-encode so encode_ms reflects real PNG+Base64 serialization time
            encoded_b64 = output_image.to_base64()
            encode_ms = (time.perf_counter() - t_encode_start) * 1000.0
            total_ms = (time.perf_counter() - t_request_start) * 1000.0

            mode_cap = self.capabilities["modes"][req.mode]
            applied_settings = {
                "mode": req.mode,
                "steps": req.settings.steps,
                "strength": req.settings.strength,
                "guidance_scale": req.settings.guidance_scale,
                "seed": req.settings.seed,
                "interior_alpha_mode": effective_interior_mode,
                "interior_alpha_applied": bool(
                    effective_interior_mode != "preserve" and req.materials
                ),
                "negative_prompt_applied": bool(
                    req.negative_prompt and mode_cap.get("supports_negative_prompt", True)
                ),
                **ref_resolution.to_applied_settings_summary(),
                "region_mask_applied": req.region_mask_weights is not None,
                "material_ids_applied": [m.id for m in req.materials],
                "model_id": "mock-stylizer-v1",
            }
            timings = StageTimings(
                queue_ms=queue_ms,
                preprocess_ms=preprocess_ms,
                gpu_ms=gpu_ms,
                encode_ms=encode_ms,
                total_ms=total_ms,
            )
            combined_warnings = tuple(list(req.warnings) + list(ref_resolution.warnings))
            response = GenerateResponse(
                request_id=req.request_id,
                layer_id=req.layer_id,
                edit_revision=req.edit_revision,
                mode=req.mode,
                status="completed",
                image=output_image,
                applied_settings=applied_settings,
                timings=timings,
                warnings=combined_warnings,
            )
            final_state = "completed"
            return response, encoded_b64, False
        finally:
            with self._cond:
                self._active_jobs -= 1
                if job.state != "cancelled":
                    job.state = final_state
                job.finished_at = time.perf_counter()
                self._cond.notify_all()


def make_handler(runtime: MockServerRuntime, *, quiet: bool = False) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to a MockServerRuntime instance."""

    class AssetInkMockHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            if not quiet:
                super().log_message(format, *args)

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

        def _drop_socket(self) -> None:
            self.close_connection = True
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.connection.close()
            except OSError:
                pass

        def _drain_optional_body(self, *, max_drain_bytes: int = 65_536) -> None:
            """Drain optional request body bytes so HTTP/1.1 keep-alive connections never desync."""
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
                raise ApiError(
                    400,
                    "INVALID_JSON",
                    f"Malformed JSON request body: {exc}",
                ) from exc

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
            if path == "/_mock/state":
                self._send_json(200, runtime.mock_state_snapshot())
                return
            err = ApiError(404, "NOT_FOUND", f"Unknown endpoint 'GET {path}'")
            self._send_json(err.http_status, err.to_dict())

        def do_POST(self) -> None:
            path = urlparse(self.path).path.rstrip("/") or "/"
            try:
                if path == "/generate":
                    t_req_start = time.perf_counter()
                    payload = self._read_json_body()
                    req = parse_generate_request(
                        payload,
                        runtime.capabilities,
                        headers=dict(self.headers.items()),
                    )
                    preprocess_ms = (time.perf_counter() - t_req_start) * 1000.0
                    response, encoded_b64, should_drop = runtime.execute_generate(
                        req,
                        preprocess_ms=preprocess_ms,
                        t_request_start=t_req_start,
                    )
                    if should_drop:
                        self._drop_socket()
                        return
                    assert response is not None
                    self._send_json(200, response.to_dict(image_png_base64=encoded_b64))
                    return

                if path.startswith("/jobs/") and path.endswith("/cancel"):
                    parts = path.split("/")
                    # Expected: ['', 'jobs', '<request_id>', 'cancel']
                    if len(parts) == 4 and parts[2]:
                        self._drain_optional_body()
                        req_id = unquote(parts[2])
                        result = runtime.cancel_job(req_id)
                        self._send_json(200, result)
                        return

                if path == "/_mock/config":
                    cfg = self._read_json_body()
                    state = runtime.configure_mock(cfg)
                    self._send_json(200, state)
                    return

                if path == "/_mock/reset":
                    self._drain_optional_body()
                    state = runtime.reset_mock()
                    self._send_json(200, state)
                    return

                self._drain_optional_body()
                err = ApiError(404, "NOT_FOUND", f"Unknown endpoint 'POST {path}'")
                self._send_json(err.http_status, err.to_dict())
            except ApiError as err:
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
                self._send_json(err.http_status, err.to_dict())

    return AssetInkMockHandler


class AssetInkMockServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 64

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: MockServerRuntime,
        *,
        quiet: bool = False,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, make_handler(runtime, quiet=quiet))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the GPU-free AssetInk mock generation server."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=18000, help="Bind port (default: 18000)")
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=4,
        help="Maximum concurrent generation jobs (default: 4)",
    )
    parser.add_argument(
        "--initial-status",
        choices=sorted(VALID_HEALTH_STATES),
        default="ready",
        help="Initial /health state (default: ready)",
    )
    parser.add_argument(
        "--default-delay-ms",
        type=int,
        default=0,
        help="Default simulated GPU delay in ms for /generate (default: 0)",
    )
    parser.add_argument(
        "--default-queue-delay-ms",
        type=int,
        default=0,
        help="Default simulated queue delay in ms for /generate (default: 0)",
    )
    parser.add_argument(
        "--default-fault",
        choices=sorted(VALID_MOCK_FAULTS),
        default=None,
        help="Optional default fault mode for /generate",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="Additional allowed CORS origin (may be passed multiple times)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request access logs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    runtime = MockServerRuntime(
        max_concurrent_jobs=args.max_concurrent,
        initial_status=args.initial_status,
        default_delay_ms=args.default_delay_ms,
        default_queue_delay_ms=args.default_queue_delay_ms,
        default_fault=args.default_fault,
        cors_policy=CorsPolicy(allowed_origins=args.allow_origin, allow_loopback=True),
    )
    server = AssetInkMockServer((args.host, args.port), runtime, quiet=args.quiet)
    actual_host, actual_port = server.server_address[:2]
    print(
        f"AssetInk mock server listening on http://{actual_host}:{actual_port} "
        f"(api_version={API_VERSION}, max_concurrent={args.max_concurrent})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
