"""Thread-safe Dual-GPU (2x H100) parallel preview & finish scheduler (Issue #159).

Manages two resident `InferenceEngine` workers so AssetInk users can keep drawing
smoothly while high-detail previews or manual `finish` passes execute concurrently:

- `gpu0` (live preview worker): continuous live preview (`mode="preview"` /
  `mode="stream_preview"`, `phase="stroke_stream"` / `"poll_5s"` / `"settings_update"`).
- `gpu1` (detail & finish worker): post-pen-up high-detail preview
  (`phase="pen_up_final"` or `stream_mode="high_detail_preview"`, strictly marked
  `auto_commit=False`) AND user-requested manual `finish` (`mode="finish"`, also
  `auto_commit=False`).
- Optional `per_object_sharding` dispatch mode: when multiple independent objects
  change simultaneously and both GPUs are healthy, partitions disjoint material
  masks deterministically across `gpu0` and `gpu1`, executes both shards in parallel,
  and composites strictly inside each shard's exact mask (0 px cross-object bleed,
  0 px outside-lasso drift).

Issue #159 reliability invariants enforced by `DualGpuInferenceScheduler`:
1. **Request cancellation (`cancel(job_id)`)**: immediately cancels queued jobs and
   signals `cancel_event` on running jobs (and both sub-jobs of a sharded job).
2. **Stale preview superseding & out-of-order rejection**: newer strokes supersede
   older queued previews and out-of-order completions with older `edit_revision` or
   `submit_seq` are strictly rejected (`accepted=False`), guaranteeing older responses
   NEVER overwrite newer strokes.
3. **Project-switch isolation (`switch_project`)**: monotonic `project_generation`
   fencing + `(project_id, session_id)` validation cancels in-flight/queued work from
   the previous project, resets engine caches, and fences any late response so zero
   results leak across projects.
4. **Single-GPU failover**: if `gpu0` or `gpu1` crashes, OOMs, or is marked unhealthy,
   the scheduler marks that GPU unhealthy and cleanly reroutes BOTH live preview and
   high-detail preview / finish to the surviving GPU without crashing or leaking.
5. **Per-GPU concurrent execution trace**: records `gpu_id`, `started_at_ms`,
   `finished_at_ms`, `overlap_detected`, `peak_vram_allocated_mb`, `peak_vram_reserved_mb`,
   and `request_id` correlation across both GPUs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from server.inference.base import (
    _EQ255_TO_FF,
    _NONZERO_TO_FF,
    _SEMI_LUT,
    _ZERO_TO_FF,
    EngineLoadError,
    EngineRuntimeError,
    GpuOutOfMemoryError,
    GpuPolicyError,
    InferenceEngine,
    InferenceOutput,
    JobCancelledError,
    ModelMetadata,
)
from server.png_codec import RgbaImage, mask_weights_to_rgba_image
from server.protocol import GenerateRequest, MaterialSpec


class DualGpuUnavailableError(RuntimeError):
    """Raised when no healthy GPU worker remains to serve a request."""


@dataclass(frozen=True)
class DualGpuSchedulerConfig:
    """Configuration for `DualGpuInferenceScheduler`."""

    enable_per_object_sharding: bool = False
    supersede_queued_previews: bool = True
    supersede_inflight_previews: bool = False
    auto_failover: bool = True
    max_trace_records: int = 2000
    default_project_id: str = "default-project"
    default_session_id: str = "default-session"


@dataclass(frozen=True)
class GpuExecutionTraceRecord:
    """Per-GPU execution record for concurrency proof and `request_id` correlation."""

    request_id: str
    parent_request_id: str | None
    gpu_id: str
    device: str
    role: str  # "live_preview" | "high_detail_preview" | "finish" | "object_shard"
    project_id: str
    session_id: str
    project_generation: int
    layer_id: str
    edit_revision: int
    started_at_ms: float
    finished_at_ms: float
    duration_ms: float
    queue_wait_ms: float
    gpu_ms: float
    overlap_detected: bool
    overlapping_request_ids: tuple[str, ...]
    peak_vram_allocated_mb: float | None
    peak_vram_reserved_mb: float | None
    status: str
    auto_commit: bool = False
    failover_rerouted: bool = False
    original_gpu_id: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "parent_request_id": self.parent_request_id,
            "gpu_id": self.gpu_id,
            "device": self.device,
            "role": self.role,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "project_generation": self.project_generation,
            "layer_id": self.layer_id,
            "edit_revision": self.edit_revision,
            "started_at_ms": round(self.started_at_ms, 3),
            "finished_at_ms": round(self.finished_at_ms, 3),
            "duration_ms": round(self.duration_ms, 3),
            "queue_wait_ms": round(self.queue_wait_ms, 3),
            "gpu_ms": round(self.gpu_ms, 3),
            "overlap_detected": self.overlap_detected,
            "overlapping_request_ids": list(self.overlapping_request_ids),
            "peak_vram_allocated_mb": self.peak_vram_allocated_mb,
            "peak_vram_reserved_mb": self.peak_vram_reserved_mb,
            "status": self.status,
            "auto_commit": self.auto_commit,
            "failover_rerouted": self.failover_rerouted,
            "original_gpu_id": self.original_gpu_id,
            "error": self.error,
        }


@dataclass(frozen=True)
class ScheduledJobResult:
    """Final outcome of a scheduled Dual-GPU inference request."""

    request_id: str
    layer_id: str
    edit_revision: int
    project_id: str
    session_id: str
    project_generation: int
    role: str
    status: str  # "completed" | "cancelled" | "superseded" | "project_fenced" | "failed"
    accepted: bool
    auto_commit: bool  # Always False (Issue #159: previews & finish never auto-commit)
    gpu_id: str | None
    output: InferenceOutput | None
    queue_wait_ms: float
    wall_ms: float
    stale_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    failover_rerouted: bool = False
    original_gpu_id: str | None = None
    sharded: bool = False
    shard_gpu_ids: tuple[str, ...] = ()
    shard_material_map: dict[str, list[str]] = field(default_factory=dict)
    sharding_fallback_reason: str | None = None
    trace_records: tuple[GpuExecutionTraceRecord, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "layer_id": self.layer_id,
            "edit_revision": self.edit_revision,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "project_generation": self.project_generation,
            "role": self.role,
            "status": self.status,
            "accepted": self.accepted,
            "auto_commit": self.auto_commit,
            "gpu_id": self.gpu_id,
            "queue_wait_ms": round(self.queue_wait_ms, 3),
            "wall_ms": round(self.wall_ms, 3),
            "gpu_ms": round(self.output.gpu_ms, 3) if self.output is not None else None,
            "stale_reason": self.stale_reason,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "failover_rerouted": self.failover_rerouted,
            "original_gpu_id": self.original_gpu_id,
            "sharded": self.sharded,
            "shard_gpu_ids": list(self.shard_gpu_ids),
            "shard_material_map": dict(self.shard_material_map),
            "sharding_fallback_reason": self.sharding_fallback_reason,
        }


@dataclass
class _LayerRevisionFence:
    latest_submitted_revision: int = -1
    latest_submitted_seq: int = -1
    latest_accepted_revision: int = -1
    latest_accepted_seq: int = -1
    latest_accepted_request_id: str | None = None
    latest_accepted_image: RgbaImage | None = None


@dataclass
class _GpuSlotState:
    gpu_id: str
    engine: InferenceEngine
    preferred_roles: tuple[str, ...]
    healthy: bool = True
    metadata: ModelMetadata | None = None
    failure_count: int = 0
    completed_count: int = 0
    last_error: str | None = None
    failed_at_ms: float | None = None
    peak_vram_allocated_mb: float | None = None
    peak_vram_reserved_mb: float | None = None
    queue: deque[_InternalJob] = field(default_factory=deque)
    active_job: _InternalJob | None = None
    worker_thread: threading.Thread | None = None


@dataclass
class _InternalJob:
    request_id: str
    req: GenerateRequest
    role: str
    project_id: str
    session_id: str
    project_generation: int
    submit_seq: int
    submitted_at_s: float
    preferred_gpu_id: str
    assigned_gpu_id: str
    parent_request_id: str | None = None
    is_shard_child: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    done_event: threading.Event = field(default_factory=threading.Event)
    explicitly_cancelled: bool = False
    state: str = "queued"
    started_at_s: float | None = None
    finished_at_s: float | None = None
    failover_rerouted: bool = False
    original_gpu_id: str | None = None
    result: ScheduledJobResult | None = None


class ScheduledJobHandle:
    """Async handle returned by `DualGpuInferenceScheduler.submit(...)`."""

    def __init__(
        self,
        request_id: str,
        scheduler: DualGpuInferenceScheduler,
        done_event: threading.Event,
        get_result: Callable[[], ScheduledJobResult],
    ) -> None:
        self._request_id = request_id
        self._scheduler = scheduler
        self._done_event = done_event
        self._get_result = get_result

    @property
    def request_id(self) -> str:
        return self._request_id

    def done(self) -> bool:
        return self._done_event.is_set()

    def cancel(self) -> dict[str, Any]:
        return self._scheduler.cancel(self._request_id)

    def wait(self, timeout: float | None = 30.0) -> ScheduledJobResult:
        if not self._done_event.wait(timeout=timeout):
            raise TimeoutError(
                f"Timed out waiting for Dual-GPU job '{self._request_id}' after {timeout}s"
            )
        return self._get_result()


# ---------------------------------------------------------------------------
# Deterministic per-object sharding helpers (0 px cross-object bleed!)
# ---------------------------------------------------------------------------


def _intersect_mask_bytes(mask_a: bytes, mask_b: bytes | None) -> bytes:
    if mask_b is None:
        return mask_a
    ma = bytes(mask_a) if not isinstance(mask_a, bytes) else mask_a
    mb = bytes(mask_b) if not isinstance(mask_b, bytes) else mask_b
    n = len(ma)
    if mb.count(255) == n:
        return ma
    if ma.count(255) == n:
        return mb
    if ma.count(0) == n or mb.count(0) == n:
        return b"\x00" * n

    keep_a_i = int.from_bytes(mb.translate(_EQ255_TO_FF), "little")
    keep_b_i = int.from_bytes(ma.translate(_EQ255_TO_FF), "little")
    out = bytearray(
        ((int.from_bytes(ma, "little") & keep_a_i) | (int.from_bytes(mb, "little") & keep_b_i)).to_bytes(
            n, "little"
        )
    )
    both_semi = (
        int.from_bytes(ma.translate(_SEMI_LUT), "little")
        & int.from_bytes(mb.translate(_SEMI_LUT), "little")
    ).to_bytes(n, "little")
    semi_count = both_semi.count(1)
    if semi_count > 0:
        if semi_count <= n // 4:
            pos = both_semi.find(1, 0)
            while pos != -1:
                out[pos] = (ma[pos] * mb[pos] + 127) // 255
                pos = both_semi.find(1, pos + 1)
        else:
            for pos in range(n):
                if both_semi[pos]:
                    out[pos] = (ma[pos] * mb[pos] + 127) // 255
    return bytes(out)


def _union_mask_bytes(masks: Sequence[bytes], length: int) -> bytes:
    out = bytearray(length)
    for m in masks:
        mb = bytes(m) if not isinstance(m, bytes) else m
        if mb.count(0) == length:
            continue
        nz = mb.translate(_NONZERO_TO_FF)
        pos = nz.find(255, 0)
        while pos != -1:
            if mb[pos] > out[pos]:
                out[pos] = mb[pos]
            pos = nz.find(255, pos + 1)
    return bytes(out)


def _masks_overlap(mask_a: bytes, mask_b: bytes) -> bool:
    ma = bytes(mask_a) if not isinstance(mask_a, bytes) else mask_a
    mb = bytes(mask_b) if not isinstance(mask_b, bytes) else mask_b
    return (
        int.from_bytes(ma.translate(_NONZERO_TO_FF), "little")
        & int.from_bytes(mb.translate(_NONZERO_TO_FF), "little")
    ) != 0


def partition_independent_objects(
    req: GenerateRequest,
    *,
    dirty_object_ids: Sequence[str] | None = None,
) -> tuple[tuple[MaterialSpec, ...], tuple[MaterialSpec, ...], str | None]:
    """Deterministically split independent objects into 2 disjoint shards for `(gpu0, gpu1)`.

    Returns `(shard0_materials, shard1_materials, fallback_reason)`.
    If `< 2` independent non-overlapping active objects exist, returns `((), (), reason)`.
    """
    n_px = req.image.width * req.image.height
    dirty_set = set(dirty_object_ids) if dirty_object_ids is not None else None

    active_items: list[tuple[MaterialSpec, bytes, int]] = []
    for mat in req.materials:
        if dirty_set is not None and mat.id not in dirty_set:
            continue
        eff_mask = _intersect_mask_bytes(mat.mask_weights, req.region_mask_weights)
        px_count = len(eff_mask) - eff_mask.count(0)
        if px_count > 0:
            active_items.append((mat, eff_mask, px_count))

    if len(active_items) < 2:
        return (), (), "fewer_than_two_active_objects"

    # Build connected components of overlapping masks so overlapping objects NEVER split across GPUs
    num = len(active_items)
    parent = list(range(num))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(num):
        for j in range(i + 1, num):
            if _masks_overlap(active_items[i][1], active_items[j][1]):
                _union(i, j)

    groups_by_root: dict[int, list[tuple[MaterialSpec, int]]] = {}
    for idx, (mat, _mask, area) in enumerate(active_items):
        groups_by_root.setdefault(_find(idx), []).append((mat, area))

    groups = list(groups_by_root.values())
    if len(groups) < 2:
        return (), (), "objects_overlap_single_connected_component"

    # Deterministic greedy load-balancing by total pixel area, tie-broken by first sorted mat id
    groups.sort(
        key=lambda g: (
            -sum(area for _, area in g),
            min(m.id for m, _ in g),
        )
    )
    shard0: list[MaterialSpec] = []
    shard1: list[MaterialSpec] = []
    area0 = 0
    area1 = 0
    for grp in groups:
        grp_area = sum(area for _, area in grp)
        grp_mats = [m for m, _ in grp]
        if area0 <= area1:
            shard0.extend(grp_mats)
            area0 += grp_area
        else:
            shard1.extend(grp_mats)
            area1 += grp_area

    return tuple(shard0), tuple(shard1), None


def composite_sharded_rgba_outputs(
    original: RgbaImage,
    shard_outputs: Sequence[tuple[RgbaImage, bytes]],
    *,
    region_mask_weights: bytes | None = None,
) -> RgbaImage:
    """Deterministically composite disjoint object-shard RGBA outputs onto `original`.

    Guarantees:
    - `0 px` bleed between shards (each shard writes strictly inside its own mask).
    - `0 px` modification outside `region_mask_weights` and outside shard masks.
    - Canonical `(0, 0, 0, 0)` for fully transparent pixels (`A == 0`).
    """
    n_px = original.width * original.height
    orig_px = original.pixels
    out_r = bytearray(orig_px[0::4])
    out_g = bytearray(orig_px[1::4])
    out_b = bytearray(orig_px[2::4])
    out_a = bytearray(orig_px[3::4])

    for shard_img, raw_mask in shard_outputs:
        if shard_img.width != original.width or shard_img.height != original.height:
            raise ValueError("Shard output dimensions must match original canvas")
        eff_mask = _intersect_mask_bytes(raw_mask, region_mask_weights)
        if eff_mask.count(0) == n_px:
            continue
        sp = shard_img.pixels
        sr, sg, sb, sa = sp[0::4], sp[1::4], sp[2::4], sp[3::4]

        eq255_i = int.from_bytes(eff_mask.translate(_EQ255_TO_FF), "little")
        all_ones_i = (1 << (n_px * 8)) - 1
        keep_not255_i = all_ones_i ^ eq255_i
        take_full_i = eq255_i & int.from_bytes(sa.translate(_NONZERO_TO_FF), "little")
        out_r = bytearray(
            ((int.from_bytes(out_r, "little") & keep_not255_i) | (int.from_bytes(sr, "little") & take_full_i)).to_bytes(
                n_px, "little"
            )
        )
        out_g = bytearray(
            ((int.from_bytes(out_g, "little") & keep_not255_i) | (int.from_bytes(sg, "little") & take_full_i)).to_bytes(
                n_px, "little"
            )
        )
        out_b = bytearray(
            ((int.from_bytes(out_b, "little") & keep_not255_i) | (int.from_bytes(sb, "little") & take_full_i)).to_bytes(
                n_px, "little"
            )
        )
        out_a = bytearray(
            ((int.from_bytes(out_a, "little") & keep_not255_i) | (int.from_bytes(sa, "little") & take_full_i)).to_bytes(
                n_px, "little"
            )
        )

        semi = eff_mask.translate(_SEMI_LUT)
        semi_count = semi.count(1)
        if semi_count > 0:
            if semi_count <= n_px // 4:
                pos = semi.find(1, 0)
                while pos != -1:
                    w_val = eff_mask[pos]
                    inv = 255 - w_val
                    na = (out_a[pos] * inv + sa[pos] * w_val + 127) // 255
                    if na == 0:
                        out_r[pos] = 0
                        out_g[pos] = 0
                        out_b[pos] = 0
                        out_a[pos] = 0
                    else:
                        out_r[pos] = (out_r[pos] * inv + sr[pos] * w_val + 127) // 255
                        out_g[pos] = (out_g[pos] * inv + sg[pos] * w_val + 127) // 255
                        out_b[pos] = (out_b[pos] * inv + sb[pos] * w_val + 127) // 255
                        out_a[pos] = na
                    pos = semi.find(1, pos + 1)
            else:
                for pos in range(n_px):
                    if semi[pos]:
                        w_val = eff_mask[pos]
                        inv = 255 - w_val
                        na = (out_a[pos] * inv + sa[pos] * w_val + 127) // 255
                        if na == 0:
                            out_r[pos] = 0
                            out_g[pos] = 0
                            out_b[pos] = 0
                            out_a[pos] = 0
                        else:
                            out_r[pos] = (out_r[pos] * inv + sr[pos] * w_val + 127) // 255
                            out_g[pos] = (out_g[pos] * inv + sg[pos] * w_val + 127) // 255
                            out_b[pos] = (out_b[pos] * inv + sb[pos] * w_val + 127) // 255
                            out_a[pos] = na

    out = bytearray(n_px * 4)
    out[0::4] = out_r
    out[1::4] = out_g
    out[2::4] = out_b
    out[3::4] = out_a
    return RgbaImage(width=original.width, height=original.height, pixels=bytes(out))


# ---------------------------------------------------------------------------
# DualGpuInferenceScheduler
# ---------------------------------------------------------------------------


def classify_request_role(req: GenerateRequest) -> str:
    """Map an AssetInk `GenerateRequest` to its Dual-GPU scheduling role."""
    if req.mode == "finish":
        return "finish"
    if req.phase == "pen_up_final" or req.stream_mode == "high_detail_preview":
        return "high_detail_preview"
    return "live_preview"


class DualGpuInferenceScheduler:
    """Thread-safe 2-GPU parallel scheduler for AssetInk FLUX 3 / SDXL engines (Issue #159)."""

    def __init__(
        self,
        gpu0_engine: InferenceEngine,
        gpu1_engine: InferenceEngine | None = None,
        *,
        config: DualGpuSchedulerConfig | None = None,
    ) -> None:
        self._config = config or DualGpuSchedulerConfig()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._epoch_t0 = time.perf_counter()

        self._slots: dict[str, _GpuSlotState] = {
            "gpu0": _GpuSlotState(
                gpu_id="gpu0",
                engine=gpu0_engine,
                preferred_roles=("live_preview",),
            )
        }
        if gpu1_engine is not None:
            self._slots["gpu1"] = _GpuSlotState(
                gpu_id="gpu1",
                engine=gpu1_engine,
                preferred_roles=("high_detail_preview", "finish"),
            )

        self._started = False
        self._shutdown = False
        self._submit_counter = 0

        self._active_project_id = self._config.default_project_id
        self._active_session_id = self._config.default_session_id
        self._project_generation = 1

        self._layer_fences: dict[tuple[str, str, str], _LayerRevisionFence] = {}
        self._jobs: dict[str, _InternalJob] = {}
        self._shard_parents: dict[str, list[_InternalJob]] = {}
        self._trace_records: list[GpuExecutionTraceRecord] = []
        self._failover_events: list[dict[str, Any]] = []
        self._published_health_snapshot: dict[str, Any] = {}
        self._publish_health_snapshot_locked()

    def __enter__(self) -> DualGpuInferenceScheduler:
        self.start(load_sync=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    def _now_ms(self) -> float:
        return (time.perf_counter() - self._epoch_t0) * 1000.0

    @property
    def active_project_id(self) -> str:
        return self._active_project_id

    @property
    def active_session_id(self) -> str:
        return self._active_session_id

    @property
    def project_generation(self) -> int:
        return self._project_generation

    def _publish_health_snapshot_locked(self) -> None:
        gpus: dict[str, dict[str, Any]] = {}
        healthy_count = 0
        for gid, slot in self._slots.items():
            if slot.healthy:
                healthy_count += 1
            gpus[gid] = {
                "healthy": slot.healthy,
                "preferred_roles": list(slot.preferred_roles),
                "queue_depth": len(slot.queue),
                "active_request_id": slot.active_job.request_id if slot.active_job else None,
                "completed_count": slot.completed_count,
                "failure_count": slot.failure_count,
                "last_error": slot.last_error,
                "peak_vram_allocated_mb": slot.peak_vram_allocated_mb,
                "peak_vram_reserved_mb": slot.peak_vram_reserved_mb,
                "device_name": slot.metadata.gpu_device_name if slot.metadata else None,
                "real_gpu_verified": slot.metadata.real_gpu_verified if slot.metadata else False,
            }
        total_gpus = len(self._slots)
        self._published_health_snapshot = {
            "started": self._started,
            "active_project_id": self._active_project_id,
            "active_session_id": self._active_session_id,
            "project_generation": self._project_generation,
            "healthy_gpu_count": healthy_count,
            "total_gpu_count": total_gpus,
            "degraded_single_gpu_mode": total_gpus > 1 and healthy_count == 1,
            "gpus": gpus,
            "failover_events": list(self._failover_events),
        }

    def start(self, *, load_sync: bool = True) -> dict[str, dict[str, Any]]:
        """Load resident models on all configured GPUs and start per-GPU worker threads."""
        load_report: dict[str, dict[str, Any]] = {}
        with self._lock:
            if self._started:
                return self.health_snapshot()["gpus"]
            self._shutdown = False

        # Load models (concurrently if 2 GPUs and load_sync=True, or inline)
        for gpu_id, slot in list(self._slots.items()):
            try:
                meta = slot.engine.load()
                with self._lock:
                    slot.metadata = meta
                    slot.healthy = True
                    slot.last_error = None
                    self._publish_health_snapshot_locked()
                load_report[gpu_id] = {
                    "healthy": True,
                    "model_id": meta.model_id,
                    "model_revision": meta.model_revision,
                    "device": meta.gpu_device_name,
                    "load_wall_ms": meta.load_wall_ms,
                    "real_gpu_verified": meta.real_gpu_verified,
                }
            except Exception as exc:
                with self._lock:
                    slot.healthy = False
                    slot.failure_count += 1
                    slot.last_error = str(exc)
                    slot.failed_at_ms = self._now_ms()
                    self._failover_events.append(
                        {
                            "timestamp_ms": round(slot.failed_at_ms, 3),
                            "gpu_id": gpu_id,
                            "phase": "load",
                            "reason": str(exc),
                        }
                    )
                    self._publish_health_snapshot_locked()
                load_report[gpu_id] = {
                    "healthy": False,
                    "error": str(exc),
                }

        with self._lock:
            if not any(s.healthy for s in self._slots.values()):
                errors = {gid: s.last_error for gid, s in self._slots.items()}
                raise DualGpuUnavailableError(
                    f"All configured GPU engines failed to load: {errors}"
                )
            for gpu_id, slot in self._slots.items():
                worker = threading.Thread(
                    target=self._worker_loop,
                    args=(gpu_id,),
                    name=f"assetink-{gpu_id}-worker",
                    daemon=True,
                )
                slot.worker_thread = worker
                worker.start()
            self._started = True
            self._publish_health_snapshot_locked()

        _ = load_sync
        return load_report

    def shutdown(self) -> None:
        """Stop all GPU worker threads cleanly and cancel pending/running jobs."""
        workers: list[threading.Thread] = []
        with self._cond:
            self._shutdown = True
            for slot in self._slots.values():
                while slot.queue:
                    job = slot.queue.popleft()
                    job.cancel_event.set()
                    self._finalize_non_executed_job_locked(
                        job,
                        status="cancelled",
                        stale_reason="scheduler_shutdown",
                    )
                if slot.active_job is not None:
                    slot.active_job.cancel_event.set()
                if slot.worker_thread is not None:
                    workers.append(slot.worker_thread)
            self._publish_health_snapshot_locked()
            self._cond.notify_all()

        for worker in workers:
            if worker.is_alive():
                worker.join(timeout=5.0)

        with self._lock:
            self._started = False
            for slot in self._slots.values():
                slot.worker_thread = None
            self._publish_health_snapshot_locked()

    def mark_gpu_unhealthy(self, gpu_id: str, *, reason: str = "gpu_stopped") -> dict[str, Any]:
        """Mark a GPU unhealthy and reroute its queued work to the surviving GPU."""
        with self._cond:
            slot = self._slots.get(gpu_id)
            if slot is None:
                raise KeyError(f"Unknown GPU slot '{gpu_id}'")
            was_healthy = slot.healthy
            slot.healthy = False
            slot.failure_count += 1
            slot.last_error = reason
            slot.failed_at_ms = self._now_ms()
            self._failover_events.append(
                {
                    "timestamp_ms": round(slot.failed_at_ms, 3),
                    "gpu_id": gpu_id,
                    "phase": "runtime_mark_unhealthy",
                    "reason": reason,
                }
            )
            rerouted_ids: list[str] = []
            survivor = self._find_surviving_gpu_locked(exclude=gpu_id)
            while slot.queue:
                job = slot.queue.popleft()
                if survivor is not None and self._config.auto_failover:
                    job.original_gpu_id = job.original_gpu_id or gpu_id
                    job.assigned_gpu_id = survivor.gpu_id
                    job.failover_rerouted = True
                    survivor.queue.append(job)
                    rerouted_ids.append(job.request_id)
                else:
                    self._finalize_non_executed_job_locked(
                        job,
                        status="failed",
                        error_code="ALL_GPUS_UNHEALTHY",
                        error_message=f"GPU '{gpu_id}' unhealthy ({reason}) and no survivor available",
                    )
            if slot.active_job is not None:
                slot.active_job.cancel_event.set()
            self._publish_health_snapshot_locked()
            self._cond.notify_all()
            return {
                "gpu_id": gpu_id,
                "was_healthy": was_healthy,
                "healthy": False,
                "reason": reason,
                "surviving_gpu_id": survivor.gpu_id if survivor is not None else None,
                "rerouted_request_ids": rerouted_ids,
            }

    def recover_gpu(self, gpu_id: str) -> dict[str, Any]:
        """Mark a previously failed GPU healthy again after recovery."""
        with self._cond:
            slot = self._slots.get(gpu_id)
            if slot is None:
                raise KeyError(f"Unknown GPU slot '{gpu_id}'")
            slot.healthy = True
            slot.last_error = None
            slot.failed_at_ms = None
            self._publish_health_snapshot_locked()
            self._cond.notify_all()
            return {"gpu_id": gpu_id, "healthy": True}

    def switch_project(
        self,
        project_id: str,
        *,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically switch active project/session, fencing and cancelling all prior work."""
        cancelled_ids: list[str] = []
        with self._cond:
            prev_project = self._active_project_id
            prev_session = self._active_session_id
            self._active_project_id = project_id
            if session_id is not None:
                self._active_session_id = session_id
            self._project_generation += 1
            new_gen = self._project_generation

            for slot in self._slots.values():
                remaining: deque[_InternalJob] = deque()
                while slot.queue:
                    job = slot.queue.popleft()
                    if job.project_generation != new_gen:
                        job.cancel_event.set()
                        self._finalize_non_executed_job_locked(
                            job,
                            status="project_fenced",
                            stale_reason="project_switched",
                        )
                        cancelled_ids.append(job.request_id)
                    else:
                        remaining.append(job)
                slot.queue = remaining
                if slot.active_job is not None and slot.active_job.project_generation != new_gen:
                    slot.active_job.cancel_event.set()
                    cancelled_ids.append(slot.active_job.request_id)

            self._publish_health_snapshot_locked()
            self._cond.notify_all()

        # Reset engine conditioning caches outside worker condition wait
        cache_resets: dict[str, Any] = {}
        for gpu_id, slot in self._slots.items():
            try:
                cache_resets[gpu_id] = slot.engine.reset_stream_state(
                    reason=f"project_switch:{prev_project}->{project_id}",
                    clear_prompt_cache=True,
                )
            except Exception as exc:
                cache_resets[gpu_id] = {"error": str(exc)}

        return {
            "previous_project_id": prev_project,
            "previous_session_id": prev_session,
            "project_id": project_id,
            "session_id": self._active_session_id,
            "project_generation": new_gen,
            "cancelled_request_ids": cancelled_ids,
            "engine_resets": cache_resets,
        }

    def cancel(self, request_id: str) -> dict[str, Any]:
        """Cancel a queued or running job (or all sub-jobs of a sharded job) by `request_id`."""
        with self._cond:
            shard_children = self._shard_parents.get(request_id)
            if shard_children is not None:
                prev_states = [c.state for c in shard_children]
                for child in shard_children:
                    self._cancel_internal_job_locked(child)
                self._cond.notify_all()
                return {
                    "found": True,
                    "request_id": request_id,
                    "sharded": True,
                    "previous_states": prev_states,
                    "cancelled": True,
                }

            job = self._jobs.get(request_id)
            if job is None:
                return {
                    "found": False,
                    "request_id": request_id,
                    "previous_state": None,
                    "cancelled": False,
                }
            prev_state = job.state
            cancelled = self._cancel_internal_job_locked(job)
            self._cond.notify_all()
            return {
                "found": True,
                "request_id": request_id,
                "previous_state": prev_state,
                "cancelled": cancelled,
            }

    def _cancel_internal_job_locked(self, job: _InternalJob) -> bool:
        if job.state in ("completed", "cancelled", "superseded", "project_fenced", "failed"):
            return False
        job.explicitly_cancelled = True
        job.cancel_event.set()
        if job.state == "queued":
            slot = self._slots.get(job.assigned_gpu_id)
            if slot is not None:
                try:
                    slot.queue.remove(job)
                except ValueError:
                    pass
            self._finalize_non_executed_job_locked(
                job,
                status="cancelled",
                stale_reason="cancelled_by_request",
            )
            self._publish_health_snapshot_locked()
            return True
        # Running job: cancel_event is set; worker will catch JobCancelledError
        return True

    def submit(
        self,
        req: GenerateRequest,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
        dispatch_mode: str = "role_split",  # "role_split" | "per_object_sharding"
        dirty_object_ids: Sequence[str] | None = None,
        expected_project_generation: int | None = None,
    ) -> ScheduledJobHandle:
        """Submit a request asynchronously and return a `ScheduledJobHandle`."""
        want_sharding = (
            dispatch_mode == "per_object_sharding"
            or self._config.enable_per_object_sharding
        )
        pre_s0_mats: tuple[MaterialSpec, ...] = ()
        pre_s1_mats: tuple[MaterialSpec, ...] = ()
        pre_sharding_fb: str | None = None
        if want_sharding:
            pre_s0_mats, pre_s1_mats, pre_sharding_fb = partition_independent_objects(
                req, dirty_object_ids=dirty_object_ids
            )

        with self._cond:
            if not self._started:
                raise RuntimeError("DualGpuInferenceScheduler must be started before submit()")

            eff_project = project_id if project_id is not None else self._active_project_id
            eff_session = session_id if session_id is not None else self._active_session_id
            role = classify_request_role(req)
            t_submit = time.perf_counter()

            # Fence immediately if project_id/session_id/generation doesn't match active project
            if (
                eff_project != self._active_project_id
                or eff_session != self._active_session_id
                or (
                    expected_project_generation is not None
                    and expected_project_generation != self._project_generation
                )
            ):
                done = threading.Event()
                res = ScheduledJobResult(
                    request_id=req.request_id,
                    layer_id=req.layer_id,
                    edit_revision=req.edit_revision,
                    project_id=eff_project,
                    session_id=eff_session,
                    project_generation=expected_project_generation or self._project_generation,
                    role=role,
                    status="project_fenced",
                    accepted=False,
                    auto_commit=False,
                    gpu_id=None,
                    output=None,
                    queue_wait_ms=0.0,
                    wall_ms=0.0,
                    stale_reason="project_mismatch",
                )
                done.set()
                return ScheduledJobHandle(req.request_id, self, done, lambda: res)

            self._submit_counter += 1
            submit_seq = self._submit_counter
            gen = self._project_generation

            # Check preview revision monotonicity & supersede older previews on same layer
            if role in ("live_preview", "high_detail_preview"):
                fence_key = (eff_project, eff_session, req.layer_id)
                fence = self._layer_fences.setdefault(fence_key, _LayerRevisionFence())
                if req.edit_revision < fence.latest_submitted_revision:
                    done = threading.Event()
                    res = ScheduledJobResult(
                        request_id=req.request_id,
                        layer_id=req.layer_id,
                        edit_revision=req.edit_revision,
                        project_id=eff_project,
                        session_id=eff_session,
                        project_generation=gen,
                        role=role,
                        status="superseded",
                        accepted=False,
                        auto_commit=False,
                        gpu_id=None,
                        output=None,
                        queue_wait_ms=0.0,
                        wall_ms=0.0,
                        stale_reason="older_than_latest_revision",
                    )
                    done.set()
                    return ScheduledJobHandle(req.request_id, self, done, lambda: res)

                if req.edit_revision > fence.latest_submitted_revision:
                    fence.latest_submitted_revision = req.edit_revision
                    fence.latest_submitted_seq = submit_seq
                    self._supersede_older_previews_locked(
                        project_id=eff_project,
                        session_id=eff_session,
                        layer_id=req.layer_id,
                        newer_revision=req.edit_revision,
                    )
                else:
                    fence.latest_submitted_seq = submit_seq

            # Optional per-object sharding across both healthy GPUs
            sharding_fallback_reason: str | None = None
            if want_sharding:
                gpu0 = self._slots.get("gpu0")
                gpu1 = self._slots.get("gpu1")
                if gpu0 is None or gpu1 is None or not (gpu0.healthy and gpu1.healthy):
                    sharding_fallback_reason = "requires_two_healthy_gpus"
                elif pre_sharding_fb is not None:
                    sharding_fallback_reason = pre_sharding_fb
                else:
                    handle = self._submit_sharded_locked(
                        req=req,
                        role=role,
                        project_id=eff_project,
                        session_id=eff_session,
                        project_generation=gen,
                        submit_seq=submit_seq,
                        submitted_at_s=t_submit,
                        shard0_materials=pre_s0_mats,
                        shard1_materials=pre_s1_mats,
                    )
                    self._publish_health_snapshot_locked()
                    return handle

            preferred_gpu = self._preferred_gpu_for_role(role)
            target_gpu, rerouted = self._select_healthy_gpu_locked(preferred_gpu)
            if target_gpu is None:
                done = threading.Event()
                res = ScheduledJobResult(
                    request_id=req.request_id,
                    layer_id=req.layer_id,
                    edit_revision=req.edit_revision,
                    project_id=eff_project,
                    session_id=eff_session,
                    project_generation=gen,
                    role=role,
                    status="failed",
                    accepted=False,
                    auto_commit=False,
                    gpu_id=None,
                    output=None,
                    queue_wait_ms=0.0,
                    wall_ms=0.0,
                    error_code="ALL_GPUS_UNHEALTHY",
                    error_message="No healthy GPU worker available to accept request",
                    sharding_fallback_reason=sharding_fallback_reason,
                )
                done.set()
                return ScheduledJobHandle(req.request_id, self, done, lambda: res)

            job = _InternalJob(
                request_id=req.request_id,
                req=req,
                role=role,
                project_id=eff_project,
                session_id=eff_session,
                project_generation=gen,
                submit_seq=submit_seq,
                submitted_at_s=t_submit,
                preferred_gpu_id=preferred_gpu,
                assigned_gpu_id=target_gpu,
                failover_rerouted=rerouted,
                original_gpu_id=preferred_gpu if rerouted else None,
            )
            self._jobs[req.request_id] = job
            self._slots[target_gpu].queue.append(job)
            self._publish_health_snapshot_locked()
            self._cond.notify_all()

            def _get() -> ScheduledJobResult:
                assert job.result is not None
                if sharding_fallback_reason and job.result.sharding_fallback_reason is None:
                    return replace(job.result, sharding_fallback_reason=sharding_fallback_reason)
                return job.result

            return ScheduledJobHandle(req.request_id, self, job.done_event, _get)

    def execute(
        self,
        req: GenerateRequest,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
        dispatch_mode: str = "role_split",
        dirty_object_ids: Sequence[str] | None = None,
        timeout: float | None = 30.0,
    ) -> ScheduledJobResult:
        """Synchronously submit and await a request."""
        handle = self.submit(
            req,
            project_id=project_id,
            session_id=session_id,
            dispatch_mode=dispatch_mode,
            dirty_object_ids=dirty_object_ids,
        )
        return handle.wait(timeout=timeout)

    def _submit_sharded_locked(
        self,
        *,
        req: GenerateRequest,
        role: str,
        project_id: str,
        session_id: str,
        project_generation: int,
        submit_seq: int,
        submitted_at_s: float,
        shard0_materials: tuple[MaterialSpec, ...],
        shard1_materials: tuple[MaterialSpec, ...],
    ) -> ScheduledJobHandle:
        n_px = req.image.width * req.image.height
        shard_specs = (
            ("gpu0", shard0_materials),
            ("gpu1", shard1_materials),
        )
        children: list[_InternalJob] = []
        shard_masks: dict[str, bytes] = {}
        shard_mat_map: dict[str, list[str]] = {}

        for gpu_id, mats in shard_specs:
            union_mask = _union_mask_bytes([m.mask_weights for m in mats], n_px)
            scoped_mask = _intersect_mask_bytes(union_mask, req.region_mask_weights)
            shard_masks[gpu_id] = scoped_mask
            shard_mat_map[gpu_id] = [m.id for m in mats]

            child_req_id = f"{req.request_id}__shard_{gpu_id}"
            child_req = replace(
                req,
                request_id=child_req_id,
                materials=mats,
                region_mask_weights=scoped_mask,
                region_mask_image=mask_weights_to_rgba_image(
                    req.image.width, req.image.height, scoped_mask
                ),
            )
            child_job = _InternalJob(
                request_id=child_req_id,
                parent_request_id=req.request_id,
                is_shard_child=True,
                req=child_req,
                role="object_shard",
                project_id=project_id,
                session_id=session_id,
                project_generation=project_generation,
                submit_seq=submit_seq,
                submitted_at_s=submitted_at_s,
                preferred_gpu_id=gpu_id,
                assigned_gpu_id=gpu_id,
            )
            children.append(child_job)
            self._jobs[child_req_id] = child_job
            self._slots[gpu_id].queue.append(child_job)

        self._shard_parents[req.request_id] = children
        parent_done = threading.Event()
        parent_result_box: list[ScheduledJobResult] = []

        def _join_shards() -> None:
            for child in children:
                child.done_event.wait()
            wall_ms = round((time.perf_counter() - submitted_at_s) * 1000.0, 3)

            all_traces: list[GpuExecutionTraceRecord] = []
            for child in children:
                if child.result is not None:
                    all_traces.extend(child.result.trace_records)

            # Check cancellation / project fence / failure across shards
            for status_key in ("project_fenced", "cancelled", "superseded", "failed"):
                bad = [c for c in children if c.result is None or c.result.status == status_key]
                if bad:
                    first = bad[0].result
                    res = ScheduledJobResult(
                        request_id=req.request_id,
                        layer_id=req.layer_id,
                        edit_revision=req.edit_revision,
                        project_id=project_id,
                        session_id=session_id,
                        project_generation=project_generation,
                        role=role,
                        status=status_key,
                        accepted=False,
                        auto_commit=False,
                        gpu_id="gpu0+gpu1",
                        output=None,
                        queue_wait_ms=max(
                            (c.result.queue_wait_ms for c in children if c.result), default=0.0
                        ),
                        wall_ms=wall_ms,
                        stale_reason=first.stale_reason if first else None,
                        error_code=first.error_code if first else None,
                        error_message=first.error_message if first else None,
                        sharded=True,
                        shard_gpu_ids=tuple(
                            c.result.gpu_id or c.assigned_gpu_id for c in children if c.result
                        ),
                        shard_material_map=shard_mat_map,
                        trace_records=tuple(all_traces),
                    )
                    parent_result_box.append(res)
                    parent_done.set()
                    return

            # Deterministically composite both shards onto req.image with 0 cross-object bleed!
            shard_pairs: list[tuple[RgbaImage, bytes]] = []
            for child in children:
                assert child.result is not None and child.result.output is not None
                shard_pairs.append((child.result.output.image, shard_masks[child.preferred_gpu_id]))

            composed_img = composite_sharded_rgba_outputs(
                req.image,
                shard_pairs,
                region_mask_weights=req.region_mask_weights,
            )
            max_gpu_ms = max(
                (c.result.output.gpu_ms for c in children if c.result and c.result.output),
                default=0.0,
            )
            alloc_vals = [
                c.result.output.peak_vram_allocated_mb
                for c in children
                if c.result and c.result.output and c.result.output.peak_vram_allocated_mb is not None
            ]
            resv_vals = [
                c.result.output.peak_vram_reserved_mb
                for c in children
                if c.result and c.result.output and c.result.output.peak_vram_reserved_mb is not None
            ]
            first_out = children[0].result.output  # type: ignore[union-attr]
            assert first_out is not None
            combined_applied = dict(first_out.applied_settings)
            combined_applied.update(
                {
                    "auto_commit": False,
                    "per_object_sharding": True,
                    "shard_material_map": shard_mat_map,
                    "shard_gpu_ids": [
                        c.result.gpu_id or c.assigned_gpu_id for c in children if c.result
                    ],
                }
            )
            combined_output = InferenceOutput(
                image=composed_img,
                gpu_ms=max_gpu_ms,
                timing_method=first_out.timing_method,
                peak_vram_allocated_mb=max(alloc_vals) if alloc_vals else None,
                peak_vram_reserved_mb=max(resv_vals) if resv_vals else None,
                steps_executed=max(
                    c.result.output.steps_executed
                    for c in children
                    if c.result and c.result.output
                ),
                applied_settings=combined_applied,
                warnings=tuple(
                    dict.fromkeys(
                        w
                        for c in children
                        if c.result and c.result.output
                        for w in c.result.output.warnings
                    )
                ),
            )

            # Final acceptance gate under lock
            with self._lock:
                accepted, final_status, stale_reason = self._check_acceptance_gate_locked(
                    role=role,
                    project_id=project_id,
                    session_id=session_id,
                    project_generation=project_generation,
                    layer_id=req.layer_id,
                    edit_revision=req.edit_revision,
                    submit_seq=submit_seq,
                    request_id=req.request_id,
                    output_image=composed_img,
                )

            res = ScheduledJobResult(
                request_id=req.request_id,
                layer_id=req.layer_id,
                edit_revision=req.edit_revision,
                project_id=project_id,
                session_id=session_id,
                project_generation=project_generation,
                role=role,
                status=final_status,
                accepted=accepted,
                auto_commit=False,
                gpu_id="gpu0+gpu1",
                output=combined_output if accepted else None,
                queue_wait_ms=max(
                    (c.result.queue_wait_ms for c in children if c.result), default=0.0
                ),
                wall_ms=wall_ms,
                stale_reason=stale_reason,
                failover_rerouted=any(c.failover_rerouted for c in children),
                sharded=True,
                shard_gpu_ids=tuple(
                    c.result.gpu_id or c.assigned_gpu_id for c in children if c.result
                ),
                shard_material_map=shard_mat_map,
                trace_records=tuple(all_traces),
            )
            parent_result_box.append(res)
            parent_done.set()

        joiner = threading.Thread(
            target=_join_shards,
            name=f"assetink-shard-join-{req.request_id[:16]}",
            daemon=True,
        )
        joiner.start()
        self._cond.notify_all()
        return ScheduledJobHandle(req.request_id, self, parent_done, lambda: parent_result_box[0])

    def _preferred_gpu_for_role(self, role: str) -> str:
        if role in ("high_detail_preview", "finish") and "gpu1" in self._slots:
            return "gpu1"
        return "gpu0"

    def _find_surviving_gpu_locked(self, *, exclude: str) -> _GpuSlotState | None:
        for gid, slot in self._slots.items():
            if gid != exclude and slot.healthy:
                return slot
        return None

    def _select_healthy_gpu_locked(self, preferred_gpu_id: str) -> tuple[str | None, bool]:
        pref = self._slots.get(preferred_gpu_id)
        if pref is not None and pref.healthy:
            return preferred_gpu_id, False
        if not self._config.auto_failover:
            return None, False
        survivor = self._find_surviving_gpu_locked(exclude=preferred_gpu_id)
        if survivor is not None:
            return survivor.gpu_id, True
        return None, False

    def _supersede_older_previews_locked(
        self,
        *,
        project_id: str,
        session_id: str,
        layer_id: str,
        newer_revision: int,
    ) -> None:
        for slot in self._slots.values():
            if self._config.supersede_queued_previews:
                kept: deque[_InternalJob] = deque()
                while slot.queue:
                    qjob = slot.queue.popleft()
                    if (
                        qjob.role in ("live_preview", "high_detail_preview")
                        and qjob.project_id == project_id
                        and qjob.session_id == session_id
                        and qjob.req.layer_id == layer_id
                        and qjob.req.edit_revision < newer_revision
                    ):
                        qjob.cancel_event.set()
                        self._finalize_non_executed_job_locked(
                            qjob,
                            status="superseded",
                            stale_reason="superseded_by_newer_stroke",
                        )
                    else:
                        kept.append(qjob)
                slot.queue = kept

            active = slot.active_job
            if (
                self._config.supersede_inflight_previews
                and active is not None
                and active.role in ("live_preview", "high_detail_preview")
                and active.project_id == project_id
                and active.session_id == session_id
                and active.req.layer_id == layer_id
                and active.req.edit_revision < newer_revision
            ):
                active.cancel_event.set()

    def _finalize_non_executed_job_locked(
        self,
        job: _InternalJob,
        *,
        status: str,
        stale_reason: str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> None:
        now_s = time.perf_counter()
        job.state = status
        job.finished_at_s = now_s
        wall_ms = round((now_s - job.submitted_at_s) * 1000.0, 3)
        job.result = ScheduledJobResult(
            request_id=job.request_id,
            layer_id=job.req.layer_id,
            edit_revision=job.req.edit_revision,
            project_id=job.project_id,
            session_id=job.session_id,
            project_generation=job.project_generation,
            role=job.role,
            status=status,
            accepted=False,
            auto_commit=False,
            gpu_id=job.assigned_gpu_id,
            output=None,
            queue_wait_ms=wall_ms,
            wall_ms=wall_ms,
            stale_reason=stale_reason,
            error_code=error_code,
            error_message=error_message,
            failover_rerouted=job.failover_rerouted,
            original_gpu_id=job.original_gpu_id,
        )
        job.done_event.set()

    def _check_acceptance_gate_locked(
        self,
        *,
        role: str,
        project_id: str,
        session_id: str,
        project_generation: int,
        layer_id: str,
        edit_revision: int,
        submit_seq: int,
        request_id: str,
        output_image: RgbaImage,
    ) -> tuple[bool, str, str | None]:
        # 1. Project switch isolation fence
        if (
            project_generation != self._project_generation
            or project_id != self._active_project_id
            or session_id != self._active_session_id
        ):
            return False, "project_fenced", "project_switched"

        # 2. Preview monotonic revision & out-of-order acceptance gate
        # Manual `finish` is never rejected by newer live strokes (users can draw during finish!)
        if role in ("live_preview", "high_detail_preview"):
            fence_key = (project_id, session_id, layer_id)
            fence = self._layer_fences.setdefault(fence_key, _LayerRevisionFence())
            if (
                edit_revision < fence.latest_submitted_revision
                or edit_revision < fence.latest_accepted_revision
                or (
                    edit_revision == fence.latest_accepted_revision
                    and submit_seq < fence.latest_accepted_seq
                )
            ):
                return False, "superseded", "out_of_order_stale_response"

            fence.latest_accepted_revision = edit_revision
            fence.latest_accepted_seq = submit_seq
            fence.latest_accepted_request_id = request_id
            fence.latest_accepted_image = output_image

        return True, "completed", None

    def _record_trace_locked(
        self,
        *,
        job: _InternalJob,
        slot: _GpuSlotState,
        started_ms: float,
        finished_ms: float,
        queue_wait_ms: float,
        gpu_ms: float,
        peak_alloc_mb: float | None,
        peak_reserved_mb: float | None,
        status: str,
        error: str | None = None,
    ) -> GpuExecutionTraceRecord:
        # Detect real overlap against any trace record executed on a DIFFERENT GPU
        overlapping_ids: list[str] = []
        updated_existing: list[tuple[int, GpuExecutionTraceRecord]] = []
        for idx, prev in enumerate(self._trace_records):
            if prev.gpu_id == slot.gpu_id:
                continue
            # Strictly overlapping intervals: max(start) < min(end)
            if max(prev.started_at_ms, started_ms) < min(prev.finished_at_ms, finished_ms):
                overlapping_ids.append(prev.request_id)
                if not prev.overlap_detected or job.request_id not in prev.overlapping_request_ids:
                    new_ids = tuple(dict.fromkeys((*prev.overlapping_request_ids, job.request_id)))
                    updated_existing.append(
                        (
                            idx,
                            replace(
                                prev,
                                overlap_detected=True,
                                overlapping_request_ids=new_ids,
                            ),
                        )
                    )
        for idx, new_rec in updated_existing:
            self._trace_records[idx] = new_rec

        device_label = (
            slot.metadata.gpu_device_name
            if slot.metadata is not None
            else slot.gpu_id
        )
        rec = GpuExecutionTraceRecord(
            request_id=job.request_id,
            parent_request_id=job.parent_request_id,
            gpu_id=slot.gpu_id,
            device=device_label,
            role=job.role,
            project_id=job.project_id,
            session_id=job.session_id,
            project_generation=job.project_generation,
            layer_id=job.req.layer_id,
            edit_revision=job.req.edit_revision,
            started_at_ms=started_ms,
            finished_at_ms=finished_ms,
            duration_ms=max(0.0, finished_ms - started_ms),
            queue_wait_ms=queue_wait_ms,
            gpu_ms=gpu_ms,
            overlap_detected=bool(overlapping_ids),
            overlapping_request_ids=tuple(overlapping_ids),
            peak_vram_allocated_mb=peak_alloc_mb,
            peak_vram_reserved_mb=peak_reserved_mb,
            status=status,
            auto_commit=False,
            failover_rerouted=job.failover_rerouted,
            original_gpu_id=job.original_gpu_id,
            error=error,
        )
        self._trace_records.append(rec)
        if len(self._trace_records) > self._config.max_trace_records:
            del self._trace_records[: len(self._trace_records) - self._config.max_trace_records]

        if peak_alloc_mb is not None:
            if slot.peak_vram_allocated_mb is None or peak_alloc_mb > slot.peak_vram_allocated_mb:
                slot.peak_vram_allocated_mb = peak_alloc_mb
        if peak_reserved_mb is not None:
            if slot.peak_vram_reserved_mb is None or peak_reserved_mb > slot.peak_vram_reserved_mb:
                slot.peak_vram_reserved_mb = peak_reserved_mb

        return rec

    def _worker_loop(self, gpu_id: str) -> None:
        slot = self._slots[gpu_id]
        while True:
            with self._cond:
                while not self._shutdown and (not slot.healthy or not slot.queue):
                    self._cond.wait(timeout=0.1)
                if self._shutdown:
                    return
                if not slot.healthy or not slot.queue:
                    continue
                job = slot.queue.popleft()
                if job.cancel_event.is_set():
                    if job.result is None:
                        status = (
                            "project_fenced"
                            if job.project_generation != self._project_generation
                            else "cancelled"
                        )
                        self._finalize_non_executed_job_locked(
                            job,
                            status=status,
                            stale_reason=(
                                "project_switched"
                                if status == "project_fenced"
                                else "cancelled_before_start"
                            ),
                        )
                    self._publish_health_snapshot_locked()
                    continue
                job.state = "running"
                job.started_at_s = time.perf_counter()
                slot.active_job = job
                self._publish_health_snapshot_locked()

            started_ms = self._now_ms()
            queue_wait_ms = round((job.started_at_s - job.submitted_at_s) * 1000.0, 3)

            output: InferenceOutput | None = None
            caught_exc: Exception | None = None
            cancelled = False

            try:
                output = slot.engine.generate(job.req, cancel_event=job.cancel_event)
            except JobCancelledError:
                cancelled = True
            except Exception as exc:
                caught_exc = exc

            finished_ms = self._now_ms()
            finished_s = time.perf_counter()

            with self._cond:
                slot.active_job = None

                if cancelled:
                    # If GPU was manually marked unhealthy while job was running, reroute cleanly!
                    if (
                        not slot.healthy
                        and not job.explicitly_cancelled
                        and self._config.auto_failover
                        and job.project_generation == self._project_generation
                        and not self._shutdown
                    ):
                        survivor = self._find_surviving_gpu_locked(exclude=gpu_id)
                        if survivor is not None and not job.failover_rerouted:
                            self._record_trace_locked(
                                job=job,
                                slot=slot,
                                started_ms=started_ms,
                                finished_ms=finished_ms,
                                queue_wait_ms=queue_wait_ms,
                                gpu_ms=0.0,
                                peak_alloc_mb=None,
                                peak_reserved_mb=None,
                                status="rerouted_after_gpu_stop",
                                error=slot.last_error,
                            )
                            job.cancel_event = threading.Event()
                            job.state = "queued"
                            job.original_gpu_id = job.original_gpu_id or gpu_id
                            job.assigned_gpu_id = survivor.gpu_id
                            job.failover_rerouted = True
                            survivor.queue.append(job)
                            self._publish_health_snapshot_locked()
                            self._cond.notify_all()
                            continue

                    final_status = (
                        "project_fenced"
                        if job.project_generation != self._project_generation
                        else "cancelled"
                    )
                    trace = self._record_trace_locked(
                        job=job,
                        slot=slot,
                        started_ms=started_ms,
                        finished_ms=finished_ms,
                        queue_wait_ms=queue_wait_ms,
                        gpu_ms=0.0,
                        peak_alloc_mb=None,
                        peak_reserved_mb=None,
                        status=final_status,
                    )
                    job.state = final_status
                    job.finished_at_s = finished_s
                    job.result = ScheduledJobResult(
                        request_id=job.request_id,
                        layer_id=job.req.layer_id,
                        edit_revision=job.req.edit_revision,
                        project_id=job.project_id,
                        session_id=job.session_id,
                        project_generation=job.project_generation,
                        role=job.role,
                        status=final_status,
                        accepted=False,
                        auto_commit=False,
                        gpu_id=gpu_id,
                        output=None,
                        queue_wait_ms=queue_wait_ms,
                        wall_ms=round((finished_s - job.submitted_at_s) * 1000.0, 3),
                        stale_reason=(
                            "project_switched"
                            if final_status == "project_fenced"
                            else "cancelled_during_execution"
                        ),
                        failover_rerouted=job.failover_rerouted,
                        original_gpu_id=job.original_gpu_id,
                        trace_records=(trace,),
                    )
                    self._publish_health_snapshot_locked()
                    job.done_event.set()
                    continue

                if caught_exc is not None:
                    # Single-GPU failover: mark this GPU unhealthy & reroute to surviving GPU!
                    slot.healthy = False
                    slot.failure_count += 1
                    slot.last_error = str(caught_exc)
                    slot.failed_at_ms = finished_ms
                    self._failover_events.append(
                        {
                            "timestamp_ms": round(finished_ms, 3),
                            "gpu_id": gpu_id,
                            "phase": "inference",
                            "request_id": job.request_id,
                            "error_type": type(caught_exc).__name__,
                            "reason": str(caught_exc),
                        }
                    )
                    trace = self._record_trace_locked(
                        job=job,
                        slot=slot,
                        started_ms=started_ms,
                        finished_ms=finished_ms,
                        queue_wait_ms=queue_wait_ms,
                        gpu_ms=0.0,
                        peak_alloc_mb=None,
                        peak_reserved_mb=None,
                        status="failed",
                        error=str(caught_exc),
                    )
                    survivor = (
                        self._find_surviving_gpu_locked(exclude=gpu_id)
                        if self._config.auto_failover
                        else None
                    )

                    # Reroute any queued jobs on the failed GPU to the survivor
                    while slot.queue:
                        qjob = slot.queue.popleft()
                        if survivor is not None:
                            qjob.original_gpu_id = qjob.original_gpu_id or gpu_id
                            qjob.assigned_gpu_id = survivor.gpu_id
                            qjob.failover_rerouted = True
                            survivor.queue.append(qjob)
                        else:
                            self._finalize_non_executed_job_locked(
                                qjob,
                                status="failed",
                                error_code="ALL_GPUS_UNHEALTHY",
                                error_message=f"GPU '{gpu_id}' failed and no survivor GPU remains",
                            )

                    if survivor is not None and not job.cancel_event.is_set() and not job.failover_rerouted:
                        job.state = "queued"
                        job.original_gpu_id = gpu_id
                        job.assigned_gpu_id = survivor.gpu_id
                        job.failover_rerouted = True
                        survivor.queue.append(job)
                        self._publish_health_snapshot_locked()
                        self._cond.notify_all()
                        continue

                    err_code = (
                        "GPU_OUT_OF_MEMORY"
                        if isinstance(caught_exc, GpuOutOfMemoryError)
                        else (
                            "GPU_POLICY_ERROR"
                            if isinstance(caught_exc, GpuPolicyError)
                            else "INFERENCE_FAILED"
                        )
                    )
                    job.state = "failed"
                    job.finished_at_s = finished_s
                    job.result = ScheduledJobResult(
                        request_id=job.request_id,
                        layer_id=job.req.layer_id,
                        edit_revision=job.req.edit_revision,
                        project_id=job.project_id,
                        session_id=job.session_id,
                        project_generation=job.project_generation,
                        role=job.role,
                        status="failed",
                        accepted=False,
                        auto_commit=False,
                        gpu_id=gpu_id,
                        output=None,
                        queue_wait_ms=queue_wait_ms,
                        wall_ms=round((finished_s - job.submitted_at_s) * 1000.0, 3),
                        error_code=err_code,
                        error_message=str(caught_exc),
                        failover_rerouted=job.failover_rerouted,
                        original_gpu_id=job.original_gpu_id,
                        trace_records=(trace,),
                    )
                    self._publish_health_snapshot_locked()
                    job.done_event.set()
                    continue

                # Success path
                assert output is not None
                slot.completed_count += 1
                if job.is_shard_child:
                    accepted = (
                        job.project_generation == self._project_generation
                        and job.project_id == self._active_project_id
                        and job.session_id == self._active_session_id
                    )
                    final_status = "completed" if accepted else "project_fenced"
                    stale_reason = None if accepted else "project_switched"
                else:
                    accepted, final_status, stale_reason = self._check_acceptance_gate_locked(
                        role=job.role,
                        project_id=job.project_id,
                        session_id=job.session_id,
                        project_generation=job.project_generation,
                        layer_id=job.req.layer_id,
                        edit_revision=job.req.edit_revision,
                        submit_seq=job.submit_seq,
                        request_id=job.request_id,
                        output_image=output.image,
                    )

                trace = self._record_trace_locked(
                    job=job,
                    slot=slot,
                    started_ms=started_ms,
                    finished_ms=finished_ms,
                    queue_wait_ms=queue_wait_ms,
                    gpu_ms=output.gpu_ms,
                    peak_alloc_mb=output.peak_vram_allocated_mb,
                    peak_reserved_mb=output.peak_vram_reserved_mb,
                    status=final_status,
                )
                job.state = final_status
                job.finished_at_s = finished_s
                job.result = ScheduledJobResult(
                    request_id=job.request_id,
                    layer_id=job.req.layer_id,
                    edit_revision=job.req.edit_revision,
                    project_id=job.project_id,
                    session_id=job.session_id,
                    project_generation=job.project_generation,
                    role=job.role,
                    status=final_status,
                    accepted=accepted,
                    auto_commit=False,
                    gpu_id=gpu_id,
                    output=output if accepted else None,
                    queue_wait_ms=queue_wait_ms,
                    wall_ms=round((finished_s - job.submitted_at_s) * 1000.0, 3),
                    stale_reason=stale_reason,
                    failover_rerouted=job.failover_rerouted,
                    original_gpu_id=job.original_gpu_id,
                    trace_records=(trace,),
                )
                self._publish_health_snapshot_locked()
                job.done_event.set()

    # -----------------------------------------------------------------------
    # Telemetry, health & concurrency proof API
    # -----------------------------------------------------------------------

    def get_accepted_layer_state(
        self,
        layer_id: str,
        *,
        project_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            pid = project_id or self._active_project_id
            sid = session_id or self._active_session_id
            fence = self._layer_fences.get((pid, sid, layer_id))
            if fence is None:
                return {
                    "project_id": pid,
                    "session_id": sid,
                    "layer_id": layer_id,
                    "latest_submitted_revision": -1,
                    "latest_accepted_revision": -1,
                    "latest_accepted_request_id": None,
                }
            return {
                "project_id": pid,
                "session_id": sid,
                "layer_id": layer_id,
                "latest_submitted_revision": fence.latest_submitted_revision,
                "latest_accepted_revision": fence.latest_accepted_revision,
                "latest_accepted_request_id": fence.latest_accepted_request_id,
            }

    def health_snapshot(self) -> dict[str, Any]:
        snap = self._published_health_snapshot
        return {
            **snap,
            "gpus": {gid: dict(g) for gid, g in snap["gpus"].items()},
            "failover_events": list(snap["failover_events"]),
        }

    def get_execution_trace(self) -> list[GpuExecutionTraceRecord]:
        with self._lock:
            return list(self._trace_records)

    def compute_concurrency_report(self) -> dict[str, Any]:
        """Produce structured per-GPU concurrency overlap proof & `request_id` correlation."""
        with self._lock:
            records = list(self._trace_records)
            failovers = list(self._failover_events)
            slot_meta = {
                gid: {
                    "healthy": s.healthy,
                    "failure_count": s.failure_count,
                    "completed_count": s.completed_count,
                    "peak_vram_allocated_mb": s.peak_vram_allocated_mb,
                    "peak_vram_reserved_mb": s.peak_vram_reserved_mb,
                    "device_name": s.metadata.gpu_device_name if s.metadata else gid,
                }
                for gid, s in self._slots.items()
            }

        overlap_pairs: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for i, a in enumerate(records):
            for b in records[i + 1 :]:
                if a.gpu_id == b.gpu_id:
                    continue
                ov_start = max(a.started_at_ms, b.started_at_ms)
                ov_end = min(a.finished_at_ms, b.finished_at_ms)
                if ov_start < ov_end:
                    key = (min(a.request_id, b.request_id), max(a.request_id, b.request_id))
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        overlap_pairs.append(
                            {
                                "gpu_a": a.gpu_id,
                                "request_a": a.request_id,
                                "role_a": a.role,
                                "gpu_b": b.gpu_id,
                                "request_b": b.request_id,
                                "role_b": b.role,
                                "overlap_ms": round(ov_end - ov_start, 3),
                            }
                        )

        request_index: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            corr_key = rec.parent_request_id or rec.request_id
            request_index.setdefault(corr_key, []).append(rec.to_dict())

        return {
            "overlap_detected": len(overlap_pairs) > 0,
            "overlap_pair_count": len(overlap_pairs),
            "max_overlap_ms": max((p["overlap_ms"] for p in overlap_pairs), default=0.0),
            "overlap_pairs": overlap_pairs,
            "per_gpu_summary": slot_meta,
            "failover_event_count": len(failovers),
            "failover_events": failovers,
            "trace_count": len(records),
            "trace": [r.to_dict() for r in records],
            "request_id_correlation": request_index,
        }
