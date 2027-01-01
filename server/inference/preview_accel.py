"""Reusable GPU preview acceleration primitives for AssetInk (Issue #47).

Provides three composable, thread-safe helpers designed for clean integration
into both benchmark scripts and `server/inference/diffusers_engine.py`:

1. `PromptEmbedCache`:
   Thread-safe LRU cache keyed by
   `(prompt, negative_prompt, guidance_scale, do_cfg, model_id, device, dtype)`
   storing `(prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds,
   negative_pooled_prompt_embeds)` via `pipe.encode_prompt(...)`, with graceful
   fallback when a pipeline lacks `encode_prompt`.

2. `TinyVaePreviewManager`:
   Manages zero-reload swapping of `pipe.vae` between full SDXL `AutoencoderKL`
   (`finish`) and `madebyollin/taesdxl` (`diffusers.AutoencoderTiny`, `preview`),
   with explicit `(device, torch_dtype)` casting (`bf16` safe on A100/H100).

3. `PreviewResolutionAdapter`:
   Aspect-ratio-preserving multiple-of-8 RGB downscaling for fast preview
   inference and exact `(W, H)` upscaling afterward using Pillow `LANCZOS`
   with a pure-Python stdlib bilinear fallback.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import threading
import time
from typing import Any, NamedTuple

DEFAULT_TAESDXL_REPO = "madebyollin/taesdxl"


class PromptEmbeddings(NamedTuple):
    """Cached SDXL text encoder outputs returned by `pipe.encode_prompt(...)`."""

    prompt_embeds: Any
    negative_prompt_embeds: Any
    pooled_prompt_embeds: Any
    negative_pooled_prompt_embeds: Any


PromptCacheKey = tuple[str, str, float, bool, str, str, str]


def _canonical_dtype_key(dtype: Any) -> str:
    """Normalize string or torch.dtype representations to a canonical cache key token."""
    raw = str(dtype).strip().lower()
    if raw in ("bf16", "bfloat16", "torch.bfloat16"):
        return "bf16"
    if raw in ("fp16", "float16", "half", "torch.float16"):
        return "fp16"
    if raw in ("fp32", "float32", "float", "torch.float32"):
        return "fp32"
    return raw


def _canonical_device_key(device: Any) -> str:
    return str(device).strip().lower()


def _maybe_cast_tensor(tensor: Any, *, device: Any | None, torch_dtype: Any | None) -> Any:
    if tensor is None or not hasattr(tensor, "to"):
        return tensor
    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    if torch_dtype is not None:
        kwargs["dtype"] = torch_dtype
    if not kwargs:
        return tensor
    try:
        return tensor.to(**kwargs)
    except TypeError:
        # Handle minimal test fakes with positional or subset `.to(...)` signatures
        if device is not None and torch_dtype is not None:
            try:
                return tensor.to(device, torch_dtype)
            except TypeError:
                return tensor.to(device)
        if device is not None:
            return tensor.to(device)
        return tensor.to(torch_dtype)


def prompt_kwargs_for_pipe(
    embeds: PromptEmbeddings | None,
    *,
    prompt: str,
    negative_prompt: str | None,
    do_cfg: bool,
) -> dict[str, Any]:
    """Build Diffusers SDXL pipeline kwargs from cached embeddings or raw prompts.

    Diffusers raises a ValueError if both `prompt` and `prompt_embeds` are passed
    simultaneously, so callers should merge this helper's output instead of setting
    both sets of keys.
    """
    if embeds is not None:
        kwargs: dict[str, Any] = {
            "prompt_embeds": embeds.prompt_embeds,
            "pooled_prompt_embeds": embeds.pooled_prompt_embeds,
        }
        if do_cfg:
            if embeds.negative_prompt_embeds is not None:
                kwargs["negative_prompt_embeds"] = embeds.negative_prompt_embeds
            if embeds.negative_pooled_prompt_embeds is not None:
                kwargs["negative_pooled_prompt_embeds"] = embeds.negative_pooled_prompt_embeds
        return kwargs

    fallback: dict[str, Any] = {"prompt": prompt}
    if do_cfg and negative_prompt:
        fallback["negative_prompt"] = negative_prompt
    return fallback


class PromptEmbedCache:
    """Thread-safe LRU cache for SDXL prompt embeddings (`pipe.encode_prompt`).

    Cache key:
        `(prompt, negative_prompt, guidance_scale, do_cfg, model_id, device, dtype)`
    Cache value:
        `PromptEmbeddings(prompt_embeds, negative_prompt_embeds,
                          pooled_prompt_embeds, negative_pooled_prompt_embeds)`
    """

    def __init__(
        self,
        maxsize: int = 32,
        *,
        torch_module: Any | None = None,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"PromptEmbedCache maxsize must be >= 1, got {maxsize}.")
        self._maxsize = int(maxsize)
        self._torch = torch_module
        self._lock = threading.RLock()
        self._entries: OrderedDict[PromptCacheKey, PromptEmbeddings] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._fallbacks = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def make_key(
        self,
        *,
        prompt: str,
        negative_prompt: str | None,
        guidance_scale: float,
        do_cfg: bool | None = None,
        model_id: str = "",
        device: Any = "cuda",
        dtype: Any = "bf16",
    ) -> PromptCacheKey:
        resolved_do_cfg = (float(guidance_scale) > 1.0) if do_cfg is None else bool(do_cfg)
        neg_str = "" if negative_prompt is None else str(negative_prompt)
        return (
            str(prompt),
            neg_str,
            round(float(guidance_scale), 6),
            resolved_do_cfg,
            str(model_id),
            _canonical_device_key(device),
            _canonical_dtype_key(dtype),
        )

    def _resolve_no_grad_context(self) -> Any:
        torch_mod = self._torch
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                return nullcontext()
        no_grad = getattr(torch_mod, "no_grad", None)
        if callable(no_grad):
            return no_grad()
        inf_mode = getattr(torch_mod, "inference_mode", None)
        if callable(inf_mode):
            return inf_mode()
        return nullcontext()

    def _resolve_device_arg(self, device: Any) -> Any:
        if not isinstance(device, str):
            return device
        torch_mod = self._torch
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                return device
        device_ctor = getattr(torch_mod, "device", None)
        if callable(device_ctor):
            try:
                return device_ctor(device)
            except Exception:
                return device
        return device

    @staticmethod
    def _build_encode_kwargs(
        encode_fn: Any,
        *,
        prompt: str,
        negative_prompt: str | None,
        do_cfg: bool,
        device_arg: Any,
        num_images_per_prompt: int,
    ) -> dict[str, Any]:
        desired: dict[str, Any] = {
            "prompt": prompt,
            "prompt_2": None,
            "device": device_arg,
            "num_images_per_prompt": num_images_per_prompt,
            "do_classifier_free_guidance": do_cfg,
            "negative_prompt": negative_prompt if do_cfg else None,
            "negative_prompt_2": None,
        }
        try:
            sig = inspect.signature(encode_fn)
        except (TypeError, ValueError):
            return desired

        has_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if has_var_kw:
            return desired
        return {k: v for k, v in desired.items() if k in sig.parameters}

    def get_or_encode(
        self,
        pipe: Any,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        guidance_scale: float = 1.5,
        do_cfg: bool | None = None,
        model_id: str = "",
        device: Any = "cuda",
        dtype: Any = "bf16",
        torch_dtype: Any | None = None,
        num_images_per_prompt: int = 1,
    ) -> PromptEmbeddings | None:
        """Return cached SDXL prompt embeddings or compute & cache via `pipe.encode_prompt`.

        Falls back gracefully by returning `None` if `pipe` lacks a callable
        `encode_prompt` method or does not return the expected 4-tuple.
        """
        encode_fn = getattr(pipe, "encode_prompt", None)
        if not callable(encode_fn):
            with self._lock:
                self._fallbacks += 1
            return None

        resolved_do_cfg = (float(guidance_scale) > 1.0) if do_cfg is None else bool(do_cfg)
        key = self.make_key(
            prompt=prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            do_cfg=resolved_do_cfg,
            model_id=model_id,
            device=device,
            dtype=dtype,
        )

        with self._lock:
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self._hits += 1
                return cached

            device_arg = self._resolve_device_arg(device)
            encode_kwargs = self._build_encode_kwargs(
                encode_fn,
                prompt=prompt,
                negative_prompt=negative_prompt,
                do_cfg=resolved_do_cfg,
                device_arg=device_arg,
                num_images_per_prompt=num_images_per_prompt,
            )

            # Use torch.no_grad() (rather than inference_mode) so cached tensors
            # remain compatible with torch.compile / CUDA Graphs as well as inference_mode.
            with self._resolve_no_grad_context():
                encoded = encode_fn(**encode_kwargs)

            if not isinstance(encoded, tuple) or len(encoded) != 4:
                self._fallbacks += 1
                return None

            pe, npe, ppe, nppe = encoded
            if torch_dtype is not None:
                pe = _maybe_cast_tensor(pe, device=device_arg, torch_dtype=torch_dtype)
                npe = _maybe_cast_tensor(npe, device=device_arg, torch_dtype=torch_dtype)
                ppe = _maybe_cast_tensor(ppe, device=device_arg, torch_dtype=torch_dtype)
                nppe = _maybe_cast_tensor(nppe, device=device_arg, torch_dtype=torch_dtype)

            result = PromptEmbeddings(
                prompt_embeds=pe,
                negative_prompt_embeds=npe,
                pooled_prompt_embeds=ppe,
                negative_pooled_prompt_embeds=nppe,
            )
            self._misses += 1
            self._entries[key] = result
            self._entries.move_to_end(key)
            while len(self._entries) > self._maxsize:
                self._entries.popitem(last=False)
            return result

    def clear(self) -> None:
        """Remove all cached embeddings and reset hit/miss counters."""
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._fallbacks = 0

    def stats(self) -> dict[str, int]:
        """Return cache statistics (`hits`, `misses`, `entries`, plus `maxsize`, `fallbacks`)."""
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._entries),
                "maxsize": self._maxsize,
                "fallbacks": self._fallbacks,
            }


class TinyVaePreviewManager:
    """Zero-reload swap manager between full SDXL `AutoencoderKL` and `madebyollin/taesdxl`.

    Loads `AutoencoderTiny` at most once, casts it explicitly to `(device, torch_dtype)`
    so `bf16` A100/H100 runs never hit dtype mismatches, and keeps the full VAE
    resident so `use_preview_vae(pipe)` / `use_finish_vae(pipe)` perform O(1)
    reference swaps with zero weight reload.
    """

    def __init__(
        self,
        *,
        taesdxl_repo: str = DEFAULT_TAESDXL_REPO,
        revision: str | None = None,
        local_files_only: bool = False,
        torch_module: Any | None = None,
        diffusers_module: Any | None = None,
    ) -> None:
        self._taesdxl_repo = taesdxl_repo
        self._revision = revision
        self._local_files_only = local_files_only
        self._torch = torch_module
        self._diffusers = diffusers_module
        self._lock = threading.RLock()

        self._full_vae: Any | None = None
        self._tiny_vae: Any | None = None
        self._active_vae: str = "full"
        self._load_count: int = 0
        self._load_wall_ms: float | None = None
        self._device: Any | None = None
        self._torch_dtype: Any | None = None

    @property
    def taesdxl_repo(self) -> str:
        return self._taesdxl_repo

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._tiny_vae is not None

    @property
    def active_vae(self) -> str:
        with self._lock:
            return self._active_vae

    @property
    def load_count(self) -> int:
        with self._lock:
            return self._load_count

    @property
    def load_wall_ms(self) -> float | None:
        with self._lock:
            return self._load_wall_ms

    @property
    def full_vae(self) -> Any | None:
        with self._lock:
            return self._full_vae

    @property
    def tiny_vae(self) -> Any | None:
        with self._lock:
            return self._tiny_vae

    def _import_diffusers(self) -> Any:
        if self._diffusers is not None:
            return self._diffusers
        import diffusers as diffusers_mod  # type: ignore[import-not-found]

        self._diffusers = diffusers_mod
        return diffusers_mod

    def _sync_cuda_if_needed(self, device: Any) -> None:
        if not str(device).startswith("cuda"):
            return
        torch_mod = self._torch
        if torch_mod is None:
            try:
                import torch as torch_mod  # type: ignore[import-not-found]
            except ImportError:
                return
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            if callable(getattr(cuda, "synchronize", None)):
                cuda.synchronize(0)

    def _cast_vae(self, vae: Any, *, device: Any, torch_dtype: Any) -> Any:
        if not hasattr(vae, "to"):
            return vae
        try:
            casted = vae.to(device=device, dtype=torch_dtype)
        except TypeError:
            casted = vae.to(device)
        return casted if casted is not None else vae

    def load_tiny_vae(
        self,
        pipe: Any,
        *,
        device: Any,
        torch_dtype: Any,
    ) -> float:
        """Load `AutoencoderTiny` once and cast explicitly to `(device, torch_dtype)`.

        Captures `pipe.vae` as the full finish VAE on first call without modifying
        `pipe.vae`. Subsequent calls are no-ops (`load_count` remains 1) and return
        `0.0` ms.
        """
        with self._lock:
            if self._full_vae is None:
                self._full_vae = pipe.vae

            if self._tiny_vae is not None:
                if self._device != device or self._torch_dtype != torch_dtype:
                    self._tiny_vae = self._cast_vae(
                        self._tiny_vae, device=device, torch_dtype=torch_dtype
                    )
                    self._device = device
                    self._torch_dtype = torch_dtype
                return 0.0

            diffusers_mod = self._import_diffusers()
            tiny_cls = getattr(diffusers_mod, "AutoencoderTiny", None)
            if tiny_cls is None:
                raise RuntimeError("diffusers.AutoencoderTiny is not available in this diffusers build.")

            self._sync_cuda_if_needed(device)
            t0 = time.perf_counter()
            load_kwargs: dict[str, Any] = {
                "torch_dtype": torch_dtype,
                "local_files_only": self._local_files_only,
            }
            if self._revision:
                load_kwargs["revision"] = self._revision

            tiny_vae = tiny_cls.from_pretrained(self._taesdxl_repo, **load_kwargs)
            tiny_vae = self._cast_vae(tiny_vae, device=device, torch_dtype=torch_dtype)
            if hasattr(tiny_vae, "eval") and callable(tiny_vae.eval):
                tiny_vae.eval()
            self._sync_cuda_if_needed(device)

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._tiny_vae = tiny_vae
            self._device = device
            self._torch_dtype = torch_dtype
            self._load_count += 1
            self._load_wall_ms = wall_ms
            return wall_ms

    def use_preview_vae(
        self,
        pipe: Any,
        *,
        device: Any | None = None,
        torch_dtype: Any | None = None,
    ) -> float:
        """Swap `pipe.vae` to resident `AutoencoderTiny` (`taesdxl`) and return `switch_ms`."""
        with self._lock:
            if self._full_vae is None:
                self._full_vae = pipe.vae

            if self._tiny_vae is None:
                resolved_device = (
                    device
                    if device is not None
                    else (
                        self._device
                        if self._device is not None
                        else getattr(pipe, "device", "cuda")
                    )
                )
                resolved_dtype = (
                    torch_dtype
                    if torch_dtype is not None
                    else (
                        self._torch_dtype
                        if self._torch_dtype is not None
                        else getattr(pipe, "dtype", None)
                    )
                )
                self.load_tiny_vae(pipe, device=resolved_device, torch_dtype=resolved_dtype)

            t0 = time.perf_counter()
            pipe.vae = self._tiny_vae
            self._active_vae = "tiny"
            return round((time.perf_counter() - t0) * 1000.0, 3)

    def use_finish_vae(self, pipe: Any) -> float:
        """Swap `pipe.vae` back to full SDXL `AutoencoderKL` and return `switch_ms`."""
        with self._lock:
            if self._full_vae is None:
                self._full_vae = pipe.vae

            t0 = time.perf_counter()
            pipe.vae = self._full_vae
            self._active_vae = "full"
            return round((time.perf_counter() - t0) * 1000.0, 3)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "taesdxl_repo": self._taesdxl_repo,
                "is_loaded": self._tiny_vae is not None,
                "active_vae": self._active_vae,
                "load_count": self._load_count,
                "weights_reloaded": self._load_count > 1,
                "load_wall_ms": self._load_wall_ms,
            }


@dataclass(frozen=True)
class ResizedRgb:
    """Result returned by `PreviewResolutionAdapter` downscale / upscale operations."""

    rgb_bytes: bytes
    width: int
    height: int
    original_width: int
    original_height: int
    resized: bool
    method: str  # "identity" | "pil_lanczos" | "stdlib_bilinear"
    resize_ms: float


def _resize_rgb_bilinear_stdlib(
    rgb: bytes,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
) -> bytes:
    """Pure-Python 8-bit RGB bilinear resizer (fixed-point weights, zero external deps)."""
    if src_w == dst_w and src_h == dst_h:
        return rgb

    src_stride = src_w * 3
    dst_stride = dst_w * 3
    out = bytearray(dst_w * dst_h * 3)

    # Exact 2x box-bilinear fast path: w00=w01=w10=w11=16384 -> (a+b+c+d+2) >> 2
    if src_w == dst_w * 2 and src_h == dst_h * 2:
        for y in range(dst_h):
            row0 = (y * 2) * src_stride
            row1 = row0 + src_stride
            d = y * dst_stride
            for x in range(dst_w):
                s0 = row0 + x * 6
                s1 = row1 + x * 6
                out[d] = (rgb[s0] + rgb[s0 + 3] + rgb[s1] + rgb[s1 + 3] + 2) >> 2
                out[d + 1] = (rgb[s0 + 1] + rgb[s0 + 4] + rgb[s1 + 1] + rgb[s1 + 4] + 2) >> 2
                out[d + 2] = (rgb[s0 + 2] + rgb[s0 + 5] + rgb[s1 + 2] + rgb[s1 + 5] + 2) >> 2
                d += 3
        return bytes(out)

    scale_x = src_w / float(dst_w)
    scale_y = src_h / float(dst_h)
    max_x = src_w - 1
    max_y = src_h - 1

    # Precompute destination byte offset, source byte offsets, and 8-bit fixed-point weights (0..256)
    x_table: list[tuple[int, int, int, int, int]] = []
    for x in range(dst_w):
        sx = (x + 0.5) * scale_x - 0.5
        d_off = x * 3
        if sx <= 0.0:
            x_table.append((d_off, 0, 0, 256, 0))
        elif sx >= max_x:
            off = max_x * 3
            x_table.append((d_off, off, off, 256, 0))
        else:
            x0 = int(sx)
            x1 = x0 + 1
            wx1 = int(round((sx - x0) * 256.0))
            wx0 = 256 - wx1
            x_table.append((d_off, x0 * 3, x1 * 3, wx0, wx1))

    for y in range(dst_h):
        sy = (y + 0.5) * scale_y - 0.5
        if sy <= 0.0:
            y0 = y1 = 0
            wy0, wy1 = 256, 0
        elif sy >= max_y:
            y0 = y1 = max_y
            wy0, wy1 = 256, 0
        else:
            y0 = int(sy)
            y1 = y0 + 1
            wy1 = int(round((sy - y0) * 256.0))
            wy0 = 256 - wy1

        row0 = y0 * src_stride
        dst_row = y * dst_stride

        if wy1 == 0:
            for d_off, x0_3, x1_3, wx0, wx1 in x_table:
                p00 = row0 + x0_3
                p01 = row0 + x1_3
                d = dst_row + d_off
                out[d] = (rgb[p00] * wx0 + rgb[p01] * wx1 + 128) >> 8
                out[d + 1] = (rgb[p00 + 1] * wx0 + rgb[p01 + 1] * wx1 + 128) >> 8
                out[d + 2] = (rgb[p00 + 2] * wx0 + rgb[p01 + 2] * wx1 + 128) >> 8
        elif wy0 == 0:
            row1 = y1 * src_stride
            for d_off, x0_3, x1_3, wx0, wx1 in x_table:
                p10 = row1 + x0_3
                p11 = row1 + x1_3
                d = dst_row + d_off
                out[d] = (rgb[p10] * wx0 + rgb[p11] * wx1 + 128) >> 8
                out[d + 1] = (rgb[p10 + 1] * wx0 + rgb[p11 + 1] * wx1 + 128) >> 8
                out[d + 2] = (rgb[p10 + 2] * wx0 + rgb[p11 + 2] * wx1 + 128) >> 8
        else:
            row1 = y1 * src_stride
            for d_off, x0_3, x1_3, wx0, wx1 in x_table:
                p00 = row0 + x0_3
                p01 = row0 + x1_3
                p10 = row1 + x0_3
                p11 = row1 + x1_3
                d = dst_row + d_off

                w00 = wx0 * wy0
                w01 = wx1 * wy0
                w10 = wx0 * wy1
                w11 = wx1 * wy1

                out[d] = (
                    rgb[p00] * w00 + rgb[p01] * w01 + rgb[p10] * w10 + rgb[p11] * w11 + 32768
                ) >> 16
                out[d + 1] = (
                    rgb[p00 + 1] * w00
                    + rgb[p01 + 1] * w01
                    + rgb[p10 + 1] * w10
                    + rgb[p11 + 1] * w11
                    + 32768
                ) >> 16
                out[d + 2] = (
                    rgb[p00 + 2] * w00
                    + rgb[p01 + 2] * w01
                    + rgb[p10 + 2] * w10
                    + rgb[p11 + 2] * w11
                    + 32768
                ) >> 16

    return bytes(out)


class PreviewResolutionAdapter:
    """Resize RGB buffers to target preview resolution (aspect-preserving, multiple-of-8)
    using Pillow `LANCZOS` (with stdlib bilinear fallback) and restore exact `(W, H)`.
    """

    def __init__(
        self,
        *,
        max_side: int = 768,
        multiple: int = 8,
        min_side: int = 64,
        pil_image_module: Any | None = None,
        force_stdlib_fallback: bool = False,
    ) -> None:
        if multiple < 1:
            raise ValueError(f"multiple must be >= 1, got {multiple}.")
        if max_side < multiple:
            raise ValueError(f"max_side ({max_side}) must be >= multiple ({multiple}).")
        if min_side < multiple or min_side > max_side:
            raise ValueError(
                f"min_side ({min_side}) must be in [{multiple}, {max_side}]."
            )
        self._max_side = int(max_side)
        self._multiple = int(multiple)
        self._min_side = int(min_side)
        self._pil_image = pil_image_module
        self._force_stdlib_fallback = bool(force_stdlib_fallback)

    @property
    def max_side(self) -> int:
        return self._max_side

    @property
    def multiple(self) -> int:
        return self._multiple

    def compute_target_size(self, width: int, height: int) -> tuple[int, int]:
        """Compute aspect-ratio-preserving multiple-of-8 preview dimensions <= `max_side`."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Image dimensions must be positive, got {width}x{height}.")

        cap = max(self._multiple, (self._max_side // self._multiple) * self._multiple)
        floor = max(self._multiple, (self._min_side // self._multiple) * self._multiple)

        longest = max(width, height)
        if longest <= cap:
            # Never upscale small inputs; still align to multiple-of-8 when needed.
            if width % self._multiple == 0 and height % self._multiple == 0:
                return (width, height)
            aligned_w = max(self._multiple, int(round(width / self._multiple)) * self._multiple)
            aligned_h = max(self._multiple, int(round(height / self._multiple)) * self._multiple)
            return (min(cap, aligned_w), min(cap, aligned_h))

        scale = cap / float(longest)
        raw_w = width * scale
        raw_h = height * scale
        target_w = int(round(raw_w / self._multiple)) * self._multiple
        target_h = int(round(raw_h / self._multiple)) * self._multiple
        target_w = max(floor, min(cap, target_w))
        target_h = max(floor, min(cap, target_h))
        return (target_w, target_h)

    def _resolve_pil_image(self) -> Any | None:
        if self._force_stdlib_fallback:
            return None
        if self._pil_image is not None:
            return self._pil_image
        try:
            from PIL import Image as pil_mod  # type: ignore[import-not-found]
        except ImportError:
            return None
        self._pil_image = pil_mod
        return pil_mod

    def resize_rgb(
        self,
        rgb_bytes: bytes,
        src_w: int,
        src_h: int,
        dst_w: int,
        dst_h: int,
    ) -> tuple[bytes, str]:
        """Resize 8-bit RGB buffer via Pillow LANCZOS or stdlib bilinear fallback."""
        if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
            raise ValueError(
                f"Dimensions must be positive, got {src_w}x{src_h} -> {dst_w}x{dst_h}."
            )
        expected = src_w * src_h * 3
        if len(rgb_bytes) != expected:
            raise ValueError(
                f"RGB buffer length mismatch for {src_w}x{src_h}: expected {expected}, got {len(rgb_bytes)}."
            )
        if src_w == dst_w and src_h == dst_h:
            return rgb_bytes, "identity"

        pil_mod = self._resolve_pil_image()
        if pil_mod is not None and hasattr(pil_mod, "frombytes"):
            try:
                img = pil_mod.frombytes("RGB", (src_w, src_h), rgb_bytes)
                if hasattr(img, "resize") and callable(img.resize):
                    resampling = getattr(pil_mod, "Resampling", pil_mod)
                    lanczos = getattr(resampling, "LANCZOS", getattr(resampling, "BICUBIC", 1))
                    out_img = img.resize((dst_w, dst_h), resample=lanczos)
                    out_bytes = out_img.tobytes()
                    if len(out_bytes) == dst_w * dst_h * 3:
                        return out_bytes, "pil_lanczos"
            except Exception:
                # Fall back cleanly to stdlib bilinear if a fake/broken Pillow object fails.
                pass

        return _resize_rgb_bilinear_stdlib(rgb_bytes, src_w, src_h, dst_w, dst_h), "stdlib_bilinear"

    def downscale_for_preview(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
    ) -> ResizedRgb:
        """Downscale input RGB buffer to aspect-preserving multiple-of-8 preview resolution."""
        target_w, target_h = self.compute_target_size(width, height)
        t0 = time.perf_counter()
        out_bytes, method = self.resize_rgb(rgb_bytes, width, height, target_w, target_h)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ResizedRgb(
            rgb_bytes=out_bytes,
            width=target_w,
            height=target_h,
            original_width=width,
            original_height=height,
            resized=(target_w != width or target_h != height),
            method=method,
            resize_ms=elapsed_ms,
        )

    def upscale_to_original(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
        original_width: int,
        original_height: int,
    ) -> ResizedRgb:
        """Upscale preview output RGB buffer back to exact original `(W, H)` dimensions."""
        t0 = time.perf_counter()
        out_bytes, method = self.resize_rgb(
            rgb_bytes, width, height, original_width, original_height
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ResizedRgb(
            rgb_bytes=out_bytes,
            width=original_width,
            height=original_height,
            original_width=original_width,
            original_height=original_height,
            resized=(width != original_width or height != original_height),
            method=method,
            resize_ms=elapsed_ms,
        )


__all__ = [
    "DEFAULT_TAESDXL_REPO",
    "PreviewResolutionAdapter",
    "PromptCacheKey",
    "PromptEmbedCache",
    "PromptEmbeddings",
    "ResizedRgb",
    "TinyVaePreviewManager",
    "prompt_kwargs_for_pipe",
]
